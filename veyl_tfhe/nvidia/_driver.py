"""Shared CUDA driver and NVRTC helpers for the NVIDIA backend.

Provides error handling, kernel-argument marshalling, and NVRTC compilation
for the NTT, primitive, and TGSW kernel modules.
"""

from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
import ctypes
from functools import lru_cache, wraps
from threading import Lock, local

import numpy

from .runtime import ensure_cuda_path

ensure_cuda_path()

import cupy
from cuda.bindings import driver, nvrtc


DEFAULT_BLOCK_SIZE = 256
DEFAULT_NVRTC_OPTIONS = (b'--std=c++17', b'--device-int128')
NULL_PTR = ctypes.c_uint64(0)
_PACKER_LOCAL = local()
_CUPY_NDARRAY = cupy.ndarray
_NUMPY_NDARRAY = numpy.ndarray
_NUMPY_GENERIC = numpy.generic
_CTYPES_DATA = ctypes._SimpleCData
_CTYPES_ARRAY = ctypes.Array
_CTYPES_STRUCT = ctypes.Structure


def status_code(err) -> int:
    return int(getattr(err, 'value', err))


class CudaDriverError(RuntimeError):
    """A CUDA status with the call name retained for recovery decisions."""

    def __init__(self, status, call: str):
        self.code = status_code(status)
        self.call = call
        super().__init__(f"{call} failed with {status!r}")


def check_cuda(result, call: str):
    err = result[0] if isinstance(result, tuple) else result
    if status_code(err) != 0:
        raise CudaDriverError(err, call)


def check_nvrtc(err, prog, call: str):
    if status_code(err) == 0:
        return

    log = ''
    try:
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        buffer = bytearray(size)
        nvrtc.nvrtcGetProgramLog(prog, buffer)
        log = bytes(buffer).decode(errors='replace').strip('\x00')
    except Exception:
        pass

    raise RuntimeError(f"{call} failed with {err!r}\n{log}")


def cached_kernel_compiler(build):
    """Allow one compiler per device/architecture while other keys proceed."""
    cached = lru_cache(maxsize=8)(build)
    locks = defaultdict(Lock)
    guard = Lock()

    @wraps(build)
    def compile_cached(device_id, arch):
        with guard:
            lock = locks[device_id, arch]
        with lock:
            return cached(device_id, arch)

    compile_cached.cache_info = cached.cache_info
    compile_cached.cache_clear = cached.cache_clear
    compile_cached._locks = locks
    return compile_cached


def compile_module(device_id: int, arch: str, source: str, file_name: str,
                   options=DEFAULT_NVRTC_OPTIONS):
    """
    Compile CUDA ``source`` with NVRTC and load it as a driver module.

    :returns: ``(module, load)`` where ``load(name)`` resolves a kernel
        function from the module by name.
    """
    device = cupy.cuda.Device(device_id)
    if hasattr(device, '__enter__'):
        scope = device
    else:
        device.use()
        scope = nullcontext()
    with scope:
        check_cuda(driver.cuInit(0), 'cuInit')

        prog_err, prog = nvrtc.nvrtcCreateProgram(
            source.encode(), file_name.encode(), 0, [], [])
        check_nvrtc(prog_err, prog, 'nvrtcCreateProgram')

        try:
            all_options = [f'--gpu-architecture={arch}'.encode(), *options]
            compile_result = nvrtc.nvrtcCompileProgram(prog, len(all_options), all_options)
            check_nvrtc(compile_result[0], prog, 'nvrtcCompileProgram')

            ptx_err, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
            check_nvrtc(ptx_err, prog, 'nvrtcGetPTXSize')
            ptx = bytearray(ptx_size)
            check_nvrtc(nvrtc.nvrtcGetPTX(prog, ptx)[0], prog, 'nvrtcGetPTX')
        finally:
            check_cuda(nvrtc.nvrtcDestroyProgram(prog), 'nvrtcDestroyProgram')

        # Device selection alone leaves no context current on a fresh thread; this
        # runtime call binds the primary context so cuModuleLoadData can use it.
        try:
            cupy.cuda.runtime.free(0)
        except cupy.cuda.runtime.CUDARuntimeError:
            pass  # cuModuleLoadData reports the underlying error.
        mod_err, module = driver.cuModuleLoadData(bytes(ptx))
        check_cuda(mod_err, 'cuModuleLoadData')

        def load(name):
            if isinstance(name, bytes):
                name = name.decode()
            fn_err, function = driver.cuModuleGetFunction(module, name.encode())
            check_cuda(fn_err, f'cuModuleGetFunction({name})')
            return function

        return module, load


def grid_size(total: int, block_size: int = DEFAULT_BLOCK_SIZE) -> int:
    return max(1, (total + block_size - 1) // block_size)


def _checked_int32(value: int) -> int:
    # ctypes stores out-of-range values truncated; a wrapped size or index must fail loudly.
    if not -0x80000000 <= value <= 0x7FFFFFFF:
        raise OverflowError(f"Kernel argument {value} does not fit in int32")
    return value


class _LaunchArgPacker:
    """Thread-local zero-allocation kernel parameter buffer for cuLaunchKernel."""

    __slots__ = (
        '_cap', '_u64', '_i64', '_u32', '_i32', '_f32',
        '_base', '_ptrs', '_ptrs_addr',
    )

    def __init__(self, capacity: int = 32):
        self._alloc(capacity)

    def _alloc(self, capacity: int):
        buf = (ctypes.c_uint64 * capacity)()
        self._cap = capacity
        self._u64 = buf
        self._i64 = (ctypes.c_int64 * capacity).from_buffer(buf)
        self._u32 = (ctypes.c_uint32 * (capacity * 2)).from_buffer(buf)
        self._i32 = (ctypes.c_int32 * (capacity * 2)).from_buffer(buf)
        self._f32 = (ctypes.c_float * (capacity * 2)).from_buffer(buf)
        self._base = ctypes.addressof(buf)
        self._ptrs = (ctypes.c_void_p * capacity)()
        self._ptrs_addr = ctypes.addressof(self._ptrs)

    def pack(self, args):
        n = len(args)
        if n > self._cap:
            self._alloc(max(n, self._cap * 2))
        u64 = self._u64
        i64 = self._i64
        u32 = self._u32
        i32 = self._i32
        f32 = self._f32
        base = self._base
        ptrs = self._ptrs
        keepalive = None
        for i, arg in enumerate(args):
            t = type(arg)
            if t is _CUPY_NDARRAY:
                u64[i] = arg.data.ptr
                ptrs[i] = base + (i << 3)
            elif t is int:
                i32[i << 1] = _checked_int32(arg)
                ptrs[i] = base + (i << 3)
            elif isinstance(arg, (_CTYPES_DATA, _CTYPES_ARRAY, _CTYPES_STRUCT)):
                ptrs[i] = ctypes.addressof(arg)
            elif isinstance(arg, _CUPY_NDARRAY):
                u64[i] = arg.data.ptr
                ptrs[i] = base + (i << 3)
            elif isinstance(arg, _NUMPY_NDARRAY):
                ptrs[i] = arg.ctypes.data
            elif isinstance(arg, _NUMPY_GENERIC):
                if t is numpy.int32:
                    i32[i << 1] = int(arg)
                    ptrs[i] = base + (i << 3)
                elif t is numpy.uint32:
                    u32[i << 1] = int(arg)
                    ptrs[i] = base + (i << 3)
                elif t is numpy.int64:
                    i64[i] = int(arg)
                    ptrs[i] = base + (i << 3)
                elif t is numpy.uint64:
                    u64[i] = int(arg)
                    ptrs[i] = base + (i << 3)
                elif t is numpy.float32:
                    f32[i << 1] = float(arg)
                    ptrs[i] = base + (i << 3)
                else:
                    holder = numpy.asarray(arg)
                    if keepalive is None:
                        keepalive = [holder]
                    else:
                        keepalive.append(holder)
                    ptrs[i] = holder.ctypes.data
            else:
                i32[i << 1] = _checked_int32(int(arg))
                ptrs[i] = base + (i << 3)
        return keepalive, self._ptrs_addr


def _get_packer() -> _LaunchArgPacker:
    packer = getattr(_PACKER_LOCAL, 'packer', None)
    if packer is None:
        packer = _LaunchArgPacker()
        _PACKER_LOCAL.packer = packer
    return packer


def launch_1d(function, count: int, stream_ptr: int, *args,
              block_size: int = DEFAULT_BLOCK_SIZE):
    keepalive, arg_ptrs = _get_packer().pack(args)
    check_cuda(
        driver.cuLaunchKernel(
            function,
            grid_size(count, block_size), 1, 1,
            block_size, 1, 1,
            0,
            stream_ptr,
            arg_ptrs,
            0),
        'cuLaunchKernel')


def launch_blockwise(function, grid_x: int, block_x: int, stream_ptr: int, *args,
                     shared_mem_bytes: int = 0):
    keepalive, arg_ptrs = _get_packer().pack(args)
    check_cuda(
        driver.cuLaunchKernel(
            function,
            grid_x, 1, 1,
            block_x, 1, 1,
            shared_mem_bytes,
            stream_ptr,
            arg_ptrs,
            0),
        'cuLaunchKernel')


def launch_cooperative_blockwise(function, grid_x: int, block_x: int, stream_ptr: int, *args,
                                 shared_mem_bytes: int = 0):
    keepalive, arg_ptrs = _get_packer().pack(args)
    check_cuda(
        driver.cuLaunchCooperativeKernel(
            function,
            grid_x, 1, 1,
            block_x, 1, 1,
            shared_mem_bytes,
            stream_ptr,
            arg_ptrs),
        'cuLaunchCooperativeKernel')
