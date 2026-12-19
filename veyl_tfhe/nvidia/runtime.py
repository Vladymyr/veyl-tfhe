from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from importlib.util import find_spec
import sys

from ..cuda_env import ensure_cuda_path


_CUDA_RUNTIME_MODULES = ('cuda', 'cuda.bindings', 'cuda.bindings.runtime')


def _cuda_runtime():
    cached = sys.modules.get('cuda.bindings.runtime')
    if cached is not None:
        return cached
    if (
        any(name in sys.modules and sys.modules[name] is None
            for name in _CUDA_RUNTIME_MODULES)
        or ('cuda' not in sys.modules and find_spec('cuda') is None)
    ):
        from cuda.bindings import runtime
        return runtime
    ensure_cuda_path()
    from cuda.bindings import runtime
    return runtime


def _cuda_error_code(err) -> int:
    return int(getattr(err, 'value', err))


def _check_cuda(err, call: str):
    if _cuda_error_code(err) != 0:
        raise RuntimeError(f"{call} failed with {err!r}")


@dataclass(frozen=True)
class NvidiaDeviceInfo:
    device_id: int
    name: str
    major: int
    minor: int
    multiprocessors: int
    total_global_mem: int
    max_threads_per_block: int
    warp_size: int

    @property
    def compute_capability(self) -> tuple[int, int]:
        return self.major, self.minor


@dataclass(frozen=True)
class NvidiaMemoryInfo:
    device_id: int
    free_bytes: int
    total_bytes: int


@contextmanager
def _runtime_device(rt, device_id):
    err, current_device = rt.cudaGetDevice()
    _check_cuda(err, 'cudaGetDevice')

    switched = current_device != device_id
    if switched:
        err = rt.cudaSetDevice(device_id)[0]
        _check_cuda(err, 'cudaSetDevice')

    try:
        yield
    finally:
        if switched:
            err = rt.cudaSetDevice(current_device)[0]
            _check_cuda(err, 'cudaSetDevice')


class NvidiaRuntime:
    def __init__(self, device_id: int = 0):
        self.device_id = device_id

        device_count = self.device_count()
        if not 0 <= device_id < device_count:
            raise ValueError(f"device_id must be in [0, {device_count}), got {device_id}")

    @staticmethod
    def device_count() -> int:
        rt = _cuda_runtime()
        err, count = rt.cudaGetDeviceCount()
        _check_cuda(err, 'cudaGetDeviceCount')
        return count

    @staticmethod
    def get_device_info(device_id: int = 0) -> NvidiaDeviceInfo:
        rt = _cuda_runtime()
        err, props = rt.cudaGetDeviceProperties(device_id)
        _check_cuda(err, 'cudaGetDeviceProperties')

        name = bytes(props.name).split(b'\x00', 1)[0].decode()
        return NvidiaDeviceInfo(
            device_id=device_id,
            name=name,
            major=props.major,
            minor=props.minor,
            multiprocessors=props.multiProcessorCount,
            total_global_mem=props.totalGlobalMem,
            max_threads_per_block=props.maxThreadsPerBlock,
            warp_size=props.warpSize,
            )

    @staticmethod
    def get_memory_info(device_id: int = 0) -> NvidiaMemoryInfo:
        rt = _cuda_runtime()
        with _runtime_device(rt, device_id):
            err, free_bytes, total_bytes = rt.cudaMemGetInfo()
            _check_cuda(err, 'cudaMemGetInfo')
            return NvidiaMemoryInfo(
                device_id=device_id,
                free_bytes=int(free_bytes),
                total_bytes=int(total_bytes))

    def synchronize(self, stream=None):
        rt = _cuda_runtime()
        if stream is None:
            with _runtime_device(rt, self.device_id):
                _check_cuda(rt.cudaDeviceSynchronize()[0], 'cudaDeviceSynchronize')
        else:
            result = rt.cudaStreamSynchronize(stream)
            err = result[0]
            _check_cuda(err, 'cudaStreamSynchronize')
