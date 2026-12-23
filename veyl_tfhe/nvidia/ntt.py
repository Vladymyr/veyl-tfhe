from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math

import numpy

from .config import RingConfig, _abs_max, _integer_array
from .field_arithmetic import GOLDILOCKS_PRELUDE
from ._driver import (
    cached_kernel_compiler,
    compile_module as _compile_module,
    launch_1d as _launch_1d,
    )
from .runtime import NvidiaRuntime, ensure_cuda_path

ensure_cuda_path()

import cupy

from ..transform import ntt_cpu


_BLOCK_SIZE = 256
_MAX_ELEMENTS = 2**31 - 1
_FIELD_MODULUS = 2**64 - 2**32 + 1

_KERNEL_SOURCE = GOLDILOCKS_PRELUDE + r"""
extern "C" __global__ void pack_twist_bitreverse(
        const long long *input,
        unsigned long long *output,
        const unsigned long long *twist,
        const unsigned int *bitrev,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int position = idx % degree;
    int batch_base = idx - position;
    int dst = batch_base + (int)bitrev[position];
    output[dst] = mul_mod(signed_to_field(input[idx]), twist[position]);
}

extern "C" __global__ void pack_twist_bitreverse_i32(
        const int *input,
        unsigned long long *output,
        const unsigned long long *twist,
        const unsigned int *bitrev,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int position = idx % degree;
    int batch_base = idx - position;
    int dst = batch_base + (int)bitrev[position];
    output[dst] = mul_mod(signed_to_field((long long)input[idx]), twist[position]);
}

extern "C" __global__ void bitreverse_copy(
        const unsigned long long *input,
        unsigned long long *output,
        const unsigned int *bitrev,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int position = idx % degree;
    int batch_base = idx - position;
    int dst = batch_base + (int)bitrev[position];
    output[dst] = input[idx];
}

extern "C" __global__ void ntt_stage(
        unsigned long long *data,
        const unsigned long long *twiddles,
        int stage,
        int degree,
        int batches)
{
    int half_m = 1 << stage;
    int step = half_m << 1;
    int butterflies_per_batch = degree >> 1;
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = batches * butterflies_per_batch;

    if (idx >= total)
    {
        return;
    }

    int batch = idx / butterflies_per_batch;
    int pair = idx - batch * butterflies_per_batch;
    int group = pair / half_m;
    int offset = pair - group * half_m;
    int left = batch * degree + group * step + offset;
    int right = left + half_m;
    int twiddle_index = offset * (degree / step);

    unsigned long long u = data[left];
    unsigned long long v = mul_mod(data[right], twiddles[twiddle_index]);

    data[left] = add_mod(u, v);
    data[right] = sub_mod(u, v);
}

extern "C" __global__ void pointwise_mul_inplace(
        unsigned long long *lhs,
        const unsigned long long *rhs,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    lhs[idx] = mul_mod(lhs[idx], rhs[idx]);
}

extern "C" __global__ void untwist_scale_store(
        const unsigned long long *input,
        long long *output,
        const unsigned long long *untwist_scale,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int position = idx % degree;
    unsigned long long value = mul_mod(input[idx], untwist_scale[position]);
    output[idx] = field_to_signed(value);
}

extern "C" __global__ void untwist_scale_store_add_torus32(
        const unsigned long long *input,
        const int *__restrict__ addend,
        int *output,
        const unsigned long long *untwist_scale,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int position = idx % degree;
    unsigned long long value = mul_mod(input[idx], untwist_scale[position]);
    unsigned int external_low = (unsigned int)field_to_signed(value);
    unsigned int addend_low = (unsigned int)__ldg(addend + idx);
    output[idx] = (int)(external_low + addend_low);
}
"""


@dataclass(frozen=True)
class _KernelBundle:
    module: object
    pack_twist_bitreverse: object
    pack_twist_bitreverse_i32: object
    bitreverse_copy: object
    ntt_stage: object
    pointwise_mul_inplace: object
    untwist_scale_store: object
    untwist_scale_store_add_torus32: object


@dataclass(frozen=True)
class _DeviceTables:
    bitrev: cupy.ndarray
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray
    forward_twist: cupy.ndarray
    inverse_twist_scaled: cupy.ndarray


@dataclass(frozen=True)
class _BatchLaunchParams:
    total: int
    butterflies: int
    total_arg: numpy.ndarray
    batches_arg: numpy.ndarray
    stage_args: tuple[numpy.ndarray, ...]


def _power_table(base: ntt_cpu.GaloisNumber, degree: int, scale: ntt_cpu.GaloisNumber | None = None):
    values = numpy.empty(degree, dtype=numpy.uint64)
    current = ntt_cpu.GaloisNumber(1 if scale is None else scale.val)
    for index in range(degree):
        values[index] = current.val
        current *= base
    return values


@lru_cache(maxsize=32)
def _host_tables(degree: int):
    log_degree = int(math.log2(degree))
    omega = ntt_cpu.root_of_unity(degree)
    psi = ntt_cpu.root_of_unity(2 * degree)
    n_inv = ntt_cpu.galois_fft_inverse_coeff(degree)

    bitrev = numpy.array(
        [ntt_cpu.bitreverse(index, log_degree) for index in range(degree)],
        dtype=numpy.uint32)

    return dict(
        bitrev=bitrev,
        forward_twiddles=_power_table(omega, degree),
        inverse_twiddles=_power_table(omega.inverse(), degree),
        forward_twist=_power_table(psi, degree),
        inverse_twist_scaled=_power_table(psi.inverse(), degree, scale=n_inv),
        )


@cached_kernel_compiler
def _compile_kernels(device_id: int, arch: str):
    module, load = _compile_module(device_id, arch, _KERNEL_SOURCE, 'veyl_ntt.cu')

    return _KernelBundle(
        module=module,
        pack_twist_bitreverse=load('pack_twist_bitreverse'),
        pack_twist_bitreverse_i32=load('pack_twist_bitreverse_i32'),
        bitreverse_copy=load('bitreverse_copy'),
        ntt_stage=load('ntt_stage'),
        pointwise_mul_inplace=load('pointwise_mul_inplace'),
        untwist_scale_store=load('untwist_scale_store'),
        untwist_scale_store_add_torus32=load('untwist_scale_store_add_torus32'),
        )


_DEVICE_TABLE_DEVICES: set[int] = set()


@lru_cache(maxsize=32)
def _device_tables(device_id: int, degree: int):
    tables = _host_tables(degree)
    with cupy.cuda.Device(device_id):
        upload_stream = cupy.cuda.Stream(non_blocking=True)
        with upload_stream:
            result = _DeviceTables(
                bitrev=cupy.asarray(tables['bitrev']),
                forward_twiddles=cupy.asarray(tables['forward_twiddles']),
                inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
                forward_twist=cupy.asarray(tables['forward_twist']),
                inverse_twist_scaled=cupy.asarray(tables['inverse_twist_scaled']),
                )
        upload_stream.synchronize()
        _DEVICE_TABLE_DEVICES.add(int(device_id))
        return result


class NegacyclicNTT:
    def __init__(self, ring: RingConfig, device_id: int | None = None):
        self.ring = ring
        self.device_id = cupy.cuda.runtime.getDevice() if device_id is None else device_id
        self._log_degree = int(math.log2(self.ring.degree))

        device = NvidiaRuntime.get_device_info(self.device_id)
        self._arch = f'compute_{device.major}{device.minor}'
        self._kernels = _compile_kernels(self.device_id, self._arch)
        self._tables = _device_tables(self.device_id, self.ring.degree)
        self._degree_arg = numpy.array(self.ring.degree, dtype=numpy.int32)
        self._bitrev_arg = numpy.array(self._tables.bitrev.data.ptr, dtype=numpy.uint64)
        self._forward_twiddles_arg = numpy.array(
            self._tables.forward_twiddles.data.ptr,
            dtype=numpy.uint64)
        self._inverse_twiddles_arg = numpy.array(
            self._tables.inverse_twiddles.data.ptr,
            dtype=numpy.uint64)
        self._forward_twist_arg = numpy.array(
            self._tables.forward_twist.data.ptr,
            dtype=numpy.uint64)
        self._inverse_twist_scaled_arg = numpy.array(
            self._tables.inverse_twist_scaled.data.ptr,
            dtype=numpy.uint64)
        self._batch_cache: dict[int, _BatchLaunchParams] = {}

    @property
    def modulus(self) -> int:
        return _FIELD_MODULUS

    def _reshape_coeffs(self, values):
        dtype = numpy.int32 if getattr(values, 'dtype', None) == numpy.int32 else numpy.int64
        coeffs = cupy.asarray(values, dtype=dtype)
        coeffs = cupy.ascontiguousarray(coeffs)
        if coeffs.ndim == 0 or coeffs.shape[-1] != self.ring.degree:
            raise ValueError(
                f"Expected the last axis to have length {self.ring.degree}, got {coeffs.shape}")
        original_shape = tuple(coeffs.shape)
        return coeffs.reshape(-1, self.ring.degree), original_shape

    def _reshape_transformed(self, values):
        transformed = cupy.asarray(_integer_array(values, numpy.uint64), dtype=numpy.uint64)
        transformed = cupy.ascontiguousarray(transformed)
        if transformed.ndim == 0 or transformed.shape[-1] != self.ring.degree:
            raise ValueError(
                f"Expected the last axis to have length {self.ring.degree}, got {transformed.shape}")
        original_shape = tuple(transformed.shape)
        return transformed.reshape(-1, self.ring.degree), original_shape

    def _chunks(self, batches):
        # Stage indices address entire polynomials, even for half-size butterfly grids.
        step = _MAX_ELEMENTS // self.ring.degree
        for start in range(0, batches, step):
            yield slice(start, start + step)

    def _batch_params(self, batches: int):
        params = self._batch_cache.get(batches)
        if params is not None:
            return params

        total = batches * self.ring.degree
        params = _BatchLaunchParams(
            total=total,
            butterflies=batches * (self.ring.degree // 2),
            total_arg=numpy.array(total, dtype=numpy.int32),
            batches_arg=numpy.array(batches, dtype=numpy.int32),
            stage_args=tuple(
                numpy.array(stage, dtype=numpy.int32)
                for stage in range(self._log_degree)))
        self._batch_cache[batches] = params
        return params

    def _forward_device(self, coeffs, output, *, stream_ptr: int):
        if coeffs.ndim != 2 or coeffs.shape[-1] != self.ring.degree:
            raise ValueError(
                f"Expected coefficient matrix shape (batch, {self.ring.degree}), got {coeffs.shape}")
        if output.shape != coeffs.shape:
            raise ValueError(f"Expected output shape {coeffs.shape}, got {output.shape}")

        if coeffs.size > _MAX_ELEMENTS:
            for part in self._chunks(coeffs.shape[0]):
                self._forward_device(
                    coeffs[part], output[part], stream_ptr=stream_ptr)
            return output

        batch_params = self._batch_params(coeffs.shape[0])
        if coeffs.dtype == numpy.dtype(numpy.int64):
            pack_kernel = self._kernels.pack_twist_bitreverse
        elif coeffs.dtype == numpy.dtype(numpy.int32):
            pack_kernel = self._kernels.pack_twist_bitreverse_i32
        else:
            raise ValueError(
                f"Expected coefficient dtype int32 or int64, got {coeffs.dtype}")
        _launch_1d(
            pack_kernel,
            batch_params.total,
            stream_ptr,
            coeffs,
            output,
            self._forward_twist_arg,
            self._bitrev_arg,
            self._degree_arg,
            batch_params.total_arg)

        for stage in range(self._log_degree):
            _launch_1d(
                self._kernels.ntt_stage,
                batch_params.butterflies,
                stream_ptr,
                output,
                self._forward_twiddles_arg,
                batch_params.stage_args[stage],
                self._degree_arg,
                batch_params.batches_arg)

        return output

    def _inverse_device(self, transformed, work, result64, *, stream_ptr: int):
        if transformed.ndim != 2 or transformed.shape[-1] != self.ring.degree:
            raise ValueError(
                f"Expected transformed matrix shape (batch, {self.ring.degree}), got {transformed.shape}")
        if work.shape != transformed.shape:
            raise ValueError(f"Expected inverse work shape {transformed.shape}, got {work.shape}")
        if result64.shape != transformed.shape:
            raise ValueError(
                f"Expected inverse output shape {transformed.shape}, got {result64.shape}")

        if transformed.size > _MAX_ELEMENTS:
            for part in self._chunks(transformed.shape[0]):
                self._inverse_device(
                    transformed[part], work[part], result64[part], stream_ptr=stream_ptr)
            return result64

        batch_params = self._batch_params(transformed.shape[0])
        _launch_1d(
            self._kernels.bitreverse_copy,
            batch_params.total,
            stream_ptr,
            transformed,
            work,
            self._bitrev_arg,
            self._degree_arg,
            batch_params.total_arg)

        for stage in range(self._log_degree):
            _launch_1d(
                self._kernels.ntt_stage,
                batch_params.butterflies,
                stream_ptr,
                work,
                self._inverse_twiddles_arg,
                batch_params.stage_args[stage],
                self._degree_arg,
                batch_params.batches_arg)

        _launch_1d(
            self._kernels.untwist_scale_store,
            batch_params.total,
            stream_ptr,
            work,
            result64,
            self._inverse_twist_scaled_arg,
            self._degree_arg,
            batch_params.total_arg)

        return result64

    def _inverse_device_add_torus32(self, transformed, work, addend, output, *, stream_ptr: int):
        if transformed.ndim != 2 or transformed.shape[-1] != self.ring.degree:
            raise ValueError(
                f"Expected transformed matrix shape (batch, {self.ring.degree}), got {transformed.shape}")
        if work.shape != transformed.shape:
            raise ValueError(f"Expected inverse work shape {transformed.shape}, got {work.shape}")
        if addend.shape != transformed.shape:
            raise ValueError(f"Expected addend shape {transformed.shape}, got {addend.shape}")
        if output.shape != transformed.shape:
            raise ValueError(f"Expected output shape {transformed.shape}, got {output.shape}")
        if addend.dtype != numpy.dtype(numpy.int32):
            raise ValueError(f"Expected int32 addend dtype, got {addend.dtype}")
        if output.dtype != numpy.dtype(numpy.int32):
            raise ValueError(f"Expected int32 output dtype, got {output.dtype}")

        if transformed.size > _MAX_ELEMENTS:
            for part in self._chunks(transformed.shape[0]):
                self._inverse_device_add_torus32(
                    transformed[part], work[part], addend[part], output[part], stream_ptr=stream_ptr)
            return output

        batch_params = self._batch_params(transformed.shape[0])
        _launch_1d(
            self._kernels.bitreverse_copy,
            batch_params.total,
            stream_ptr,
            transformed,
            work,
            self._bitrev_arg,
            self._degree_arg,
            batch_params.total_arg)

        for stage in range(self._log_degree):
            _launch_1d(
                self._kernels.ntt_stage,
                batch_params.butterflies,
                stream_ptr,
                work,
                self._inverse_twiddles_arg,
                batch_params.stage_args[stage],
                self._degree_arg,
                batch_params.batches_arg)

        _launch_1d(
            self._kernels.untwist_scale_store_add_torus32,
            batch_params.total,
            stream_ptr,
            work,
            addend,
            output,
            self._inverse_twist_scaled_arg,
            self._degree_arg,
            batch_params.total_arg)

        return output

    def _validate_output(self, out, shape, dtype):
        if (not isinstance(out, cupy.ndarray) or out.device.id != self.device_id
                or out.shape != shape or out.dtype != dtype or not out.flags.c_contiguous):
            raise ValueError(
                f"Expected contiguous output of shape {shape} and dtype {dtype} on device {self.device_id}")

    def forward(self, values, *, return_device: bool = False, out=None):
        """Transform integer coefficients that fit int64 into uint64 field elements."""
        with cupy.cuda.Device(self.device_id):
            values = _integer_array(values)
            if values.dtype.kind == 'u' and values.dtype.itemsize >= 8:
                _abs_max(values)
            return self._forward(values, return_device, out)

    def _forward(self, values, return_device, out=None):
        coeffs, original_shape = self._reshape_coeffs(values)
        if out is None:
            output = cupy.empty_like(coeffs, dtype=numpy.uint64)
        else:
            self._validate_output(out, original_shape, numpy.uint64)
            output = out.reshape(coeffs.shape)
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        self._forward_device(coeffs, output, stream_ptr=stream_ptr)

        output = out if out is not None else output.reshape(original_shape)
        return output if return_device else cupy.asnumpy(output)

    def inverse(self, values, *, return_device: bool = False, work=None, out=None):
        """Decode uint64 field elements as centered residues, narrowing int32 modulo 2**32."""
        with cupy.cuda.Device(self.device_id):
            transformed, original_shape = self._reshape_transformed(values)
            if work is None:
                work = cupy.empty_like(transformed)
            else:
                work = cupy.asarray(work, dtype=numpy.uint64)
                work = cupy.ascontiguousarray(work).reshape(-1, self.ring.degree)
                if work.shape != transformed.shape:
                    raise ValueError(f"Expected inverse work shape {transformed.shape}, got {work.shape}")

            if out is not None:
                self._validate_output(out, original_shape, self.ring.coeff_dtype)
            if out is None or out.dtype != numpy.int64:
                result64 = cupy.empty(transformed.shape, dtype=numpy.int64)
            else:
                result64 = out.reshape(transformed.shape)
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
            self._inverse_device(transformed, work, result64, stream_ptr=stream_ptr)

            result = result64.reshape(original_shape)
            if out is not None:
                if out.dtype != numpy.int64:
                    out[...] = result
                result = out
            elif self.ring.coeff_dtype != numpy.dtype(numpy.int64):
                result = result.astype(self.ring.coeff_dtype)
            return result if return_device else cupy.asnumpy(result)

    def multiply_transformed(self, lhs, rhs, *, return_device: bool = False):
        with cupy.cuda.Device(self.device_id):
            lhs_tr, original_shape = self._reshape_transformed(lhs)
            rhs_tr, rhs_shape = self._reshape_transformed(rhs)
            if original_shape != rhs_shape:
                raise ValueError(f"Expected matching shapes, got {original_shape} and {rhs_shape}")

            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
            product = lhs_tr.copy()
            for part in self._chunks(product.shape[0]):
                chunk = product[part]
                _launch_1d(
                    self._kernels.pointwise_mul_inplace,
                    chunk.size,
                    stream_ptr,
                    chunk,
                    rhs_tr[part],
                    numpy.array(chunk.size, dtype=numpy.int32))

            return self.inverse(product.reshape(original_shape), return_device=return_device)

    def multiply(self, lhs, rhs, *, return_device: bool = False):
        """Multiply integer coefficients, narrowing int32 output modulo 2**32."""
        with cupy.cuda.Device(self.device_id):
            lhs, rhs = self.ring.validate_ntt_bounds(lhs, rhs)
            lhs_tr = self._forward(lhs, return_device=True)
            rhs_tr = self._forward(rhs, return_device=True)
            return self.multiply_transformed(lhs_tr, rhs_tr, return_device=return_device)
