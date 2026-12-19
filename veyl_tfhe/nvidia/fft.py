from __future__ import annotations

from dataclasses import dataclass

import numpy

from .config import RingConfig
from .runtime import ensure_cuda_path

ensure_cuda_path()

import cupy
from nvmath.fft import FFT, FFTDirection


@dataclass
class _PlannedFFT:
    forward: FFT
    inverse: FFT


class CuFFTPlanCache:
    def __init__(self):
        self._plans = {}

    def get(self, shape, fft_dtype) -> _PlannedFFT:
        shape = tuple(shape)
        fft_dtype = numpy.dtype(fft_dtype)
        key = (cupy.cuda.runtime.getDevice(), shape, fft_dtype.str)

        if key not in self._plans:
            template = cupy.zeros(shape, dtype=fft_dtype)
            forward = FFT(template, axes=(-1,))
            forward.plan(direction=FFTDirection.FORWARD)

            inverse = FFT(template.copy(), axes=(-1,))
            inverse.plan(direction=FFTDirection.INVERSE)

            self._plans[key] = _PlannedFFT(forward=forward, inverse=inverse)

        return self._plans[key]

    def clear(self):
        for plan_pair in self._plans.values():
            for plan in (plan_pair.forward, plan_pair.inverse):
                try:
                    plan.free()
                except Exception:
                    pass
        self._plans.clear()

    def __del__(self):
        try:
            self.clear()
        except Exception:
            pass


def negacyclic_convolution_reference(lhs, rhs):
    lhs_arr = numpy.asarray(lhs, dtype=numpy.int64)
    rhs_arr = numpy.asarray(rhs, dtype=numpy.int64)

    if lhs_arr.shape != rhs_arr.shape:
        raise ValueError(f"Expected matching shapes, got {lhs_arr.shape} and {rhs_arr.shape}")

    ring_degree = lhs_arr.shape[-1]
    flat_lhs = lhs_arr.reshape(-1, ring_degree)
    flat_rhs = rhs_arr.reshape(-1, ring_degree)
    flat_result = numpy.empty_like(flat_lhs)

    for batch_idx, (lhs_row, rhs_row) in enumerate(zip(flat_lhs, flat_rhs)):
        conv = numpy.convolve(lhs_row, rhs_row)
        padded = numpy.zeros(ring_degree * 2, dtype=numpy.int64)
        padded[:conv.shape[0]] = conv
        flat_result[batch_idx] = padded[:ring_degree] - padded[ring_degree:]

    return flat_result.reshape(lhs_arr.shape)


class NegacyclicCuFFTMultiplier:
    def __init__(self, ring: RingConfig, plan_cache: CuFFTPlanCache | None = None):
        self.ring = ring
        self.plan_cache = CuFFTPlanCache() if plan_cache is None else plan_cache

    def _forward(self, operand):
        plans = self.plan_cache.get(operand.shape, operand.dtype)
        plans.forward.reset_operand(operand)
        return plans.forward.execute(direction=FFTDirection.FORWARD)

    def _inverse(self, operand):
        plans = self.plan_cache.get(operand.shape, operand.dtype)
        plans.inverse.reset_operand(operand)
        return plans.inverse.execute(direction=FFTDirection.INVERSE)

    def multiply(self, lhs, rhs, *, return_device: bool = False):
        self.ring.validate_precision(lhs, rhs)
        lhs_dev = cupy.asarray(lhs, dtype=numpy.int64)
        rhs_dev = cupy.asarray(rhs, dtype=numpy.int64)
        if not lhs_dev.size:
            xp = cupy if return_device else numpy
            return xp.empty(lhs_dev.shape, dtype=self.ring.coeff_dtype)

        padded_shape = lhs_dev.shape[:-1] + (self.ring.fft_length,)

        lhs_padded = cupy.zeros(padded_shape, dtype=self.ring.fft_dtype)
        rhs_padded = cupy.zeros(padded_shape, dtype=self.ring.fft_dtype)
        lhs_padded[..., :self.ring.degree] = lhs_dev
        rhs_padded[..., :self.ring.degree] = rhs_dev

        lhs_fft = self._forward(lhs_padded)
        rhs_fft = self._forward(rhs_padded)
        product_fft = lhs_fft * rhs_fft

        time_domain = self._inverse(product_fft) / self.ring.fft_length
        wrapped = cupy.rint(
            time_domain.real[..., :self.ring.degree]
            - time_domain.real[..., self.ring.degree:]).astype(numpy.int64).astype(self.ring.coeff_dtype, copy=False)

        if return_device:
            return wrapped
        return cupy.asnumpy(wrapped)
