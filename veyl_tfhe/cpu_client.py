"""Key generation, encryption and decryption in main memory, without CUDA."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy

from .utils import run_in_threads


class CpuThread:
    """
    Keeps arrays in main memory for key generation, encryption and decryption.
    Takes the place of ``NvidiaThread`` in functions that do not evaluate circuits.
    """

    nvidia_backend = False

    def __init__(self) -> None:
        self._closed = False

    def array(self, shape: tuple[int, ...], dtype: Any) -> numpy.ndarray:
        return numpy.empty(shape, dtype=dtype)

    def to_device(self, array: Any) -> numpy.ndarray:
        return numpy.asarray(array)

    def synchronize(self) -> None:
        pass

    def wait_current_stream(self) -> None:
        pass

    def close(self) -> None:
        self._closed = True


_MAX_DEGREE = 65536
_CHUNK_ROWS = 8  # Fits the CPU cache at degree 2048.


@lru_cache(maxsize=4)
def _twist(degree):
    twist = numpy.exp(1j * numpy.pi * numpy.arange(degree) / degree)
    twist.flags.writeable = False
    return twist


def binary_key_multiplier(key):
    """
    Return a function that multiplies ``int32`` polynomials by the binary polynomials
    ``key`` modulo ``X^N + 1`` and ``2^32``. Leading axes broadcast.

    Each FFT carries two signed 16-bit halves of the coefficients. The result is exact while
    the float64 error stays below 1/2. A worst-case estimate gives 0.0012 at degree 2048
    and 0.3 at the largest accepted degree.
    """
    if key.shape[-1] > _MAX_DEGREE:
        raise ValueError(f"CPU key generation supports ring degrees up to {_MAX_DEGREE}")
    twist = _twist(key.shape[-1])
    key_transformed = numpy.fft.fft(key * twist)

    def multiply(coeffs):
        # The key broadcasts against the last axes. Only an additional first axis has independent rows.
        if coeffs.ndim <= key.ndim or len(coeffs) <= _CHUNK_ROWS:
            return multiply_chunk(coeffs)
        result = numpy.empty(
            coeffs.shape[:1] + numpy.broadcast_shapes(coeffs.shape[1:], key.shape), numpy.int32)

        def fill(start):
            rows = slice(start, start + _CHUNK_ROWS)
            result[rows] = multiply_chunk(coeffs[rows])

        run_in_threads(fill, range(0, len(coeffs), _CHUNK_ROWS))
        return result

    def multiply_chunk(coeffs):
        low = coeffs.astype(numpy.int16)
        high = (coeffs >> 16) + ((coeffs >> 15) & 1)
        packed = numpy.empty(coeffs.shape, numpy.complex128)
        packed.real = low
        packed.imag = high
        packed *= twist
        product = numpy.fft.ifft(numpy.fft.fft(packed) * key_transformed)
        product *= twist.conj()
        result = numpy.rint(product.imag).astype(numpy.int64) << 16
        result += numpy.rint(product.real).astype(numpy.int64)
        return result.astype(numpy.int32)

    return multiply
