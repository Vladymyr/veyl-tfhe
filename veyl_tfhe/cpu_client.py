"""Key generation, encryption and decryption in main memory, without CUDA."""

from functools import lru_cache

import numpy


class CpuThread:
    """
    Keeps arrays in main memory for key generation, encryption and decryption.
    Takes the place of ``NvidiaThread`` in functions that do not evaluate circuits.
    """

    nvidia_backend = False

    def __init__(self):
        self._closed = False

    def array(self, shape, dtype):
        return numpy.empty(shape, dtype=dtype)

    def to_device(self, array):
        return numpy.asarray(array)

    def synchronize(self):
        pass

    def close(self):
        self._closed = True


@lru_cache(maxsize=4)
def _twist(degree):
    twist = numpy.exp(1j * numpy.pi * numpy.arange(degree) / degree)
    twist.flags.writeable = False
    return twist


def binary_key_multiplier(key):
    """
    Return a function that multiplies ``int32`` polynomials by the binary polynomials
    ``key`` modulo ``X^N + 1`` and ``2^32``. Leading axes broadcast.

    The products are exact. Each FFT carries two signed 16-bit halves of the coefficients,
    so a product coefficient stays below ``2^15 * N``. The rounding error of float64
    is far below 1/2 for every ring degree that fits in memory.
    """
    twist = _twist(key.shape[-1])
    key_transformed = numpy.fft.fft(key * twist)

    def multiply(coeffs):
        low = coeffs.astype(numpy.int16)
        high = (coeffs.astype(numpy.int64) - low) >> 16
        packed = numpy.empty(coeffs.shape, numpy.complex128)
        packed.real = low
        packed.imag = high
        packed *= twist
        product = numpy.fft.ifft(numpy.fft.fft(packed) * key_transformed)
        product *= twist.conj()
        result = numpy.rint(product.imag).astype(numpy.int64) << 16
        result += numpy.rint(product.real).astype(numpy.int64)
        return result

    return multiply
