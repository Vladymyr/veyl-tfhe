"""Random number generators for key generation and encryption.

Samples are generated on the CPU and transferred to the GPU if the thread uses one.
"""

from __future__ import annotations

import math
import numpy
import random

from os import urandom

from numpy.typing import NDArray

from .numeric_functions import Torus32, Int32
from .utils import run_in_threads


# Used to generate uniform floats.
Float = numpy.dtype('float64')
MantissaInt = numpy.dtype('uint64') # an integer type that fits all possible mantissa values

BPF = numpy.finfo(Float).nmant + 1 # mantissa size + the implicit constant bit
RECIP_BPF = 2**(-BPF)


_RANDOM_CHUNK_BYTES = 4 * 1024**2
_GAUSS_CHUNK = 2**15  # Fits the CPU cache. Even, because samples come in pairs.


def _random_bytes(size):
    """Return ``size`` bytes from the operating system as a ``uint8`` array."""
    if size <= _RANDOM_CHUNK_BYTES:
        return numpy.frombuffer(urandom(size), numpy.uint8)
    result = numpy.empty(size, numpy.uint8)

    def fill(start):
        stop = min(start + _RANDOM_CHUNK_BYTES, size)
        result[start:stop] = numpy.frombuffer(urandom(stop - start), numpy.uint8)

    run_in_threads(fill, range(0, size, _RANDOM_CHUNK_BYTES))
    return result


class InsecureRNGWarning(UserWarning):
    """Warning emitted when :py:class:`DeterministicRNG` is used with a named security profile."""


class DeterministicRNG:
    """
    A fast, but not cryptographically secure RNG.
    Useful for testing, since it allows seeding the initial state.
    """

    def __init__(self, seed: int | None = None):
        self.rng = numpy.random.RandomState(seed)

    def uniform_bool(self, shape: tuple[int, ...]) -> NDArray[numpy.int32]:
        """Return random bits."""
        return self.rng.randint(0, 2, size=shape, dtype=Int32)

    def uniform_torus32(self, shape: tuple[int, ...]) -> NDArray[numpy.int32]:
        """Return uniform 32-bit torus elements."""
        return self.rng.randint(-2**31, 2**31, size=shape, dtype=Torus32)

    def gauss(self, shape: tuple[int, ...], std_dev: float) -> NDArray[numpy.float64]:
        """Return normal samples with mean 0."""
        return self.rng.normal(size=shape, scale=std_dev)


class SecureRNG:
    """
    A cryptographically secure RNG provided by the OS.

    Gaussian samples use a vectorized Box-Muller transform on the CPU.
    """

    def __init__(self) -> None:
        self.rng = random.SystemRandom()

    def uniform_bool(self, shape: tuple[int, ...]) -> NDArray[numpy.int32]:
        """Return random bits."""
        length = math.prod(shape)
        nbytes = (length + 7) // 8
        random_bytes = _random_bytes(nbytes)
        random_bits = numpy.unpackbits(random_bytes)[:length]
        return random_bits.reshape(shape).astype(Int32)

    def uniform_torus32(self, shape: tuple[int, ...]) -> NDArray[numpy.int32]:
        """Return uniform 32-bit torus elements."""
        length = math.prod(shape)
        nbytes = length * numpy.dtype(Int32).itemsize
        return _random_bytes(nbytes).view(Int32).reshape(shape)

    def _uniform_float(self, length):
        """
        Returns an array of uniformly distributed floats in the interval (0, 1)
        (open at both ends!).
        """

        # The number of possible values in the interval [0, 1) is
        # 2**(mantissa size + the implicit constant bit)
        # (and they are uniformly distributed).

        nbytes = length * MantissaInt.itemsize
        mantissa_bits = _random_bytes(nbytes).view(MantissaInt)

        # We want an open interval, so we want to exclude 0 without using rejection sampling.
        # To do that, we drop an additional bit from our generated integer,
        # and shift the range from [0, 2^(bpf-1)-1] to [2^(-bpf), 1 - 2^(-bpf)]
        mantissa_bits = mantissa_bits >> (MantissaInt.itemsize * 8 - (BPF - 1))
        mantissa_bits = mantissa_bits * 2 + 1

        return mantissa_bits * RECIP_BPF

    def gauss(self, shape: tuple[int, ...], std_dev: float) -> NDArray[numpy.float64]:
        """Return normal samples with mean 0."""
        orig_length = math.prod(shape)

        # Make the length even since Box-Muller transform generates pairs of randoms
        length = orig_length + orig_length % 2

        # Box-Muller transform

        u1 = self._uniform_float(length // 2)
        u2 = self._uniform_float(length // 2)

        r = (-2 * numpy.log(u1))**0.5
        theta = 2 * numpy.pi * u2

        z0 = r * numpy.cos(theta)
        z1 = r * numpy.sin(theta)

        result = numpy.concatenate([z0, z1])[:orig_length]

        return result.reshape(shape) * std_dev


# Gaussian sample centered in message, with standard deviation sigma
def _rand_gaussian_torus32(rng, message: Torus32, sigma: float, shape, centered=False):
    # Attention: all the implementation will use the stdev instead of the gaussian fourier param
    # Only SecureRNG has no state, so its samples do not depend on the chunks and their order.
    if type(rng) is SecureRNG and not centered and math.prod(shape) > _GAUSS_CHUNK:
        result = numpy.empty(math.prod(shape), Torus32)

        def fill(start):
            chunk = result[start:start + _GAUSS_CHUNK]
            chunk[...] = _torus_units(rng.gauss(chunk.shape, sigma))
            chunk += Torus32(message)

        run_in_threads(fill, range(0, result.size, _GAUSS_CHUNK))
        return result.reshape(shape)

    rfloats = rng.gauss(shape, sigma)
    if centered:
        rfloats -= rfloats.mean()
    return Torus32(message) + _torus_units(rfloats)


def _torus_units(rfloats):
    # Truncation reduces the intended noise, especially near one torus unit.
    units = numpy.rint((rfloats - numpy.rint(rfloats)) * 2**32)
    return units.astype(numpy.int64).astype(Torus32)


def owned_sample(rng, sample):
    """Copy a sample of a custom generator, which can return a buffer that it uses again."""
    return sample if type(rng) in (SecureRNG, DeterministicRNG) else numpy.array(sample)


def rand_uniform_bool(thr, rng, shape):
    return thr.to_device(owned_sample(rng, rng.uniform_bool(shape)))


def rand_uniform_torus32(thr, rng, shape):
    return thr.to_device(owned_sample(rng, rng.uniform_torus32(shape)))


def rand_gaussian_torus32(thr, rng, message: Torus32, sigma: float, shape, centered=False):
    return thr.to_device(_rand_gaussian_torus32(rng, message, sigma, shape, centered=centered))
