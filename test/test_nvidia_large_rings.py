import numpy
import pytest

from veyl_tfhe.nvidia import (
    NegacyclicCuFFTMultiplier,
    NegacyclicNTT,
    RingConfig,
    negacyclic_convolution_reference,
)


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('degree', [2048, 4096])
def test_large_ring_ntt_matches_reference(degree):
    rng = numpy.random.default_rng(degree)
    ring = RingConfig(degree)
    lhs = rng.integers(-32, 33, size=degree, dtype=numpy.int64)
    rhs = rng.integers(-32, 33, size=degree, dtype=numpy.int64)

    result = NegacyclicNTT(ring).multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs, rhs)

    numpy.testing.assert_array_equal(result, reference)


@pytest.mark.parametrize('degree', [2048, 4096, 8192, 16384])
def test_large_ring_fft_matches_ntt(degree):
    rng = numpy.random.default_rng(degree + 1)
    ring = RingConfig(degree)
    lhs = rng.integers(-8, 9, size=degree, dtype=numpy.int64)
    rhs = rng.integers(-8, 9, size=degree, dtype=numpy.int64)

    ntt_result = NegacyclicNTT(ring).multiply(lhs, rhs)
    fft_result = NegacyclicCuFFTMultiplier(ring).multiply(lhs, rhs)

    numpy.testing.assert_array_equal(fft_result, ntt_result)
