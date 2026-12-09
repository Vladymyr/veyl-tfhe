import numpy
import pytest

from veyl_tfhe.nvidia import RingConfig, recommended_ring_degrees


def test_ring_config_requires_power_of_two_degree():
    with pytest.raises(ValueError, match='power of two'):
        RingConfig(1536)


def test_ring_config_reports_exact_coefficient_budget():
    small = RingConfig(1024)
    large = RingConfig(4096)

    assert small.max_exact_coefficient > large.max_exact_coefficient
    assert small.max_exact_ntt_coefficient > small.max_exact_coefficient
    assert 4096 in recommended_ring_degrees()


def test_ring_config_rejects_precision_unsafe_inputs():
    ring = RingConfig(4096)
    unsafe = [ring.max_exact_coefficient + 1] * ring.degree

    with pytest.raises(ValueError, match='too large'):
        ring.validate_precision(unsafe, unsafe)


def test_ring_config_rejects_ntt_overflow_inputs():
    ring = RingConfig(4096)
    unsafe = [ring.max_exact_ntt_coefficient + 1] * ring.degree

    with pytest.raises(ValueError, match='too large'):
        ring.validate_ntt_bounds(unsafe, unsafe)


@pytest.mark.parametrize('method', ['validate_precision', 'validate_ntt_bounds'])
@pytest.mark.parametrize('minimum_operand', [0, 1])
def test_ring_config_rejects_int64_minimum(method, minimum_operand):
    ring = RingConfig(1024)
    operands = [numpy.ones(ring.degree, dtype=numpy.int64) for _ in range(2)]
    operands[minimum_operand][0] = numpy.iinfo(numpy.int64).min

    with pytest.raises(ValueError, match='too large'):
        getattr(ring, method)(*operands)


@pytest.mark.parametrize('degree', recommended_ring_degrees())
@pytest.mark.parametrize('fft_dtype', [numpy.complex64, numpy.complex128])
def test_ring_config_advertised_fft_budget_is_accepted(degree, fft_dtype):
    ring = RingConfig(degree, fft_dtype=fft_dtype)
    safe = numpy.full(degree, ring.max_exact_coefficient, dtype=numpy.int64)
    ring.validate_precision(safe, safe)

    with pytest.raises(ValueError, match='too large'):
        ring.validate_precision(safe + 1, safe + 1)
