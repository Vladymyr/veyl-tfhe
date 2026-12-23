import numpy
import pytest

try:
    import cupy
except Exception:  # pragma: no cover - optional GPU dependency at collection time
    cupy = None

from veyl_tfhe.nvidia import (
    NegacyclicCuFFTMultiplier, NegacyclicNTT, RingConfig, negacyclic_convolution_reference)


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('seed, shape, limit, on_device', [
    (0, (1024,), 8, False),
    (0, (2048,), 8, False),
    (1, (3, 1024), 4, False),
    (2, (2, 2048), 4, True),
], ids=['1024', '2048', 'batch', 'device-inputs'])
def test_negacyclic_cufft_matches_reference(seed, shape, limit, on_device):
    rng = numpy.random.default_rng(seed)
    lhs, rhs = (rng.integers(-limit, limit + 1, size=shape, dtype=numpy.int64) for _ in range(2))
    operands = (cupy.asarray(lhs), cupy.asarray(rhs)) if on_device else (lhs, rhs)
    result = NegacyclicCuFFTMultiplier(RingConfig(shape[-1])).multiply(*operands)
    numpy.testing.assert_array_equal(result, negacyclic_convolution_reference(lhs, rhs))


@pytest.mark.parametrize('degree', [2048, 4096, 8192, 16384])
def test_large_ring_fft_matches_ntt(degree):
    rng = numpy.random.default_rng(degree + 1)
    ring = RingConfig(degree)
    lhs, rhs = (rng.integers(-8, 9, size=degree, dtype=numpy.int64) for _ in range(2))
    numpy.testing.assert_array_equal(
        NegacyclicCuFFTMultiplier(ring).multiply(lhs, rhs), NegacyclicNTT(ring).multiply(lhs, rhs))


@pytest.mark.parametrize('minimum_operand', [0, 1])
def test_negacyclic_cufft_rejects_device_int64_minimum(minimum_operand):
    ring = RingConfig(1024)
    operands = [cupy.ones(ring.degree, dtype=cupy.int64) for _ in range(2)]
    operands[minimum_operand][0] = numpy.iinfo(numpy.int64).min

    with pytest.raises(ValueError, match='too large'):
        NegacyclicCuFFTMultiplier(ring).multiply(*operands)


def test_cufft_wraps_int32_results():
    ring = RingConfig(1024, coeff_dtype=numpy.int32)
    values = numpy.full(ring.degree, 100000)
    expected = negacyclic_convolution_reference(values, values).astype(numpy.int32)
    numpy.testing.assert_array_equal(NegacyclicCuFFTMultiplier(ring).multiply(values, values), expected)


@pytest.mark.parametrize('degree', [512, 1024, 2048, 4096, 8192])
@pytest.mark.parametrize('fft_dtype', [numpy.complex64, numpy.complex128])
def test_cufft_at_coefficient_limit(degree, fft_dtype):
    ring = RingConfig(degree, fft_dtype=fft_dtype)
    limit = ring.max_exact_coefficient
    assert limit > 0
    values = numpy.full((2, degree), limit, dtype=numpy.int64)
    values[1, 1::2] *= -1
    expected = (2 * numpy.arange(1, degree + 1) - degree) * limit * values
    numpy.testing.assert_array_equal(NegacyclicCuFFTMultiplier(ring).multiply(values, values), expected)


def test_cufft_validates_before_narrowing():
    ring = RingConfig(64, coeff_dtype=numpy.int32)
    values = numpy.full(ring.degree, 2**32 + 1, dtype=numpy.int64)
    with pytest.raises(ValueError, match='too large'):
        NegacyclicCuFFTMultiplier(ring).multiply(values, values)


@pytest.mark.parametrize('return_device', [False, True])
def test_cufft_empty_batch(return_device):
    ring = RingConfig(64, coeff_dtype=numpy.int32)
    values = numpy.empty((0, 64), dtype=numpy.int64)
    result = NegacyclicCuFFTMultiplier(ring).multiply(values, values, return_device=return_device)
    assert isinstance(result, cupy.ndarray if return_device else numpy.ndarray)
    assert result.shape == values.shape
    assert result.dtype == ring.coeff_dtype


def test_plan_cache_separates_devices(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from veyl_tfhe.nvidia import fft

    device = 0
    fake = SimpleNamespace(zeros=numpy.zeros, cuda=SimpleNamespace(
        runtime=SimpleNamespace(getDevice=lambda: device)))
    monkeypatch.setattr(fft, 'cupy', fake)
    monkeypatch.setattr(fft, 'FFT', lambda *args, **kwargs: Mock())
    cache = fft.CuFFTPlanCache()
    first = cache.get((64,), numpy.complex128)
    device = 1
    assert cache.get((64,), numpy.complex128) is not first
    device = 0
    assert cache.get((64,), numpy.complex128) is first


def test_exact_products_outside_transform_bounds():
    limit = 2**63 - 1
    lhs = numpy.array([[-2**63, 0, 0, 0], [-limit, -limit, -limit, limit]])
    rhs = numpy.array([[1, 0, 0, 0], [-1, 1, -1, 0]])
    expected = [[-2**63, 0, 0, 0], [-limit, limit, limit, -limit]]
    numpy.testing.assert_array_equal(negacyclic_convolution_reference(lhs, rhs), expected)
    numpy.testing.assert_array_equal(negacyclic_convolution_reference(rhs, lhs), expected)
    with pytest.raises(ValueError, match='too large'):
        negacyclic_convolution_reference(lhs, -rhs)
    ring = RingConfig(4)
    for multiplier in (NegacyclicNTT(ring), NegacyclicCuFFTMultiplier(ring)):
        with pytest.raises(ValueError, match='too large'):
            multiplier.multiply(lhs, rhs)


def test_reference_checks_before_conversion():
    one = [1, 0]
    for values in ([1.0, 0], [1j, 0], ['1', '0']):
        with pytest.raises(TypeError, match='integer'):
            negacyclic_convolution_reference(one, values)
    with pytest.raises(ValueError, match='int64'):
        negacyclic_convolution_reference(numpy.array([2**64 - 1, 0], dtype='>u8'), one)
    mixed = [numpy.int64(1), numpy.uint64(2**63 - 1)]
    numpy.testing.assert_array_equal(negacyclic_convolution_reference(mixed, one), [1, 2**63 - 1])
