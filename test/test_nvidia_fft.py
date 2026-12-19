import numpy
import pytest

try:
    import cupy
except Exception:  # pragma: no cover - optional GPU dependency at collection time
    cupy = None

from veyl_tfhe.nvidia import NegacyclicCuFFTMultiplier, RingConfig, negacyclic_convolution_reference


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('degree', [1024, 2048])
def test_negacyclic_cufft_matches_reference(degree):
    rng = numpy.random.default_rng(0)
    lhs = rng.integers(-8, 9, size=degree, dtype=numpy.int64)
    rhs = rng.integers(-8, 9, size=degree, dtype=numpy.int64)

    ring = RingConfig(degree)
    multiplier = NegacyclicCuFFTMultiplier(ring)

    result = multiplier.multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs, rhs)

    numpy.testing.assert_array_equal(result, reference)


def test_negacyclic_cufft_supports_batched_inputs():
    rng = numpy.random.default_rng(1)
    lhs = rng.integers(-4, 5, size=(3, 1024), dtype=numpy.int64)
    rhs = rng.integers(-4, 5, size=(3, 1024), dtype=numpy.int64)

    ring = RingConfig(1024)
    multiplier = NegacyclicCuFFTMultiplier(ring)

    result = multiplier.multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs, rhs)

    numpy.testing.assert_array_equal(result, reference)


@pytest.mark.skipif(cupy is None, reason="CuPy not available")
def test_negacyclic_cufft_accepts_device_inputs():
    rng = numpy.random.default_rng(2)
    lhs_host = rng.integers(-4, 5, size=(2, 2048), dtype=numpy.int64)
    rhs_host = rng.integers(-4, 5, size=(2, 2048), dtype=numpy.int64)

    lhs = cupy.asarray(lhs_host)
    rhs = cupy.asarray(rhs_host)

    ring = RingConfig(2048)
    multiplier = NegacyclicCuFFTMultiplier(ring)

    result = multiplier.multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs_host, rhs_host)

    numpy.testing.assert_array_equal(result, reference)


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
