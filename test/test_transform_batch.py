"""Tests for batched negacyclic polynomial multiplication in veyl_tfhe.transform.batch."""

import numpy as np
import pytest

import veyl_tfhe.transform.batch as batch_module
from veyl_tfhe.transform.batch import (
    batch_poly_mul,
    estimate_optimal_batch_size,
    get_default_batch_size,
    poly_multiply_batch,
)


def _reference_negacyclic_mul(poly_a: np.ndarray, poly_b: np.ndarray) -> np.ndarray:
    n = len(poly_a)
    conv = np.convolve(poly_a.astype(np.int64), poly_b.astype(np.int64))
    res = conv[:n].copy()
    res[:n - 1] -= conv[n:]
    return res.astype(np.int32)


def _random_pairs(degree: int, num_pairs: int, max_coeff: int = 5, seed: int = 0):
    rng = np.random.default_rng(seed + degree * 31 + num_pairs)
    a = [rng.integers(-max_coeff, max_coeff + 1, degree, dtype=np.int32) for _ in range(num_pairs)]
    b = [rng.integers(-max_coeff, max_coeff + 1, degree, dtype=np.int32) for _ in range(num_pairs)]
    return a, b


def test_batch_size_env_and_heuristics(monkeypatch):
    monkeypatch.delenv('VEYL_BATCH_SIZE', raising=False)
    assert get_default_batch_size() == 32
    monkeypatch.setenv('VEYL_BATCH_SIZE', '64')
    assert get_default_batch_size() == 64
    monkeypatch.setenv('VEYL_BATCH_SIZE', 'invalid')
    assert get_default_batch_size() == 32

    assert estimate_optimal_batch_size(256, 100) == 64
    assert estimate_optimal_batch_size(1024, 100) == 32
    assert estimate_optimal_batch_size(2048, 100) == 16
    assert estimate_optimal_batch_size(4096, 100) == 8
    assert estimate_optimal_batch_size(1024, 5) == 5
    assert estimate_optimal_batch_size(1024, 10) == 8


def test_batch_poly_mul_validation():
    assert batch_poly_mul([], [], method='auto') == []
    a, b = _random_pairs(64, 5)
    with pytest.raises(ValueError, match="Input lists must have same length"):
        batch_poly_mul(a, b[:3])
    with pytest.raises(ValueError, match="All polynomials must have same shape"):
        batch_poly_mul([np.zeros(64, dtype=np.int32), np.zeros(128, dtype=np.int32)], b[:2])


def test_batch_poly_mul_nvidia_dispatch_and_fft_fallback(monkeypatch):
    degree = 32
    poly_a, poly_b = _random_pairs(degree, 3, max_coeff=3)
    calls = []

    class FakeMultiplier:
        def multiply(self, lhs, rhs):
            return np.stack([_reference_negacyclic_mul(pa, pb) for pa, pb in zip(lhs, rhs)]).astype(np.int32)

    class FailingFFT:
        def multiply(self, lhs, rhs):
            raise ValueError("too large for exact FFT")

    def fake_build(deg, method, coeff_dtype):
        calls.append((deg, method, np.dtype(coeff_dtype)))
        return FailingFFT() if (method == 'FFT' and fail_fft[0]) else FakeMultiplier()

    fail_fft = [False]
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: True)
    monkeypatch.setattr(batch_module, '_build_nvidia_multiplier', fake_build)
    results = batch_poly_mul(poly_a, poly_b, method='NTT', batch_size=2)
    assert len(results) == 3 and calls == [(degree, 'NTT', np.dtype(np.int32))]

    calls.clear()
    fail_fft[0] = True
    monkeypatch.setattr(batch_module, '_resolve_transform_method', lambda *a, **kw: 'FFT')
    results2 = batch_poly_mul(poly_a, poly_b, method='auto', batch_size=1)
    assert len(results2) == 3 and [m for _, m, _ in calls] == ['FFT', 'NTT']


@pytest.mark.parametrize("degree", [32, 256, 1024])
def test_mathematical_correctness_against_reference(degree):
    poly_a, poly_b = _random_pairs(degree, 4, max_coeff=5)
    results = batch_poly_mul(poly_a, poly_b, batch_size=2)
    for pa, pb, got in zip(poly_a, poly_b, results):
        np.testing.assert_array_equal(got, _reference_negacyclic_mul(pa, pb))


def test_batch_consistency_api_variants_and_edge_cases(monkeypatch):
    poly_a, poly_b = _random_pairs(64, 8, max_coeff=5)
    ref = batch_poly_mul(poly_a, poly_b, batch_size=1)
    for bs in (4, 8):
        for got, exp in zip(batch_poly_mul(poly_a, poly_b, batch_size=bs), ref):
            np.testing.assert_array_equal(got, exp)

    # High-level wrapper, numpy 2D array inputs, and VEYL_BATCH_SIZE integration
    import veyl_tfhe.transform as transform_pkg
    assert transform_pkg.poly_multiply_batch is poly_multiply_batch
    monkeypatch.setenv('VEYL_BATCH_SIZE', '4')
    for got, exp in zip(poly_multiply_batch(np.array(poly_a), np.array(poly_b), method='FFT'), ref):
        np.testing.assert_array_equal(got, exp)

    # Known negacyclic identities, zero/unit polynomials, and large-value exactness
    cases = [
        (np.array([0, 0, 0, 1], dtype=np.int32), np.array([0, 0, 1, 0], dtype=np.int32)),  # x^3 * x^2 = -x
        (np.array([1, 1, 0, 0], dtype=np.int32), np.array([1, -1, 0, 0], dtype=np.int32)),
        (np.zeros(32, dtype=np.int32), poly_a[0][:32]),
        (np.array([1] + [0] * 31, dtype=np.int32), poly_a[0][:32]),
        (np.array([1000] + [0] * 15, dtype=np.int32), np.array([1000] + [0] * 15, dtype=np.int32)),
    ]
    for pa, pb in cases:
        np.testing.assert_array_equal(batch_poly_mul([pa], [pb], batch_size=1)[0], _reference_negacyclic_mul(pa, pb))

    # Degree-2048 smoke check
    a2048, b2048 = _random_pairs(2048, 2, max_coeff=2)
    out = batch_poly_mul(a2048, b2048, batch_size=1)
    assert len(out) == 2 and all(r.shape == (2048,) and r.dtype == np.int32 for r in out)
    assert not np.all(out[0] == 0)


def test_degree_one_auto_uses_reference(monkeypatch):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: True)
    monkeypatch.setattr(batch_module, '_resolve_transform_method', lambda *args: 'FFT')
    values = np.array([3])
    np.testing.assert_array_equal(batch_poly_mul(values, values)[0], [9])


def test_uint32_preserves_high_bit(monkeypatch):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: False)
    values = np.array([2**31 + 5, 0], dtype=np.uint32)
    result = batch_poly_mul(values, np.array([1, 0], dtype=np.int32))[0]
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, values)


@pytest.mark.parametrize('method', ['FFT', 'NTT', 'auto'])
def test_batch_propagates_bound_errors(monkeypatch, method):
    class RejectingMultiplier:
        def multiply(self, lhs, rhs):
            raise ValueError('too large')

    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: True)
    monkeypatch.setattr(batch_module, '_resolve_transform_method', lambda *args: 'NTT' if method == 'auto' else method)
    monkeypatch.setattr(batch_module, '_build_nvidia_multiplier', lambda *args: RejectingMultiplier())
    values = np.full(64, 10**10, dtype=np.int64)
    with pytest.raises(ValueError, match='too large'):
        batch_poly_mul(values, values, method=method)


@pytest.mark.parametrize('degree', [3, 8])
def test_cpu_reference_rejects_results_that_can_overflow_int64(monkeypatch, degree):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: False)
    large = np.full(degree, 10**10, dtype=np.int64)
    with pytest.raises(ValueError, match='too large'):
        batch_poly_mul(large, large, method='NTT')
    minimum = np.array([np.iinfo(np.int64).min] + [0] * (degree - 1))
    with pytest.raises(ValueError, match='too large'):
        batch_poly_mul(minimum, np.eye(1, degree, dtype=np.int64)[0])

    # The largest accepted value, in a sparse polynomial, stays exact.
    maximum = np.array([0] * (degree - 1) + [np.iinfo(np.int64).max])
    x = np.eye(1, degree, 1, dtype=np.int64)[0]
    np.testing.assert_array_equal(
        batch_poly_mul(maximum, x)[0], [-np.iinfo(np.int64).max] + [0] * (degree - 1))


def test_cpu_reference_int32_results_wrap_modulo_2_32(monkeypatch):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: False)
    values = np.full(8, -2**31, dtype=np.int32)
    odd = np.full(8, 2**31 - 1, dtype=np.int32)
    exact = [sum((1 if i <= k else -1) for i in range(8)) * -2**31 * (2**31 - 1) for k in range(8)]
    wrapped = [(value + 2**31) % 2**32 - 2**31 for value in exact]
    np.testing.assert_array_equal(batch_poly_mul(values, odd)[0], wrapped)


@pytest.mark.parametrize('dtype', ['<u8', '>u8'])
@pytest.mark.parametrize('gpu', [False, True])
def test_uint64_above_int64_is_rejected(monkeypatch, gpu, dtype):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: gpu)
    one = np.array([1, 0], dtype=dtype)
    with pytest.raises(ValueError, match='too large'):
        batch_poly_mul(np.array([2**64 - 1, 0], dtype=dtype), one, method='NTT')
    with pytest.raises(ValueError, match='too large'):
        batch_poly_mul(one, np.array([2**63, 0], dtype=dtype), method='NTT')


@pytest.mark.parametrize('dtype', ['>i4', '>i8', '>u8'])
def test_byte_swapped_input_gives_native_results(monkeypatch, dtype):
    monkeypatch.setattr(batch_module, '_nvidia_backend_available', lambda: False)
    result = batch_poly_mul(np.array([3, 5], dtype=dtype), np.array([2, 1], dtype=dtype))[0]
    assert result.dtype.isnative
    np.testing.assert_array_equal(result, [1, 13])


def test_fft_reference_single_polynomial():
    from veyl_tfhe.transform.fft import fft_transform_ref

    values = np.arange(64, dtype=np.int32)
    transformed = fft_transform_ref(values, i32_conversion=True)
    assert transformed.shape == (32,)
    restored = fft_transform_ref(transformed, inverse=True, i32_conversion=True)
    np.testing.assert_array_equal(restored, values)
