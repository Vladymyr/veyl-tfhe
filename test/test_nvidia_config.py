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


@pytest.mark.parametrize('method, limit', [
    ('validate_precision', 'max_exact_coefficient'),
    ('validate_ntt_bounds', 'max_exact_ntt_coefficient'),
])
def test_ring_config_rejects_coefficients_above_the_limit(method, limit):
    ring = RingConfig(4096)
    unsafe = [getattr(ring, limit) + 1] * ring.degree
    with pytest.raises(ValueError, match='too large'):
        getattr(ring, method)(unsafe, unsafe)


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


@pytest.mark.parametrize('method', ['validate_precision', 'validate_ntt_bounds'])
def test_scalar_coefficients_rejected(method):
    with pytest.raises(ValueError, match='last axis'):
        getattr(RingConfig(64), method)(numpy.array(1), numpy.array(2))


def _device_scope_fakes():
    from contextlib import contextmanager
    from types import SimpleNamespace

    active = [0]

    @contextmanager
    def device(index):
        active.append(index)
        try:
            yield
        finally:
            active.pop()

    class Array:
        device = SimpleNamespace(id=1)
        shape = (64,)
        size = 64
        dtype = numpy.dtype(numpy.int64)

    def asarray(value, dtype):
        assert active[-1] == 1
        return value

    def absolute(value):
        assert active[-1] == 1
        return numpy.ones(64, dtype=numpy.int64)

    fake = SimpleNamespace(ndarray=Array, asarray=asarray, abs=absolute, max=numpy.max,
                           uint64=numpy.uint64, cuda=SimpleNamespace(Device=device))
    return active, Array, fake


def test_validation_scopes_device(monkeypatch):
    from veyl_tfhe.nvidia import config

    active, Array, fake = _device_scope_fakes()
    monkeypatch.setattr(config, 'cupy', fake)
    RingConfig(64).validate_precision(Array(), Array())
    assert active == [0]


def test_ntt_multiply_validates_on_its_device(monkeypatch):
    pytest.importorskip('cupy')
    from veyl_tfhe.nvidia import config, ntt

    active, Array, fake = _device_scope_fakes()
    monkeypatch.setattr(config, 'cupy', fake)
    monkeypatch.setattr(ntt, 'cupy', fake)
    transform = ntt.NegacyclicNTT.__new__(ntt.NegacyclicNTT)
    transform.device_id = 1
    transform.ring = RingConfig(64)

    pair = config._coefficient_pair

    def validate(lhs, rhs, degree):
        assert active[-1] == 1
        return pair(lhs, rhs, degree)

    monkeypatch.setattr(config, '_coefficient_pair', validate)
    transform._forward = lambda values, **kwargs: values
    transform.multiply_transformed = lambda lhs, rhs, **kwargs: lhs
    transform.multiply(Array(), Array())
    assert active == [0]


@pytest.mark.parametrize('method', ['validate_precision', 'validate_ntt_bounds'])
def test_ring_config_checks_before_conversion(method):
    validate = getattr(RingConfig(2), method)
    zero = numpy.zeros(2, dtype=numpy.int64)
    for dtype in ('<u8', '>u8'):
        validate(numpy.array([2**63 - 1, 0], dtype=dtype), zero)
        with pytest.raises(ValueError, match='int64'):
            validate(zero, numpy.array([0, 2**63], dtype=dtype))
    for values in ([1.0, 0], [1j, 0], ['1', '0']):
        with pytest.raises(TypeError, match='integer'):
            validate(values, zero)
