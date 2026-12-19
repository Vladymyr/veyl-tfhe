import numpy
import pytest

try:
    import cupy
except Exception:  # pragma: no cover - optional GPU dependency at collection time
    cupy = None

from veyl_tfhe.nvidia import NegacyclicNTT, RingConfig, negacyclic_convolution_reference


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('degree', [1024, 2048])
def test_negacyclic_ntt_matches_reference(degree):
    rng = numpy.random.default_rng(degree)
    ring = RingConfig(degree)
    limit = min(ring.max_exact_ntt_coefficient, 1 << 12)
    lhs = rng.integers(-limit, limit + 1, size=degree, dtype=numpy.int64)
    rhs = rng.integers(-limit, limit + 1, size=degree, dtype=numpy.int64)

    ntt = NegacyclicNTT(ring)

    result = ntt.multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs, rhs)

    numpy.testing.assert_array_equal(result, reference)


def test_negacyclic_ntt_roundtrip_matches_input():
    rng = numpy.random.default_rng(7)
    ring = RingConfig(1024)
    limit = min(ring.max_exact_ntt_coefficient, 1 << 10)
    values = rng.integers(-limit, limit + 1, size=(2, ring.degree), dtype=numpy.int64)

    ntt = NegacyclicNTT(ring)

    transformed = ntt.forward(values, return_device=True)
    restored = ntt.inverse(transformed)

    numpy.testing.assert_array_equal(restored, values)


def test_negacyclic_ntt_supports_batched_inputs():
    rng = numpy.random.default_rng(9)
    ring = RingConfig(1024)
    limit = min(ring.max_exact_ntt_coefficient, 1 << 10)
    lhs = rng.integers(-limit, limit + 1, size=(3, ring.degree), dtype=numpy.int64)
    rhs = rng.integers(-limit, limit + 1, size=(3, ring.degree), dtype=numpy.int64)

    ntt = NegacyclicNTT(ring)

    result = ntt.multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs, rhs)

    numpy.testing.assert_array_equal(result, reference)


@pytest.mark.skipif(cupy is None, reason="CuPy not available")
def test_negacyclic_ntt_accepts_device_inputs():
    rng = numpy.random.default_rng(11)
    ring = RingConfig(2048)
    limit = min(ring.max_exact_ntt_coefficient, 1 << 10)
    lhs_host = rng.integers(-limit, limit + 1, size=(2, ring.degree), dtype=numpy.int64)
    rhs_host = rng.integers(-limit, limit + 1, size=(2, ring.degree), dtype=numpy.int64)

    lhs = cupy.asarray(lhs_host)
    rhs = cupy.asarray(rhs_host)

    result = NegacyclicNTT(ring).multiply(lhs, rhs)
    reference = negacyclic_convolution_reference(lhs_host, rhs_host)

    numpy.testing.assert_array_equal(result, reference)


def test_negacyclic_ntt_rejects_unsafe_magnitudes():
    ring = RingConfig(1024)
    unsafe = numpy.full(ring.degree, ring.max_exact_ntt_coefficient + 1, dtype=numpy.int64)

    with pytest.raises(ValueError, match='too large'):
        NegacyclicNTT(ring).multiply(unsafe, unsafe)


@pytest.mark.parametrize('minimum_operand', [0, 1])
def test_negacyclic_ntt_rejects_device_int64_minimum(minimum_operand):
    ring = RingConfig(1024)
    operands = [cupy.ones(ring.degree, dtype=cupy.int64) for _ in range(2)]
    operands[minimum_operand][0] = numpy.iinfo(numpy.int64).min

    with pytest.raises(ValueError, match='too large'):
        NegacyclicNTT(ring).multiply(*operands)


def test_ntt_writes_int32_output():
    ntt = NegacyclicNTT(RingConfig(64, coeff_dtype=numpy.int32))
    values = cupy.arange(64, dtype=cupy.int32)
    transformed = cupy.empty(64, dtype=cupy.uint64)
    output = cupy.zeros_like(values)
    assert ntt.forward(values, out=transformed, return_device=True) is transformed
    assert ntt.inverse(transformed, out=output, return_device=True) is output
    cupy.testing.assert_array_equal(output, values)


@pytest.mark.parametrize('method,dtype', [('forward', numpy.uint64), ('inverse', numpy.int64)])
def test_ntt_rejects_unusable_output(method, dtype):
    ntt = NegacyclicNTT(RingConfig(64))
    values = cupy.zeros(64, dtype=cupy.int64)
    for out in (cupy.empty(128, dtype=dtype)[::2], cupy.empty(64, dtype=cupy.float32)):
        with pytest.raises(ValueError, match='output'):
            getattr(ntt, method)(values, out=out)
