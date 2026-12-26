import numpy
import pytest

from veyl_tfhe.lwe import LweParams, LweSampleArray, LweSampleArrayShapeInfo


@pytest.mark.parametrize('shape', [(), (0,), (2, 3)])
def test_ciphertext_metadata_preserves_array_layout(shape):
    a = numpy.zeros(shape + (4,), dtype=numpy.int32)
    b = numpy.zeros(shape, dtype=numpy.int32)
    variances = numpy.zeros(shape, dtype=numpy.float32)
    info = LweSampleArrayShapeInfo(a, b, variances)
    assert info.shape == shape
    for actual, array in zip((info.a, info.b, info.current_variances), (a, b, variances)):
        assert actual.dtype == array.dtype
        assert actual.shape == array.shape
        assert actual.strides == array.strides
        assert actual.offset == 0
        assert actual.nbytes == array.nbytes


def test_ciphertext_metadata_preserves_strided_views_and_hashes():
    a = numpy.zeros((6, 8, 4), dtype=numpy.int32)[::2, ::-2]
    b = numpy.zeros((6, 8), dtype=numpy.int32)[::2, ::-2]
    variances = numpy.zeros((6, 8), dtype=numpy.float32)[::2, ::-2]
    info = LweSampleArrayShapeInfo(a, b, variances)
    same = LweSampleArrayShapeInfo(a, b, variances)
    contiguous = LweSampleArrayShapeInfo(a.copy(), b.copy(), variances.copy())
    assert info == same
    assert hash(info) == hash(same)
    assert info != contiguous
    assert info.a.strides == a.strides
    assert info.b.strides == b.strides
    assert info.current_variances.strides == variances.strides


@pytest.mark.parametrize('b_shape,variance_shape', [((3,), (3,)), ((2,), (2, 1))])
def test_ciphertext_metadata_rejects_inconsistent_shapes(b_shape, variance_shape):
    with pytest.raises(ValueError, match='Inconsistent shapes'):
        LweSampleArrayShapeInfo(
            numpy.zeros((2, 4), dtype=numpy.int32),
            numpy.zeros(b_shape, dtype=numpy.int32),
            numpy.zeros(variance_shape, dtype=numpy.float32))


def _sample(shape, noise=0.1):
    params = LweParams(4, noise, 0.5)
    b = numpy.zeros(shape, dtype=numpy.int32)
    a = numpy.arange(b.size * params.size).reshape(shape + (params.size,))
    return LweSampleArray(params, a, b, numpy.zeros(shape, dtype=numpy.float32))


def test_logical_indexing():
    ct = _sample((2, 3))
    numpy.testing.assert_array_equal(ct[..., 0].a, ct.a[:, 0, :])
    assert ct[..., None].a.shape == (2, 3, 1, 4)
    ct[..., 1] = ct[..., 0]
    numpy.testing.assert_array_equal(ct.a[:, 1], ct.a[:, 0])


def test_invalid_mask_size():
    ct = _sample((2,))
    with pytest.raises(ValueError, match='mask size'):
        LweSampleArray(ct.params, ct.a[:, :1], ct.b, ct.current_variances)


def test_mismatched_params():
    from veyl_tfhe.lwe import concatenate, lwe_decrypt, LweKey, stack

    a, b = _sample((2,)), _sample((2,), noise=0.2)
    with pytest.raises(ValueError, match='LWE parameters'):
        a[:] = b
    with pytest.raises(ValueError, match='LWE parameters'):
        concatenate([a, b])
    with pytest.raises(ValueError, match='LWE parameters'):
        concatenate([a], out=b)
    with pytest.raises(ValueError, match='LWE parameters'):
        stack([a, b], xp=numpy)
    with pytest.raises(ValueError, match='LWE parameters'):
        lwe_decrypt(None, a, LweKey(b.params, None))


@pytest.mark.parametrize('size', [1, 3])
def test_ciphertext_equality_requires_same_shape(size):
    a, b = _sample((size,)), _sample((4,))
    a.a.fill(0)
    b.a.fill(0)
    assert a != b


@pytest.fixture(params=['bits', 'integers'])
def ciphertext(request):
    from veyl_tfhe.integer import BitArray

    bits = _sample((2, 3))
    if request.param == 'integers':
        return BitArray.from_boolean_ciphertext(bits, l1_norm=1, bit_width=3)
    return bits


@pytest.mark.parametrize('operation', [bool, lambda x: not x, lambda x: x and 1, lambda x: x or 1])
def test_ciphertext_truth_is_unknown(ciphertext, operation):
    with pytest.raises(TypeError, match='integer.select.*is not None'):
        operation(ciphertext[0])


@pytest.mark.parametrize('operation', [
    numpy.sum, numpy.any, numpy.add.reduce, numpy.flip, numpy.sort, numpy.cumsum, numpy.argmax,
    numpy.asarray, lambda x: numpy.sum([x]), lambda x: numpy.asarray([[x]])])
def test_ciphertext_rejects_numpy_operations(ciphertext, operation):
    with pytest.raises(TypeError):
        operation(ciphertext)


def test_ciphertext_structural_comparisons(ciphertext):
    x = ciphertext
    same = x[[0, 1]]
    assert x is not None and x == same and x != x[::-1]
    assert x in [None, numpy.int64(5), x[::-1], same]
    assert {'data': list(x)} == {'data': list(same)}
    assert numpy.shape(a=x) == x.shape
    assert numpy.array_equal(x, same) and not numpy.array_equal(a1=x, a2=x[::-1])
    assert numpy.equal(same, x) and not numpy.not_equal(x, same)
    boxed = numpy.array([x], dtype=object)
    assert boxed[0] is x
    for lhs, rhs in ((boxed, x), (x, boxed), (x, [same])):
        with pytest.raises(TypeError):
            numpy.equal(lhs, rhs)
    with pytest.raises(TypeError):
        numpy.equal(x, same, where=False)
    with pytest.raises(TypeError):
        numpy.array_equal(x, same, equal_nan=True)
    with pytest.raises(TypeError, match='unhashable'):
        hash(x)


def test_plaintext_bit_array_structural_equality():
    from veyl_tfhe.integer import BitArray, Encoding, PlaintextSignedEvaluator

    ev = PlaintextSignedEvaluator()
    a = ev.encrypt_integer([1, 2], 8)
    b = ev.encrypt_integer([1, 2], 8)
    rev = ev.encrypt_integer([2, 1], 8)
    assert a == b and not (a != b)
    assert a != rev and not (a == rev)
    assert a in [None, rev, b]
    assert numpy.array_equal(a, b) and not numpy.array_equal(a, rev)
    assert numpy.equal(a, b) and not numpy.not_equal(a, b)
    assert a != BitArray(b.data, Encoding.BOOLEAN, l1_norm=1, bit_width=8)
    assert a != BitArray(b.data, Encoding.SIGNED, l1_norm=2, bit_width=8)
    assert a != BitArray(b.data, Encoding.SIGNED, l1_norm=1, bit_width=8, signed=True)
    assert a != BitArray(b.data, Encoding.SIGNED, l1_norm=1, bit_width=None)
    assert a != BitArray.from_boolean_ciphertext(_sample((2, 8)), l1_norm=1, bit_width=8)
    assert a != 1 and a is not None
    with pytest.raises(TypeError, match='unhashable'):
        hash(a)
