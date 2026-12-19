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
