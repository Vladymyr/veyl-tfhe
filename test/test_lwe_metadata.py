import numpy
import pytest

from veyl_tfhe.lwe import LweSampleArrayShapeInfo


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
