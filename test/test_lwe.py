import pytest
import numpy

from veyl_tfhe import DeterministicRNG, lwe
from veyl_tfhe.api_low_level import VeylParameters, VeylSecretKey, decrypt, encrypt
from veyl_tfhe.lwe import LweSampleArray, concatenate
from utils import get_test_array

pytestmark = pytest.mark.gpu


def mock_ciphertext(thread, params, shape):
    ciphertext = LweSampleArray.empty(thread, params, shape)
    ciphertext.a = thread.to_device(get_test_array(ciphertext.a.shape, ciphertext.a.dtype))
    ciphertext.b = thread.to_device(get_test_array(ciphertext.b.shape, ciphertext.b.dtype))
    ciphertext.current_variances = thread.to_device(
        get_test_array(ciphertext.current_variances.shape, ciphertext.current_variances.dtype))
    return ciphertext


def test_lwe_copy(thread):

    params = VeylParameters(security_profile=None)
    lwe_params = params.in_out_params

    shape = (3, 4, 5)

    ciphertext = mock_ciphertext(thread, lwe_params, shape)
    ciphertext_copy = ciphertext.copy()

    assert ciphertext == ciphertext_copy
    assert ciphertext.a is not ciphertext_copy.a
    assert ciphertext.b is not ciphertext_copy.b
    assert ciphertext.current_variances is not ciphertext_copy.current_variances


@pytest.mark.parametrize('shift', [7, -9, 0])
@pytest.mark.parametrize('axis', [0, 1, -1])
def test_lwe_roll(thread, shift, axis):

    params = VeylParameters(security_profile=None)
    lwe_params = params.in_out_params

    shape = (3, 4, 5)

    ciphertext = mock_ciphertext(thread, lwe_params, shape)

    ciphertext_rolled = ciphertext.copy()
    ciphertext_rolled.roll(shift, axis=axis)

    src_a = ciphertext.a.get()
    src_b = ciphertext.b.get()
    src_cv = ciphertext.current_variances.get()

    res_a = ciphertext_rolled.a.get()
    res_b = ciphertext_rolled.b.get()
    res_cv = ciphertext_rolled.current_variances.get()

    roll_axis = axis % len(shape)

    assert (numpy.roll(src_a, shift, roll_axis) == res_a).all()
    assert (numpy.roll(src_b, shift, roll_axis) == res_b).all()
    assert numpy.allclose(numpy.roll(src_cv, shift, roll_axis), res_cv)


@pytest.mark.parametrize('axis', [-2, -1, 0, 1])
@pytest.mark.parametrize('out_none', [False, True])
def test_lwe_concatenate(thread, axis, out_none):

    params = VeylParameters(security_profile=None)
    lwe_params = params.in_out_params

    if axis % 2 == 0:
        shapes = [(3, 4), (1, 4), (4, 4)]
    else:
        shapes = [(4, 3), (4, 1), (4, 4)]

    ciphertexts = [mock_ciphertext(thread, lwe_params, shape) for shape in shapes]

    if out_none:
        out = None
    else:
        out = mock_ciphertext(thread, lwe_params, (8, 4) if axis % 2 == 0 else (4, 8))

    out = concatenate(ciphertexts, axis=axis, out=out)

    ref_a = numpy.concatenate([ciphertext.a.get() for ciphertext in ciphertexts], axis=axis % 2)
    ref_b = numpy.concatenate([ciphertext.b.get() for ciphertext in ciphertexts], axis=axis % 2)
    ref_cv = numpy.concatenate(
        [ciphertext.current_variances.get() for ciphertext in ciphertexts], axis=axis % 2)

    assert (out.a.get() == ref_a).all()
    assert (out.b.get() == ref_b).all()
    assert numpy.allclose(out.current_variances.get(), ref_cv)


class _GetSlices:
    def __getitem__(self, index):
        return index

_get_slices = _GetSlices()

_lwe_assign_tests = [
    ((3, 4), _get_slices[1:], (3, 4), _get_slices[:-1], "[contig]=[contig]"),
    ((10,), _get_slices[1:10:2], (10,), _get_slices[:10:2], "[discontig]=[discontig]"),
    ((5,), _get_slices[1], (5,), _get_slices[2], "[scalar]=[scalar]"),
]

@pytest.mark.parametrize(
    'lwe_assign_test',
    [test[:-1] for test in _lwe_assign_tests],
    ids=[test[-1] for test in _lwe_assign_tests])
def test_lwe_assign(thread, lwe_assign_test):

    src_shape, src_slice, dst_shape, dst_slice = lwe_assign_test

    params = VeylParameters(security_profile=None)
    lwe_params = params.in_out_params

    ct_src = mock_ciphertext(thread, lwe_params, src_shape)
    ct_dst = mock_ciphertext(thread, lwe_params, dst_shape)

    ref_a = ct_dst.a.get()
    ref_b = ct_dst.b.get()
    ref_cv = ct_dst.current_variances.get()

    ct_dst[dst_slice] = ct_src[src_slice]

    ref_a[dst_slice] = ct_src.a.get()[src_slice]
    ref_b[dst_slice] = ct_src.b.get()[src_slice]
    ref_cv[dst_slice] = ct_src.current_variances.get()[src_slice]

    assert (ct_dst.a.get() == ref_a).all()
    assert (ct_dst.b.get() == ref_b).all()
    assert numpy.allclose(ct_dst.current_variances.get(), ref_cv)


def test_concatenate_requires_axis(thread):
    ct = mock_ciphertext(thread, VeylParameters().in_out_params, (2,))
    with pytest.raises(ValueError, match='integer axis'):
        concatenate([ct], axis=None)


@pytest.mark.parametrize('shape', [(), (0,), (7,), (3, 5)])
def test_crypt_chunks(thread, monkeypatch, shape):
    params = VeylParameters(security_profile=None)
    key = VeylSecretKey.from_rng(thread, params, DeterministicRNG(1))
    bits = numpy.random.RandomState(2).randint(0, 2, shape).astype(bool)
    whole = encrypt(thread, DeterministicRNG(3), key, bits)
    # Two lanes per chunk.
    monkeypatch.setattr(lwe, '_CRYPT_CHUNK_BYTES', 16 * params.in_out_params.size)
    chunked = encrypt(thread, DeterministicRNG(3), key, bits)
    assert chunked == whole
    numpy.testing.assert_array_equal(decrypt(thread, key, chunked), bits)
    numpy.testing.assert_array_equal(decrypt(thread, key, whole), bits)
