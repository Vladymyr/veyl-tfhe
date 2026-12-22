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


def lwe_params():
    return VeylParameters(security_profile=None).in_out_params


def host_fields(ciphertext):
    return ciphertext.a.get(), ciphertext.b.get(), ciphertext.current_variances.get()


def check_fields(ciphertext, expected):
    a, b, variances = host_fields(ciphertext)
    numpy.testing.assert_array_equal(a, expected[0])
    numpy.testing.assert_array_equal(b, expected[1])
    assert numpy.allclose(variances, expected[2])


def test_lwe_copy(thread):
    ciphertext = mock_ciphertext(thread, lwe_params(), (3, 4, 5))
    ciphertext_copy = ciphertext.copy()

    assert ciphertext == ciphertext_copy
    assert ciphertext.a is not ciphertext_copy.a
    assert ciphertext.b is not ciphertext_copy.b
    assert ciphertext.current_variances is not ciphertext_copy.current_variances


@pytest.mark.parametrize('shift', [7, -9, 0])
@pytest.mark.parametrize('axis', [0, 1, -1])
def test_lwe_roll(thread, shift, axis):
    ciphertext = mock_ciphertext(thread, lwe_params(), (3, 4, 5))
    rolled = ciphertext.copy()
    rolled.roll(shift, axis=axis)
    check_fields(rolled, [numpy.roll(field, shift, axis % 3) for field in host_fields(ciphertext)])


@pytest.mark.parametrize('axis', [-2, -1, 0, 1])
@pytest.mark.parametrize('out_none', [False, True])
def test_lwe_concatenate(thread, axis, out_none):
    if axis % 2 == 0:
        shapes, out_shape = [(3, 4), (1, 4), (4, 4)], (8, 4)
    else:
        shapes, out_shape = [(4, 3), (4, 1), (4, 4)], (4, 8)
    ciphertexts = [mock_ciphertext(thread, lwe_params(), shape) for shape in shapes]
    out = None if out_none else mock_ciphertext(thread, lwe_params(), out_shape)

    result = concatenate(ciphertexts, axis=axis, out=out)

    check_fields(result, [
        numpy.concatenate(fields, axis=axis % 2) for fields in zip(*map(host_fields, ciphertexts))])


@pytest.mark.parametrize('shape, src_slice, dst_slice', [
    ((3, 4), numpy.s_[1:], numpy.s_[:-1]),
    ((10,), numpy.s_[1:10:2], numpy.s_[:10:2]),
    ((5,), numpy.s_[1], numpy.s_[2]),
], ids=["[contig]=[contig]", "[discontig]=[discontig]", "[scalar]=[scalar]"])
def test_lwe_assign(thread, shape, src_slice, dst_slice):
    source, dest = (mock_ciphertext(thread, lwe_params(), shape) for _ in range(2))
    expected = host_fields(dest)
    source_fields = host_fields(source)
    for field, source_field in zip(expected, source_fields):
        field[dst_slice] = source_field[src_slice]

    dest[dst_slice] = source[src_slice]

    check_fields(dest, expected)
    check_fields(source, source_fields)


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
