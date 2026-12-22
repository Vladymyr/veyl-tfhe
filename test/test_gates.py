import pytest
import numpy

from veyl_tfhe import *
from veyl_tfhe.operators_integer import uint_min, bitarray_to_uintarray, uintarray_to_bitarray


def get_plaintexts(rng, num, shape=(32,)):
    return [rng.uniform_bool(shape).astype(numpy.bool_) for i in range(num)]


def check_gate(thread, key_pair, num_arguments, veyl_func, reference_func, shape=(32,)):
    secret_key, cloud_key = key_pair
    rng = DeterministicRNG(456)
    plaintexts = get_plaintexts(rng, num_arguments, shape=shape)
    ciphertexts = [encrypt(thread, rng, secret_key, plaintext) for plaintext in plaintexts]
    answer = empty_ciphertext(thread, cloud_key.params, shape)
    veyl_func(thread, cloud_key, answer, *ciphertexts)
    numpy.testing.assert_array_equal(decrypt(thread, secret_key, answer), reference_func(*plaintexts))


def nand_ref(a, b):
    return ~(a & b)


def uint_min_ref(p1, p2):
    return uintarray_to_bitarray(numpy.minimum(bitarray_to_uintarray(p1), bitarray_to_uintarray(p2)))


@pytest.mark.parametrize('tlwe_mask_size', [1, 2], ids=['mask_size=1', 'mask_size=2'])
def test_tlwe_mask_size(thread, tlwe_mask_size):
    keys = make_key_pair(thread, DeterministicRNG(), security_profile=None, tlwe_mask_size=tlwe_mask_size)
    check_gate(thread, keys, 2, gate_nand, nand_ref)


@pytest.mark.parametrize('gate, num_arguments, reference', [
    (gate_nand, 2, nand_ref),
    (gate_or, 2, lambda a, b: a | b),
    (gate_and, 2, lambda a, b: a & b),
    (gate_xor, 2, lambda a, b: a ^ b),
    (gate_xnor, 2, lambda a, b: ~(a ^ b)),
    (gate_not, 1, lambda a: ~a),
    (gate_copy, 1, lambda a: a),
    (gate_nor, 2, lambda a, b: ~(a | b)),
    (gate_andny, 2, lambda a, b: ~a & b),
    (gate_andyn, 2, lambda a, b: a & ~b),
    (gate_orny, 2, lambda a, b: ~a | b),
    (gate_oryn, 2, lambda a, b: a | ~b),
    (gate_mux, 3, lambda a, b, c: numpy.where(a, b, c)),
], ids=[
    'nand', 'or', 'and', 'xor', 'xnor', 'not', 'copy', 'nor', 'andny', 'andyn', 'orny', 'oryn', 'mux'])
def test_gate(thread, key_pair, gate, num_arguments, reference):
    check_gate(thread, key_pair, num_arguments, gate, reference)


def test_constant_gate(thread, key_pair):
    # Not using check_gate(), because no encryption is required.
    secret_key, cloud_key = key_pair
    answer = empty_ciphertext(thread, cloud_key.params, (32,))
    vals, = get_plaintexts(DeterministicRNG(), 1)
    gate_constant(thread, cloud_key, answer, vals)
    numpy.testing.assert_array_equal(decrypt(thread, secret_key, answer), vals)


def test_uint_min(thread, key_pair):
    check_gate(thread, key_pair, 2, uint_min, uint_min_ref, shape=(4, 16))


def test_gate_over_view(thread, key_pair):
    secret_key, cloud_key = key_pair
    rng = DeterministicRNG()
    shape = (5, 8)
    slices1 = (slice(3, 5), slice(1, 7, 2))
    slices2 = (slice(1, 3), slice(2, 8, 2))
    result_slices = (slice(2, 4), slice(0, 6, 2))

    pt1, pt2 = get_plaintexts(rng, 2, shape=shape)
    ct1, ct2 = (encrypt(thread, rng, secret_key, plaintext) for plaintext in (pt1, pt2))
    answer = empty_ciphertext(thread, cloud_key.params, shape)
    gate_nand(thread, cloud_key, answer[result_slices], ct1[slices1], ct2[slices2])

    numpy.testing.assert_array_equal(
        decrypt(thread, secret_key, answer)[result_slices], nand_ref(pt1[slices1], pt2[slices2]))


@pytest.mark.parametrize('dtype,width', [(numpy.uint8, 16), (numpy.int16, 32), (numpy.uint32, 64)])
def test_decode_narrow_integer_bits(dtype, width):
    bits = numpy.zeros((1, width), dtype=dtype)
    bits[0, 0] = 1
    assert bitarray_to_uintarray(bits).item() == 1 << (width - 1)


@pytest.mark.parametrize('shape', [(), (2, 0)])
def test_uint_bit_roundtrip_scalar_and_empty(shape):
    values = numpy.full(shape, 42, dtype=numpy.uint16)
    bits = uintarray_to_bitarray(values)
    assert bits.shape == shape + (16,) and bits.dtype == numpy.bool_
    decoded = bitarray_to_uintarray(bits)
    assert decoded.dtype == values.dtype
    numpy.testing.assert_array_equal(decoded, values)


def test_zero_width_bits():
    bits = uintarray_to_bitarray(numpy.array([0], dtype=numpy.uint8), itemsize=0)
    assert bits.shape == (1, 0) and bits.dtype == numpy.bool_
