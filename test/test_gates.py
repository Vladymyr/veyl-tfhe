import pytest
import numpy


from veyl_tfhe import *
from veyl_tfhe.operators_integer import uint_min, bitarray_to_uintarray, uintarray_to_bitarray


def get_plaintexts(rng, num, shape=(32,)):
    return [rng.uniform_bool(shape).astype(numpy.bool_) for i in range(num)]


def check_gate(thread, key_pair, num_arguments, veyl_func, reference_func, shape=32):
    if not isinstance(shape, tuple):
        shape = (shape,)
    secret_key, cloud_key = key_pair
    rng = DeterministicRNG(456)
    plaintexts = get_plaintexts(rng, num_arguments, shape=shape)
    ciphertexts = [encrypt(thread, rng, secret_key, plaintext) for plaintext in plaintexts]
    answer = empty_ciphertext(thread, cloud_key.params, shape)
    veyl_func(thread, cloud_key, answer, *ciphertexts)
    numpy.testing.assert_array_equal(decrypt(thread, secret_key, answer), reference_func(*plaintexts))


@pytest.mark.parametrize('tlwe_mask_size', [1, 2], ids=['mask_size=1', 'mask_size=2'])
def test_tlwe_mask_size(thread, tlwe_mask_size):
    rng = DeterministicRNG()
    secret_key, cloud_key = make_key_pair(thread, rng, security_profile=None, tlwe_mask_size=tlwe_mask_size)
    check_gate(thread, (secret_key, cloud_key), 2, gate_nand, nand_ref)


def nand_ref(a, b):
    return ~(a * b)

def or_ref(a, b):
    return a + b

def and_ref(a, b):
    return a * b

def xor_ref(a, b):
    return a ^ b

def xnor_ref(a, b):
    return ~(a ^ b)

def not_ref(a):
    return ~a

def copy_ref(a):
    return a

def nor_ref(a, b):
    return ~(a + b)

def andny_ref(a, b):
    return ~a * b

def andyn_ref(a, b):
    return a * ~b

def orny_ref(a, b):
    return ~a + b

def oryn_ref(a, b):
    return a + ~b

def mux_ref(a, b, c):
    return a * b + ~a * c

def uint_min_ref(p1, p2):
    ints1 = bitarray_to_uintarray(p1)
    ints2 = bitarray_to_uintarray(p2)
    ires = numpy.minimum(ints1, ints2)
    res = uintarray_to_bitarray(ires)
    return res


def test_nand_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_nand, nand_ref)


def test_or_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_or, or_ref)


def test_and_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_and, and_ref)


def test_xor_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_xor, xor_ref)


def test_xnor_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_xnor, xnor_ref)


def test_not_gate(thread, key_pair):
    check_gate(thread, key_pair, 1, gate_not, not_ref)


def test_copy_gate(thread, key_pair):
    check_gate(thread, key_pair, 1, gate_copy, copy_ref)


def test_nor_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_nor, nor_ref)


def test_andny_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_andny, andny_ref)


def test_andyn_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_andyn, andyn_ref)


def test_orny_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_orny, orny_ref)


def test_oryn_gate(thread, key_pair):
    check_gate(thread, key_pair, 2, gate_oryn, oryn_ref)


def test_mux_gate(thread, key_pair):
    check_gate(thread, key_pair, 3, gate_mux, mux_ref)


def test_constant_gate(thread, key_pair):
    # Not using check_gate(), because no encryption is required.

    size = 32

    secret_key, cloud_key = key_pair
    rng = DeterministicRNG()

    params = cloud_key.params
    answer = empty_ciphertext(thread, params, (size,))

    vals = get_plaintexts(rng, 1, shape=(size,))[0]

    gate_constant(thread, cloud_key, answer, vals)
    answer_bits = decrypt(thread, secret_key, answer)
    assert (answer_bits == vals).all()


def test_uint_min(thread, key_pair):
    check_gate(thread, key_pair, 2, uint_min, uint_min_ref, shape=(4, 16))


def test_gate_over_view(thread, key_pair):

    secret_key, cloud_key = key_pair
    params = cloud_key.params

    veyl_func = gate_nand
    reference_func = nand_ref
    num_arguments = 2

    rng = DeterministicRNG()

    shape = (5, 8)

    slices1 = (slice(3, 5), slice(1, 7, 2))
    slices2 = (slice(1, 3), slice(2, 8, 2))
    result_slices = (slice(2, 4), slice(0, 6, 2))

    plaintexts = get_plaintexts(rng, num_arguments, shape=shape)
    pt1 = plaintexts[0][slices1]
    pt2 = plaintexts[1][slices2]

    ciphertexts = [encrypt(thread, rng, secret_key, plaintext) for plaintext in plaintexts]
    ct1 = ciphertexts[0][slices1]
    ct2 = ciphertexts[1][slices2]

    reference = reference_func(pt1, pt2)

    answer = empty_ciphertext(thread, params, shape)
    answer_view = answer[result_slices]

    veyl_func(thread, cloud_key, answer_view, ct1, ct2)

    answer_bits = decrypt(thread, secret_key, answer)
    answer_bits_view = answer_bits[result_slices]

    assert (answer_bits_view == reference).all()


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
