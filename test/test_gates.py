from types import SimpleNamespace

import numpy
import pytest
from mux_reference import sequential_mux
from utils import assert_bit_exact

from veyl_tfhe import *
from veyl_tfhe import gates
from veyl_tfhe.api_high_level import VirtualMachine
from veyl_tfhe.lwe import LweParams
from veyl_tfhe.nvidia import planner
from veyl_tfhe.operators_integer import bitarray_to_uintarray, uint_min, uintarray_to_bitarray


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


@pytest.fixture
def host_gates(monkeypatch):
    """Run gates on NumPy arrays. The fake bootstrap copies its input and records the shape."""
    params = LweParams(4, 0, 1)
    bk = SimpleNamespace(
        in_out_params=params, bk_params=SimpleNamespace(decomp_length=2), tgsw=None,
        accum_params=SimpleNamespace(mask_size=1, polynomial_degree=8, extracted_lweparams=params))
    cloud_key = SimpleNamespace(
        params=SimpleNamespace(
            in_out_params=params, tgsw_params=SimpleNamespace(tlwe_params=bk.accum_params)),
        bootstrap_key=bk, keyswitch_key=SimpleNamespace(input_size=4, output_size=4))
    thr = SimpleNamespace(array=numpy.empty, nvidia_backend=False)
    rng = numpy.random.default_rng(31)
    calls = []

    def sample(shape):
        result = LweSampleArray.empty(thr, params, shape)
        for field in (result.a, result.b):
            field[...] = rng.integers(-2**31, 2**31, size=field.shape, dtype=numpy.int32)
        result.current_variances[...] = rng.random(shape)
        return result

    def copy_sample(result, source):
        result.a[...], result.b[...] = source.a, source.b
        result.current_variances[...] = source.current_variances

    def bootstrap(thr, result, bk, ks, mu, x, **kwargs):
        calls.append(result.shape)
        copy_sample(result, x)

    monkeypatch.setattr(gates, 'bootstrap', bootstrap)
    monkeypatch.setattr(gates, 'lwe_keyswitch', lambda thr, result, ks, x: copy_sample(result, x))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 1024)
    return SimpleNamespace(thr=thr, cloud_key=cloud_key, sample=sample, calls=calls)


@pytest.mark.parametrize('shapes, limit, batches', [
    ([((3,), (3,))] * 10, 1024, [(30,)]),
    ([((2, 1), (3,))] * 10, 24, [(24,), (24,), (12,)]),
    ([((), ())] * 3, 2, [(2,), ()]),
    ([((3,), (3,))] * 2, 5, [(3,), (3,)]),
    ([((3,), (3,)), ((2,), (1,))], 1024, [(5,)]),
    ([((3,), (3,))] * 2, 2, [(2,), (1,)] * 2),
    ([((0,), (0,))] * 2, 1024, [(0,), (0,)]),
    ([((), ()), ((2, 1), (3,)), ((1,), (2,)), ((2,), (1,))], 7, [(7,), (4,)]),
    ([((0,), (0,)), ((), ()), ((2,), (1,)), ((0,), (0,))], 7, [(0,), (3,), (0,)]),
    ([], 1024, []),
], ids=['joint', 'broadcast', 'scalar', 'no_pair_fits', 'mixed', 'one_gate_chunked', 'empty', 'mixed_tiles', 'mixed_empty', 'none'])
def test_gate_many_batches(host_gates, monkeypatch, shapes, limit, batches):
    host, names = host_gates, list(gates._TWO_INPUT_GATES)
    vm = VirtualMachine(host.thr, host.cloud_key)
    operations = [(names[i], host.sample(a), host.sample(b)) for i, (a, b) in enumerate(shapes)]
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
    results = vm.gate_many(iter(operations))
    assert host.calls == batches
    assert len(results) == len(operations)
    for (name, a, b), result in zip(operations, results):
        expected = getattr(vm, 'gate_' + name)(a, b)
        assert result.shape == expected.shape and not hasattr(result, '_owner')
        numpy.testing.assert_array_equal(result.a, expected.a)
        numpy.testing.assert_array_equal(result.b, expected.b)
        numpy.testing.assert_array_equal(result.current_variances, expected.current_variances)


def test_gate_many_checks_every_operation_first(host_gates):
    host = host_gates
    vm = VirtualMachine(host.thr, host.cloud_key)
    a, b = host.sample((3,)), host.sample((3,))
    other = LweSampleArray.empty(host.thr, LweParams(5, 0, 1), (3,))
    for operation, error, match in [
            (('mux', a, b), ValueError, 'Operation 1 has an unknown gate'),
            ((['and'], a, b), ValueError, 'Operation 1 has an unknown gate'),
            (('and', a), TypeError, 'Operation 1 must be'),
            (('and', a, [True] * 3), TypeError, 'gate_constant'),
            (('and', a, SimpleNamespace(shape=a.shape, params=a.params)), TypeError, 'LweSampleArray'),
            (('and', a, host.sample((2,))), ValueError, 'Incompatible shapes'),
            (('and', a, other), ValueError, 'different profiles')]:
        with pytest.raises(error, match=match):
            vm.gate_many([('xor', a, b), operation])
    assert host.calls == []


@pytest.mark.parametrize('shapes, step, limit, batches', [
    (((4, 1), (4, 8), ()), 4, 1024, [(4, 8), (4, 1)]),
    (((4, 1), (), (4, 8)), 4, 1024, [(4, 1), (4, 8)]),
    (((8, 1), (8, 16), ()), 4, 1024, [(8, 16), (8, 1)]),
    (((2, 1), (2, 2), ()), 4, 1024, [(2, 2, 2)]),
    (((4, 8), (4, 8), ()), 4, 1024, [(2, 4, 8)]),
    (((4, 1), (4, 8), ()), 64, 1024, [(2, 4, 8)]),
    (((4, 1), (4, 8), ()), 1, 1024, [(2, 4, 8)]),
    (((4, 1), (4, 8), ()), 4, 32, [(4, 1), (2, 8), (2, 8)]),
    (((), (8,), (5, 8)), 4, 32, [(8,), (2, 8), (2, 8), (1, 8)]),
    (((), (5, 8), (8,)), 4, 32, [(8,), (2, 8), (2, 8), (1, 8)]),
    (((), (4, 1), (1, 8)), 4, 12, [(4, 1), (1, 8)]),
    (((0, 1), (0, 8), ()), 4, 1024, [(2, 0, 8)]),
], ids=['4x8', 'small_then', '8x16', '2x2', 'full_selector', 'many_sms', 'unknown_step',
        'chunked', 'cache_then', 'cache_else', 'reuse_across_tiles', 'empty'])
def test_mux_splits_small_branches(host_gates, monkeypatch, shapes, step, limit, batches):
    host = host_gates
    a, b, c = map(host.sample, shapes)
    result = host.sample(numpy.broadcast_shapes(*shapes))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
    monkeypatch.setattr(planner, 'rotation_widths', lambda bk, device_id: (step, 0))
    gate_mux(host.thr, host.cloud_key, result, a, b, c)
    assert host.calls == batches
    # The fake bootstrap is the identity, so the selector cancels and -1/8 remains.
    numpy.testing.assert_array_equal(
        result.b, numpy.broadcast_to(b.b + c.b + numpy.int32(-2**29), result.shape))
    numpy.testing.assert_array_equal(result.a, numpy.broadcast_to(b.a + c.a, result.a.shape))


@pytest.mark.parametrize('dest_mode', ['new', 'inplace', 'strided'])
@pytest.mark.parametrize('lanes', [None, 32])
def test_mux_split_matches_sequential(thread, key_pair, monkeypatch, dest_mode, lanes):
    secret_key, cloud_key = key_pair
    rng = DeterministicRNG(77)
    plaintexts = [rng.uniform_bool(shape).astype(numpy.bool_) for shape in ((4, 1), (4, 8), ())]
    a, b, c = (encrypt(thread, rng, secret_key, plaintext) for plaintext in plaintexts)
    expected = empty_ciphertext(thread, cloud_key.params, (4, 8))
    sequential_mux(thread, cloud_key, expected, a, b, c)

    if lanes:
        monkeypatch.setattr(planner, 'MAX_GATE_LANES', lanes)
    # Fix the step, so that every GPU takes the split path.
    monkeypatch.setattr(planner, 'rotation_widths', lambda bk, device_id: (4, 0))
    monkeypatch.setattr(
        gates, '_bootstrap_mux_branches', lambda *args, **kwargs: pytest.fail('MUX did not split'))
    result = b if dest_mode == 'inplace' else empty_ciphertext(thread, cloud_key.params, (4, 8))
    if dest_mode == 'strided':
        result = result[:, ::-1]
    gate_mux(thread, cloud_key, result, a, b, c)
    assert_bit_exact(result, expected, variance_rtol=1e-4)
    numpy.testing.assert_array_equal(
        decrypt(thread, secret_key, result), numpy.where(*plaintexts))


@pytest.mark.parametrize('full_branch', [None, 'then', 'else'])
def test_mux_reuses_broadcast_branches_with_overlapping_destination(thread, key_pair, monkeypatch, full_branch):
    secret, cloud = key_pair
    rng = DeterministicRNG(81)
    data = rng.uniform_bool((4, 8)).astype(numpy.bool_)
    dest = encrypt(thread, rng, secret, data)
    args = (dest[1, 1], dest if full_branch == 'then' else dest[:, :1],
            dest if full_branch == 'else' else dest[:1, :])
    expected = empty_ciphertext(thread, cloud.params, data.shape)
    sequential_mux(thread, cloud, expected, *args)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 16 if full_branch else 12)
    monkeypatch.setattr(planner, 'rotation_widths', lambda bk, device_id: (4, 0))
    gate_mux(thread, cloud, dest, *args)
    assert_bit_exact(dest, expected, variance_rtol=1e-4)
    numpy.testing.assert_array_equal(
        decrypt(thread, secret, dest), numpy.where(data[1, 1], data if full_branch == 'then' else data[:, :1],
                                                  data if full_branch == 'else' else data[:1, :]))
