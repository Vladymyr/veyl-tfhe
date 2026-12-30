"""GPU end-to-end verification tests for veyl_tfhe.integer on integer-128."""

import math

import numpy
import pytest

import veyl_tfhe
import veyl_tfhe.integer as integer_mod
from veyl_tfhe.integer import (
    ALL_TWO_INPUT_GATES,
    BitArray,
    Encoding,
    NoiseBudgetExceededError,
    add_uint,
    bitwise_and3,
    bitwise_gate,
    bitwise_not,
    bitwise_or3,
    decrypt_signed_bits,
    decrypt_signed_uint,
    encrypt_signed_bits,
    encrypt_signed_uint,
    eq_uint,
    le_uint,
    lt_uint,
    max_uint,
    min_uint,
    mul_uint,
    select,
    sub_uint,
    )
from veyl_tfhe.nvidia import planner


pytestmark = pytest.mark.gpu


_GATE_REFS = {
    'false': lambda a, b: numpy.zeros_like(a, dtype=numpy.bool_),
    'true': lambda a, b: numpy.ones_like(a, dtype=numpy.bool_),
    'a': lambda a, b: a.copy(),
    'not_a': lambda a, b: ~a,
    'b': lambda a, b: b.copy(),
    'not_b': lambda a, b: ~b,
    'and': lambda a, b: a & b,
    'nand': lambda a, b: ~(a & b),
    'or': lambda a, b: a | b,
    'nor': lambda a, b: ~(a | b),
    'andny': lambda a, b: (~a) & b,
    'andyn': lambda a, b: a & (~b),
    'orny': lambda a, b: (~a) | b,
    'oryn': lambda a, b: a | (~b),
    'xor': lambda a, b: a ^ b,
    'xnor': lambda a, b: ~(a ^ b),
}


@pytest.fixture(scope='module')
def integer_context_and_keys():
    rng = veyl_tfhe.DeterministicRNG(2026)
    with veyl_tfhe.Context(api='NVIDIA', rng=rng) as ctx:  # default pool: views must keep owners
        sk, ck = ctx.make_key_pair(security_profile='integer-128')
        yield ctx, sk, ck
    veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)


def test_gpu_signed_integer_ops_and_mixed_boolean_interop(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    vm = ctx.make_virtual_machine(ck)
    ev = ctx.make_integer_evaluator(ck)

    # 1. Arithmetic & comparison ops on 8 lanes
    a_vals = numpy.array([0, 1, 15, 127, 128, 200, 254, 255], dtype=numpy.int64)
    b_vals = numpy.array([0, 255, 17, 129, 128, 100, 1, 255], dtype=numpy.int64)
    a_ct = encrypt_signed_uint(ctx.thread, ctx.rng, sk, a_vals, 8)
    b_ct = encrypt_signed_uint(ctx.thread, ctx.rng, sk, b_vals, 8)

    numpy.testing.assert_array_equal(
        decrypt_signed_uint(ctx.thread, sk, add_uint(ev, a_ct, b_ct)), (a_vals + b_vals) & 0xFF)
    numpy.testing.assert_array_equal(
        decrypt_signed_uint(ctx.thread, sk, sub_uint(ev, a_ct, b_ct)), (a_vals - b_vals) & 0xFF)

    for mode in ('ripple', 'tree', 'auto'):
        numpy.testing.assert_array_equal(
            decrypt_signed_bits(ctx.thread, sk, lt_uint(ev, a_ct, b_ct, mode=mode)),
            a_vals < b_vals)
        numpy.testing.assert_array_equal(
            decrypt_signed_bits(ctx.thread, sk, le_uint(ev, a_ct, b_ct, mode=mode)),
            a_vals <= b_vals)

    numpy.testing.assert_array_equal(
        decrypt_signed_bits(ctx.thread, sk, eq_uint(ev, a_ct, b_ct)), a_vals == b_vals)

    for mode in ('dadda', 'ripple'):
        numpy.testing.assert_array_equal(
            decrypt_signed_uint(ctx.thread, sk, mul_uint(ev, a_ct, b_ct, full=False, mode=mode)),
            (a_vals * b_vals) & 0xFF)
        numpy.testing.assert_array_equal(
            decrypt_signed_uint(ctx.thread, sk, mul_uint(ev, a_ct, b_ct, full=True, mode=mode)),
            a_vals * b_vals)

    # 2. All 16 two-input bitwise gates + NOT + AND3/OR3 (signed & mixed)
    x_raw = numpy.array([False, False, True, True, False, True, True, False])
    y_raw = numpy.array([False, True, False, True, True, False, True, False])
    z_raw = numpy.array([False, True, True, True, False, True, False, True])
    x_s = encrypt_signed_bits(ctx.thread, ctx.rng, sk, x_raw, encoding=Encoding.SIGNED)
    y_b = BitArray.from_boolean_ciphertext(ctx.encrypt(sk, y_raw), l1_norm=1)
    z_s = encrypt_signed_bits(ctx.thread, ctx.rng, sk, z_raw, encoding=Encoding.SIGNED)

    for gate in ALL_TWO_INPUT_GATES:
        res = bitwise_gate(ev, gate, x_s, y_b, output_encoding=Encoding.BOOLEAN)
        numpy.testing.assert_array_equal(
            ctx.decrypt(sk, res.to_lwe()), _GATE_REFS[gate](x_raw, y_raw), err_msg=gate)

    numpy.testing.assert_array_equal(
        decrypt_signed_bits(ctx.thread, sk, bitwise_not(ev, x_s)), ~x_raw)
    numpy.testing.assert_array_equal(
        ctx.decrypt(sk, bitwise_and3(ev, x_s, y_b, z_s, output_encoding=Encoding.BOOLEAN).to_lwe()),
        x_raw & y_raw & z_raw)
    numpy.testing.assert_array_equal(
        decrypt_signed_bits(ctx.thread, sk, bitwise_or3(ev, x_s, y_b, z_s)),
        x_raw | y_raw | z_raw)

    # 3. Direct Boolean -> integer -> Boolean roundtrip feeding standard vm.gate_nand
    a_bool_raw = ((a_vals[:, None] >> numpy.arange(8)) & 1).astype(numpy.bool_)
    b_bool_raw = ((b_vals[:, None] >> numpy.arange(8)) & 1).astype(numpy.bool_)
    a_bool_ct = BitArray.from_boolean_ciphertext(ctx.encrypt(sk, a_bool_raw), l1_norm=1, bit_width=8)
    b_bool_ct = BitArray.from_boolean_ciphertext(ctx.encrypt(sk, b_bool_raw), l1_norm=1, bit_width=8)

    lt_bool = lt_uint(ev, a_bool_ct, b_bool_ct, output_encoding=Encoding.BOOLEAN)
    eq_bool = eq_uint(ev, a_bool_ct, b_bool_ct, output_encoding=Encoding.BOOLEAN)
    with pytest.raises(ValueError, match='Boolean gates require Boolean encoding'):
        a_ct.to_lwe(require_boolean=True)
    # Feed Boolean outputs straight into standard Boolean VirtualMachine gates!
    lt_lwe = lt_bool.to_lwe(require_boolean=True)
    nand_res = vm.gate_nand(lt_lwe, eq_bool.to_lwe(require_boolean=True))
    numpy.testing.assert_array_equal(
        ctx.decrypt(sk, nand_res), ~((a_vals < b_vals) & (a_vals == b_vals)))
    # Nonconstant flag NANDed with itself verifies both True and False outputs.
    not_lt = ctx.decrypt(sk, vm.gate_nand(lt_lwe, lt_lwe))
    assert not_lt.any() and not not_lt.all()
    numpy.testing.assert_array_equal(not_lt, ~(a_vals < b_vals))

    sum_bool = add_uint(ev, a_bool_ct, b_bool_ct, output_encoding=Encoding.BOOLEAN)
    sum_bits = ctx.decrypt(sk, sum_bool.to_lwe()).astype(numpy.int64)
    numpy.testing.assert_array_equal(
        (sum_bits << numpy.arange(8)).sum(axis=-1), (a_vals + b_vals) & 0xFF)

    # Mixed ripple stages exchange a Boolean-amplitude carry or borrow.
    for left, right in ((a_ct, b_bool_ct), (a_bool_ct, b_ct)):
        for op, expected in ((add_uint, (a_vals + b_vals) & 255),
                             (sub_uint, (a_vals - b_vals) & 255)):
            ev.reset_stats()
            result = op(ev, left, right, output_encoding=Encoding.BOOLEAN)
            numpy.testing.assert_array_equal(decrypt_signed_uint(ctx.thread, sk, result), expected)
            assert ev.stats['pbs_calls'] == 8
        for op, expected in ((lt_uint, a_vals < b_vals), (le_uint, a_vals <= b_vals)):
            ev.reset_stats()
            result = op(ev, left, right, mode='ripple', output_encoding=Encoding.BOOLEAN)
            numpy.testing.assert_array_equal(ctx.decrypt(sk, result.to_lwe()), expected)
            assert ev.stats['pbs_calls'] == 8

    for op, expected in ((bitwise_and3, a_vals & b_vals & b_vals),
                         (bitwise_or3, a_vals | b_vals | b_vals)):
        ev.reset_stats()
        result = op(ev, a_bool_ct, b_bool_ct, b_bool_ct, output_encoding=Encoding.BOOLEAN)
        numpy.testing.assert_array_equal(decrypt_signed_uint(ctx.thread, sk, result), expected)
        assert ev.stats['waves'] == [24, 8]

    # 4. GPU budget guard refuses gain > 9
    bad = ev.linear_comb([(1, x_s), (1, z_s), (1, x_s), (1, z_s)])
    with pytest.raises(NoiseBudgetExceededError, match='gain=16'):
        ev.pbs_wave([(bad, 'sign_s')])


def test_gpu_linear_pair_preserves_terms_and_budget(integer_context_and_keys, monkeypatch):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    left = ev.unpack_bits(encrypt_signed_uint(ctx.thread, ctx.rng, sk, numpy.array([[1], [3]]), 3))
    right = ev.unpack_bits(encrypt_signed_uint(ctx.thread, ctx.rng, sk, numpy.array([2, 4, 5]), 3))
    terms = [(-2, left[0]), (1, right[1]), (-1, left[2])]
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', '0')
    expected = ev.linear_comb(terms, constant_t32=2**31 + 1)
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', '1')
    actual = ev.linear_comb(terms, constant_t32=2**31 + 1)
    assert actual.noise_gain == expected.noise_gain == 16
    for field in ('a', 'b', 'current_variances'):
        numpy.testing.assert_array_equal(
            getattr(actual.data, field).get(), getattr(expected.data, field).get(), err_msg=field)
    with pytest.raises(NoiseBudgetExceededError, match='gain=16'):
        ev.pbs_wave([(actual, 'sign_s')])


@pytest.fixture
def lut_calls(monkeypatch):
    orig_bootstrap_lut = integer_mod.bootstrap_lut
    calls = []

    def spy_bootstrap_lut(thr, out, bk, ks, tv, src, *, lut_indices=None, memory_pool=None):
        calls.append((
            out.shape,
            None if lut_indices is None else lut_indices.get().copy(),
        ))
        return orig_bootstrap_lut(
            thr, out, bk, ks, tv, src, lut_indices=lut_indices, memory_pool=memory_pool)

    monkeypatch.setattr(integer_mod, 'bootstrap_lut', spy_bootstrap_lut)
    return calls


def test_gpu_forced_subwaves_mixed_luts(integer_context_and_keys, monkeypatch, lut_calls):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    calls = lut_calls
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 12)

    x = numpy.array([[7, 0, 9], [255, 128, 255]], dtype=numpy.int64)
    y = numpy.array([[8, 255, 1], [255, 128, 1]], dtype=numpy.int64)
    lanes = x.size
    a_s = encrypt_signed_uint(ctx.thread, ctx.rng, sk, x, 8)
    b_s = encrypt_signed_uint(ctx.thread, ctx.rng, sk, y, 8)
    b_bool_bits = ((y[..., None] >> numpy.arange(8)) & 1).astype(numpy.bool_)
    b_b = BitArray.from_boolean_ciphertext(ctx.encrypt(sk, b_bool_bits), l1_norm=1, bit_width=8)

    # Full 8-bit Dadda product with Boolean output forced into 12-lane sub-waves.
    prod = mul_uint(ev, a_s, b_s, full=True, mode='dadda', output_encoding=Encoding.BOOLEAN)
    assert prod.encoding is Encoding.BOOLEAN and prod.bit_width == 16 and prod.l1_norm == 1
    numpy.testing.assert_array_equal(decrypt_signed_uint(ctx.thread, sk, prod), x * y)
    assert ev.stats['pbs_calls'] == len(ev.stats['waves']) == 15
    assert ev.stats['pbs_per_lane'] == sum(ev.stats['waves']) == 176
    assert len(calls) == 88
    assert all(math.prod(shape) <= 12 for shape, _ in calls)
    assert sum(math.prod(shape) for shape, _ in calls) == ev.stats['pbs_per_lane'] * lanes
    mixed_calls = [(shape, idx) for shape, idx in calls if idx is not None]
    assert mixed_calls
    for shape, idx in mixed_calls:
        assert len(shape) == 3 and shape[1:] == x.shape
        per_item = idx.reshape(shape[0], lanes)
        assert len(set(per_item[:, 0].tolist())) > 1
        assert numpy.all(per_item == per_item[:, :1])

    # Fresh mixed add with signed output exercises sign_s/sign_b mixed LUT waves.
    calls.clear()
    ev.reset_stats()
    total = add_uint(ev, a_s, b_b, output_encoding=Encoding.SIGNED)
    assert total.encoding is Encoding.SIGNED and total.bit_width == 8 and total.l1_norm == 1
    numpy.testing.assert_array_equal(decrypt_signed_uint(ctx.thread, sk, total), (x + y) & 0xFF)
    assert ev.stats['pbs_calls'] == len(ev.stats['waves']) == 8
    assert ev.stats['pbs_per_lane'] == sum(ev.stats['waves']) == 15
    assert len(calls) == 8
    assert all(math.prod(shape) <= 12 for shape, _ in calls)
    assert sum(math.prod(shape) for shape, _ in calls) == ev.stats['pbs_per_lane'] * lanes
    want_mixed_idx = numpy.repeat([ev._lut_index['sign_s'], ev._lut_index['sign_b']], lanes)
    for shape, idx in calls[:-1]:
        assert shape == (2,) + x.shape
        numpy.testing.assert_array_equal(idx, want_mixed_idx)
    assert calls[-1][0] == x.shape and calls[-1][1] is None


def test_gpu_batch_packs_mixed_shapes_and_luts(integer_context_and_keys, monkeypatch, lut_calls):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    batch = ev.batch()
    bits = [numpy.array(True), numpy.array([True, False, True]), numpy.eye(2, dtype=bool)]
    inputs = [encrypt_signed_bits(ctx.thread, ctx.rng, sk, values) for values in bits]
    recorded = batch.pbs_wave([(batch.linear_comb([(1, x)]), name)
                               for x, name in zip(inputs, ('sign_s', 'sign_b', 'sign_s'))])
    for limit, waves in [(8, [3]), (5, [2, 1]), (3, [1, 1, 1])]:
        monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
        ev.reset_stats()
        lut_calls.clear()
        outputs = batch.run(*recorded)
        assert ev.stats['waves'] == waves, limit
        if limit == 8:
            # One scalar, three Boolean lanes, then four signed lanes.
            [(shape, indices)] = lut_calls
            assert shape == (8,)
            signed, boolean = ev._lut_index['sign_s'], ev._lut_index['sign_b']
            numpy.testing.assert_array_equal(indices, numpy.repeat([signed, boolean, signed], [1, 3, 4]))
        assert [out.encoding for out in outputs] == [Encoding.SIGNED, Encoding.BOOLEAN, Encoding.SIGNED]
        for out, expected in zip(outputs, bits, strict=True):
            assert out.shape == expected.shape, limit
            numpy.testing.assert_array_equal(decrypt_signed_bits(ctx.thread, sk, out), expected)


def test_gpu_add_mux_outputs(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    vm = ctx.make_virtual_machine(ck)
    ev = ctx.make_integer_evaluator(ck)
    bits = ctx.encrypt(sk, numpy.array([[True, False, True]]))
    mux = vm.gate_mux(bits, bits, bits)
    a = BitArray.from_boolean_ciphertext(mux, l1_norm=2, bit_width=3)
    numpy.testing.assert_array_equal(decrypt_signed_uint(ctx.thread, sk, add_uint(ev, a, a)), [2])


def test_gpu_select_min_max_and_public_operands(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    rng = numpy.random.RandomState(7)
    x, y, cond = rng.randint(0, 256, (2, 3)), rng.randint(0, 256, 3), rng.randint(0, 2, (2, 1)).astype(bool)
    signed = encrypt_signed_uint(ctx.thread, ctx.rng, sk, x, 8)
    boolean = encrypt_signed_uint(ctx.thread, ctx.rng, sk, y, 8, encoding=Encoding.BOOLEAN)
    bit = encrypt_signed_bits(ctx.thread, ctx.rng, sk, cond)

    def check(result, expected):
        decrypt = decrypt_signed_bits if result.bit_width is None else decrypt_signed_uint
        numpy.testing.assert_array_equal(decrypt(ctx.thread, sk, result), expected)

    check(select(ev, bit, signed, boolean), numpy.where(cond, x, y))
    vm, flag = ctx.make_virtual_machine(ck), ctx.encrypt(sk, cond)
    for gate_output in (flag, vm.gate_mux(flag, flag, vm.gate_not(flag))):
        condition = ctx.decrypt(sk, gate_output)
        check(select(ev, gate_output, signed, boolean), numpy.where(condition, x, y))
        check(select(ev, gate_output, 9, signed), numpy.where(condition, 9, x))
    check(select(ev, bit, 200, signed, output_encoding='boolean'), numpy.where(cond, 200, x))
    check(min_uint(ev, signed, boolean), numpy.minimum(x, y))
    check(max_uint(ev, boolean, 100), numpy.maximum(y, 100))
    check(add_uint(ev, signed, 77), (x + 77) % 256)
    check(sub_uint(ev, [5, 6, 7], signed), (numpy.array([5, 6, 7]) - x) % 256)
    for k in (0, 100, 255):
        check(lt_uint(ev, signed, k), x < k)
        check(le_uint(ev, k, signed, output_encoding='boolean'), k <= x)
        check(eq_uint(ev, boolean, k), y == k)
        check(eq_uint(ev, signed, k), x == k)
        check(select(ev, bit, signed, k), numpy.where(cond, x, k))
        check(mul_uint(ev, signed, k, full=True), x * k)
        check(bitwise_gate(ev, 'xor', signed, k), x ^ k)
    check(mul_uint(ev, boolean, 10, output_encoding='boolean'), (y * 10) % 256)
    check(mul_uint(ev, signed, signed, full=True), x * x)
    check(mul_uint(ev, boolean, boolean), y * y % 256)

    total = add_uint(ev, signed, boolean)
    restored = ctx.load_integer(total.dumps())
    assert (restored.encoding, restored.l1_norm, restored.bit_width) == (Encoding.SIGNED, 1, 8)
    check(max_uint(ev, restored, 0), (x + y) % 256)


def test_gpu_signed_integers(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    x, y = numpy.array([[-128, -1, 127], [5, -77, 0]]), numpy.array([-128, 100, -1])
    a, b = (ctx.encrypt_integer(sk, v, 8, signed=True) for v in (x, y))

    def wrap(v):
        return (v + 128) % 256 - 128

    def check(result, expected, signed=True):
        assert result.signed is signed
        decrypt = ctx.decrypt if result.bit_width is None else ctx.decrypt_integer
        numpy.testing.assert_array_equal(decrypt(sk, result), expected)

    check(integer_mod.add(ev, a, b), wrap(x + y))
    check(integer_mod.sub(ev, -3, a, output_encoding='boolean'), wrap(-3 - x))
    check(integer_mod.mul(ev, a, b, full=True), x * y)
    check(integer_mod.mul(ev, a, -100, full=True), x * -100)
    check(integer_mod.mul(ev, a, a, full=True), x * x)
    for mode in ('ripple', 'tree'):
        check(integer_mod.lt(ev, a, b, mode=mode), x < y, signed=False)
    check(integer_mod.le(ev, a, -1), x <= -1, signed=False)
    check(integer_mod.gt(ev, a, b), x > y, signed=False)
    check(integer_mod.ge(ev, a, -1), x >= -1, signed=False)
    check(integer_mod.ne(ev, a, b), x != y, signed=False)
    check(integer_mod.bitwise_xor(ev, integer_mod.gt(ev, a, 0), integer_mod.constant_bit(ev, True)),
          ~(x > 0), signed=False)
    check(integer_mod.maximum(ev, a, b), numpy.maximum(x, y))
    check(integer_mod.minimum(ev, a, 0), numpy.minimum(x, 0))
    check(integer_mod.absolute(ev, a), abs(x), signed=False)
    check(bitwise_gate(ev, 'xor', a, b), x ^ y)


def test_gpu_free_integer_operations(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    x = numpy.array([[-128, -1, 127], [5, -77, 0]])
    a = ctx.encrypt_integer(sk, x, 8, signed=True)
    for result, expected in [
            (integer_mod.cast(ev, a, 64), x), (integer_mod.cast(ev, a, signed=False), x % 256),
            (integer_mod.shift_right(ev, a, 3), x >> 3), (integer_mod.shift_left(ev, a, 9), 0 * x),
            (integer_mod.shift_left(ev, a, 1), (2 * x + 128) % 256 - 128),
            (integer_mod.rotate_left(ev, integer_mod.cast(ev, a, signed=False), 4),
             x % 16 * 16 + x % 256 // 16),
            (integer_mod.constant(ev, x, 8, signed=True), x),
            (integer_mod.concatenate([a[1:], ev.copy_bit(a), a[:0]], axis=0), numpy.r_[x[1:], x]),
            (integer_mod.concatenate([a, a[:, :1]], axis=-1), numpy.c_[x, x[:, :1]])]:
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, result), expected)
    assert ev.stats['waves'] == []


def test_gpu_min_max_with_index(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    vals = numpy.array([[-2, 3, 3, -2, 1], [0, -4, -4, 3, 3]])
    x = ctx.encrypt_integer(sk, vals, 3, signed=True)
    batch = ev.batch()
    recorded = batch.run(*integer_mod.max_with_index(batch, x, axis=1, output_encoding='boolean'))
    single = integer_mod.min_with_index(ev, x[:, :1], axis=1)
    x_copy = ev.copy_bit(x)
    direct = integer_mod.min_with_index(ev, x_copy, axis=1)
    # The results do not depend on the memory of the input.
    x_copy.data.a.fill(0)
    x_copy.data.b.fill(0)
    for result, expected in zip(
            (*direct, *recorded, *single), ([-2, -4], [0, 1], [3, 3], [1, 3], [-2, 0], [0, 0]), strict=True):
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, result), expected)


@pytest.mark.parametrize('name', ['sum_of', 'weighted_sum', 'count_ones', 'any_of', 'all_of',
                                  'min_of', 'max_of', 'argmin', 'argmax'])
def test_gpu_reductions(integer_context_and_keys, name):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    op = getattr(integer_mod, name)

    def check(result, expected):
        decrypt = ctx.decrypt if result.bit_width is None else ctx.decrypt_integer
        numpy.testing.assert_array_equal(decrypt(sk, result), expected)

    if name in ('min_of', 'max_of', 'argmin', 'argmax'):
        vals = numpy.array([[-2, 3, 3, -2, 1], [0, -4, -4, 3, 3]])
        s3 = ctx.encrypt_integer(sk, vals, 3, signed=True)
        expected = {'min_of': [-2, -4], 'max_of': [3, 3], 'argmin': [0, 1], 'argmax': [1, 3]}[name]
        check(op(ev, s3, axis=1), expected)
        if name in ('argmin', 'argmax'):
            pt_ev = integer_mod.PlaintextSignedEvaluator()
            with pytest.raises(TypeError, match='LweSampleArray'):
                op(ev, [pt_ev.encrypt_integer([1], 8)])
            other_sk, _ = ctx.make_key_pair(security_profile='balanced-128')
            wrong_ct = ctx.encrypt_integer(other_sk, [1], 8, allow_unaudited_params=True)
            with pytest.raises(ValueError, match='LWE parameters'):
                op(ev, [wrong_ct])
        return

    if name in ('sum_of', 'weighted_sum'):
        x, y = numpy.array([[-8, -1, 7], [5, -7, 0]]), numpy.array([[1], [3]])
        a = ctx.encrypt_integer(sk, x, 4, signed=True)
        b = encrypt_signed_uint(ctx.thread, ctx.rng, sk, y, 2, encoding=Encoding.BOOLEAN)
        if name == 'sum_of':
            check(op(ev, a, axis=1), x.sum(1))
            check(op(ev, a[:, :0], axis=0), numpy.zeros(0))
            check(op(ev, [a, b, a], bit_width=3, output_encoding='boolean'), (2 * x + y + 4) % 8 - 4)
        else:
            score = op(ev, [a, b, a], [6, -3, 1], offset=-2)
            check(score, 7 * x - 3 * y - 2)
            check(select(ev, integer_mod.lt(ev, 0, score), score, 0), numpy.maximum(7 * x - 3 * y - 2, 0))
        return
    flags = numpy.array([[0, 1, 1, 1, 0], [1, 1, 1, 1, 1], [0, 0, 0, 0, 0]], dtype=bool)
    expected = {'count_ones': flags.sum, 'any_of': flags.any, 'all_of': flags.all}[name]
    check(op(ev, encrypt_signed_bits(ctx.thread, ctx.rng, sk, flags), axis=1), expected(axis=1))
    boolean = BitArray.from_boolean_ciphertext(ctx.encrypt(sk, flags), l1_norm=1)
    check(op(ev, boolean), expected(axis=0))
    numbers = BitArray(boolean.data, Encoding.BOOLEAN, bit_width=5)
    check(op(ev, numbers, output_encoding='boolean'), expected(axis=1))


def test_gpu_divide(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    x = numpy.array([[-128, -11, -10], [-1, 9, 127]])
    a = ctx.encrypt_integer(sk, x, 8, signed=True)
    quotient, remainder = integer_mod.divide(ev, a, 10, output_encoding='boolean')
    assert quotient.encoding is remainder.encoding is Encoding.BOOLEAN
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, quotient), x // 10)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, remainder), x % 10)


def test_gpu_lookup(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    table = numpy.array([-100, 5, 0, 127, -1, 3, 3, 77, -128, 9, 31])
    # Index 21 has the low bits of the entry 5.
    index = ctx.encrypt_integer(sk, [[0, 3, 10], [8, 11, 21]], 6)
    result = integer_mod.lookup(ev, table, index)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, result), [[-100, 127, 31], [-128, 0, 0]])


def test_gpu_encrypted_shifts(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    # 1-bit rotate broadcast (2, 1) by (3,) -> (2, 3).
    x1 = ctx.encrypt_integer(sk, [[0], [-1]], 1, signed=True)
    a1 = ctx.encrypt_integer(sk, [0, 1, 2], 2)
    rot1 = integer_mod.rotate_left(ev, x1, a1)
    assert rot1.batch_shape == (2, 3)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, rot1), [[0, 0, 0], [-1, -1, -1]])

    # 8-bit signed shifts and rotations with broadcasting and out-of-range amounts.
    xs = numpy.array([[-128], [0x5A]])
    amts = numpy.array([0, 3, 8, 11])
    x = ctx.encrypt_integer(sk, xs, 8, signed=True)
    amt = ctx.encrypt_integer(sk, amts, 4)
    sl = integer_mod.shift_left(ev, x, amt)
    sr = integer_mod.shift_right(ev, x, amt, output_encoding='boolean')
    rl = integer_mod.rotate_left(ev, x, amt)
    rr = integer_mod.rotate_right(ev, x, amt)
    assert sr.encoding is Encoding.BOOLEAN
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, sl), [[-128, 0, 0, 0], [0x5A, -48, 0, 0]])
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, sr), [[-128, -16, -1, -1], [0x5A, 11, 0, 0]])
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, rl), [[-128, 4, -128, 4], [0x5A, -46, 0x5A, -46]])
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, rr), [[-128, 16, -128, 16], [0x5A, 75, 0x5A, 75]])

    # Non-power-of-two width 5 with amount >= width and same object.
    u5 = ctx.encrypt_integer(sk, [0, 5, 19, 31], 5)
    same = integer_mod.rotate_left(ev, u5, u5)
    expected = [((v << (v % 5)) | (v >> (5 - (v % 5)))) & 31 if v % 5 else v for v in (0, 5, 19, 31)]
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, same), expected)


def test_gpu_encrypted_lookup(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    vals = numpy.array([[[-100, 5, 0, 127, -1]], [[77, -128, 9, 31, 42]]])
    table = ctx.encrypt_integer(sk, vals, 8, signed=True)
    idx_vals = numpy.array([0, 4, 5, 12])
    idx = ctx.encrypt_integer(sk, idx_vals, 4)
    expected = numpy.array([[-100, -1, 0, 0], [77, 42, 0, 0]])

    res = integer_mod.lookup(ev, table, idx, output_encoding='boolean')
    assert res.encoding is Encoding.BOOLEAN and res.signed and res.batch_shape == (2, 4)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, res), expected)

    pub_res = integer_mod.lookup(ev, table, idx_vals)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, pub_res), expected)

    # Same object: x[x[i]], and 2-entry 1-bit select path.
    x = ctx.encrypt_integer(sk, [2, 0, 5, 1], 4)
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, integer_mod.lookup(ev, x, x)), [5, 2, 0, 0])
    t2 = ctx.encrypt_integer(sk, [-12, 77], 8, signed=True)
    i1 = ctx.encrypt_integer(sk, [0, 1, 0], 1)
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, integer_mod.lookup(ev, t2, i1)), [-12, 77, -12])


def test_gpu_encrypted_divide_unsigned(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    ux = ctx.encrypt_integer(sk, [0, 17, 255], 8)
    ud = ctx.encrypt_integer(sk, [0, 5, 255], 8)
    uq, ur = integer_mod.divide(ev, ux, ud)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, uq), [255, 3, 1])
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, ur), [0, 2, 0])
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, integer_mod.floor_divide(ev, ud, ud)), [255, 1, 1])


def test_gpu_encrypted_divide_signed(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    xs = numpy.array([[-128], [7]])
    ds = numpy.array([0, -3, 10])
    x = ctx.encrypt_integer(sk, xs, 8, signed=True)
    d = ctx.encrypt_integer(sk, ds, 8, signed=True)
    q, r = integer_mod.divide(ev, x, d, output_encoding='boolean')
    assert q.encoding is r.encoding is Encoding.BOOLEAN
    assert q.signed and r.signed and q.batch_shape == (2, 3)
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, q), [[-1, 42, -13], [-1, -3, 0]])
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, r), [[-128, -2, 2], [7, -2, 7]])


def test_gpu_encrypted_floor_divide_signed(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    x = ctx.encrypt_integer(sk, [-128, 7, -7, 0], 8, signed=True)
    d = ctx.encrypt_integer(sk, [-1, -3, 10, 0], 8, signed=True)
    fq = integer_mod.floor_divide(ev, x, d)
    assert fq.signed and fq.batch_shape == (4,)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, fq), [-128, -3, -1, -1])
    pq = integer_mod.floor_divide(ev, -7, d)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, pq), [7, 2, -1, -1])


def _mixed_program(ev, a, b):
    total = integer_mod.add(ev, a, b)
    return [total, integer_mod.lt(ev, total, b), integer_mod.mul(ev, a, 11),
            integer_mod.sum_of(ev, [a, total, b]), integer_mod.minimum(ev, a[:, ::-1], b),
            integer_mod.concatenate([total, a[:1]]), integer_mod.shift_right(ev, b, 2),
            integer_mod.add(ev, a, [1, 2, 3]), bitwise_gate(ev, 'xor', a, b, output_encoding='boolean')]


def _assert_same_ciphertexts(results, expected):
    for result, want in zip(results, expected, strict=True):
        assert (result.encoding, result.l1_norm, result.bit_width, result.signed) == (
            want.encoding, want.l1_norm, want.bit_width, want.signed)
        assert result.data == want.data


def _assert_same_values(ctx, sk, results, expected):
    for result, want in zip(results, expected, strict=True):
        assert (result.encoding, result.l1_norm, result.bit_width, result.signed) == (
            want.encoding, want.l1_norm, want.bit_width, want.signed)
        decrypt = ctx.decrypt if result.bit_width is None else ctx.decrypt_integer
        numpy.testing.assert_array_equal(decrypt(sk, result), decrypt(sk, want))


def test_gpu_batch_equals_direct_execution(integer_context_and_keys, monkeypatch):
    import cupy
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    x, y = numpy.array([[-128, -1, 127], [5, -77, 0]]), numpy.array([[1, 2, 3], [-4, 127, -128]])
    a, b = (ctx.encrypt_integer(sk, v, 8, signed=True) for v in (x, y))
    expected = _mixed_program(ev, a, b)

    class NoAllocation(cupy.cuda.memory_hook.MemoryHook):
        name = 'NoAllocation'

        def malloc_preprocess(self, **kwargs):
            raise AssertionError('GPU allocation during recording')

    ev.reset_stats()
    pool = ctx.get_memory_pool_statistics()
    ctx.wait_current_stream()
    batch = ev.batch()
    with NoAllocation():
        recorded = _mixed_program(batch, a, b)
    assert cupy.cuda.get_current_stream().done
    assert ctx.get_memory_pool_statistics() == pool and ev.stats['waves'] == []
    results = batch.run(*recorded, recorded[0])
    ctx.wait_current_stream()
    _assert_same_values(ctx, sk, results, [*expected, expected[0]])
    assert results[0].data == results[-1].data
    assert not cupy.shares_memory(results[0].data.a, results[-1].data.a)
    numpy.testing.assert_array_equal(
        ctx.decrypt_integer(sk, results[0]), (x + y + 128) % 256 - 128)
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, results[2]), (x * 11 + 128) % 256 - 128)

    # Groups are split before their inputs are built.
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 12)
    ev.reset_stats()
    _assert_same_ciphertexts(batch.run(*recorded[:3]), results[:3])
    assert max(ev.stats['waves']) == 2


def test_gpu_batch_streams_and_retry(integer_context_and_keys, monkeypatch):
    import cupy
    ctx, sk, ck = integer_context_and_keys
    a = ctx.encrypt_integer(sk, [[1, 12, 15]], 4)
    b = ctx.encrypt_integer(sk, [[15, 7, 15]], 4)
    first = ctx.make_integer_evaluator(ck)
    expected = _mixed_program(first, a, b)
    ctx.wait_current_stream()

    producer, consumer = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))
    with producer:  # the new evaluator uploads its LUTs behind this product
        mul_uint(first, a, b)
        ev = ctx.make_integer_evaluator(ck)
        batch = ev.batch()
        recorded = _mixed_program(batch, a, b)
    with consumer:
        results = batch.run(*recorded)
        ctx.wait_current_stream()
        _assert_same_values(ctx, sk, results, expected)

    original, calls = integer_mod.bootstrap_lut, []

    def fail_late(*args, **kwargs):
        calls.append(1)
        if len(calls) == 7:
            raise MemoryError('injected')
        return original(*args, **kwargs)

    with producer, monkeypatch.context() as patch:
        patch.setattr(integer_mod, 'bootstrap_lut', fail_late)
        with pytest.raises(MemoryError, match=r'failed in .+ \(wave \d+ of \d+\): injected'):
            batch.run(*recorded)
    with consumer:
        retried = batch.run(*recorded)
        ctx.wait_current_stream()
        _assert_same_ciphertexts(retried, results)
    ctx.thread.synchronize()


def test_closed_context_rejects_evaluator(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    with veyl_tfhe.Context(thread=ctx.thread) as other:
        ev = other.make_integer_evaluator(ck)
        a = encrypt_signed_uint(other.thread, other.rng, sk, [1], 4)
        expr = ev.linear_comb([(1, a)])
        batch = ev.batch()
        total = add_uint(batch, a, a)
    for call in (lambda: add_uint(ev, a, a), lambda: ev.pbs_wave([(expr, 'sign_s')]),
                 lambda: ev.pack_bits([a]), lambda: ev.copy_bit(a), lambda: ev.negate_bit(a),
                 lambda: ev.trivial_constant(True, (1,)), ev.batch,
                 lambda: add_uint(batch, a, a), lambda: batch.run(total)):
        with pytest.raises(RuntimeError, match='closed'):
            call()


def test_gpu_evaluator_dropped_while_other_stream_reads_luts(integer_context_and_keys):
    import gc
    import threading
    import weakref
    import cupy
    from veyl_tfhe import memory_management

    ctx, sk, ck = integer_context_and_keys
    a_vals = numpy.array([13, 200], dtype=numpy.uint64)
    b_vals = numpy.array([29, 77], dtype=numpy.uint64)
    a = encrypt_signed_uint(ctx.thread, ctx.rng, sk, a_vals, 8)
    b = encrypt_signed_uint(ctx.thread, ctx.rng, sk, b_vals, 8)
    inputs_ready = cupy.cuda.get_current_stream().record()

    stream_a = cupy.cuda.Stream(non_blocking=True)
    stream_b = cupy.cuda.Stream(non_blocking=True)
    stream_a.wait_event(inputs_ready)
    stream_b.wait_event(inputs_ready)

    with stream_a:
        ev = ctx.make_integer_evaluator(ck)
        warm = add_uint(ev, a, b)
        ready_a = stream_a.record()
    # Warm up stream B workspaces and graphs before blocking it with launch_host_func.
    with stream_b:
        stream_b.wait_event(ready_a)
        warm_b = add_uint(ev, a, b)
    ctx.thread.synchronize()
    numpy.testing.assert_array_equal(
        decrypt_signed_uint(ctx.thread, sk, warm), (a_vals + b_vals) & 0xFF)
    numpy.testing.assert_array_equal(
        decrypt_signed_uint(ctx.thread, sk, warm_b), (a_vals + b_vals) & 0xFF)
    assert ev._lut_idx_cache

    b_paused = threading.Event()
    release_b = threading.Event()
    cb_done = threading.Event()
    cb_timed_out = []
    out_box, err_box = [], []

    def hold_stream(_arg):
        try:
            b_paused.set()
            if not release_b.wait(10.0):
                cb_timed_out.append(True)
        finally:
            cb_done.set()

    def worker_b(evaluator):
        try:
            with stream_b:
                out_box.append(add_uint(evaluator, a, b))
        except Exception as exc:
            err_box.append(exc)

    stream_b.launch_host_func(hold_stream, None)
    try:
        assert b_paused.wait(timeout=5.0)
        thread_b = threading.Thread(target=worker_b, args=(ev,))
        thread_b.start()
        thread_b.join(timeout=5.0)
        assert not thread_b.is_alive() and not err_box and len(out_box) == 1

        table_ref = weakref.ref(ev._device_lut_table)
        idx_ref = weakref.ref(next(iter(ev._lut_idx_cache.values())).array)
        del ev
        gc.collect()
        still_alive = table_ref() is not None and idx_ref() is not None
        assert still_alive and not cb_done.is_set()
    finally:
        release_b.set()

    stream_b.synchronize()
    assert not cb_timed_out
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert table_ref() is None and idx_ref() is None
    numpy.testing.assert_array_equal(
        decrypt_signed_uint(ctx.thread, sk, out_box[0]), (a_vals + b_vals) & 0xFF)


def test_gpu_prefix_and_fa_circuits(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    for width, batch in ((8, 1), (8, 2), (8, 4), (16, 1)):
        mod = 1 << width
        half = 1 << (width - 1)
        x = numpy.arange(batch, dtype=numpy.int64) * 37 - half
        y = half - 1 - numpy.arange(batch, dtype=numpy.int64) * 53
        a = ctx.encrypt_integer(sk, x, width, signed=True)
        b = ctx.encrypt_integer(sk, y, width, signed=True)
        wrap = lambda v: ((v + half) % mod) - half

        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.add(ev, a, b)), wrap(x + y))
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.sub(ev, a, b)), wrap(x - y))
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.add(ev, a, 100 % half)), wrap(x + 100 % half))
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.negative(ev, a)), wrap(-x))
        abs_res = integer_mod.absolute(ev, a, output_encoding='boolean')
        assert not abs_res.signed and abs_res.encoding is Encoding.BOOLEAN
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, abs_res), numpy.abs(x))
        if width == 8 and batch == 1:
            # These operations are eligible for the prefix and FA-first plans; the device selects the schedule.
            ab = encrypt_signed_uint(ctx.thread, ctx.rng, sk, [127], 8, encoding=Encoding.BOOLEAN)
            bb = encrypt_signed_uint(ctx.thread, ctx.rng, sk, [129], 8, encoding=Encoding.BOOLEAN)
            numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.add(ev, ab, bb)), [0])
            s8 = ctx.encrypt_integer(sk, [[i * 23] for i in range(8)], 8)
            numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.sum_of(ev, s8)), [sum(i * 23 for i in range(8))])
            flags32 = encrypt_signed_bits(ctx.thread, ctx.rng, sk, [[i % 2 == 0] for i in range(32)])
            numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.count_ones(ev, flags32)), [16])
            u1, u2 = ctx.encrypt_integer(sk, [199], 8), ctx.encrypt_integer(sk, [215], 8)
            numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, integer_mod.mul(ev, u1, u2, full=True)), [199 * 215])


def test_gpu_constant_shortcuts_and_backing_fail_before_work(integer_context_and_keys, monkeypatch):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)
    with veyl_tfhe.Context(api='CPU', rng=veyl_tfhe.DeterministicRNG(11)) as cpu:
        cpu_sk = cpu.load_secret_key(sk.dumps())
        host_ct = cpu.encrypt_integer(cpu_sk, [4, 1], 8)
        wrong_profile = cpu.encrypt_integer(
            cpu.make_secret_key(security_profile='balanced-128'), [1, 0], 8, allow_unaudited_params=True)
    plain = integer_mod.PlaintextSignedEvaluator().encrypt_integer([1, 0], 8)

    def forbid(*args, **kwargs):
        raise AssertionError('trivial_constant called on invalid operand')

    monkeypatch.setattr(ev, 'trivial_constant', forbid)
    for target in (ev, ev.batch()):
        for operand, exc, pattern in (
            (host_ct, ValueError, 'gpu.load_integer'),
            (plain, TypeError, 'Expected LweSampleArray backing data'),
            (wrong_profile, ValueError, 'Mismatched LWE parameters'),
        ):
            for fn in (
                lambda e=target, x=operand: integer_mod.argmin(e, [x]),
                lambda e=target, x=operand: integer_mod.lookup(e, [0], x),
                lambda e=target, x=operand: integer_mod.lookup(e, x, [6]),
                lambda e=target, x=operand: integer_mod.shift_left(e, x, 8),
                lambda e=target, x=operand: integer_mod.shift_left(e, x, 1),
                lambda e=target, x=operand: integer_mod.floor_divide(e, x, 1000),
                lambda e=target, x=operand: integer_mod.divide(e, x, 1000),
                lambda e=target, x=operand: integer_mod.gt(e, x, 1),
            ):
                with pytest.raises(exc, match=pattern):
                    fn()


def test_gpu_encrypted_divide_prefix_edges_and_batch(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    ev = ctx.make_integer_evaluator(ck)

    # Width 1 signed and unsigned (exhaustive 4-pair batch).
    for signed, xs, ds, exp_q, exp_r in (
        (False, [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 0, 1], [0, 1, 0, 0]),
        (True, [0, -1, 0, -1], [0, 0, -1, -1], [-1, -1, 0, -1], [0, -1, 0, 0]),
    ):
        x1 = ctx.encrypt_integer(sk, xs, 1, signed=signed)
        d1 = ctx.encrypt_integer(sk, ds, 1, signed=signed)
        q1, r1 = integer_mod.divide(ev, x1, d1, output_encoding='boolean')
        fq1 = integer_mod.floor_divide(ev, x1, d1, output_encoding='boolean')
        assert q1.encoding is r1.encoding is fq1.encoding is Encoding.BOOLEAN
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, q1), exp_q)
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, r1), exp_r)
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, fq1), exp_q)

    # Single-lane (batch=1) exercises GPU prefix carry-out and conditional negate.
    for a_val, b_val, exp_q, exp_r in ((-128, -1, -128, 0), (-7, 0, -1, -7), (7, -3, -3, -2)):
        x = ctx.encrypt_integer(sk, [a_val], 8, signed=True)
        d = ctx.encrypt_integer(sk, [b_val], 8, signed=True)
        q, r = integer_mod.divide(ev, x, d)
        fq = integer_mod.floor_divide(ev, x, d)
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, q), [exp_q])
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, r), [exp_r])
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, fq), [exp_q])

    # Alias and recorded Batch execution.
    x_s = ctx.encrypt_integer(sk, [-128, -7, 0, 7], 8, signed=True)
    d_s = ctx.encrypt_integer(sk, [-1, 0, -3, -3], 8, signed=True)
    batch = ev.batch()
    bq, br = integer_mod.divide(batch, x_s, d_s, output_encoding='boolean')
    bfq = integer_mod.floor_divide(batch, d_s, d_s)
    rq, rr, rfq = batch.run(bq, br, bfq)
    assert rq.encoding is rr.encoding is Encoding.BOOLEAN
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, rq), [-128, -1, 0, -3])
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, rr), [0, -7, 0, -2])
    numpy.testing.assert_array_equal(ctx.decrypt_integer(sk, rfq), [1, -1, 1, 1])


def test_gpu_public_lookup_bit_wiring_and_guard(integer_context_and_keys):
    ctx, sk, ck = integer_context_and_keys
    with ctx.make_integer_evaluator(ck) as ev:
        table = [int(f'{i:04b}'[::-1], 2) for i in range(16)]
        index = ctx.encrypt_integer(sk, [0, 1, 10, 15], 4)
        result = integer_mod.lookup(ev, table, index)
        assert ev.stats['pbs_calls'] == 0
        assert ctx.decrypt_integer(sk, result).tolist() == [0, 8, 5, 15]
        # Public columns encode XOR, AND and a constant. High index bits must still force zero.
        index = ctx.encrypt_integer(sk, [0, 1, 2, 3, 5, 19], 5)
        guarded = integer_mod.lookup(ev, [4, 5, 5, 6], index, output_encoding='boolean')
        assert ctx.decrypt_integer(sk, guarded).tolist() == [4, 5, 5, 6, 0, 0]
