"""CPU tests for veyl_tfhe.integer_batch with the exact plaintext evaluator."""

import gc
import math
import weakref

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import integer
from veyl_tfhe.integer import BitArray, Encoding, NoiseBudgetExceededError, PlaintextSignedEvaluator


X = numpy.array([[0, 1, 200], [255, 77, 128]])
Y = numpy.array([[255, 1, 13], [128, 78, 127]])


def _inputs(ev, signed=False, encoding='signed'):
    offset = 128 if signed else 0
    return [ev.encrypt_integer(v - offset, 8, signed=signed, encoding=encoding) for v in (X, Y)]


def _assert_same(result, expected):
    for name in ('encoding', 'l1_norm', 'bit_width', 'signed', 'shape'):
        assert getattr(result, name) == getattr(expected, name), name
    numpy.testing.assert_array_equal(result.data, expected.data)


# Each entry takes an evaluator or a batch and two arrays of the same type.
_ANY = {
    'add': integer.add,
    'sub': lambda e, a, b: integer.sub(e, a, b, output_encoding='boolean'),
    'mul': integer.mul,
    'mul_full': lambda e, a, b: integer.mul(e, a, b, full=True),
    'square': lambda e, a, b: integer.mul(e, a, a, full=True),
    'mul_public': lambda e, a, b: integer.mul(e, a, 13, full=True),
    'lt': integer.lt,
    'lt_tree': lambda e, a, b: integer.lt(e, a, b, mode='tree'),
    'le_public': lambda e, a, b: integer.le(e, 5, a, output_encoding='boolean'),
    'gt': integer.gt,
    'ge_public': lambda e, a, b: integer.ge(e, a, 5, output_encoding='boolean'),
    'eq': integer.eq,
    'eq_public': lambda e, a, b: integer.eq(e, a, 1),
    'ne': integer.ne,
    'ne_public': lambda e, a, b: integer.ne(e, 1, a, output_encoding='boolean'),
    'constant_bit': lambda e, a, b: integer.bitwise_xor(
        e, integer.lt(e, a, b), integer.constant_bit(e, [True, False, True])),
    'minimum': integer.minimum,
    'maximum': integer.maximum,
    'maximum_public': lambda e, a, b: integer.maximum(e, a, 100),
    'min_of': lambda e, a, b: integer.min_of(e, a, axis=1),
    'max_of': lambda e, a, b: integer.max_of(e, [a, b[0], b], output_encoding='boolean'),
    'argmin': lambda e, a, b: integer.argmin(e, a, axis=1),
    'argmax': lambda e, a, b: integer.argmax(e, [a, b[0], b], output_encoding='boolean'),
    'negative': lambda e, a, b: integer.negative(e, a),
    'absolute': lambda e, a, b: integer.absolute(e, a),
    'select': lambda e, a, b: integer.select(e, integer.lt(e, a, b), a, b),
    'select_broadcast': lambda e, a, b: integer.select(e, integer.lt(e, a, b)[:1], a[0], b),
    'select_public': lambda e, a, b: integer.select(e, integer.eq(e, a, b), 7, b),
    'and3': lambda e, a, b: integer.bitwise_and3(e, a, b, a),
    'or3': lambda e, a, b: integer.bitwise_or3(e, a, b, integer.bitwise_not(e, a)),
    'not': lambda e, a, b: integer.bitwise_not(e, a, output_encoding='boolean'),
    'public_array': lambda e, a, b: integer.add(e, a, numpy.array([1, 2, 3])),
    'constant': lambda e, a, b: integer.add(
        e, a, integer.constant(e, [3, 2, 1], 8, signed=a.signed)),
    'to_encoding': lambda e, a, b: integer.to_encoding(e, a, 'boolean'),
    'to_signed': lambda e, a, b: integer.to_encoding(e, a, 'signed'),
    'cast_wide': lambda e, a, b: integer.cast(e, a, 12, signed=True),
    'cast_narrow': lambda e, a, b: integer.cast(e, a, 3, signed=False),
    'shift_left': lambda e, a, b: integer.shift_left(e, a, 3),
    'shift_right': lambda e, a, b: integer.shift_right(e, a, 9),
    'rotate_left': lambda e, a, b: integer.rotate_left(e, a, 3),
    'rotate_right': lambda e, a, b: integer.rotate_right(e, a, 3),
    'shift_left_encrypted': lambda e, a, b: integer.shift_left(
        e, a, integer.cast(e, b, 3, signed=False)),
    'shift_right_encrypted': lambda e, a, b: integer.shift_right(
        e, a, integer.cast(e, b, 4, signed=False), output_encoding='boolean'),
    'rotate_left_encrypted': lambda e, a, b: integer.rotate_left(
        e, a, integer.cast(e, b, 4, signed=False)),
    'rotate_right_encrypted': lambda e, a, b: integer.rotate_right(
        e, a, integer.cast(e, b, 3, signed=False)),
    'sum_of': lambda e, a, b: integer.sum_of(e, a, axis=1),
    'sum_of_list': lambda e, a, b: integer.sum_of(e, [a, b[0], b]),
    'weighted_sum': lambda e, a, b: integer.weighted_sum(e, [a, b, a[:, :1]], [6, -3, 1], offset=-2),
    'weighted_sum_power': lambda e, a, b: integer.weighted_sum(e, [a], [4]),
    'count_ones': lambda e, a, b: integer.count_ones(e, a),
    'count_flags': lambda e, a, b: integer.count_ones(e, integer.lt(e, a, b), axis=1),
    'any_of': lambda e, a, b: integer.any_of(e, a),
    'all_of': lambda e, a, b: integer.all_of(
        e, [integer.lt(e, a, b), integer.eq(e, a, b)], output_encoding='boolean'),
    'concatenate': lambda e, a, b: integer.concatenate([a, b[:1], b[:0]]),
    'concatenate_flags': lambda e, a, b: veyl_tfhe.concatenate(
        [integer.lt(e, a, b), integer.eq(e, a, b)], axis=-1),
    'index': lambda e, a, b: a[1, 2],
    'index_arrays': lambda e, a, b: a[..., numpy.array([2, 0])],
    'index_mask': lambda e, a, b: b[numpy.array([[True, False, True], [False, True, False]])],
    'bits_of_integer': lambda e, a, b: integer.bitwise_not(e, BitArray(a.data, a.encoding)),
    'bits_index': lambda e, a, b: BitArray(a.data, a.encoding)[..., 7],
    'integer_of_flags': lambda e, a, b: integer.cast(
        e, BitArray(integer.lt(e, a, b).data, Encoding.SIGNED, bit_width=3), 4),
    'quotient': lambda e, a, b: integer.divide(e, a, 10)[0],
    'remainder': lambda e, a, b: integer.divide(e, a, 12, output_encoding='boolean')[1],
    'floor_divide': lambda e, a, b: integer.floor_divide(e, a, 7),
    'divide_encrypted_q': lambda e, a, b: integer.divide(
        e, integer.cast(e, a, 4), integer.cast(e, b, 4))[0],
    'divide_encrypted_r': lambda e, a, b: integer.divide(
        e, integer.cast(e, a, 4), integer.cast(e, b, 4), output_encoding='boolean')[1],
    'floor_divide_encrypted': lambda e, a, b: integer.floor_divide(
        e, integer.cast(e, a, 4), integer.cast(e, b, 4)),
    'lookup': lambda e, a, b: integer.lookup(
        e, [5, -3, 0, 100, 7], integer.cast(e, a, signed=False), output_encoding='boolean'),
    'lookup_encrypted': lambda e, a, b: integer.lookup(
        e, a[0], integer.cast(e, b, 2, signed=False), output_encoding='boolean'),
    'lookup_encrypted_public_idx': lambda e, a, b: integer.lookup(
        e, a, [2, 5], output_encoding='boolean'),
    'pack_flags': lambda e, a, b: integer.sum_of(e, e.pack_bits([integer.lt(e, a, b)]), axis=0),
}
for _gate in integer.ALL_TWO_INPUT_GATES:
    _ANY[_gate] = lambda e, a, b, gate=_gate: integer.bitwise_gate(e, gate, a, b)
    _ANY[_gate + '_public'] = lambda e, a, b, gate=_gate: integer.bitwise_gate(e, gate, a, 100)
_UNSIGNED = {name: getattr(integer, name) for name in (
    'add_uint', 'sub_uint', 'lt_uint', 'le_uint', 'eq_uint', 'mul_uint', 'min_uint', 'max_uint')}
_UNSIGNED['mul_ripple'] = lambda e, a, b: integer.mul_uint(e, a, b, full=True, mode='ripple')


@pytest.mark.parametrize('pending', [False, True])
@pytest.mark.parametrize('signed,encoding', [(False, 'signed'), (True, 'signed'), (False, 'boolean'), (True, 'boolean')])
def test_every_function_equals_direct_execution(signed, encoding, pending):
    ev = PlaintextSignedEvaluator()
    batch = ev.batch()
    a, b = _inputs(ev, signed, encoding)

    def build(e, function):
        x, y = a, b
        if pending:
            x = integer.add(e, a, b, output_encoding=encoding)
            y = integer.bitwise_not(e, b)
        return function(e, x, y)

    functions = _ANY if signed else {**_ANY, **_UNSIGNED}
    recorded = [build(batch, function) for function in functions.values()]
    assert ev.stats['pbs_calls'] == 0
    results = batch.run(*recorded)
    for name, result, pending_result in zip(functions, results, recorded):
        try:
            _assert_same(result, build(ev, functions[name]))
            _assert_same(batch.run(pending_result)[0], result)
        except AssertionError as error:
            raise AssertionError(name) from error


def test_dependent_operations_share_waves():
    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)

    def total(e):
        return integer.add(e, integer.add(e, integer.add(e, a, b), a), b)

    batch = ev.batch()
    unused = integer.mul(batch, a, b)
    result, less = batch.run(total(batch), integer.lt(batch, a, b, mode='ripple'))
    assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (10, 3 * 15 + 8)
    numpy.testing.assert_array_equal(ev.decrypt_integer(result), 2 * (X + Y) % 256)
    numpy.testing.assert_array_equal(ev.decrypt_bits(less), X < Y)
    assert batch.run() == []
    numpy.testing.assert_array_equal(ev.decrypt_integer(batch.run(unused)[0]), X * Y % 256)


def test_batch_min_max_argmin_argmax_ties_and_lists():
    ev = PlaintextSignedEvaluator()
    vals = [-2, 3, 3, -2, 1]
    s3 = ev.encrypt_integer(vals, 3, signed=True)
    r0 = ev.encrypt_integer([4, 1], 4)
    r1 = ev.encrypt_integer([[2], [4]], 4)
    batch = ev.batch()
    mn = integer.min_of(batch, s3)
    mx = integer.max_of(batch, s3, output_encoding='boolean')
    am = integer.argmin(batch, s3)
    ax = integer.argmax(batch, s3, output_encoding='boolean')
    b_am = integer.argmin(batch, [r0, r1, integer.constant(batch, 2, 4)])
    mn, mx, am, ax, b_am = batch.run(mn, mx, am, ax, b_am)
    assert (int(ev.decrypt_integer(mn)), int(ev.decrypt_integer(mx)),
            int(ev.decrypt_integer(am)), int(ev.decrypt_integer(ax))) == (-2, 3, 0, 1)
    numpy.testing.assert_array_equal(ev.decrypt_integer(b_am), [[1, 0], [2, 0]])


def test_batch_fills_rotation_steps_like_direct_execution(monkeypatch):
    monkeypatch.setattr(PlaintextSignedEvaluator, '_rotation_widths', lambda self: (16, 8))
    ev = PlaintextSignedEvaluator()
    a, b = (ev.encrypt_uint(v, 8) for v in (199, 215))
    integer.mul(ev, a, b)
    direct = ev.stats_snapshot()
    ev.reset_stats()
    batch = ev.batch()
    product = integer.mul(batch, a, b)
    assert ev.decrypt_integer(batch.run(product)[0]) == 199 * 215 % 256
    assert ev.stats['pbs_calls'] == direct['pbs_calls'] == 8
    assert ev.stats['pbs_per_lane'] == direct['pbs_per_lane'] == 85

    def steps(stats):
        return sum(0.5 if n <= 8 else math.ceil(n / 16) for n in stats['waves'])
    assert steps(ev.stats) <= steps(direct)
    # Batch() keeps ripple for add even when the evaluator has GPU wave widths.
    ev.reset_stats()
    total = integer.add(batch, a, b)
    assert ev.decrypt_integer(batch.run(total)[0]) == (199 + 215) % 256
    assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (8, 15)
    # Recording keeps the 0.8.0 circuits so the recorded programs asserted below stay within their step bounds.
    monkeypatch.setattr(PlaintextSignedEvaluator, '_rotation_widths', lambda self: (80, 8))
    flags = ev.encrypt_bits([[i % 2 == 0, i % 3 == 0, True] for i in range(32)])
    ev.reset_stats()
    b80 = ev.batch()
    cnt, = b80.run(integer.count_ones(b80, flags))
    assert ev.decrypt_integer(cnt).tolist() == [16, 11, 32]
    assert sum(0.5 if 3 * w <= 8 else math.ceil(3 * w / 80) for w in ev.stats['waves']) <= 7.0
    # Mixed public add + public mul batch at (80, 8), 2 lanes: stays <= 10.0 steps.
    x16 = ev.encrypt_integer([3, 5], 16)
    y16 = ev.encrypt_integer([2, 4], 16)
    ev.reset_stats()
    b_pub = ev.batch()
    r1, r2, r3 = b_pub.run(
        integer.add(b_pub, x16, 26283),
        integer.add(b_pub, y16, 26283),
        integer.mul(b_pub, y16, 26283))
    assert [ev.decrypt_integer(r).tolist() for r in (r1, r2, r3)] == [
        [26286, 26288], [26285, 26287], [52566, 39596]]
    assert sum(0.5 if 2 * w <= 8 else math.ceil(2 * w / 80) for w in ev.stats['waves']) <= 10.0
    # Mixed signed absolute + encrypted add batch at (80, 8), 2 lanes: stays <= 5.5 steps.
    a6 = ev.encrypt_integer([-3, -1], 6, signed=True)
    x6 = ev.encrypt_integer([3, 1], 6)
    y6 = ev.encrypt_integer([2, 3], 6)
    ev.reset_stats()
    b_abs = ev.batch()
    out_abs = b_abs.run(
        integer.absolute(b_abs, a6),
        integer.absolute(b_abs, a6),
        integer.add(b_abs, x6, y6),
        integer.add(b_abs, x6, y6),
        integer.add(b_abs, x6, y6))
    assert [ev.decrypt_integer(r).tolist() for r in out_abs] == [
        [3, 1], [3, 1], [5, 4], [5, 4], [5, 4]]
    assert sum(0.5 if 2 * w <= 8 else math.ceil(2 * w / 80) for w in ev.stats['waves']) <= 5.5
    monkeypatch.setattr(PlaintextSignedEvaluator, '_rotation_widths', lambda self: (16, 8))
    # Several operations use the same bits, so one bit has several deadlines.
    mixed = batch.run(integer.add(batch, product, a), integer.lt(batch, product, b),
                      integer.mul(batch, product, product))
    assert [int(ev.decrypt_integer(mixed[i])) for i in (0, 2)] == [(33 + 199) % 256, 33 * 33 % 256]
    assert ev.decrypt_bits(mixed[1])


def test_one_array_with_two_interpretations():
    ev = PlaintextSignedEvaluator()
    a, _ = _inputs(ev)
    bits = BitArray(a.data, a.encoding)
    batch = ev.batch()
    outputs = [integer.bitwise_not(batch, a), integer.bitwise_not(batch, bits), a, bits]
    for result, expected in zip(
            batch.run(*outputs), [integer.bitwise_not(ev, a), integer.bitwise_not(ev, bits), a, bits]):
        _assert_same(result, expected)


def test_outputs_are_independent_copies():
    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)
    batch = ev.batch()
    total, less = integer.add(batch, a, b), integer.lt(batch, a, b)
    results = batch.run(total, total, less, less, a, integer.cast(batch, a), total[:1])
    for i, x in enumerate(results):
        for y in [a, b, *results[:i]]:
            assert not numpy.shares_memory(x.data, y.data)


def test_public_values_are_copied():
    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)
    batch = ev.batch()
    flags, index = numpy.array([True, False, True]), numpy.array([2, 0])
    outputs = [integer.bitwise_xor(batch, integer.lt(batch, a, b), flags),
               integer.add(batch, a, b)[:, index]]
    flags[:], index[:] = False, 1
    gate, part = batch.run(*outputs)
    numpy.testing.assert_array_equal(ev.decrypt_bits(gate), (X < Y) ^ [True, False, True])
    numpy.testing.assert_array_equal(ev.decrypt_integer(part), ((X + Y) % 256)[:, [2, 0]])


def test_recording_errors_add_no_work():
    ev = PlaintextSignedEvaluator(max_gain=4)
    a, b = _inputs(ev)
    batch = ev.batch()
    good = integer.bitwise_and(batch, a, b)
    with pytest.raises(NoiseBudgetExceededError) as direct:
        integer.add_uint(ev, a, b)
    with pytest.raises(NoiseBudgetExceededError) as recorded:
        integer.add_uint(batch, a, b)
    assert str(recorded.value) == f"add_uint: {direct.value}"
    ev.reset_stats()
    numpy.testing.assert_array_equal(ev.decrypt_integer(batch.run(good)[0]), X & Y)
    assert ev.stats['waves'] == [8]
    ev.max_gain = 9
    with pytest.raises(ValueError, match='max_gain'):
        batch.run(good)


def test_recorded_results_are_refused_elsewhere():
    import copy

    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)
    batch, other = ev.batch(), ev.batch()
    total = integer.add(batch, a, b)
    again = integer.add(batch, a, b)
    assert total == copy.copy(total)
    assert total != again and total != a and a != total
    assert ev.stats['pbs_calls'] == 0
    for call in (lambda: integer.add(other, total, a), lambda: other.run(total),
                 lambda: integer.to_encoding(other, total, 'signed'),
                 lambda: integer.to_encoding(ev, total, 'signed'),
                 lambda: integer.concatenate([total, integer.add(other, a, b)]),
                 # Circuits that need no bootstrap of this operand
                 lambda: integer.weighted_sum(other, [total], [0]), lambda: integer.lookup(other, [0], total),
                 lambda: integer.floor_divide(other, total, 256), lambda: integer.divide(other, total, 256),
                 lambda: integer.rotate_left(other, integer.cast(other, a, 1), total),
                 lambda: integer.lookup(other, total, 10),
                 lambda: integer.divide(other, a, total),
                 lambda: integer.bitwise_gate(other, 'false', a, total),
                 lambda: integer.bitwise_gate(other, 'a', a, total),
                 lambda: other.pbs_wave([(batch.linear_comb([(1, batch.unpack_bits(total)[0])]), 'sign_s')])):
        with pytest.raises(ValueError, match='recorded'):
            call()
    ctx = veyl_tfhe.Context(api='CPU')
    secret_key = ctx.make_key_pair(security_profile=None, lwe_dimension=4, tlwe_polynomial_degree=1024)[0]
    for call in (total.dumps, total.to_lwe, lambda: ctx.decrypt_integer(secret_key, total),
                 lambda: ev.decrypt_integer(total), lambda: integer.cast(ev, total),
                 lambda: integer.add(ev, total, a), lambda: integer.add(ev, total, 1),
                 lambda: integer.lt(ev, total, 1), lambda: integer.bitwise_not(ev, total),
                 lambda: ev.copy_bit(total)):
        with pytest.raises(TypeError, match='only recorded'):
            call()
    with pytest.raises(IndexError):
        total[2]
    with pytest.raises(TypeError, match='BitArray'):
        batch.run([total])
    numpy.testing.assert_array_equal(ev.decrypt_integer(batch.run(total)[0]), (X + Y) % 256)


def test_values_are_freed_and_groups_are_split(monkeypatch):
    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)
    batch = ev.batch()
    product = integer.mul(batch, a, b, full=True)
    live, peak, computed = {}, [0], [0]

    def watch(name):
        real = getattr(PlaintextSignedEvaluator, name)

        def call(self, *args, **kwargs):
            result = real(self, *args, **kwargs)
            for x in result if isinstance(result, list) else [result]:
                computed[0] += 1
                live[computed[0]] = weakref.ref(x.data, lambda _, key=computed[0]: live.pop(key))
            peak[0] = max(peak[0], len(live))
            return result
        monkeypatch.setattr(PlaintextSignedEvaluator, name, call)

    for name in ('linear_comb', 'pbs_wave', 'pack_bits', 'copy_bit', 'negate_bit'):
        watch(name)
    monkeypatch.setattr(PlaintextSignedEvaluator, '_wave_width', lambda self, lanes: 60 // lanes)
    gc.disable()
    try:
        result, = batch.run(product)
        assert len(live) == 1  # the result
        assert max(ev.stats['waves']) == 10 and ev.stats['pbs_per_lane'] == 176
        assert peak[0] <= 100 < 176 < computed[0]
        del result
        references = [weakref.ref(batch), weakref.ref(product.data.inputs[-1])]
        del batch, product
        assert [r() for r in references] == [None, None]
    finally:
        gc.enable()


@pytest.mark.parametrize('error,kind', [(MemoryError, MemoryError), (ValueError, RuntimeError)])
def test_retry_after_a_late_failure(monkeypatch, error, kind):
    ev = PlaintextSignedEvaluator()
    a, b = _inputs(ev)
    batch = ev.batch()
    outputs = [integer.mul(batch, a, b), integer.lt(batch, a, b)]
    real, calls = PlaintextSignedEvaluator.pbs_wave, []

    def fail(self, items):
        calls.append(len(items))
        if len(calls) == 6:
            raise error('no memory')
        return real(self, items)

    with monkeypatch.context() as patch:
        patch.setattr(PlaintextSignedEvaluator, 'pbs_wave', fail)
        with pytest.raises(kind, match=r"failed in mul, lt \(wave 6 of 8\): no memory"):
            batch.run(*outputs)
    product, less = batch.run(*outputs)
    numpy.testing.assert_array_equal(ev.decrypt_integer(product), X * Y % 256)
    numpy.testing.assert_array_equal(ev.decrypt_bits(less), X < Y)


def test_long_chains_need_no_recursion():
    ev = PlaintextSignedEvaluator()
    a, _ = _inputs(ev)
    batch = ev.batch()
    x, flag = a, integer.lt(batch, a, 3)
    for _ in range(3001):
        x, flag = integer.bitwise_not(batch, x), integer.bitwise_not(batch, flag)
    x, flag = batch.run(x, flag)
    numpy.testing.assert_array_equal(ev.decrypt_integer(x), 255 - X)
    numpy.testing.assert_array_equal(ev.decrypt_bits(flag), X >= 3)


def test_public_index_lookup_defers_reads_during_recording(monkeypatch):
    ev = PlaintextSignedEvaluator()
    table = ev.encrypt_integer([2, 4, 6], 4)
    batch, other = ev.batch(), ev.batch()

    orig_getitem = BitArray.__getitem__

    def trap_getitem(self, index):
        if self is table:
            raise AssertionError("eager read of concrete table during batch recording")
        return orig_getitem(self, index)

    with monkeypatch.context() as patch:
        patch.setattr(BitArray, '__getitem__', trap_getitem)
        all_in = integer.lookup(batch, table, [2, 0])
        mixed = integer.lookup(batch, table, [1, 7])
        scalar = integer.lookup(batch, table, 1)

    for rec in (all_in, mixed, scalar):
        with pytest.raises((TypeError, AttributeError), match='only recorded'):
            ev.decrypt_integer(rec)
        with pytest.raises(ValueError, match='recorded'):
            other.run(rec)

    r_all, r_mixed, r_scalar = batch.run(all_in, mixed, scalar)
    assert ev.decrypt_integer(r_all).tolist() == [6, 2]
    assert ev.decrypt_integer(r_mixed).tolist() == [4, 0]
    assert int(ev.decrypt_integer(r_scalar)) == 4


def test_rotation_scheduler_counts_repeated_wires_once():
    # Two equal-deadline tasks compete for the last slot of the first wave.
    a = (('input',), ('a',))
    b = (('input',), ('b',))
    c = (('input',), ('c',))
    d = (('a', 'a', 'b'), ('d',))
    assert integer._fill_rotation_steps([[a, b, c], [d]], 1, 2, 0) == [[a, b], [c, d]]
