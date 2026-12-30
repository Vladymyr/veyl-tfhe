"""CPU unit and exhaustive 8-bit functional tests for veyl_tfhe.integer."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import io
import itertools
import math
import pickle
import random
import time
from types import SimpleNamespace

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import integer
from veyl_tfhe.api_low_level import VeylParameters
from veyl_tfhe.experimental.multibit import cpu_pbs_lut_reference
from veyl_tfhe.integer import (
    ALL_TWO_INPUT_GATES,
    BOOLEAN_MU,
    BitArray,
    Encoding,
    NoiseBudgetExceededError,
    PlaintextSignedEvaluator,
    QUARTER_T32,
    SIGNED_THETA,
    SignedIntegerEvaluator,
    _LinearExpr,
    add_uint,
    bitwise_and3,
    bitwise_gate,
    bitwise_not,
    bitwise_or3,
    combine_bits_to_uint,
    constant_uint,
    decode_bits_t32,
    encode_bits_t32,
    eq_uint,
    le_uint,
    lt_uint,
    max_uint,
    min_uint,
    mul_uint,
    phase_error_signed_torus,
    select,
    signed_input_radius,
    signed_parity_lut,
    signed_sign_lut,
    split_uint_to_bits,
    sub_uint,
    to_encoding,
    )
from veyl_tfhe.numeric_functions import Torus32
from utils import HostThread


_Q = 1 << 32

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


def _bits(*values):
    return numpy.broadcast_arrays(*(split_uint_to_bits(v, 4) for v in values))


@pytest.mark.parametrize('N,out_enc', [(64, Encoding.SIGNED), (2048, Encoding.BOOLEAN), (8192, Encoding.SIGNED)])
def test_signed_lut_geometry_all_safe_bins(N, out_enc):
    amp = BOOLEAN_MU if out_enc is Encoding.BOOLEAN else SIGNED_THETA
    parity, sign = signed_parity_lut(N, out_enc), signed_sign_lut(N, out_enc)
    assert parity.shape == sign.shape == (N,) and parity.dtype == sign.dtype == Torus32

    bins = numpy.arange(2 * N, dtype=numpy.int64)
    interval = _Q // (2 * N)
    safe_radius = ((2 * N) // 12) * interval
    for j in range(4):
        center = (2 * j - 3) * SIGNED_THETA
        distance = (bins * interval - center + _Q // 2) % _Q - _Q // 2
        safe = numpy.abs(distance) < safe_radius
        for lut, expected_bit in ((parity, j % 2), (sign, j // 2)):
            table = numpy.concatenate([lut.astype(numpy.int64), -lut.astype(numpy.int64)])
            numpy.testing.assert_array_equal(table[safe], amp if expected_bit else -amp)


def test_small_ring_cpu_pbs_lut_signed_and_free_signed_to_boolean():
    N = 64
    params = VeylParameters(
        transform_type='NTT', security_profile=None, lwe_dimension=16, tlwe_mask_size=1,
        tlwe_polynomial_degree=N, lwe_noise_stddev=2.0 ** -18, tlwe_noise_stddev=2.0 ** -24,
        bootstrap_decomp_length=4, bootstrap_log2_base=6, keyswitch_decomp_length=16,
    )
    centers = numpy.array([(-3 + 2 * j) * SIGNED_THETA for j in range(4)], dtype=Torus32)
    for out_enc in (Encoding.SIGNED, Encoding.BOOLEAN):
        table = numpy.stack([signed_parity_lut(N, out_enc), signed_sign_lut(N, out_enc)], axis=0)
        batched_in = numpy.concatenate([centers, centers])
        batched_idx = numpy.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=numpy.int32)
        phases, _ = cpu_pbs_lut_reference(
            params, batched_in, table, lut_indices=batched_idx, seed=707 + (1 if out_enc is Encoding.BOOLEAN else 0))
        want = numpy.array([False, True, False, True, False, False, True, True])
        numpy.testing.assert_array_equal(decode_bits_t32(phases), want)
        assert float(numpy.max(numpy.abs(phase_error_signed_torus(phases, want, out_enc)))) < 0.02


def test_split_and_combine_bits_validation():
    rng = numpy.random.default_rng(19)
    for width in (1, 7, 8, 16, 32):
        vals = rng.integers(0, 1 << width, size=(32,), dtype=numpy.int64)
        bits = split_uint_to_bits(vals, width)
        assert bits.shape == (32, width) and bits.dtype == numpy.bool_
        numpy.testing.assert_array_equal(combine_bits_to_uint(bits, width), vals)
    values = [0, 2**63 + 1, 2**64 - 1]
    assert combine_bits_to_uint(split_uint_to_bits(values, 64), 64).tolist() == values

    for dtype in (numpy.uint64, numpy.dtype(numpy.uint64).newbyteorder()):
        vals = numpy.array(values, dtype=dtype)
        numpy.testing.assert_array_equal(combine_bits_to_uint(split_uint_to_bits(vals, 64)), vals)
    for vals in (numpy.array(255), numpy.array([0, 255]), numpy.array([]),
                 numpy.empty((2, 0), dtype=numpy.int16)):
        bits = split_uint_to_bits(vals, 8)
        assert bits.shape == vals.shape + (8,)
        restored = combine_bits_to_uint(bits)
        assert restored.shape == vals.shape
        numpy.testing.assert_array_equal(restored, vals)
    assert combine_bits_to_uint(split_uint_to_bits([True, 1], 8)).tolist() == [1, 1]

    with pytest.raises(ValueError):
        split_uint_to_bits(numpy.array([1]), 0)
    with pytest.raises(ValueError):
        combine_bits_to_uint(numpy.zeros((4, 8), dtype=numpy.bool_), bit_width=7)
    with pytest.raises(ValueError, match='integers'):
        split_uint_to_bits([0.5, 2**63], 64)


@pytest.mark.parametrize('values,width', [
    ([0, -1], 8), ([0, 256], 8),
    (numpy.array([0, -1]), 8), (numpy.array([0, 256]), 8),
    (numpy.array([0, -1], dtype=object), 8), (numpy.array([0, 256], dtype=object), 8),
    (numpy.array([0, 256], dtype=numpy.uint16), 8),
    (numpy.uint64(2**63), 63), (numpy.int64(-1), 64),
    (2**64, 64), (numpy.array([2**64], dtype=object), 64),
    ([True], 8), ([1.0], 8), ([0.5], 8),
    (numpy.timedelta64(1, 'ns'), 8), (numpy.array([1], dtype='m8[ns]'), 8),
    (numpy.array([numpy.timedelta64(1, 'D')], dtype=object), 8),
])
def test_encrypt_uint_rejects_invalid_values(values, width):
    with pytest.raises(ValueError):
        PlaintextSignedEvaluator().encrypt_uint(values, width)


def test_all_16_two_input_and_3input_gates_all_encodings():
    ev = PlaintextSignedEvaluator(2048)
    a_raw = numpy.array([False, False, True, True])
    b_raw = numpy.array([False, True, False, True])
    assert len(ALL_TWO_INPUT_GATES) == 16
    for enc_a in (Encoding.SIGNED, Encoding.BOOLEAN):
        for enc_b in (Encoding.SIGNED, Encoding.BOOLEAN):
            a, b = ev.encrypt_bits(a_raw, encoding=enc_a), ev.encrypt_bits(b_raw, encoding=enc_b)
            for out_enc in (Encoding.SIGNED, Encoding.BOOLEAN):
                for gate in ALL_TWO_INPUT_GATES:
                    ev.reset_stats()
                    res = bitwise_gate(ev, gate, a, b, output_encoding=out_enc)
                    assert res.encoding is out_enc
                    numpy.testing.assert_array_equal(ev.decrypt_bits(res), _GATE_REFS[gate](a_raw, b_raw))
                    if gate in ('false', 'true'):
                        assert ev.stats['pbs_per_lane'] == 0
                    elif gate in ('a', 'not_a'):
                        assert ev.stats['pbs_per_lane'] == (0 if enc_a is out_enc else 1)
                    elif gate in ('b', 'not_b'):
                        assert ev.stats['pbs_per_lane'] == (0 if enc_b is out_enc else 1)
                    else:
                        assert ev.stats['pbs_calls'] == 1 and ev.stats['pbs_per_lane'] == 1

    triples = numpy.array([[(i >> 2) & 1, (i >> 1) & 1, i & 1] for i in range(8)], dtype=numpy.bool_)
    a3, b3, c3 = (ev.encrypt_bits(triples[:, k], encoding=Encoding.SIGNED) for k in range(3))
    ev.reset_stats()
    na = bitwise_not(ev, a3)
    assert ev.stats['pbs_per_lane'] == 0 and na.encoding is Encoding.SIGNED
    numpy.testing.assert_array_equal(ev.decrypt_bits(na), ~triples[:, 0])

    for fn, out_enc, ref in ((bitwise_and3, Encoding.BOOLEAN, triples[:, 0] & triples[:, 1] & triples[:, 2]),
                             (bitwise_or3, Encoding.SIGNED, triples[:, 0] | triples[:, 1] | triples[:, 2])):
        ev.reset_stats()
        out = fn(ev, a3, b3, c3, output_encoding=out_enc)
        assert ev.stats['pbs_calls'] == 1 and ev.stats['pbs_per_lane'] == 1 and out.encoding is out_enc
        numpy.testing.assert_array_equal(ev.decrypt_bits(out), ref)


def test_exhaustive_8bit_arithmetic_and_comparisons():
    ev = PlaintextSignedEvaluator(2048)
    vals = numpy.arange(256, dtype=numpy.int64)
    x, y = numpy.meshgrid(vals, vals, indexing='ij')
    a_s, b_s = ev.encrypt_uint(x, 8, encoding=Encoding.SIGNED), ev.encrypt_uint(y, 8, encoding=Encoding.SIGNED)
    a_b, b_b = ev.encrypt_uint(x, 8, encoding=Encoding.BOOLEAN), ev.encrypt_uint(y, 8, encoding=Encoding.BOOLEAN)

    for out_enc in (Encoding.SIGNED, Encoding.BOOLEAN):
        for op, want in ((add_uint, (x + y) & 0xFF), (sub_uint, (x - y) & 0xFF)):
            ev.reset_stats()
            res = op(ev, a_s, b_s, output_encoding=out_enc)
            assert res.encoding is out_enc and ev.stats['pbs_per_lane'] == 15
            numpy.testing.assert_array_equal(ev.decrypt_uint(res), want)
        for mode, want_pbs in (('ripple', 8), ('tree', 12)):
            for op, want in ((lt_uint, x < y), (le_uint, x <= y)):
                ev.reset_stats()
                res = op(ev, a_s, b_s, mode=mode, output_encoding=out_enc)
                assert res.encoding is out_enc and ev.stats['pbs_per_lane'] == want_pbs
                numpy.testing.assert_array_equal(ev.decrypt_bits(res), want)
        ev.reset_stats()
        res_eq = eq_uint(ev, a_s, b_s, output_encoding=out_enc)
        assert res_eq.encoding is out_enc and ev.stats['pbs_per_lane'] == 12
        numpy.testing.assert_array_equal(ev.decrypt_bits(res_eq), x == y)

    # Direct Boolean and mixed-encoding inputs (zero input conversion).
    for op, lhs, rhs, kw, want_pbs, dec, want in (
        (add_uint, a_b, b_b, {'output_encoding': Encoding.BOOLEAN}, 15, ev.decrypt_uint, (x + y) & 0xFF),
        (sub_uint, a_b, b_b, {'output_encoding': Encoding.BOOLEAN}, 15, ev.decrypt_uint, (x - y) & 0xFF),
        (lt_uint, a_b, b_b, {'mode': 'ripple', 'output_encoding': Encoding.BOOLEAN}, 8, ev.decrypt_bits, x < y),
        (add_uint, a_s, b_b, {}, 15, ev.decrypt_uint, (x + y) & 0xFF),
        (lt_uint, a_s, b_b, {'mode': 'tree'}, 26, ev.decrypt_bits, x < y),
        (eq_uint, a_s, b_b, {'output_encoding': Encoding.BOOLEAN}, 12, ev.decrypt_bits, x == y),
    ):
        ev.reset_stats()
        res = op(ev, lhs, rhs, **kw)
        assert ev.stats['pbs_per_lane'] == want_pbs
        numpy.testing.assert_array_equal(dec(res), want)


@pytest.mark.parametrize('mode,full,want_pbs,want_waves', [
    ('dadda', False, 85, 8),
    ('dadda', True, 176, 15),
    ('ripple', False, 92, 8),
    ('ripple', True, 206, 16),
])
def test_exhaustive_8bit_mul_dadda_and_ripple(mode, full, want_pbs, want_waves):
    ev = PlaintextSignedEvaluator(2048)
    vals = numpy.arange(256, dtype=numpy.int64)
    x, y = numpy.meshgrid(vals, vals, indexing='ij')
    a, b = ev.encrypt_uint(x, 8, encoding=Encoding.SIGNED), ev.encrypt_uint(y, 8, encoding=Encoding.SIGNED)

    ev.reset_stats()
    res = mul_uint(ev, a, b, full=full, mode=mode, output_encoding=Encoding.BOOLEAN)
    snap = ev.stats_snapshot()
    assert res.encoding is Encoding.BOOLEAN and res.bit_width == (16 if full else 8)
    assert snap['pbs_per_lane'] == want_pbs and snap['pbs_calls'] == want_waves
    numpy.testing.assert_array_equal(ev.decrypt_uint(res), (x * y) if full else ((x * y) & 0xFF))


def test_mul_mixed_and_boolean_zero_conversion():
    ev = PlaintextSignedEvaluator(2048)
    rng = numpy.random.default_rng(123)
    x, y = rng.integers(0, 256, size=(2, 64), dtype=numpy.int64)
    for enc_a, enc_b in ((Encoding.BOOLEAN, Encoding.BOOLEAN), (Encoding.SIGNED, Encoding.BOOLEAN)):
        a, b = ev.encrypt_uint(x, 8, encoding=enc_a), ev.encrypt_uint(y, 8, encoding=enc_b)
        ev.reset_stats()
        res = mul_uint(ev, a, b, full=True, mode='dadda', output_encoding=Encoding.BOOLEAN)
        assert ev.stats['pbs_per_lane'] == 176 and res.encoding is Encoding.BOOLEAN
        numpy.testing.assert_array_equal(ev.decrypt_uint(res), x * y)


@pytest.mark.parametrize('width', [1, 7, 16])
def test_arbitrary_bit_widths(width):
    ev = PlaintextSignedEvaluator(2048)
    rng = numpy.random.default_rng(200 + width)
    mod = 1 << width
    x, y = rng.integers(0, mod, size=(2, 32), dtype=numpy.int64)
    x[:3], y[:3] = [0, mod - 1, mod - 1], [0, 1, mod - 1]
    a, b = ev.encrypt_uint(x, width), ev.encrypt_uint(y, width)

    numpy.testing.assert_array_equal(ev.decrypt_uint(add_uint(ev, a, b)), (x + y) % mod)
    numpy.testing.assert_array_equal(ev.decrypt_uint(sub_uint(ev, a, b)), (x - y) % mod)
    numpy.testing.assert_array_equal(ev.decrypt_bits(lt_uint(ev, a, b, mode='ripple')), x < y)
    numpy.testing.assert_array_equal(ev.decrypt_bits(lt_uint(ev, a, b, mode='tree')), x < y)
    numpy.testing.assert_array_equal(ev.decrypt_bits(le_uint(ev, a, b, mode='tree')), x <= y)
    numpy.testing.assert_array_equal(ev.decrypt_bits(eq_uint(ev, a, b)), x == y)
    numpy.testing.assert_array_equal(ev.decrypt_uint(mul_uint(ev, a, b, full=False, mode='dadda')), (x * y) % mod)
    numpy.testing.assert_array_equal(ev.decrypt_uint(mul_uint(ev, a, b, full=True, mode='dadda')), x * y)


def test_compare_auto_dispatch_and_16bit_wave_counts():
    ev = PlaintextSignedEvaluator(2048)
    for bits, encoding, lanes, waves in (
            (8, 'signed', 4, [7, 3, 1, 1]), (8, 'signed', 5, [1] * 8),
            (16, 'signed', 4, [15, 7, 3, 1, 1]), (16, 'signed', 5, [1] * 16),
            (8, 'boolean', 1, [15, 7, 3, 1]), (8, 'boolean', 2, [1] * 8)):
        a = ev.encrypt_uint(numpy.arange(lanes), bits, encoding=encoding)
        ev.reset_stats()
        lt_uint(ev, a, a, mode='auto')
        assert ev.stats['waves'] == waves

    a16, b16 = ev.encrypt_uint(numpy.array([0x1234]), 16), ev.encrypt_uint(numpy.array([0x5678]), 16)
    ev.reset_stats()
    prod = mul_uint(ev, a16, b16, full=True, mode='dadda')
    snap = ev.stats_snapshot()
    assert snap['pbs_per_lane'] == 736 and snap['pbs_calls'] == 31
    assert int(ev.decrypt_uint(prod)[0]) == 0x1234 * 0x5678
    ev.reset_stats()
    add_uint(ev, a16, b16)
    assert snap['pbs_per_lane'] == 736 and len(snap['waves']) == 31


def test_reset_during_a_wave_keeps_the_wave_whole():
    ev = PlaintextSignedEvaluator()

    class ResettingLuts(dict):
        def __getitem__(self, name):
            ev.reset_stats()
            return super().__getitem__(name)

    ev._luts = ResettingLuts(ev._luts)
    bit = ev.encrypt_bits([True])
    ev.pbs_wave([(ev.linear_comb([(3, bit)]), 'sign_s'), (ev.linear_comb([(1, bit)]), 'sign_s')])
    snap = ev.stats_snapshot()
    assert snap['waves'] == [2] and snap['pbs_calls'] == 1 and snap['max_gain_seen'] == 9


def test_statistics_with_several_threads(monkeypatch):
    monkeypatch.setattr(integer, '_MAX_RECENT_WAVES', 16)
    ev = PlaintextSignedEvaluator()
    items = [(ev.linear_comb([(1, ev.encrypt_bits([True]))]), 'sign_s')] * 2
    ev.stats['pbs_calls'] = _YieldingInt(0)
    snapshots = []

    def work():
        for _ in range(50):
            ev.pbs_wave(items)
            snapshots.append(ev.stats_snapshot())

    with ThreadPoolExecutor(4) as pool:
        for future in [pool.submit(work) for _ in range(4)]:
            future.result()
    assert ev.stats['pbs_calls'] == 200 and ev.stats['waves_dropped'] == 184
    for snap in snapshots:
        assert snap['pbs_per_lane'] == 2 * snap['pbs_calls']
        assert len(snap['waves']) + snap['waves_dropped'] == snap['pbs_calls'] and len(snap['waves']) <= 16


class _YieldingInt(int):
    """Lets other threads run between the read and the write of ``+=``."""

    def __add__(self, other):
        time.sleep(1e-5)
        return _YieldingInt(int(self) + other)


def test_noise_budget_and_api_guards():
    ev = PlaintextSignedEvaluator(2048)
    a, b, c, d = (ev.encrypt_bits(numpy.array(bits), encoding=Encoding.SIGNED)
                  for bits in ([True, False], [False, True], [True, True], [False, False]))

    ok_expr = ev.linear_comb([(1, a), (1, b), (1, c)])
    assert ok_expr.noise_gain == 9
    ev.pbs_wave([(ok_expr, 'sign_s')])

    for bad_terms, lut in (([(1, a), (1, b), (1, c), (1, d)], 'sign_s'), ([(2, a), (2, b)], 'parity_s')):
        with pytest.raises(NoiseBudgetExceededError, match='gain=16'):
            ev.pbs_wave([(ev.linear_comb(bad_terms), lut)])

    a_b, b_b = (ev.encrypt_bits(numpy.array(bits), encoding=Encoding.BOOLEAN)
                for bits in ([True, False], [False, True]))
    mixed_sum = ev.linear_comb([(-2, a_b), (-2, b_b), (-3, c)], decision_radius=0.25)
    assert mixed_sum.noise_gain == 49
    ev.pbs_wave([(mixed_sum, 'sign_s')])
    with pytest.raises(NoiseBudgetExceededError, match='parity_s'):
        ev.pbs_wave([(mixed_sum, 'parity_s')])
    too_big = ev.linear_comb([(5, a_b), (5, b_b)], constant_t32=QUARTER_T32, decision_radius=0.25)
    assert too_big.noise_gain == 100
    with pytest.raises(NoiseBudgetExceededError, match='gain=100'):
        ev.pbs_wave([(too_big, 'sign_s')])

    for radius in (float('nan'), float('inf'), 0.0, -0.1, 0.3):
        with pytest.raises(NoiseBudgetExceededError, match='not in'):
            ev.pbs_wave([(ev.linear_comb([(1, a)], decision_radius=radius), 'sign_s')])
    with pytest.raises(NoiseBudgetExceededError, match='gain=9'):
        ev.pbs_wave([(ev.linear_comb([(3, a)], decision_radius=ev.signed_radius / 2), 'sign_s')])

    # GPU evaluator guard, public exports, and parameter checks.
    gpu_stub = SignedIntegerEvaluator.__new__(SignedIntegerEvaluator)
    gpu_stub.signed_radius, gpu_stub.max_gain = signed_input_radius(2048), 9
    gpu_stub.thr = None
    gpu_stub.reset_stats()
    with pytest.raises(NoiseBudgetExceededError, match='gain=16'):
        gpu_stub.pbs_wave([(_LinearExpr(object(), l1_norm=4, decision_radius=gpu_stub.signed_radius), 'sign_s')])

    assert veyl_tfhe.integer.SignedIntegerEvaluator is SignedIntegerEvaluator and veyl_tfhe.integer.to_encoding is to_encoding
    with pytest.raises(ValueError, match='64-bit'):
        mul_uint(ev, ev.encrypt_uint(numpy.array([1]), 33), ev.encrypt_uint(numpy.array([1]), 33), full=True)
    with pytest.raises(TypeError):
        BitArray.from_boolean_ciphertext(object())
    with pytest.raises(ValueError, match="integer-128"):
        SignedIntegerEvaluator(None, SimpleNamespace(params=VeylParameters()))
    mutated = VeylParameters(security_profile='integer-128')
    mutated.ks_decomp_length = 2
    assert mutated != VeylParameters(security_profile='integer-128')
    with pytest.raises(ValueError, match="integer-128"):
        SignedIntegerEvaluator(None, SimpleNamespace(params=mutated))


@pytest.mark.parametrize('width', [None, 8])
def test_threshold_conversion_waves(width):
    ev = PlaintextSignedEvaluator()
    rng = numpy.random.default_rng(705)
    values = [rng.integers(0, 2, size=(2, 4, width or 1)).astype(bool) for _ in range(3)]
    for i, bits in enumerate(values):
        bits[0, :, 0] = [(j >> i) & 1 for j in range(4)]
        bits[1, :, 0] = [(j >> i) & 1 for j in range(4, 8)]
    for mask in range(8):
        args = []
        for i, bits in enumerate(values):
            enc = Encoding.BOOLEAN if mask & (1 << i) else Encoding.SIGNED
            args.append(ev.encrypt_bits(bits[..., 0], encoding=enc) if width is None
                        else ev.encrypt_uint(combine_bits_to_uint(bits), width, encoding=enc))
        size = width or 1
        expected_waves = ([mask.bit_count() * size] if mask else []) + [size]
        for gate, reference in ((bitwise_and3, numpy.bitwise_and), (bitwise_or3, numpy.bitwise_or)):
            ev.reset_stats()
            out = gate(ev, *args, output_encoding=Encoding.BOOLEAN)
            assert out.bit_width == width and out.encoding is Encoding.BOOLEAN
            assert ev.stats['waves'] == expected_waves and ev.stats['max_gain_seen'] == 9
            expected = reference.reduce(values)
            numpy.testing.assert_array_equal(ev.decrypt_bits(out), expected if width else expected[..., 0])


@pytest.mark.parametrize('width', [1, 8])
def test_mixed_ripple_depth_and_budget(width):
    ev = PlaintextSignedEvaluator()
    mask = (1 << width) - 1
    rng = numpy.random.default_rng(406)
    x, y = rng.integers(0, mask + 1, (2, 24), dtype=numpy.int64)
    x[:5], y[:5] = [0, mask, mask, 0, mask >> 1], [0, mask, 1, mask, 1]
    for a_enc, b_enc in ((Encoding.BOOLEAN, Encoding.SIGNED), (Encoding.SIGNED, Encoding.BOOLEAN)):
        a, b = ev.encrypt_uint(x, width, encoding=a_enc), ev.encrypt_uint(y, width, encoding=b_enc)
        for op, expected in ((add_uint, (x + y) & mask), (sub_uint, (x - y) & mask),
                             (lt_uint, x < y), (le_uint, x <= y)):
            compare = op in (lt_uint, le_uint)
            for ingress_l1 in (1, 2):
                (a if a_enc is Encoding.BOOLEAN else b).l1_norm = ingress_l1
                ev.reset_stats()
                out = op(ev, a, b, output_encoding=Encoding.BOOLEAN, **({'mode': 'ripple'} if compare else {}))
                assert out.encoding is Encoding.BOOLEAN and out.l1_norm == 1
                assert ev.stats['pbs_calls'] == width + (ingress_l1 > 1)
                work = width if compare else 2 * width - 1
                assert ev.stats['pbs_per_lane'] == work + (width if ingress_l1 > 1 else 0)
                expected_gain = (4 if width == 1 else 9) if (compare or ingress_l1 > 1) else (25 if width == 1 else 49)
                assert ev.stats['max_gain_seen'] == expected_gain
                numpy.testing.assert_array_equal((ev.decrypt_bits if compare else ev.decrypt_uint)(out), expected)


@pytest.mark.parametrize('width', [8, 32])
def test_dadda_low_and_full_product_depth(width):
    ev = PlaintextSignedEvaluator()
    rng = numpy.random.default_rng(1701)
    mask = (1 << width) - 1
    x, y = rng.integers(0, mask + 1, (2, 12), dtype=numpy.uint64)
    x[:4], y[:4] = [0, mask, mask, mask // 3], [mask, mask, 1, mask]
    a, b = ev.encrypt_uint(x, width, encoding=Encoding.BOOLEAN), ev.encrypt_uint(y, width, encoding=Encoding.SIGNED)
    for full in (False, True):
        ev.reset_stats()
        out = mul_uint(ev, a, b, full=full, output_encoding=Encoding.BOOLEAN)
        assert out.encoding is Encoding.BOOLEAN and ev.stats['max_gain_seen'] <= 9
        assert ev.stats['pbs_calls'] == (2 * width - 1 if full else width)
        numpy.testing.assert_array_equal(ev.decrypt_uint(out), x * y if full else (x * y) & mask)


@pytest.mark.parametrize('full,earliest,moved', [
    (False, [36, 21, 13, 7, 3, 2, 2, 1], [32, 15, 16, 7, 8, 4, 2, 1]),
    (True, [64, 38, 24, 16, 14] + [2] * 10, [58, 32] + [8] * 8 + [6, 6, 4, 3, 3]),
])
def test_dadda_fills_rotation_steps(monkeypatch, full, earliest, moved):
    ev = PlaintextSignedEvaluator()
    rng = numpy.random.default_rng(1702)
    x, y = rng.integers(0, 256, (2, 50), dtype=numpy.int64)
    x[:3], y[:3] = [0, 255, 255], [255, 255, 1]
    mask = 0xFFFF if full else 0xFF
    a, b = ev.encrypt_uint(x, 8), ev.encrypt_uint(y, 8)
    waves = {}
    # As if each lane of the batch were a call with one lane on a GPU with 16 SMs.
    for widths in ((1, 0), (16 * x.size, 8 * x.size)):
        monkeypatch.setattr(ev, '_rotation_widths', lambda widths=widths: widths)
        for name, rhs, want in (('product', b, x * y), ('square', a, x * x), ('public', 0x5b, x * 0x5b)):
            ev.reset_stats()
            out = mul_uint(ev, a, rhs, full=full, output_encoding=Encoding.BOOLEAN)
            assert out.encoding is Encoding.BOOLEAN and ev.stats['max_gain_seen'] <= 9
            numpy.testing.assert_array_equal(ev.decrypt_uint(out), want & mask)
            waves.setdefault(name, []).append(ev.stats['waves'])
    assert waves['product'] == [earliest, moved]
    def steps(ws):
        return sum(0.5 if n <= 8 else math.ceil(n / 16) for n in ws)
    limits = ({'product': 12.5, 'square': 7.0, 'public': 8.0} if full
              else {'product': 6.5, 'square': 3.5, 'public': 4.0})
    for name, (old, new) in waves.items():
        assert len(old) == len(new) and sum(old) == sum(new)
        assert steps(new) <= steps(old)
        assert steps(new) <= limits[name]


def test_dadda_decoupled_right_pack_and_wave_fa_schedules(monkeypatch):
    def device_steps(ws, lanes, sms, small):
        return sum(0.5 if lanes * w <= small else math.ceil(lanes * w / sms) for w in ws)

    ev = PlaintextSignedEvaluator()

    # Decoupled sum/carry placement saves steps on small multi-lane products and counts.
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    x2, y2 = numpy.array([199, 73]), numpy.array([215, 42])
    a2, b2 = ev.encrypt_uint(x2, 8), ev.encrypt_uint(y2, 8)
    ev.reset_stats()
    prod_low = mul_uint(ev, a2, b2, full=False, output_encoding=Encoding.BOOLEAN)
    assert prod_low.encoding is Encoding.BOOLEAN and ev.stats['max_gain_seen'] <= 9
    numpy.testing.assert_array_equal(ev.decrypt_uint(prod_low), (x2 * y2) & 0xFF)
    assert ev.stats['pbs_per_lane'] == 85 and ev.stats['pbs_calls'] == 8
    assert device_steps(ev.stats['waves'], 2, 16, 8) == 11.0

    ev.reset_stats()
    prod_full = mul_uint(ev, a2, b2, full=True, output_encoding=Encoding.SIGNED)
    assert prod_full.encoding is Encoding.SIGNED and ev.stats['max_gain_seen'] <= 9
    numpy.testing.assert_array_equal(ev.decrypt_uint(prod_full), x2 * y2)
    assert ev.stats['pbs_per_lane'] == 176 and ev.stats['pbs_calls'] == 15
    assert device_steps(ev.stats['waves'], 2, 16, 8) == 22.5

    # Coupled right-packing cuts steps on direct sums with zero extra PBS or waves.
    for width, want_steps, want_pbs in ((8, 5.0, 48), (16, 9.0, 96)):
        vals = numpy.array([[17], [29], [43], [55]])
        arr = ev.encrypt_integer(vals, width)
        ev.reset_stats()
        total = integer.sum_of(ev, arr, output_encoding=Encoding.BOOLEAN)
        assert total.encoding is Encoding.BOOLEAN and ev.stats['max_gain_seen'] <= 9
        assert ev.decrypt_integer(total).tolist() == [int(vals.sum())]
        assert ev.stats['pbs_per_lane'] == want_pbs
        assert device_steps(ev.stats['waves'], 1, 16, 8) == want_steps

    # Wave-by-wave FA-first reduces 64-flag count depth to 10 waves at 126 PBS on (80, 8).
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (80, 8))
    flags64 = ev.encrypt_bits([[i % 3 == 0] for i in range(64)])
    ev.reset_stats()
    cnt64 = integer.count_ones(ev, flags64, output_encoding=Encoding.BOOLEAN)
    assert cnt64.encoding is Encoding.BOOLEAN and int(ev.decrypt_integer(cnt64)[0]) == sum(i % 3 == 0 for i in range(64))
    assert ev.stats['pbs_per_lane'] == 126 and ev.stats['pbs_calls'] == 10
    assert device_steps(ev.stats['waves'], 1, 80, 8) == 7.0

    # Verify invert_top, skip > 0, and mixed encodings under decoupled/packed GPU schedules.
    for widths, lanes in (((16, 8), 5), ((32, 8), 6), ((80, 8), 6)):
        monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
        sx = numpy.array([-128 + i * 41 for i in range(lanes)], dtype=numpy.int64)
        sy = numpy.array([127 - i * 37 for i in range(lanes)], dtype=numpy.int64)
        ux = numpy.array([15 + i * 39 for i in range(lanes)], dtype=numpy.int64)
        for in_enc, out_enc in ((Encoding.SIGNED, Encoding.BOOLEAN), (Encoding.BOOLEAN, Encoding.SIGNED)):
            sa = ev.encrypt_integer(sx, 8, signed=True, encoding=in_enc)
            sb = ev.encrypt_integer(sy, 8, signed=True, encoding=in_enc)
            ua = ev.encrypt_integer(ux, 8, encoding=in_enc)
            sprod = integer.mul(ev, sa, sb, full=True, output_encoding=out_enc)
            assert sprod.signed and sprod.encoding is out_enc
            numpy.testing.assert_array_equal(ev.decrypt_integer(sprod), sx * sy)
            wsum = integer.weighted_sum(ev, [sa, sb, ua], [3, -5, 2], offset=-11, output_encoding=out_enc)
            assert wsum.encoding is out_enc
            numpy.testing.assert_array_equal(ev.decrypt_integer(wsum), 3 * sx - 5 * sy + 2 * ux - 11)
            for div in (3, 10, 13):
                q, r = integer.divide(ev, sa, div, output_encoding=out_enc)
                assert q.encoding is out_enc and r.encoding is out_enc
                assert ev.decrypt_integer(q).tolist() == [int(v) // div for v in sx]
                assert ev.decrypt_integer(r).tolist() == [int(v) % div for v in sx]
                fq = integer.floor_divide(ev, ua, div, output_encoding=out_enc)
                assert fq.encoding is out_enc
                assert ev.decrypt_integer(fq).tolist() == [int(v) // div for v in ux]

    # Verify dependency order, strict score bound, recorded path, and reference path on _dadda_waves.
    for heights, first in (
        (tuple(min(c + 1, 15 - c) for c in range(16)), tuple(range(64))),
        ((4,) * 8 + (0, 0), ()),
        ((64,) + (0,) * 6, ()),
    ):
        base_waves, base_res = integer._dadda_plan(heights)
        for lanes, sms, small in ((1, 16, 8), (2, 16, 8), (5, 16, 8), (6, 80, 8), (1, 1, 0)):
            waves, res, carries = integer._dadda_waves(heights, first, lanes, sms, small, False)
            base_sched = integer._fill_rotation_steps(integer._wrap_first(base_waves, first), lanes, sms, small)
            assert integer._plan_score(waves, lanes, sms, small) <= integer._plan_score(base_sched, lanes, sms, small)
            ready = set(range(sum(heights))) - set(first)
            for wave in waves:
                produced = []
                for inputs, outputs in wave:
                    assert set(inputs) <= ready
                    produced.extend(outputs)
                assert len(produced) == len(set(produced))
                ready.update(produced)
            assert all(w is None or w in ready for w in res)
            assert carries <= ready
            rec_waves, rec_res, _ = integer._dadda_waves(heights, first, lanes, sms, small, True)
            assert rec_waves == base_sched and rec_res == base_res


@pytest.mark.parametrize('width', [1, 8])
def test_gate_uint_min_wave_depth(monkeypatch, width):
    from veyl_tfhe import operators_integer

    waves = []

    def mock_gate(func):
        def gate(thread, key, dest, *inputs, memory_pool=None):
            waves.append(dest.shape[-1])
            dest[...] = func(*inputs)
        return gate

    monkeypatch.setattr(operators_integer, 'empty_ciphertext', lambda thr, params, shape, memory_pool: numpy.empty(shape, bool))
    monkeypatch.setattr(operators_integer, 'gate_mux', mock_gate(numpy.where))
    monkeypatch.setattr(operators_integer, 'gate_xnor', mock_gate(numpy.equal))
    monkeypatch.setattr(operators_integer, 'gate_and', mock_gate(numpy.bitwise_and))
    mask = (1 << width) - 1
    rng = numpy.random.default_rng(510)
    x, y = rng.integers(0, mask + 1, (2, 2, 12), dtype=numpy.uint64)
    x[0, :4], y[0, :4] = [mask, 0, mask, 1], [mask, mask, 0, 0]
    a, b = (split_uint_to_bits(vals, width)[..., ::-1] for vals in (x, y))
    dest = numpy.empty_like(a)
    operators_integer.uint_min(None, SimpleNamespace(params=None), dest, a, b)
    assert waves == ([1] if width == 1 else [width - 1] + [1] * (width - 1) + [width])
    numpy.testing.assert_array_equal(combine_bits_to_uint(dest[..., ::-1]), numpy.minimum(x, y))


def test_forced_subwaves_mixed_luts_cpu_production_path(monkeypatch):
    import math
    import veyl_tfhe.integer as integer_mod
    import veyl_tfhe.lwe as lwe_mod
    from veyl_tfhe.lwe import LweSampleArray
    from veyl_tfhe.nvidia import planner

    params = VeylParameters(security_profile='integer-128')
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    bk = SimpleNamespace(
        in_out_params=params.in_out_params, bk_params=params.tgsw_params,
        accum_params=params.tgsw_params.tlwe_params, tgsw=None,
    )
    ks = SimpleNamespace(input_size=degree, output_size=params.in_out_params.size)
    thr = SimpleNamespace(array=numpy.empty, nvidia_backend=False, device_id=0)

    ev = object.__new__(SignedIntegerEvaluator)
    ev.thr, ev.params, ev.polynomial_degree, ev.memory_pool = thr, params, degree, None
    ev.cloud_key = SimpleNamespace(params=params, bootstrap_key=bk, keyswitch_key=ks)
    ev.signed_radius, ev.max_gain = signed_input_radius(degree), 9
    ev._cupy = SimpleNamespace(asarray=numpy.asarray, int32=numpy.int32, stack=numpy.stack)
    luts = integer_mod._standard_signed_luts(degree)
    ev._lut_names = tuple(luts.keys())
    ev._lut_index = {name: idx for idx, name in enumerate(ev._lut_names)}
    ev._upload_luts(numpy.ascontiguousarray(numpy.stack([luts[n] for n in ev._lut_names], axis=0), dtype=Torus32))
    ev.reset_stats()

    calls = []
    interval = _Q // (2 * degree)
    half = interval // 2

    def mock_bootstrap_lut(thread, out, bkey, kkey, tv, src, *, lut_indices=None, memory_pool=None):
        assert thread is thr and bkey is bk and kkey is ks
        calls.append((out.shape, None if lut_indices is None else lut_indices.copy()))
        bins = ((src.b.view(numpy.uint32).astype(numpy.int64) + half) % _Q) // interval
        signs = numpy.where(bins < degree, 1, -1).reshape(-1)
        flat_bins = (bins % degree).reshape(-1)
        if lut_indices is None:
            vals = tv[flat_bins]
        else:
            assert tv is ev._device_lut_table and lut_indices.shape == (src.b.size,)
            vals = tv[lut_indices, flat_bins]
        out.a.fill(0)
        out.b[...] = (signs * vals.astype(numpy.int64)).astype(Torus32).reshape(out.shape)
        out.current_variances.fill(0)

    def make_uint(values, width, encoding):
        bits = split_uint_to_bits(values, width)
        ct = LweSampleArray.empty(thr, params.in_out_params, bits.shape)
        ct.a.fill(0)
        ct.b[...] = encode_bits_t32(bits, encoding)
        ct.current_variances.fill(0)
        return BitArray(ct, encoding, l1_norm=1, bit_width=width)

    monkeypatch.setattr(lwe_mod, 'cupy', numpy)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 12)
    monkeypatch.setattr(integer_mod, 'bootstrap_lut', mock_bootstrap_lut)

    x = numpy.array([[7, 0, 9], [255, 128, 255]], dtype=numpy.int64)
    y = numpy.array([[8, 255, 1], [255, 128, 1]], dtype=numpy.int64)
    lanes = x.size
    a_s, b_s, b_b = make_uint(x, 8, Encoding.SIGNED), make_uint(y, 8, Encoding.SIGNED), make_uint(y, 8, Encoding.BOOLEAN)

    prod = mul_uint(ev, a_s, b_s, full=True, mode='dadda', output_encoding=Encoding.BOOLEAN)
    assert prod.encoding is Encoding.BOOLEAN and prod.bit_width == 16 and prod.l1_norm == 1
    numpy.testing.assert_array_equal(combine_bits_to_uint(decode_bits_t32(prod.to_lwe().b), 16), x * y)
    assert ev.stats['pbs_calls'] == len(ev.stats['waves']) == 15
    assert ev.stats['pbs_per_lane'] == sum(ev.stats['waves']) == 176
    assert len(calls) == 88 and all(math.prod(shape) <= 12 for shape, _ in calls)
    assert sum(math.prod(shape) for shape, _ in calls) == ev.stats['pbs_per_lane'] * lanes
    mixed_calls = [(shape, idx) for shape, idx in calls if idx is not None]
    assert mixed_calls
    for shape, idx in mixed_calls:
        per_item = idx.reshape(shape[0], lanes)
        assert len(shape) == 3 and shape[1:] == x.shape
        assert len(set(per_item[:, 0].tolist())) > 1 and numpy.all(per_item == per_item[:, :1])

    calls.clear()
    ev.reset_stats()
    total = add_uint(ev, a_s, b_b, output_encoding=Encoding.SIGNED)
    assert total.encoding is Encoding.SIGNED and total.bit_width == 8 and total.l1_norm == 1
    numpy.testing.assert_array_equal(combine_bits_to_uint(decode_bits_t32(total.to_lwe().b), 8), (x + y) & 0xFF)
    assert ev.stats['pbs_calls'] == len(ev.stats['waves']) == 8 and ev.stats['pbs_per_lane'] == 15
    assert len(calls) == 8 and all(math.prod(shape) <= 12 for shape, _ in calls)
    want_mixed_idx = numpy.repeat([ev._lut_index['sign_s'], ev._lut_index['sign_b']], lanes)
    for shape, idx in calls[:-1]:
        assert shape == (2,) + x.shape and numpy.array_equal(idx, want_mixed_idx)
    assert calls[-1][0] == x.shape and calls[-1][1] is None


@pytest.mark.parametrize('norms', [(2, 1), (1, 2), (2, 2)])
def test_boolean_mux_ripple_refresh(norms):
    ev = PlaintextSignedEvaluator()
    x, y = numpy.array([1, 6, 3]), numpy.array([2, 4, 3])
    a, b = (ev.encrypt_uint(v, 3, encoding=Encoding.BOOLEAN) for v in (x, y))
    a.l1_norm, b.l1_norm = norms
    for op, expected in ((add_uint, (x + y) & 7), (sub_uint, (x - y) & 7),
                         (lt_uint, x < y), (le_uint, x <= y)):
        ev.reset_stats()
        out = op(ev, a, b)
        assert ev.stats['waves'][0] == 3 * norms.count(2)
        decode = ev.decrypt_bits if op in (lt_uint, le_uint) else ev.decrypt_uint
        numpy.testing.assert_array_equal(decode(out), expected)


@pytest.mark.parametrize('norm', [False, True, 1.9, -1])
def test_invalid_l1_norm(norm):
    with pytest.raises(ValueError, match='l1_norm'):
        BitArray(numpy.zeros(1, dtype=numpy.int32), Encoding.SIGNED, l1_norm=norm)


@pytest.mark.parametrize('width', [True, 1.5])
def test_invalid_decrypt_width(monkeypatch, width):
    from veyl_tfhe import integer

    ev = PlaintextSignedEvaluator()
    arr = ev.encrypt_uint([1], 1)
    with pytest.raises(ValueError, match='bit_width'):
        ev.decrypt_uint(arr, width)
    monkeypatch.setattr(integer, 'decrypt_signed_bits', lambda *args: ev.decrypt_bits(arr))
    with pytest.raises(ValueError, match='bit_width'):
        integer.decrypt_signed_uint(None, None, arr, width)


_ENCODINGS = (Encoding.SIGNED, Encoding.BOOLEAN)


@pytest.mark.parametrize('cond_enc', _ENCODINGS)
@pytest.mark.parametrize('a_enc', _ENCODINGS)
@pytest.mark.parametrize('b_enc', _ENCODINGS)
@pytest.mark.parametrize('out_enc', _ENCODINGS)
@pytest.mark.parametrize('norms', [(1, 1, 1), (2, 2, 2), (2, 1, 2)])
def test_select_truth_table(cond_enc, a_enc, b_enc, out_enc, norms):
    ev = PlaintextSignedEvaluator()
    c, a, b = (numpy.array(v, dtype=bool) for v in zip(*numpy.ndindex(2, 2, 2)))
    cond, x, y = (ev.encrypt_bits(v, encoding=enc) for v, enc in ((c, cond_enc), (a, a_enc), (b, b_enc)))
    for operand, norm in zip((cond, x, y), norms):
        if operand.encoding is Encoding.BOOLEAN:  # only gate_mux makes noisier operands
            operand.l1_norm = norm
    out = select(ev, cond, x, y, output_encoding=out_enc)
    assert out.encoding is out_enc and out.l1_norm == 1 and out.bit_width is None
    numpy.testing.assert_array_equal(ev.decrypt_bits(out), numpy.where(c, a, b))
    noisy = sum(x.l1_norm > 1 for x in (x, y))
    assert ev.stats['waves'] == [noisy] * bool(noisy) + [1, 1]


def test_exhaustive_min_max():
    ev = PlaintextSignedEvaluator()
    x, y = (v.ravel() for v in numpy.meshgrid(numpy.arange(32), numpy.arange(32)))
    for a_enc in _ENCODINGS:
        for b_enc in _ENCODINGS:
            a, b = ev.encrypt_uint(x, 5, encoding=a_enc), ev.encrypt_uint(y, 5, encoding=b_enc)
            for mode in ('ripple', 'tree'):
                numpy.testing.assert_array_equal(
                    ev.decrypt_uint(min_uint(ev, a, b, mode=mode)), numpy.minimum(x, y))
                numpy.testing.assert_array_equal(
                    ev.decrypt_uint(max_uint(ev, a, b, mode=mode)), numpy.maximum(x, y))
    ev.reset_stats()
    max_uint(ev, ev.encrypt_uint(x, 5), ev.encrypt_uint(y, 5))
    assert ev.stats['waves'] == [1] * 5 + [5, 5] and ev.stats['max_gain_seen'] == 9


@pytest.mark.parametrize('encoding', _ENCODINGS)
@pytest.mark.parametrize('x_shape, y_shape', [((3,), ()), ((), (3,)), ((2, 1), (3,)), ((0,), (1,))])
def test_public_operands_and_broadcasting(encoding, x_shape, y_shape):
    ev = PlaintextSignedEvaluator()
    rng = numpy.random.RandomState(1)
    x, y = rng.randint(0, 16, x_shape), rng.randint(0, 16, y_shape)
    a, b = ev.encrypt_uint(x, 4, encoding=encoding), ev.encrypt_uint(y, 4, encoding=encoding)
    for op, expected in [
            (add_uint, (x + y) & 15), (sub_uint, (x - y) & 15), (mul_uint, (x * y) & 15),
            (min_uint, numpy.minimum(x, y)), (max_uint, numpy.maximum(x, y)),
            (lambda ev, a, b: bitwise_gate(ev, 'xor', a, b), x ^ y),
            (lambda ev, a, b: bitwise_or3(ev, a, b, 1), x | y | 1)]:
        for left, right in ((a, b), (a, y), (x, b)):
            result = ev.decrypt_uint(op(ev, left, right))
            numpy.testing.assert_array_equal(result, expected)
            assert result.shape == numpy.shape(expected)
    for op, expected in ((lt_uint, x < y), (le_uint, x <= y), (eq_uint, x == y)):
        for left, right in ((a, b), (a, y), (x, b)):
            numpy.testing.assert_array_equal(ev.decrypt_bits(op(ev, left, right)), expected)


@pytest.mark.parametrize('encoding,norm', [('signed', 1), ('boolean', 1), ('boolean', 2)])
@pytest.mark.parametrize('out_enc', _ENCODINGS)
def test_one_public_value_exhaustive(encoding, norm, out_enc):
    ev = PlaintextSignedEvaluator()
    x = numpy.arange(16)
    cond = x % 3 == 0
    a, bit = ev.encrypt_uint(x, 4, encoding=encoding), ev.encrypt_bits(cond, encoding=encoding)
    a.l1_norm = bit.l1_norm = norm
    kw = {'output_encoding': out_enc}
    for k in range(16):
        for result, expected in [
                (lt_uint(ev, a, k, **kw), x < k), (lt_uint(ev, k, a, **kw), k < x),
                (le_uint(ev, a, k, **kw), x <= k), (le_uint(ev, k, a, **kw), k <= x),
                (eq_uint(ev, a, k, **kw), x == k), (eq_uint(ev, k, a, **kw), x == k),
                (select(ev, bit, a, k, **kw), numpy.where(cond, x, k)),
                (select(ev, bit, k, a, **kw), numpy.where(cond, k, x)),
                (min_uint(ev, a, k, **kw), numpy.minimum(x, k)),
                (max_uint(ev, k, a, **kw), numpy.maximum(x, k)),
                *((mul_uint(ev, a, k, full=full, mode=mode, **kw), x * k % (256 if full else 16))
                  for full in (False, True) for mode in ('dadda', 'ripple')),
                *((bitwise_gate(ev, gate, *args, **kw), _GATE_REFS[gate](*bits))
                  for gate in ALL_TWO_INPUT_GATES
                  for args, bits in (((a, k), _bits(x, k)), ((k, a), _bits(k, x))))]:
            assert result.encoding is out_enc and result.l1_norm <= max(1, norm)
            decrypted = ev.decrypt_bits(result)
            if result.bit_width is not None and expected.dtype != bool:
                decrypted = ev.decrypt_uint(result)
            numpy.testing.assert_array_equal(decrypted, expected)


def test_one_public_value_wave_counts():
    ev = PlaintextSignedEvaluator()
    a, bit = ev.encrypt_uint(numpy.arange(8), 8), ev.encrypt_bits(True)
    for op, waves in [
            (lambda: eq_uint(ev, a, 100), [3, 1]), (lambda: eq_uint(ev, a, [100]), [3, 1]),
            (lambda: lt_uint(ev, a, 100), [3, 1, 1]), (lambda: lt_uint(ev, a, 128), []),
            (lambda: lt_uint(ev, a, 0), []), (lambda: le_uint(ev, a, 255), []),
            (lambda: select(ev, bit, a, 100), [8]), (lambda: min_uint(ev, a, 100), [3, 1, 1, 8]),
            (lambda: bitwise_gate(ev, 'and', a, 0x0F), []),
            (lambda: mul_uint(ev, a, 0), []), (lambda: mul_uint(ev, a, 8), []),
            (lambda: mul_uint(ev, a, 100), [5, 2, 1]), (lambda: mul_uint(ev, a, 255), [2] * 7 + [1]),
            (lambda: mul_uint(ev, a, a), [12, 9, 5, 2, 2, 2, 1])]:
        ev.reset_stats()
        op()
        assert ev.stats['waves'] == waves

    # Equal arrays that are not the same object use the circuit for two ciphertexts.
    ev.reset_stats()
    mul_uint(ev, a, ev.copy_bit(a))
    assert ev.stats['waves'][0] == 36
    # Only bits that change their encoding need a bootstrap, and they share a wave.
    boolean = ev.encrypt_uint(numpy.arange(8), 8, encoding='boolean')
    for op, waves in [
            (lambda: bitwise_gate(ev, 'true', a, 0, output_encoding='boolean'), []),
            (lambda: bitwise_gate(ev, 'and', a, 0x0F, output_encoding='boolean'), [4]),
            (lambda: mul_uint(ev, boolean, 0), []),
            (lambda: mul_uint(ev, boolean, 4, output_encoding='boolean'), []),
            (lambda: mul_uint(ev, boolean, 4), [6]),
            (lambda: mul_uint(ev, a, 3, output_encoding="boolean"), [3] + [2] * 5 + [1])]:
        ev.reset_stats()
        op()
        assert ev.stats['waves'] == waves


def test_unchanged_bits_are_copied():
    ev = PlaintextSignedEvaluator()
    a = ev.encrypt_uint([5, 6], 4)
    for result, norm in [
            (bitwise_gate(ev, 'and', a, 0), 0), (bitwise_gate(ev, 'or', a, 0), 1),
            (bitwise_gate(ev, 'xor', a, 3), 1), (mul_uint(ev, a, 1), 1),
            (eq_uint(ev, a, 5), 1), (lt_uint(ev, a, 8), 1), (lt_uint(ev, a, 0), 0)]:
        assert result.l1_norm == norm
        assert not numpy.shares_memory(result.data, a.data)


@pytest.mark.parametrize('width', [1, 2, 7, 8])
@pytest.mark.parametrize('encoding', _ENCODINGS)
def test_square(width, encoding):
    ev = PlaintextSignedEvaluator()
    x = numpy.arange(1 << width)
    a = ev.encrypt_uint(x, width, encoding=encoding)
    for mode in ('dadda', 'ripple'):
        for out_enc in _ENCODINGS:
            for full in (False, True):
                result = mul_uint(ev, a, a, full=full, mode=mode, output_encoding=out_enc)
                assert result.encoding is out_enc
                numpy.testing.assert_array_equal(
                    ev.decrypt_uint(result), x * x % (1 << width * (1 + full)))


@pytest.mark.parametrize('width', [16, 32])
def test_wide_public_factors(width):
    ev = PlaintextSignedEvaluator()
    x = numpy.random.RandomState(width).randint(0, 1 << width, 4, dtype=numpy.int64)
    a = ev.encrypt_uint(x, width)
    for k in (1, (1 << width) - 1, 0x5A5A5A5A % (1 << width), 1 << (width - 1)):
        for full in (False, True):
            expected = [int(v) * k % (1 << width * (1 + full)) for v in x]
            assert ev.decrypt_uint(mul_uint(ev, a, k, full=full)).tolist() == expected
        numpy.testing.assert_array_equal(ev.decrypt_bits(lt_uint(ev, a, k)), x < k)


def test_select_broadcasts_over_batch_axes():
    ev = PlaintextSignedEvaluator()
    # The condition length equals the bit width, which must not matter.
    cond = numpy.array([True, False, True, False])
    out = select(ev, ev.encrypt_bits(cond), ev.encrypt_uint([9], 4), 3)
    numpy.testing.assert_array_equal(ev.decrypt_uint(out), numpy.where(cond, 9, 3))
    table = ev.encrypt_uint(numpy.arange(8).reshape(2, 4), 4)
    out = select(ev, ev.encrypt_bits([[True], [False]]), table, 0)
    numpy.testing.assert_array_equal(ev.decrypt_uint(out), [[0, 1, 2, 3], [0, 0, 0, 0]])
    bits = select(ev, ev.encrypt_bits(cond), ev.encrypt_bits(True), False)
    numpy.testing.assert_array_equal(ev.decrypt_bits(bits), cond)


def test_public_operand_errors():
    ev = PlaintextSignedEvaluator()
    a, bit = ev.encrypt_uint([1, 2], 4), ev.encrypt_bits([True, False])
    u8, u16 = ev.encrypt_integer([255, 2], 8), ev.encrypt_integer([1, 2], 16)
    for value in (16, -1, 1.5, True, 'x'):
        with pytest.raises(ValueError):
            add_uint(ev, a, value)
    for neg in (-1, numpy.int64(-1), numpy.array([-1], dtype=object), [-1, 2**70]):
        with pytest.raises(ValueError, match='signed=True with sufficient width'):
            integer.add(ev, u8, neg)
    for over in (256, numpy.int64(256), [256, 2**70]):
        with pytest.raises(ValueError, match=r'^values must be in \[0, 2\*\*8\)$'):
            integer.add(ev, u8, over)
    numpy.testing.assert_array_equal(
        ev.decrypt_integer(integer.add(ev, integer.cast(ev, u8, 9, signed=True), -1)), [254, 1])
    with pytest.raises(ValueError, match='booleans'):
        bitwise_gate(ev, 'and', bit, 1)
    with pytest.raises(TypeError, match='BitArray'):
        add_uint(ev, 1, 2)
    with pytest.raises(ValueError, match=r'shapes: \(2,\) vs \(3,\)'):
        add_uint(ev, a, [1, 2, 3])
    with pytest.raises(ValueError, match=r'Mismatched bit_width: 8 vs 16\. Use integer\.cast to match widths\.'):
        integer.add(ev, u8, u16)
    with pytest.raises(ValueError, match=r'Cannot mix a single bit and an integer\. Use ev\.pack_bits\(\[flag\]\) to make a one-bit integer\.'):
        integer.add(ev, u8, bit)
    with pytest.raises(ValueError, match='bit_width'):
        add_uint(ev, a, ev.encrypt_uint([1, 2], 5))
    with pytest.raises(ValueError, match='cond'):
        select(ev, a, a, a)
    with pytest.raises(ValueError, match='cond'):
        select(ev, True, a, a)
    for call in (lambda: select(ev, bit, 1, 0), lambda: select(ev, bit, -1, 1)):
        with pytest.raises(TypeError, match=r'constant\(ev, value, bit_width, signed='):
            call()
    numpy.testing.assert_array_equal(
        ev.decrypt_uint(select(ev, bit, constant_uint(ev, 1, 4), 0)), [1, 0])
    numpy.testing.assert_array_equal(
        ev.decrypt_integer(select(ev, bit, integer.constant(ev, -1, 2, signed=True), 1)), [-1, 1])
    assert bitwise_gate(ev, 'and', ev.encrypt_bits([]), []).shape == (0,)
    with pytest.raises(ValueError, match='shapes'):
        select(ev, ev.encrypt_bits([True] * 3), a, a)
    with pytest.raises(ValueError):
        constant_uint(ev, 4, 2)


def _host_ciphertext(shape):
    params = VeylParameters(security_profile='integer-128').in_out_params
    arrays = [numpy.zeros(shape + tail, dtype) for tail, dtype in (
        ((params.size,), numpy.int32), ((), numpy.int32), ((), numpy.float32))]
    return veyl_tfhe.LweSampleArray(params, *arrays)


@pytest.mark.parametrize('encoding, norm, width', [
    (Encoding.SIGNED, 1, 4), (Encoding.BOOLEAN, 2, 4), (Encoding.SIGNED, 0, None)])
def test_bit_array_round_trip(encoding, norm, width):
    data = BitArray(_host_ciphertext((3, 4)), encoding, l1_norm=norm, bit_width=width)
    loaded = BitArray.loads(data.dumps(), HostThread())
    assert (loaded.encoding, loaded.l1_norm, loaded.bit_width) == (encoding, norm, width)
    assert loaded.data == data.data


def test_bit_array_rejects_other_data():
    thread = HostThread()
    ciphertext = _host_ciphertext((3,))
    with pytest.raises(ValueError, match='BitArray.dump'):
        BitArray.loads(ciphertext.dumps(), thread)
    with pytest.raises(ValueError, match='LweParams'):
        veyl_tfhe.LweSampleArray.loads(BitArray(ciphertext, Encoding.SIGNED).dumps(), thread)
    for header in (('veyl-tfhe-bit-array', 2, 'signed', 1, None),
                   ('veyl-tfhe-bit-array', 1, 'other', 1, None),
                   ('veyl-tfhe-bit-array', 1, 'signed', -1, None),
                   ('veyl-tfhe-bit-array', 1, 'signed', 1, 4)):
        with pytest.raises(ValueError):
            BitArray.loads(pickle.dumps(header) + ciphertext.dumps(), thread)


def test_header_formats():
    ciphertext, thread = _host_ciphertext((3, 4)), HostThread()
    for signed, header in (
            (False, ('veyl-tfhe-bit-array', 1, 'boolean', 2, 4)),
            (True, ('veyl-tfhe-bit-array', 2, 'boolean', 2, 4, True, 'full'))):
        data = BitArray(ciphertext, 'boolean', l1_norm=2, bit_width=4, signed=signed)
        saved = data.dumps()
        assert pickle.load(io.BytesIO(saved)) == header
        assert BitArray.loads(saved, thread) == data


@pytest.mark.parametrize('fields, message', [
    ((True, 'signed', 1, 4), 'format'), ((1.0, 'signed', 1, 4), 'format'), ((3, 'signed', 1, 4), 'format'),
    ((1, 'signed', 1, 4, True, 'full'), 'format'), ((2, 'signed', 1, 4, True), 'format'), ((), 'format'),
    ((1, 'signed', True, 4), 'header'), ((1, 'signed', 1, 4.0), 'header'), ((1, 'signed', 1, 0), 'header'),
    ((1, None, 1, 4), 'header'), ((2, 'signed', 1, 4, 1, 'full'), 'header'),
    ((2, 'signed', 1, None, True, 'full'), 'header'), ((2, 'signed', 1, 65, True, 'full'), 'header'),
    ((2, 'signed', 1, 4, True, 'other'), 'header'), ((2, 'signed', 1, 4, False, 'full'), 'format 2 needs signed'),
    ((2, 'signed', 1, 4, True, 'seeded'), 'seeded storage'), ((2, 'signed', 1, 4, False, 'seeded'), 'seeded storage')])
def test_invalid_headers_fail_before_the_arrays(fields, message):
    # Nothing follows the header, so reading an array would fail with another error.
    with pytest.raises(ValueError, match=message):
        BitArray.loads(pickle.dumps(('veyl-tfhe-bit-array', *fields)), HostThread())


def test_shape_is_checked_before_the_transfer():
    data = pickle.dumps(('veyl-tfhe-bit-array', 1, 'signed', 1, 4)) + _host_ciphertext((3,)).dumps()
    with pytest.raises(ValueError, match='does not match'):
        BitArray.loads(data, SimpleNamespace())  # has no to_device


def _wrap(values, width):
    """Reduce to signed integers of ``width`` bits."""
    half = 1 << (width - 1)
    return [(int(v) + half) % (2 * half) - half for v in values]


def _check_signed_pairs(ev, a, b, x, y, width, **kw):
    pairs = list(zip(map(int, x), map(int, y)))
    flag = [(p ^ q) & 1 == 1 for p, q in pairs]
    results = [
        (integer.add, [p + q for p, q in pairs]), (integer.sub, [p - q for p, q in pairs]),
        (integer.mul, [p * q for p, q in pairs]), (integer.minimum, [min(p, q) for p, q in pairs]),
        (integer.maximum, [max(p, q) for p, q in pairs]),
        (lambda ev, a, b, **kw: select(ev, ev.encrypt_bits(flag), a, b, **kw),
         [p if c else q for c, (p, q) in zip(flag, pairs)]),
        (lambda ev, a, b, **kw: bitwise_and3(ev, a, b, a, **kw), [p & q for p, q in pairs])]
    gates = {'xor': lambda p, q: p ^ q, 'true': lambda p, q: -1, 'a': lambda p, q: p, 'not_b': lambda p, q: ~q}
    results += [(lambda ev, a, b, gate=gate, **kw: bitwise_gate(ev, gate, a, b, **kw),
                 [f(p, q) for p, q in pairs]) for gate, f in gates.items()]
    for op, expected in results:
        result = op(ev, a, b, **kw)
        assert (result.signed, result.bit_width) == (True, width)
        assert ev.decrypt_integer(result).tolist() == _wrap(expected, width)
    if 2 * width <= 64:
        result = integer.mul(ev, a, b, full=True, **kw)
        assert (result.signed, result.bit_width) == (True, 2 * width)
        assert ev.decrypt_integer(result).tolist() == [p * q for p, q in pairs]
    for mode in ('ripple', 'tree'):
        for op, expected in ((integer.lt, [p < q for p, q in pairs]), (integer.le, [p <= q for p, q in pairs]),
                             (integer.gt, [p > q for p, q in pairs]), (integer.ge, [p >= q for p, q in pairs]),
                             (lambda ev, a, b, mode, **kw: integer.eq(ev, a, b, **kw), [p == q for p, q in pairs]),
                             (lambda ev, a, b, mode, **kw: integer.ne(ev, a, b, **kw), [p != q for p, q in pairs])):
            result = op(ev, a, b, mode=mode, **kw)
            assert not result.signed and ev.decrypt_bits(result).tolist() == expected


@pytest.mark.parametrize('width', [1, 2, 3, 4])
@pytest.mark.parametrize('a_enc, b_enc, out_enc', [
    ('signed', 'signed', 'signed'), ('boolean', 'signed', 'boolean'), ('boolean', 'boolean', 'signed')])
def test_signed_exhaustive(width, a_enc, b_enc, out_enc):
    ev, values = PlaintextSignedEvaluator(), range(-1 << (width - 1), 1 << (width - 1))
    x, y = zip(*itertools.product(values, values))
    a = ev.encrypt_integer(x, width, signed=True, encoding=a_enc)
    b = ev.encrypt_integer(y, width, signed=True, encoding=b_enc)
    if a_enc == b_enc == 'boolean':
        a.l1_norm = b.l1_norm = 2
    _check_signed_pairs(ev, a, b, x, y, width, output_encoding=out_enc)
    for k in values:
        a = ev.encrypt_integer(values, width, signed=True, encoding=a_enc)
        _check_signed_pairs(ev, a, k, values, [k] * len(values), width, output_encoding=out_enc)
        _check_signed_pairs(ev, k, a, [k] * len(values), values, width, output_encoding=out_enc)


@pytest.mark.parametrize('width', [8, 16, 32, 64])
def test_signed_limits(width):
    ev, low = PlaintextSignedEvaluator(), -1 << (width - 1)
    edges = [low, low + 1, -1, 0, 1, -low - 1]
    x, y = zip(*itertools.product(edges, edges))
    a, b = (ev.encrypt_integer(v, width, signed=True) for v in (x, y))
    assert ev.decrypt_integer(a).dtype == numpy.int64
    _check_signed_pairs(ev, a, b, x, y, width)


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('encoding, out_enc', [('signed', 'signed'), ('boolean', 'signed'), ('signed', 'boolean')])
def test_one_operand(signed, encoding, out_enc):
    ev = PlaintextSignedEvaluator()
    for width in (1, 4, 64):
        low = -1 << (width - 1) if signed else 0
        high = low + (1 << width) - 1
        values = list(range(low, high + 1)) if width < 64 else [low, high, 0, 1, high // 3]
        x = ev.encrypt_integer(values, width, signed=signed, encoding=encoding)

        def check(result, expected, width=width, signed=signed, encoding=out_enc):
            assert (result.bit_width, result.signed, result.encoding) == (width, signed, encoding)
            expected = _wrap(expected, width) if signed else [v % (1 << width) for v in expected]
            assert ev.decrypt_integer(result).tolist() == expected

        check(integer.negative(ev, x, output_encoding=out_enc), [-v for v in values])
        check(integer.absolute(ev, x, output_encoding=out_enc), [abs(v) for v in values], signed=False)
        check(integer.mul(ev, x, x, output_encoding=out_enc), [v * v for v in values])
        if width < 64:
            check(integer.mul(ev, x, x, full=True, output_encoding=out_enc), [v * v for v in values], 2 * width)
        check(bitwise_not(ev, x, output_encoding=out_enc), [~v for v in values])
        check(to_encoding(ev, x, out_enc), values)
        check(ev.copy_bit(x)[::-1], values[::-1], encoding=encoding)
        ev.reset_stats()
        x.l1_norm = 2
        for new_width, new_signed in itertools.product((1, 3, 5, 64, None), (False, True, None)):
            result = integer.cast(ev, x, new_width, new_signed)
            check(result, values, new_width or width, signed if new_signed is None else new_signed, encoding)
            assert result.l1_norm == 2
        for n in (0, 1, width - 1, width, width + 1, 2**70 + 1):
            check(integer.shift_left(ev, x, n), [v << min(n, 64) for v in values], encoding=encoding)
            check(integer.shift_right(ev, x, n), [v >> n for v in values], encoding=encoding)
            r, raw = n % width, [v % (1 << width) for v in values]
            check(integer.rotate_left(ev, x, n), [v << r | v >> (width - r) for v in raw], encoding=encoding)
            check(integer.rotate_right(ev, x, n), [v >> r | v << (width - r) for v in raw], encoding=encoding)
        assert ev.stats['waves'] == []


def test_signed_circuits_have_the_unsigned_size():
    ev = PlaintextSignedEvaluator()
    for op in (lambda x, y: integer.add(ev, x, y), lambda x, y: integer.lt(ev, x, y),
               lambda x, y: integer.lt(ev, x, 100), lambda x, y: integer.minimum(ev, x, y),
               lambda x, y: integer.mul(ev, x, y), lambda x, y: integer.mul(ev, x, 8, full=True)):
        waves = []
        for signed in (False, True):
            x = ev.encrypt_integer([1, 2], 8, signed=signed)
            ev.reset_stats()
            op(x, ev.copy_bit(x))
            waves.append(ev.stats['waves'])
        assert waves[0] == waves[1]


def test_signed_type_errors():
    ev = PlaintextSignedEvaluator()
    signed, unsigned = ev.encrypt_integer([-3, 2], 4, signed=True), ev.encrypt_integer([3, 2], 4)
    for op in (add_uint, sub_uint, mul_uint, lt_uint, le_uint, eq_uint, min_uint, max_uint):
        for args in ((signed, signed), (signed, 1), (0, signed), (unsigned, signed)):
            with pytest.raises(ValueError, match='takes unsigned integers'):
                op(ev, *args)
    with pytest.raises(ValueError, match='decrypt_integer'):
        ev.decrypt_uint(signed)
    with pytest.raises(ValueError, match='decrypt_integer'):
        integer.decrypt_signed_uint(None, None, signed)

    bit = ev.encrypt_bits([True, False])
    binary = [integer.add, integer.sub, integer.mul, integer.lt, integer.le, integer.eq,
              integer.minimum, integer.maximum, lambda ev, a, b: select(ev, bit, a, b),
              lambda ev, a, b: bitwise_gate(ev, 'false', a, b), lambda ev, a, b: bitwise_or3(ev, 0, a, b)]
    for op in binary:
        for args in ((signed, unsigned), (unsigned, integer.cast(ev, signed, 8))):
            with pytest.raises(ValueError, match='use cast'):
                op(ev, *args)
        for value in (8, -9, 1.0, True, [1, 2.5]):
            with pytest.raises(ValueError):
                op(ev, signed, value)
        with pytest.raises(ValueError):
            op(ev, unsigned, -1)
    for op in binary[:8]:
        with pytest.raises(TypeError, match='BitArray'):
            op(ev, 1, 2)
    with pytest.raises(ValueError, match='64-bit'):
        integer.mul(ev, *[ev.encrypt_integer([-1], 33, signed=True)] * 2, full=True)

    for op in (integer.shift_left, integer.shift_right, integer.rotate_left, integer.rotate_right):
        for amount in (1.0, True, -1, [1], signed):
            with pytest.raises(ValueError, match='shift amount'):
                op(ev, signed, amount)
        with pytest.raises(TypeError, match='BitArray of integers'):
            op(ev, bit, 1)
    for kwargs in ({'bit_width': True}, {'bit_width': 65}, {'bit_width': 0}, {'signed': 1}, {'signed': 'signed'}):
        with pytest.raises(ValueError):
            integer.cast(ev, signed, **kwargs)
    with pytest.raises(ValueError, match='bit_width'):
        BitArray(bit.data, 'signed', signed=True)
    for values, width in (([8], 4), ([-9], 4), ([2**63], 64), ([-2**63 - 1], 64), ([True], 4), ([0.5], 4)):
        with pytest.raises(ValueError):
            integer.constant(ev, values, width, signed=True)
    assert ev.decrypt_integer(integer.constant(ev, [-2**63, 5], 64, signed=True)).tolist() == [-2**63, 5]


def test_concatenate():
    ev = PlaintextSignedEvaluator()
    x = numpy.arange(-6, 6).reshape(3, 4)
    a = ev.encrypt_integer(x, 4, signed=True)
    noisy = a[::-1]
    noisy.l1_norm = 2
    for axis in (0, 1, -1, -2):
        joined = veyl_tfhe.concatenate([a, noisy, a[:0] if axis % 2 == 0 else a[:, :0]], axis=axis)
        numpy.testing.assert_array_equal(
            ev.decrypt_integer(joined), numpy.concatenate([x, x[::-1]], axis=axis))
        assert (joined.signed, joined.bit_width, joined.l1_norm) == (True, 4, 2)
    joined = integer.concatenate([a])
    assert not numpy.shares_memory(joined.data, a.data)
    bits = integer.concatenate([ev.encrypt_bits([True]), ev.encrypt_bits([False])])
    assert ev.decrypt_bits(bits).tolist() == [True, False]

    for other in (integer.cast(ev, a, signed=False), integer.cast(ev, a, 5), to_encoding(ev, a, 'boolean'),
                  a[:, :2], a[0]):
        with pytest.raises(ValueError):
            integer.concatenate([a, other])
    for arrays in ([], a, [a, None], [_host_ciphertext((3, 4)), a], [a, _host_ciphertext((3, 4))]):
        with pytest.raises(TypeError, match='sequence of BitArray'):
            integer.concatenate(arrays)
    with pytest.raises(TypeError, match='plaintext phases'):
        integer.concatenate([a, BitArray(_host_ciphertext((3, 4, 4)), 'signed', bit_width=4, signed=True)])
    for axis in (True, numpy.False_, None, 0.0):
        with pytest.raises(TypeError):
            integer.concatenate([a, a], axis=axis)
    for arrays, axis in (([a], 2), ([a], -3), ([a[0, 0]], 0)):
        with pytest.raises(ValueError, match='axis'):
            integer.concatenate(arrays, axis=axis)
    with pytest.raises(ValueError, match='out'):
        veyl_tfhe.concatenate([a, a], out=a)


def _total(ev, result, expected):
    """Check values and that the default type is the smallest one for the ``expected`` values."""
    low, high = min(expected), max(expected)
    signed = low < 0
    width = next(w for w in range(1, 65) if -signed << (w - 1) <= low and high < 1 << (w - signed))
    assert (result.signed, result.bit_width) == (signed, width)
    assert ev.decrypt_integer(result).tolist() == expected


@pytest.mark.parametrize('out_enc', ['signed', 'boolean'])
@pytest.mark.parametrize('weights, offset', [
    ((1, 1, 1), 0), ((1, 1, 1), -9), ((0, 0, 0), 0), ((0, 0, 0), -1), ((0, 0, 0), -8), ((0, 0, 0), 8),
    ((0, 4, 0), 0), ((0, -4, 0), 0), ((0, 0, -3), 0), ((3, -7, 5), 11), ((1, -1, 1), -100),
    ((-2, 0, 1), 300), ((23, 45, -90), -1)])
def test_weighted_sum_exhaustive(weights, offset, out_enc):
    ev = PlaintextSignedEvaluator()
    values = list(itertools.product(range(-2, 2), range(8), range(-1, 1)))
    a, b, c = (ev.encrypt_integer(v, width, signed=signed, encoding=encoding) for v, width, signed, encoding
               in zip(zip(*values), (2, 3, 1), (True, False, True), ('signed', 'boolean', 'signed')))
    b.l1_norm = 2
    expected = [sum(w * v for w, v in zip(weights, row)) + offset for row in values]
    _total(ev, integer.weighted_sum(ev, [a, b, c], weights, offset=offset, output_encoding=out_enc), expected)
    for width in (1, 2, 5, 64):
        # Equal weights and offsets modulo 2**width give the same wrapped sum.
        for shift in (0, 1 << width, -3 << 70):
            result = integer.weighted_sum(
                ev, [a, b, c], [w + shift for w in weights], offset=offset - shift, bit_width=width,
                output_encoding=out_enc)
            assert result.encoding == out_enc and result.bit_width == width
            if shift == 0:
                assert result.signed is (min(expected) < 0)
            wrapped = [v % (1 << width) for v in ev.decrypt_integer(result).tolist()]
            assert wrapped == [v % (1 << width) for v in expected]


def test_sum_axes_and_lists():
    ev = PlaintextSignedEvaluator()
    values = numpy.arange(-12, 12).reshape(2, 3, 4)
    x = ev.encrypt_integer(values, 5, signed=True)
    for axis in (0, 1, 2, -1, -3):
        count = values.shape[axis]
        result = integer.sum_of(ev, x, axis)
        assert (result.signed, result.bit_width) == (True, 5 + (count - 1).bit_length())
        numpy.testing.assert_array_equal(ev.decrypt_integer(result), values.sum(axis))
        weights = numpy.array([5, 0, -3, 1], dtype=numpy.int8)[:count]
        result = integer.weighted_sum(ev, x, weights, axis, 7)
        numpy.testing.assert_array_equal(
            ev.decrypt_integer(result), numpy.moveaxis(values, axis, -1) @ weights.astype(int) + 7)

    # Operands of a list broadcast, also if they repeat or have the weight zero.
    row = ev.encrypt_integer([1, 2, 3, 0], 2)
    result = integer.weighted_sum(ev, [row, x, row, x[:, :1]], [1, 1, -1, 0])
    numpy.testing.assert_array_equal(ev.decrypt_integer(result), values)
    # Zero lanes are valid if there is an operand.
    assert ev.decrypt_integer(integer.sum_of(ev, x[:, :0], axis=0)).shape == (0, 4)
    assert ev.decrypt_bits(integer.any_of(ev, x[:0])).shape == (0, 3, 4)


def test_gt_ge_ne_and_constant_bit():
    ev = PlaintextSignedEvaluator()
    for signed in (False, True):
        vals = [-4, -1, 0, 3] if signed else [0, 1, 4, 7]
        a = ev.encrypt_integer(vals, 3, signed=signed)
        for k in (vals[0], vals[-1]):
            for mode in ('auto', 'ripple', 'tree'):
                assert ev.decrypt_bits(integer.gt(ev, a, k, mode=mode)).tolist() == [v > k for v in vals]
                assert ev.decrypt_bits(integer.gt(ev, k, a, mode=mode)).tolist() == [k > v for v in vals]
                assert ev.decrypt_bits(integer.ge(ev, a, k, mode=mode)).tolist() == [v >= k for v in vals]
                assert ev.decrypt_bits(integer.ge(ev, k, a, mode=mode)).tolist() == [k >= v for v in vals]
            ev.reset_stats()
            integer.eq(ev, a, k, output_encoding='boolean')
            eq_pbs = ev.stats['pbs_per_lane']
            ev.reset_stats()
            ne_res = integer.ne(ev, a, k, output_encoding='boolean')
            assert ev.stats['pbs_per_lane'] == eq_pbs
            assert ne_res.encoding is Encoding.BOOLEAN and not ne_res.signed and ne_res.bit_width is None
            assert ev.decrypt_bits(ne_res).tolist() == [v != k for v in vals]
            assert ev.decrypt_bits(integer.ne(ev, k, a)).tolist() == [k != v for v in vals]
        assert ev.decrypt_bits(integer.ne(ev, a, a)).tolist() == [False] * len(vals)
        assert ev.decrypt_bits(integer.gt(ev, a, a)).tolist() == [False] * len(vals)
        assert ev.decrypt_bits(integer.ge(ev, a, a)).tolist() == [True] * len(vals)

    ev.reset_stats()
    false_bit = integer.constant_bit(ev, False)
    assert (false_bit.bit_width, false_bit.signed, false_bit.l1_norm, false_bit.shape) == (None, False, 0, ())
    assert bool(ev.decrypt_bits(false_bit)) is False
    arr_bit = integer.constant_bit(ev, [[True, False]], encoding='boolean')
    assert arr_bit.encoding is Encoding.BOOLEAN and arr_bit.shape == (1, 2) and arr_bit.l1_norm == 0
    assert ev.decrypt_bits(arr_bit).tolist() == [[True, False]]
    empty_bit = integer.constant_bit(ev, [])
    assert empty_bit.shape == (0,) and empty_bit.bit_width is None
    assert ev.stats['waves'] == []
    with pytest.raises(ValueError, match='booleans'):
        integer.constant_bit(ev, 1)


def test_min_max_argmin_argmax():
    ev = PlaintextSignedEvaluator()
    vals = [-2, 3, 3, -2, 1]
    s3 = ev.encrypt_integer(vals, 3, signed=True)
    for out_enc in ('signed', 'boolean'):
        mn = integer.min_of(ev, s3, output_encoding=out_enc)
        mx = integer.max_of(ev, s3, output_encoding=out_enc)
        am = integer.argmin(ev, s3, output_encoding=out_enc)
        ax = integer.argmax(ev, s3, output_encoding=out_enc)
        assert (mn.bit_width, mn.signed, mn.encoding) == (3, True, Encoding(out_enc))
        assert (mx.bit_width, mx.signed, mx.encoding) == (3, True, Encoding(out_enc))
        assert (am.bit_width, am.signed, am.encoding) == (3, False, Encoding(out_enc))
        assert (ax.bit_width, ax.signed, ax.encoding) == (3, False, Encoding(out_enc))
        assert (int(ev.decrypt_integer(mn)), int(ev.decrypt_integer(mx)),
                int(ev.decrypt_integer(am)), int(ev.decrypt_integer(ax))) == (-2, 3, 0, 1)

    # Unsigned ties at width 1
    u1_vals = numpy.array([[0, 0, 1, 1], [1, 1, 0, 0], [0, 1, 0, 1]])
    u1 = ev.encrypt_integer(u1_vals, 1, signed=False)
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.min_of(ev, u1, axis=1)), [0, 0, 0])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.max_of(ev, u1, axis=1)), [1, 1, 1])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmin(ev, u1, axis=1)), [0, 2, 0])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmax(ev, u1, axis=1)), [2, 0, 1])

    # Singleton
    one = ev.encrypt_integer([[5, 2]], 4, signed=False)
    ev.reset_stats()
    assert ev.decrypt_integer(integer.min_of(ev, one, axis=0)).tolist() == [5, 2]
    idx0 = integer.argmin(ev, one, axis=0, output_encoding='boolean')
    assert (idx0.bit_width, idx0.signed, idx0.encoding, idx0.l1_norm) == (1, False, Encoding.BOOLEAN, 0)
    assert ev.decrypt_integer(idx0).tolist() == [0, 0]
    assert ev.stats['waves'] == []

    # Negative axes and negative-stride views
    grid = numpy.array([[3, 1, 1], [2, 2, 0]])
    g = ev.encrypt_integer(grid, 3, signed=False)
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmin(ev, g, axis=-1)), [1, 2])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmax(ev, g[:, ::-1], axis=-1)), [2, 1])

    # Broadcast list and empty lanes vs empty axis
    r0 = ev.encrypt_integer([4, 1], 4)
    r1 = ev.encrypt_integer([[2], [4]], 4)
    r2 = integer.constant(ev, 2, 4)
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.min_of(ev, [r0, r1, r2])), [[2, 1], [2, 1]])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmin(ev, [r0, r1, r2])), [[1, 0], [2, 0]])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.max_of(ev, [r0, r1, r2])), [[4, 2], [4, 4]])
    numpy.testing.assert_array_equal(ev.decrypt_integer(integer.argmax(ev, [r0, r1, r2])), [[0, 1], [0, 1]])
    assert ev.decrypt_integer(integer.min_of(ev, g[:, :0], axis=0)).shape == (0,)
    assert ev.decrypt_integer(integer.argmin(ev, g[:, :0], axis=0)).shape == (0,)

    # Validation errors before circuit work
    for fn in (integer.min_of, integer.max_of, integer.argmin, integer.argmax,
               integer.min_with_index, integer.max_with_index):
        with pytest.raises(ValueError, match='A reduction needs at least one operand'):
            fn(ev, [])
        with pytest.raises(ValueError, match='A reduction needs at least one operand'):
            fn(ev, g[:0], axis=0)
        with pytest.raises(TypeError, match='integers'):
            fn(ev, ev.encrypt_bits([True, False]))
        with pytest.raises(TypeError, match='only recorded'):
            b_other = ev.batch()
            fn(ev, integer.add(b_other, g, 1))
        with pytest.raises(ValueError, match='recorded'):
            b_other = ev.batch()
            b_second = ev.batch()
            fn(b_second, integer.add(b_other, g, 1))
        with pytest.raises(ValueError, match='Cannot mix signed and unsigned'):
            fn(ev, [ev.encrypt_integer([1], 4, signed=False), ev.encrypt_integer([1], 4, signed=True)])
        with pytest.raises(ValueError, match='Mismatched bit_width'):
            fn(ev, [ev.encrypt_integer([1], 4), ev.encrypt_integer([1], 5)])
        with pytest.raises(ValueError, match='mode'):
            fn(ev, one, axis=0, mode='fast')
        with pytest.raises(ValueError, match='axis must be 0'):
            fn(ev, [r0, r1], axis=1)
        with pytest.raises(TypeError, match='axis'):
            fn(ev, g, axis=True)


@pytest.mark.parametrize('batched', [False, True])
def test_min_max_with_index(batched):
    from benchmarks.estimate_noise import TraceEvaluator, trace_operations

    known = set().union(*trace_operations(2048).values())
    ev = TraceEvaluator(2048)
    ops = ((integer.min_with_index, numpy.min, numpy.argmin), (integer.max_with_index, numpy.max, numpy.argmax))

    def call(fn, x, **kwargs):
        if not batched:
            return fn(ev, x, **kwargs)
        batch = ev.batch()
        return tuple(batch.run(*fn(batch, x, **kwargs)))

    # All tuples of 2 bits have every tie pattern.
    for count in (1, 2, 3, 5):
        for signed in (False, True):
            vals = numpy.array(list(itertools.product(range(4), repeat=count))) - 2 * signed
            for encoding, norm in (('signed', 1), ('boolean', 1), ('boolean', 2)):
                x = ev.encrypt_integer(vals, 2, signed=signed, encoding=encoding)
                x.l1_norm = norm
                for (fn, extremum, position), out_enc in itertools.product(ops, ('signed', 'boolean')):
                    value, index = call(fn, x, axis=-1, output_encoding=out_enc)
                    assert (value.bit_width, value.signed, value.encoding) == (2, signed, Encoding(out_enc))
                    assert (index.bit_width, index.signed, index.encoding) == (
                        max(1, (count - 1).bit_length()), False, Encoding(out_enc))
                    numpy.testing.assert_array_equal(ev.decrypt_integer(value), extremum(vals, axis=1))
                    numpy.testing.assert_array_equal(ev.decrypt_integer(index), position(vals, axis=1))
                    for left, right in ((value, index), (value, x), (index, x)):
                        assert not numpy.shares_memory(left.data, right.data)
    assert set(ev.classes()) <= known

    # A broadcast list, and an operand that occurs twice.
    a, b = ev.encrypt_integer([4, 1], 4), ev.encrypt_integer([[2], [4]], 4)
    value, index = call(integer.max_with_index, [a, b, a])
    assert ev.decrypt_integer(value).tolist() == [[4, 2], [4, 4]]
    assert ev.decrypt_integer(index).tolist() == [[0, 1], [0, 1]]


def test_min_with_index_shares_the_comparisons():
    ev = PlaintextSignedEvaluator()
    x = ev.encrypt_integer([9, 4, 7, 4, 8, 6, 5, 12], 8)

    def cost(fn):
        ev.reset_stats()
        fn(ev, x)
        return ev.stats['pbs_calls'], ev.stats['pbs_per_lane']

    minimum, both = cost(integer.min_of), cost(integer.min_with_index)
    # The index needs one bit in round 2 and two in round 3, with at most 2 PBS each.
    assert both[0] == minimum[0] and both[1] <= minimum[1] + 2 * (2 * 1 + 1 * 2)


def test_auto_comparison_uses_the_rotation_widths(monkeypatch):
    ev = PlaintextSignedEvaluator()
    # The widths of the plan are those of the circuit.
    for width in range(1, 18):
        for encoding in ('signed', 'boolean'):
            a = ev.encrypt_integer([1], width, encoding=encoding)
            ev.reset_stats()
            lt_uint(ev, a, a, mode='tree')
            assert tuple(ev.stats['waves']) == integer._compare_tree_widths(width, encoding == 'signed')

    tree, ripple = [7, 3, 1, 1], [1] * 8
    for widths, lanes, waves in (
            ((16, 8), 4, tree), ((16, 8), 5, ripple), ((16, 8), 9, ripple),  # 9 lanes tie
            ((128, 8), 5, tree), ((128, 8), 18, tree), ((128, 8), 128, ripple),
            ((1, 0), 4, tree), ((1, 0), 5, ripple)):
        monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
        a = ev.encrypt_integer(numpy.arange(lanes), 8)
        for mode, expected in (('auto', waves), ('tree', tree), ('ripple', ripple)):
            ev.reset_stats()
            integer.lt(ev, a, a, mode=mode)
            assert ev.stats['waves'] == expected, (widths, lanes, mode)

    # Each round of a reduction counts all its pairs: 8 and 4 pairs of one lane.
    compare, modes = integer.lt, []

    def record(*args, mode, **kwargs):
        modes.append(mode)
        return compare(*args, mode=mode, **kwargs)

    monkeypatch.setattr(integer, 'lt', record)
    vals = numpy.arange(16)[::-1] % 7
    x = ev.encrypt_integer(vals, 8)
    for widths, mode, expected in (
            ((16, 8), 'auto', ['ripple'] * 8 + ['tree'] * 7), ((128, 8), 'auto', ['tree'] * 15),
            ((1, 0), 'auto', ['tree'] * 15), ((16, 8), 'tree', ['tree'] * 15),
            ((128, 8), 'ripple', ['ripple'] * 15)):
        monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
        for target in (ev, ev.batch()):
            modes.clear()
            index = integer.argmin(target, x, mode=mode)
            assert modes == expected
            if target is not ev:
                (index,) = target.run(index)
            assert int(ev.decrypt_integer(index)) == vals.argmin()


def test_minmax_reduction_memory_guard(monkeypatch):
    ev = PlaintextSignedEvaluator()
    x = ev.encrypt_integer(numpy.arange(48).reshape(8, 6), 8, encoding='boolean')
    x.l1_norm = 2
    monkeypatch.setattr(ev, '_bit_capacity', lambda: 384)

    def forbid(*args, **kwargs):
        raise AssertionError('evaluator work started before memory guard')

    monkeypatch.setattr(ev, 'trivial_constant', forbid)
    monkeypatch.setattr(ev, 'copy_bit', forbid)
    monkeypatch.setattr(ev, 'pbs_wave', forbid)
    for fn in (integer.min_of, integer.max_of, integer.argmin, integer.argmax,
               integer.min_with_index, integer.max_with_index):
        with pytest.raises(ValueError, match=r'processes.*smaller batches'):
            fn(ev, x, axis=0)
        with pytest.raises(ValueError, match=r'processes.*smaller batches'):
            fn(ev.batch(), x, axis=0)

    # Singleton and zero-lane paths remain permitted when within capacity.
    monkeypatch.undo()
    monkeypatch.setattr(ev, '_bit_capacity', lambda: 384)
    assert ev.decrypt_integer(integer.min_of(ev, x[:1], axis=0)).shape == (6,)
    assert ev.decrypt_integer(integer.argmin(ev, x[:1], axis=0)).shape == (6,)
    assert ev.decrypt_integer(integer.min_of(ev, x[:, :0], axis=0)).shape == (0,)
    assert ev.decrypt_integer(integer.argmin(ev, x[:, :0], axis=0)).shape == (0,)


def test_invalid_inputs_fail_before_evaluator_work(monkeypatch):
    ev = PlaintextSignedEvaluator()
    vec = ev.encrypt_integer(numpy.arange(8), 8)
    flag = ev.encrypt_bits([True, False])
    pending = integer.add(ev.batch(), vec, 1)
    noisy = ev.encrypt_integer([[1], [2]], 4)
    noisy.l1_norm = 10
    clean = ev.encrypt_integer([[3, 4]], 4)

    def forbid(*args, **kwargs):
        raise AssertionError('evaluator work started on invalid input')

    for name in ('trivial_constant', 'copy_bit', 'linear_comb', 'pbs_wave'):
        monkeypatch.setattr(ev, name, forbid)

    for op in (integer.gt, integer.ge, integer.ne, integer.add):
        with pytest.raises(ValueError, match='Mismatched shapes'):
            op(ev, vec, [1, 2])
    for op in (integer.lt, integer.add):
        with pytest.raises(TypeError, match='only recorded'):
            op(ev, pending, [1, 2])
        with pytest.raises(TypeError, match='only recorded'):
            op(ev, pending, 1)
        with pytest.raises(ValueError, match='bit_width >= 1'):
            op(ev, flag, [1, 2])
    for fn in (integer.min_of, integer.max_of, integer.argmin, integer.argmax,
               integer.min_with_index, integer.max_with_index):
        with pytest.raises(NoiseBudgetExceededError):
            fn(ev, [clean, noisy])


def test_constant_shortcuts_and_backing_fail_before_work(monkeypatch):
    from types import SimpleNamespace
    import veyl_tfhe

    ev = PlaintextSignedEvaluator()
    with veyl_tfhe.Context(api='CPU', rng=veyl_tfhe.DeterministicRNG(23)) as cpu:
        sk = cpu.make_secret_key(security_profile='integer-128')
        host_ct = cpu.encrypt_integer(sk, [4, 1], 8)
        other_sk = cpu.make_secret_key(security_profile='balanced-128')
        wrong_profile = cpu.encrypt_integer(other_sk, [4, 1], 8, allow_unaudited_params=True)

    def forbid(*args, **kwargs):
        raise AssertionError('evaluator work started on invalid input')

    for name in ('trivial_constant', 'copy_bit', 'linear_comb', 'pbs_wave'):
        monkeypatch.setattr(ev, name, forbid)

    # Plaintext evaluator must reject materialized LweSampleArray ciphertexts before work.
    for target in (ev, ev.batch()):
        for fn in (
            lambda e=target: integer.argmin(e, [host_ct]),
            lambda e=target: integer.argmax(e, [host_ct]),
            lambda e=target: integer.min_of(e, [host_ct]),
            lambda e=target: integer.lookup(e, [0], host_ct),
            lambda e=target: integer.lookup(e, host_ct, [6]),
            lambda e=target: integer.shift_left(e, host_ct, 8),
            lambda e=target: integer.shift_left(e, host_ct, 1),
            lambda e=target: integer.shift_right(e, host_ct, 8),
            lambda e=target: integer.rotate_right(e, host_ct, 0),
            lambda e=target: integer.floor_divide(e, host_ct, 1000),
            lambda e=target: integer.divide(e, host_ct, 1000),
            lambda e=target: integer.weighted_sum(e, [host_ct], [0]),
            lambda e=target: integer.gt(e, host_ct, 1),
        ):
            with pytest.raises(TypeError, match='LweSampleArray'):
                fn()

    # NVIDIA SignedIntegerEvaluator._ciphertext must reject host NumPy arrays and wrong GPU devices.
    gpu_ev = object.__new__(integer.SignedIntegerEvaluator)
    gpu_ev.params = veyl_tfhe.VeylParameters(security_profile='integer-128')
    gpu_ev.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    gpu_ev.signed_radius = ev.signed_radius
    gpu_ev.max_gain = ev.max_gain
    gpu_ev._check_open = lambda: None
    gpu_ev._bit_capacity = lambda: 1 << 24
    gpu_ev._rotation_widths = lambda: (1, 0)
    for name in ('trivial_constant', 'copy_bit', 'linear_comb', 'pbs_wave'):
        setattr(gpu_ev, name, forbid)

    plain_x = ev.encrypt_integer([1, 0], 8)
    for target in (gpu_ev, gpu_ev.batch()):
        for operand, exc, pattern in (
            (host_ct, ValueError, 'gpu.load_integer'),
            (wrong_profile, ValueError, 'Mismatched LWE parameters'),
            (plain_x, TypeError, 'Expected LweSampleArray backing data'),
        ):
            for fn in (
                lambda e=target, x=operand: integer.argmin(e, [x]),
                lambda e=target, x=operand: integer.lookup(e, [0], x),
                lambda e=target, x=operand: integer.lookup(e, x, [6]),
                lambda e=target, x=operand: integer.shift_left(e, x, 8),
                lambda e=target, x=operand: integer.shift_left(e, x, 1),
                lambda e=target, x=operand: integer.floor_divide(e, x, 1000),
                lambda e=target, x=operand: integer.divide(e, x, 1000),
                lambda e=target, x=operand: integer.weighted_sum(e, [x], [0]),
            ):
                with pytest.raises(exc, match=pattern):
                    fn()

    # Wrong GPU device ID is rejected on backing arrays.
    wrong_dev_ct = object.__new__(veyl_tfhe.LweSampleArray)
    wrong_dev_ct.params = gpu_ev.params.in_out_params
    wrong_dev_ct.shape_info = SimpleNamespace(shape=(2, 8))
    wrong_dev_ct.a = SimpleNamespace(device=SimpleNamespace(id=1))
    wrong_dev_ct.b = SimpleNamespace(device=SimpleNamespace(id=1))
    wrong_dev_ct.current_variances = SimpleNamespace(device=SimpleNamespace(id=1))
    wrong_dev_ba = BitArray(wrong_dev_ct, Encoding.SIGNED, bit_width=8)
    with pytest.raises(ValueError, match='GPU 1.*GPU 0'):
        gpu_ev._ciphertext(wrong_dev_ba)


def test_minmax_shared_refresh_and_batch_policy(monkeypatch):
    ev = PlaintextSignedEvaluator()
    vals = numpy.arange(48).reshape(8, 6) % 200
    x = ev.encrypt_integer(vals, 8, encoding='boolean')
    x.l1_norm = 2
    ev.reset_stats()
    idx = integer.argmin(ev, x, axis=0)
    assert ev.stats['pbs_per_lane'] <= 224
    numpy.testing.assert_array_equal(ev.decrypt_integer(idx), vals.argmin(axis=0))

    # Execution errors follow one consistent internal-batch policy for n >= 2.
    a = ev.encrypt_integer([[1, 2], [3, 4], [5, 6]], 4)
    for n in (2, 3):
        monkeypatch.setattr(ev, 'pbs_wave', lambda items: (_ for _ in ()).throw(ValueError('boom')))
        with pytest.raises(RuntimeError, match='Batch.run failed') as err:
            integer.min_of(ev, a[:n], axis=0)
        assert isinstance(err.value.__cause__, ValueError)
        monkeypatch.setattr(ev, 'pbs_wave', lambda items: (_ for _ in ()).throw(MemoryError('oom')))
        with pytest.raises(MemoryError, match='oom'):
            integer.min_of(ev, a[:n], axis=0)


def test_sum_circuits():
    ev = PlaintextSignedEvaluator()
    x = ev.encrypt_integer([[200], [255], [1], [2], [3], [4], [5], [6]], 8)
    for width, rotations in ((None, 112), (8, 97)):
        ev.reset_stats()
        integer.sum_of(ev, x, bit_width=width)
        assert ev.stats['pbs_per_lane'] == rotations
    # One operand with a power of two needs no bootstrap in any type.
    ev.reset_stats()
    for signed in (False, True):
        one = ev.encrypt_integer([[5, 7]], 4, signed=signed)
        for width in (None, 2, 6, 64):
            result = integer.weighted_sum(ev, one, [4], bit_width=width)
            assert result.data.shape == (2, width or 6)
    assert ev.stats['waves'] == []


def test_sum_64_bit_limits():
    ev = PlaintextSignedEvaluator()
    top = ev.encrypt_integer([2**63 - 1, 0], 63)
    result = integer.weighted_sum(ev, [top, top], [1, 1], offset=1)
    assert (result.signed, result.bit_width) == (False, 64)
    assert ev.decrypt_integer(result).tolist() == [2**64 - 1, 1]
    result = integer.weighted_sum(ev, [top], [-1], offset=-1)
    assert (result.signed, result.bit_width) == (True, 64)
    assert ev.decrypt_integer(result).tolist() == [-2**63, -1]
    result = integer.weighted_sum(ev, [top], [0], offset=-2**63)
    assert ev.decrypt_integer(result).tolist() == [-2**63] * 2
    for weights, offset in (([1, 1], 2), ([1, 1], -1), ([-1, -1], 0), ([0, 0], 2**64), ([0, 0], -2**63 - 1)):
        with pytest.raises(ValueError, match='bit_width'):
            integer.weighted_sum(ev, [top, top], weights, offset=offset)
        wrapped = integer.weighted_sum(ev, [top, top], weights, offset=offset, bit_width=64)
        assert [v % 2**64 for v in ev.decrypt_integer(wrapped).tolist()] == [
            (sum(weights) * v + offset) % 2**64 for v in (2**63 - 1, 0)]


@pytest.mark.parametrize('out_enc', ['signed', 'boolean'])
@pytest.mark.parametrize('count', [1, 2, 3, 4, 5, 7, 8])
def test_flag_reductions_exhaustive(count, out_enc):
    values = numpy.array(list(itertools.product([False, True], repeat=count)))
    for encoding, norm in (('signed', 1), ('boolean', 1), ('boolean', 2)):
        ev = PlaintextSignedEvaluator()
        flags = ev.encrypt_bits(values, encoding=encoding)
        flags.l1_norm = norm
        numbers = BitArray(flags.data, encoding, l1_norm=norm, bit_width=count, signed=True)
        mixed = [flags[:, i] for i in range(count)]
        mixed[0] = ev.encrypt_bits(values[:, 0])
        for args in ((flags, 1), (flags, -1), (numbers,), (mixed,)):
            result = integer.count_ones(ev, *args, output_encoding=out_enc)
            assert (result.bit_width, result.signed) == (count.bit_length(), False)
            numpy.testing.assert_array_equal(ev.decrypt_integer(result), values.sum(axis=1))
            for op, expected in ((integer.any_of, values.any(axis=1)), (integer.all_of, values.all(axis=1))):
                result = op(ev, *args, output_encoding=out_enc)
                assert result.encoding == out_enc
                numpy.testing.assert_array_equal(ev.decrypt_bits(result), expected)
    wide = integer.all_of(ev, [flags, ev.encrypt_bits([[True]])])
    numpy.testing.assert_array_equal(ev.decrypt_bits(wide), values)


def test_reduction_errors(monkeypatch):
    ev = PlaintextSignedEvaluator()
    x, flags = ev.encrypt_integer([[1, 2, 3]], 4), ev.encrypt_bits([[True, False]])
    reductions = [integer.sum_of, integer.count_ones, integer.any_of, integer.all_of]
    for op in reductions:
        data = x if op is integer.sum_of else flags
        for empty in ([], data[:0]):
            with pytest.raises(ValueError, match='at least one operand'):
                op(ev, empty)
        for axis, error in ((2, ValueError), (-3, ValueError), (True, TypeError), (0.0, TypeError)):
            with pytest.raises(error, match='axis|integer'):
                op(ev, data, axis)
        with pytest.raises(ValueError, match='axis'):
            op(ev, data[0, 0])
        for axis in (1, -1, False):
            with pytest.raises(ValueError, match='axis must be 0'):
                op(ev, [data], axis)
        with pytest.raises(TypeError, match='list of BitArray'):
            op(ev, [data, 1])
    for op in reductions[1:]:
        with pytest.raises(ValueError, match='axis must be 0'):
            op(ev, x, 1)
        with pytest.raises(TypeError, match='not integers'):
            op(ev, [x, x])
        with pytest.raises(ValueError, match='Mismatched shapes'):
            op(ev, [flags, ev.encrypt_bits([True] * 3)])
    with pytest.raises(TypeError, match='integers'):
        integer.sum_of(ev, flags)
    with pytest.raises(ValueError, match='Mismatched shapes'):
        integer.sum_of(ev, [x, x[:, :2]])
    for bad in (True, numpy.True_, 1.0, 0.5, '1', None, numpy.timedelta64(1, 's'), x):
        with pytest.raises(ValueError, match='weight must be a public integer'):
            integer.weighted_sum(ev, x, [bad])
        with pytest.raises(ValueError, match='offset must be a public integer'):
            integer.weighted_sum(ev, x, [1], offset=bad)
    for weights in ([], [1, 2]):
        with pytest.raises(ValueError, match='one for each operand'):
            integer.weighted_sum(ev, x, weights)
    for width in (0, 65, True, 2.0):
        with pytest.raises(ValueError, match='bit_width'):
            integer.sum_of(ev, x, bit_width=width)

    # The limits apply before the operands are unpacked.
    monkeypatch.setattr(ev, 'unpack_bits', None)
    huge = BitArray(numpy.broadcast_to(numpy.int32(SIGNED_THETA), (1 << 40, 8)), 'signed', bit_width=8)
    with pytest.raises(ValueError, match='the limit is 65536'):
        integer.sum_of(ev, huge)
    with pytest.raises(ValueError, match='the limit is 65536'):
        integer.sum_of(ev, huge[:1 << 14])
    with pytest.raises(ValueError, match='device memory'):
        integer.sum_of(ev, [huge, huge])


def _python_division(ev, values, width, signed, divisor, *, encoding='signed', l1_norm=1, out_enc='signed'):
    x = ev.encrypt_integer(values, width, signed=signed, encoding=encoding)
    x.l1_norm = l1_norm
    quotient, remainder = integer.divide(ev, x, divisor, output_encoding=out_enc)
    assert ev.decrypt_integer(remainder).tolist() == [v % divisor for v in values]
    largest = divisor - 1 if signed else min(divisor, 1 << width) - 1
    assert (remainder.signed, remainder.bit_width) == (False, max(1, largest.bit_length()))
    for result in (quotient, integer.floor_divide(ev, x, divisor, output_encoding=out_enc)):
        assert ev.decrypt_integer(result).tolist() == [v // divisor for v in values]
        assert (result.signed, result.bit_width) == (signed, width)
        assert result.encoding == remainder.encoding == out_enc


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('width', [1, 2, 3, 4, 8])
def test_division_exhaustive(width, signed):
    ev = PlaintextSignedEvaluator()
    low = -1 << (width - 1) if signed else 0
    values = list(range(low, low + (1 << width)))
    small = range(1, (1 << width) + 3) if width < 8 else (
        1, 2, 3, 7, 10, 31, 96, 127, 128, 129, 171, 200, 254, 255, 256, 257)
    for i, divisor in enumerate((*small, 1000, 2**40 + 1, 2**63, 2**64 - 1, 2**64)):
        for j, (encoding, norm) in enumerate((('signed', 1), ('boolean', 1), ('boolean', 2))):
            if width < 4 or j == i % 3:
                _python_division(ev, values, width, signed, divisor, encoding=encoding, l1_norm=norm,
                                 out_enc=('signed', 'boolean')[(i + j) % 2])


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('width', [16, 31, 32, 63, 64])
def test_division_wide(width, signed):
    ev, rng = PlaintextSignedEvaluator(), random.Random(width)
    low = -1 << (width - 1) if signed else 0
    high = low + (1 << width) - 1
    half = 1 << (width - 1)
    for divisor in (3, 10, 641, half - 1, half, half + 1, 2 * half - 1, 2**40 + 1, 2**64 - 1,
                    *(rng.getrandbits(rng.randint(2, width)) + 1 for _ in range(4))):
        values = {low, low + 1, -1, 0, 1, high, *(rng.randint(low, high) for _ in range(20))}
        for q in (low // divisor, -1, 0, 1, high // divisor, *(v // divisor for v in tuple(values))):
            values |= {q * divisor - 1, q * divisor, q * divisor + divisor - 1}
        _python_division(ev, [v for v in sorted(values) if low <= v <= high], width, signed, divisor)


def test_division_circuits_and_errors():
    ev = PlaintextSignedEvaluator()
    unsigned, signed = ev.encrypt_integer([[200]], 8), ev.encrypt_integer([[-7]], 8, signed=True)
    for op, rotations in ((integer.divide, 44), (integer.floor_divide, 36)):
        ev.reset_stats()
        op(ev, unsigned, 10)
        assert ev.stats['pbs_per_lane'] == rotations
    ev.reset_stats()
    for x in (unsigned, signed):
        for divisor in (1, 2, 128, 2**20, 2**64):
            integer.divide(ev, x, divisor)
    integer.divide(ev, unsigned, 3**50)
    # The remainder of -7 has 65 bits, but the quotient is -1.
    assert ev.decrypt_integer(integer.floor_divide(ev, signed, 2**64 + 1)).tolist() == [[-1]]
    assert ev.stats['waves'] == []
    with pytest.raises(ValueError, match='use floor_divide'):
        integer.divide(ev, signed, 2**64 + 1)

    for op in (integer.divide, integer.floor_divide):
        for divisor in (True, 2.0, '2', None, [2]):
            with pytest.raises(ValueError, match='divisor must be a public integer'):
                op(ev, unsigned, divisor)
        for divisor in (0, -3):
            with pytest.raises(ValueError, match='must be positive'):
                op(ev, unsigned, divisor)
        for x in (5, ev.encrypt_bits([True])):
            with pytest.raises(TypeError, match='BitArray of integers'):
                op(ev, x, 2)


@pytest.mark.parametrize('table', [
    [0], [7], [-1], [3, 1], [0, 0, 0], [1, 1], [-8, 5, 7], [0, 2**64 - 1, 1], [-2**63, 2**63 - 1, 0, -1],
    [1] * 16, [12, 5, 0, 200, 255, 3, 3, 77, 128, 9, 31, 64, 1, 254, 100, 17], list(range(-9, 10)),
    [(37 * j) % 101 for j in range(33)]])
def test_lookup(table):
    ev = PlaintextSignedEvaluator()
    signed = min(table) < 0
    bits = max(1, max(v.bit_length() if v >= 0 else (~v).bit_length() for v in table) + signed)
    needed = max(1, (len(table) - 1).bit_length())
    for i, width in enumerate((needed, needed + 1, needed + 2, 9, 64)):
        indices = list(range(min(1 << width, 512)))
        # Indices with high bits, and low bits that are in the table.
        indices += [1 << k | j for k in range(needed, width) for j in (0, len(table) - 1)] + [(1 << width) - 1]
        for j, (encoding, norm) in enumerate((('signed', 1), ('boolean', 1), ('boolean', 2))):
            index = ev.encrypt_integer(indices, width, encoding=encoding)
            index.l1_norm = norm
            out_enc = ('signed', 'boolean')[(i + j) % 2]
            result = integer.lookup(ev, table, index, output_encoding=out_enc)
            assert (result.signed, result.bit_width, result.encoding) == (signed, bits, out_enc)
            assert ev.decrypt_integer(result).tolist() == [
                table[v] if v < len(table) else 0 for v in indices]


def test_lookup_circuits_and_errors(monkeypatch):
    ev = PlaintextSignedEvaluator()
    index = ev.encrypt_integer([[1, 9]], 4)
    table = [12, 5, 0, 200, 255, 3, 3, 77, 128, 9, 31, 64, 1, 254, 100, 17]
    assert ev.decrypt_integer(integer.lookup(ev, numpy.array(table, dtype=numpy.uint8), index)).tolist() == [[5, 9]]
    assert ev.stats['pbs_calls'] == 4 and ev.stats['pbs_per_lane'] <= 52
    # A wide index of a short table decodes two bits and compares the others with zero.
    ev.reset_stats()
    integer.lookup(ev, [-8, 5, 7], ev.encrypt_integer([2], 64))
    assert ev.stats['pbs_per_lane'] <= 45

    monkeypatch.setattr(ev, 'unpack_bits', None)
    with pytest.raises(ValueError, match='at least one entry'):
        integer.lookup(ev, [], index)
    for entry in (True, 1.0, None, '1', [1], numpy.array([1, 2])):
        with pytest.raises(ValueError, match='entry must be a public integer'):
            integer.lookup(ev, [1, entry], index)
    for entries in ([2**64], [-1, 2**63], [-2**63 - 1]):
        with pytest.raises(ValueError, match='65 bits'):
            integer.lookup(ev, entries, index)
    with pytest.raises(ValueError, match='reaches only 16'):
        integer.lookup(ev, [0] * 17, index)
    with pytest.raises(ValueError, match='index must be unsigned'):
        integer.lookup(ev, [1], replace(index, signed=True))
    with pytest.raises(TypeError, match='public integers'):
        integer.lookup(ev, _host_ciphertext((2, 4)), index)
    with pytest.raises(TypeError, match='BitArray of integers'):
        integer.lookup(ev, [1, 2], 1)
    # The limits apply before anything is built.
    wide = BitArray(numpy.broadcast_to(numpy.int32(SIGNED_THETA), (1 << 26, 32)), 'signed', bit_width=32)
    with pytest.raises(ValueError, match='the limit is 65536'):
        integer.lookup(ev, range(1 << 31), wide)
    with pytest.raises(ValueError, match='terms for each result, but the limit is 65536'):
        integer.lookup(ev, range(1 << 15), wide)
    with pytest.raises(ValueError, match='device memory'):
        integer.lookup(ev, range(64), wide)


def test_lookup_simple_columns_exhaustive_and_mixed():
    from benchmarks.estimate_noise import TraceEvaluator

    ev = TraceEvaluator(2048)

    def check_table(table, widths, enc_norms=(('signed', 1), ('boolean', 1), ('boolean', 2), ('signed', 2))):
        signed = min(table) < 0
        bits = max(1, max(v.bit_length() if v >= 0 else (~v).bit_length() for v in table) + signed)
        needed = max(1, (len(table) - 1).bit_length())
        for w in widths:
            indices = list(range(min(1 << w, 64)))
            indices += [1 << k | j for k in range(needed, w) for j in (0, len(table) - 1)]
            if (1 << w) - 1 not in indices:
                indices.append((1 << w) - 1)
            expected = [table[v] if v < len(table) else 0 for v in indices]
            for enc, norm in enc_norms:
                for out_enc in ('signed', 'boolean'):
                    idx = ev.encrypt_integer(indices, w, encoding=enc)
                    idx.l1_norm = norm
                    res = integer.lookup(ev, table, idx, output_encoding=out_enc)
                    assert (res.signed, res.bit_width, res.encoding) == (signed, bits, out_enc)
                    assert res.l1_norm <= 1
                    assert not numpy.shares_memory(res.data, idx.data)
                    assert ev.decrypt_integer(res).tolist() == expected
                    # Batch execution matches direct execution.
                    b = ev.batch()
                    (bres,) = b.run(integer.lookup(b, table, idx, output_encoding=out_enc))
                    assert (bres.signed, bres.bit_width, bres.encoding, bres.l1_norm) == (
                        res.signed, res.bit_width, res.encoding, res.l1_norm)
                    assert ev.decrypt_integer(bres).tolist() == expected

    # All 16 2-variable Boolean functions packed as 16 output columns of a 4-entry table,
    # plus a zero-padded 3-entry table and non-adjacent bit pairs in a 16-entry table.
    all_16_tt = [sum(((fn >> v) & 1) << fn for fn in range(16)) for v in range(4)]
    check_table(all_16_tt, (2, 3, 4, 5, 8))
    check_table(all_16_tt[:3], (2, 3, 4, 5, 8))

    # Width-1 index with 1-entry and 2-entry tables (signed and unsigned, all encodings & norms).
    for tbl in ([0], [1], [-1], [7], [0, 1], [1, 0], [0, 3], [3, 1], [-1, 0]):
        check_table(tbl, (1, 2, 3, 5))

    # Bit permutations: identity, bit-reversal, swap+complement, and non-adjacent 2-bit gates.
    bit_rev4 = [int(f'{v:04b}'[::-1], 2) for v in range(16)]
    swap_inv4 = [(((v >> 2) & 3) | ((~v & 3) << 2)) for v in range(16)]
    check_table(bit_rev4, (4, 5, 6, 8))
    check_table(swap_inv4, (4, 5, 6))

    # Mixed simple (0, 1, and all 2-bit gate kinds) + general (>=3-bit) columns, both exact and zero-padded.
    gen_col = [12, 5, 0, 200, 255, 3, 3, 77, 128, 9, 31, 64, 1, 254, 100, 17]
    mixed_table = []
    for v in range(16):
        b0, b1, b2, b3 = ((v >> k) & 1 for k in range(4))
        cols = [
            0, 1, b2, 1 - b3, b0 ^ b2, 1 - (b0 ^ b2),
            b1 & b3, b1 | b3, (1 - b0) & b1, b2 | (1 - b3),
            gen_col[v] & 1, (gen_col[v] >> 2) & 1,
        ]
        mixed_table.append(sum(bit << k for k, bit in enumerate(cols)))
    check_table(mixed_table, (4, 5, 6, 8), enc_norms=(('signed', 1), ('boolean', 1), ('boolean', 2)))
    check_table(mixed_table[:13], (4, 5, 6), enc_norms=(('signed', 1), ('boolean', 1), ('boolean', 2)))
    # Signed mixed table (negative entries).
    signed_mixed = [val - (1 << 11) if (v & 1) else val for v, val in enumerate(mixed_table)]
    check_table(signed_mixed, (4, 5, 7), enc_norms=(('signed', 1), ('boolean', 1)))

    # Verify circuit savings on simple tables.
    plain = PlaintextSignedEvaluator()
    for enc in ('signed', 'boolean'):
        idx4 = plain.encrypt_integer(list(range(16)), 4, encoding=enc)
        plain.reset_stats()
        out = integer.lookup(plain, bit_rev4, idx4, output_encoding=enc)
        assert plain.stats['pbs_per_lane'] == 0 and plain.stats['waves'] == []
        assert not numpy.shares_memory(out.data, idx4.data)
        assert plain.decrypt_integer(out).tolist() == bit_rev4

        other = 'boolean' if enc == 'signed' else 'signed'
        plain.reset_stats()
        out2 = integer.lookup(plain, bit_rev4, idx4, output_encoding=other)
        assert plain.stats['pbs_calls'] == 1 and plain.stats['pbs_per_lane'] == 4
        assert plain.decrypt_integer(out2).tolist() == bit_rev4

        idx2 = plain.encrypt_integer([0, 1, 2, 3], 2, encoding=enc)
        plain.reset_stats()
        pop2 = integer.lookup(plain, [0, 1, 1, 2], idx2, output_encoding=other)
        assert plain.stats['pbs_calls'] == 1 and plain.stats['pbs_per_lane'] == 2
        assert plain.decrypt_integer(pop2).tolist() == [0, 1, 1, 2]

    plain.reset_stats()
    integer.lookup(plain, [-8, 5, 7], plain.encrypt_integer([2], 64))
    assert plain.stats['pbs_per_lane'] <= 36

    plain.reset_stats()
    res_b1 = integer.lookup(plain, [1], plain.encrypt_integer([0, 1, 128], 8, encoding='boolean'))
    assert plain.decrypt_integer(res_b1).tolist() == [1, 0, 0]
    assert plain.stats['pbs_per_lane'] <= 6


def test_reductions_count_the_result_and_the_high_index_bits(monkeypatch):
    monkeypatch.setattr(PlaintextSignedEvaluator, '_bit_capacity', lambda self: 8)
    ev = PlaintextSignedEvaluator()
    column, row = ev.encrypt_integer([[1], [0]], 1), ev.encrypt_integer([[0, 1]], 1)
    index = ev.encrypt_integer([0, 1, 2], 8)
    for e in (ev, ev.batch()):
        for call in (lambda: integer.weighted_sum(e, [column, row], [0, 0], bit_width=64),
                     lambda: integer.weighted_sum(e, [column], [1], bit_width=64),
                     lambda: integer.lookup(e, [1], index)):
            with pytest.raises(ValueError, match='device memory'):
                call()
    assert ev.stats['pbs_calls'] == 0


def test_integer_arguments_reject_other_types():
    ev = PlaintextSignedEvaluator()
    x, time_step = ev.encrypt_uint([1], 4), numpy.timedelta64(2, 'ns')
    for call in (lambda: integer.sum_of(ev, [x], 0.0), lambda: integer.any_of(ev, x, numpy.array([0])),
                 lambda: integer.shift_left(ev, x, time_step), lambda: integer.cast(ev, x, time_step),
                 lambda: BitArray(x.data, x.encoding, time_step, 4), lambda: BitArray(x.data, x.encoding, 1, time_step)):
        with pytest.raises((TypeError, ValueError)):
            call()
    huge = BitArray(x.data, x.encoding, 10**160, 4)
    for e in (ev, ev.batch()):
        with pytest.raises(NoiseBudgetExceededError):
            integer.add(e, huge, huge)


# ---------------------------------------------------------------------------
# Encrypted shifts and rotations
# ---------------------------------------------------------------------------


def _ref_shift_rotate(op_name, value, amount, width, signed):
    mask = (1 << width) - 1
    if op_name == 'shift_left':
        raw = 0 if amount >= width else (value << amount) & mask
        return _wrap([raw], width)[0] if signed else raw
    if op_name == 'shift_right':
        if amount >= width:
            return -1 if signed and value < 0 else 0
        return value >> amount
    r = amount % width
    raw = value & mask
    if op_name == 'rotate_left':
        rot = ((raw << r) | (raw >> (width - r))) & mask if r else raw
    else:
        rot = ((raw >> r) | (raw << (width - r))) & mask if r else raw
    return _wrap([rot], width)[0] if signed else rot


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('width, amt_width', [(1, 1), (1, 3), (3, 3), (3, 4), (4, 2), (4, 4), (5, 4)])
def test_encrypted_shifts_exhaustive(width, amt_width, signed):
    ev = PlaintextSignedEvaluator()
    low = -1 << (width - 1) if signed else 0
    xs = list(range(low, low + (1 << width)))
    amts = list(range(1 << amt_width))
    x_vals, a_vals = zip(*itertools.product(xs, amts))
    x = ev.encrypt_integer(x_vals, width, signed=signed)
    amt = ev.encrypt_integer(a_vals, amt_width)
    for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
        op = getattr(integer, name)
        res = op(ev, x, amt)
        assert (res.bit_width, res.signed, res.encoding) == (width, signed, Encoding.SIGNED)
        expected = [_ref_shift_rotate(name, v, a, width, signed) for v, a in zip(x_vals, a_vals)]
        assert ev.decrypt_integer(res).tolist() == expected


def test_encrypted_shifts_shapes_aliases_widths_and_chaining():
    ev = PlaintextSignedEvaluator()
    # Prototype fault: 1-bit rotate of shape (2, 1) by amounts of shape (3,) must return (2, 3).
    for signed in (False, True):
        x1 = ev.encrypt_integer([[0], [-1 if signed else 1]], 1, signed=signed)
        a1 = ev.encrypt_integer([0, 1, 2], 2)
        for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
            res = getattr(integer, name)(ev, x1, a1)
            assert res.batch_shape == (2, 3) and res.signed is signed and res.bit_width == 1
            x_arr = numpy.array([[0], [-1 if signed else 1]])
            a_arr = numpy.array([0, 1, 2])
            xb, ab = numpy.broadcast_arrays(x_arr, a_arr)
            expected = numpy.vectorize(
                lambda v, a: _ref_shift_rotate(name, int(v), int(a), 1, signed))(xb, ab)
            numpy.testing.assert_array_equal(ev.decrypt_integer(res), expected)

    # Broadcasting, same object (x is amount), mixed encodings / l1_norm=2, and chaining.
    x = ev.encrypt_integer([[0, 5, 13], [7, 15, 2]], 4, encoding='boolean')
    x.l1_norm = 2
    for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
        op = getattr(integer, name)
        same = op(ev, x, x)
        assert same.encoding is Encoding.BOOLEAN and same.l1_norm == 1
        vals = numpy.array([[0, 5, 13], [7, 15, 2]])
        expected = numpy.vectorize(lambda v: _ref_shift_rotate(name, int(v), int(v), 4, False))(vals)
        numpy.testing.assert_array_equal(ev.decrypt_integer(same), expected)
        # Use result again as both data and shift amount.
        chained = op(ev, same, same, output_encoding='signed')
        assert chained.encoding is Encoding.SIGNED
        expected2 = numpy.vectorize(
            lambda v: _ref_shift_rotate(name, int(v), int(v), 4, False))(expected)
        numpy.testing.assert_array_equal(ev.decrypt_integer(chained), expected2)

    # Wide 8, 16, 32, 64 bits (including non-power-of-two width 6 and 64-bit amounts).
    rng = random.Random(2026)
    for width, amt_width, signed in ((6, 8, True), (8, 8, True), (16, 5, False), (32, 7, True), (64, 64, True), (64, 64, False)):
        low = -1 << (width - 1) if signed else 0
        high = low + (1 << width) - 1
        xs = [low, low + 1, -1 if signed else 0, 0, 1, high] + [rng.randint(low, high) for _ in range(4)]
        amts = [0, 1, width - 1, width, width + 1, (1 << amt_width) - 1] + [
            rng.randint(0, min((1 << amt_width) - 1, 2 * width)) for _ in range(4)]
        x_ct = ev.encrypt_integer(xs, width, signed=signed)
        a_ct = ev.encrypt_integer(amts, amt_width)
        for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
            res = getattr(integer, name)(ev, x_ct, a_ct)
            expected = [_ref_shift_rotate(name, v, a, width, signed) for v, a in zip(xs, amts)]
            assert ev.decrypt_integer(res).tolist() == expected


def test_encrypted_shifts_errors():
    ev = PlaintextSignedEvaluator()
    x = ev.encrypt_integer([[1], [2]], 4, signed=True)
    bad_shape = ev.encrypt_integer([[1, 2], [3, 4], [5, 6]], 4)
    flag = ev.encrypt_bits([True])
    for op in (integer.shift_left, integer.shift_right, integer.rotate_left, integer.rotate_right):
        with pytest.raises(ValueError, match='unsigned'):
            op(ev, x, x)
        with pytest.raises(ValueError, match='shift amount'):
            op(ev, x, flag)
        with pytest.raises(ValueError, match='Mismatched shapes'):
            op(ev, x, bad_shape)
        with pytest.raises(ValueError, match='Unknown encoding'):
            op(ev, x, 1, output_encoding='invalid')


def test_encrypted_shifts_gpu_overlap_and_edge_cases(monkeypatch):
    from benchmarks.estimate_noise import TraceEvaluator

    def device_steps(ws, lanes, sms, small):
        return sum(0.5 if lanes * w <= small else math.ceil(lanes * w / sms) for w in ws)

    # 8-bit signed right shift with amount width >= 8 overlaps high-bit checks on small GPU batches.
    ev = TraceEvaluator(2048)
    for amt_width in (8, 9, 12, 16):
        xs_full = [-128, -65, -1, 0, 1, 42, 127, -17, -99, 88, 3, -4, 15, -120, 64, -64]
        amts_full = [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 127, 255, (1 << amt_width) - 1, 5, 6, 31]
        for lanes in (1, 2, 4, 8, 16):
            xs, amts = xs_full[:lanes], amts_full[:lanes]
            expected = [_ref_shift_rotate('shift_right', v, a, 8, True) for v, a in zip(xs, amts)]
            x = ev.encrypt_integer(xs, 8, signed=True)
            amt = ev.encrypt_integer(amts, amt_width)

            monkeypatch.setattr(ev, '_rotation_widths', lambda: (1, 0))
            ev.reset_stats()
            cpu_res = integer.shift_right(ev, x, amt)
            cpu_stats = ev.stats_snapshot()
            assert ev.decrypt_integer(cpu_res).tolist() == expected

            monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
            ev.reset_stats()
            gpu_res = integer.shift_right(ev, x, amt)
            gpu_stats = ev.stats_snapshot()
            assert ev.decrypt_integer(gpu_res).tolist() == expected
            assert gpu_stats['pbs_per_lane'] == cpu_stats['pbs_per_lane']

            if lanes < 16:
                assert gpu_stats['pbs_calls'] < cpu_stats['pbs_calls']
                assert (device_steps(gpu_stats['waves'], lanes, 16, 8)
                        < device_steps(cpu_stats['waves'], lanes, 16, 8))
                if amt_width == 8:
                    assert gpu_stats['pbs_calls'] == 7 and cpu_stats['pbs_calls'] == 10
            else:
                assert gpu_stats['waves'] == cpu_stats['waves']

            # Batch matches direct execution regardless of evaluator rotation widths.
            b = ev.batch()
            (b_res,) = b.run(integer.shift_right(b, x, amt))
            assert ev.decrypt_integer(b_res).tolist() == expected

    # Also verify unsigned shift_left and shift_right overlap on small GPU batches without extra PBS.
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    x8 = ev.encrypt_integer([0xA5], 8)
    a8 = ev.encrypt_integer([9], 8)
    for op_name in ('shift_left', 'shift_right'):
        ev.reset_stats()
        res = getattr(integer, op_name)(ev, x8, a8)
        assert ev.decrypt_integer(res).tolist() == [_ref_shift_rotate(op_name, 0xA5, 9, 8, False)]
        assert ev.stats['pbs_calls'] == 7 and device_steps(ev.stats['waves'], 1, 16, 8) == 3.5

    # Exhaustive small widths, aliasing, width-1, and mixed encodings under GPU rotation widths.
    for width, amt_width in ((1, 1), (1, 3), (2, 4), (3, 5), (4, 6)):
        for signed in (False, True):
            low = -1 << (width - 1) if signed else 0
            xs = list(range(low, low + (1 << width)))
            amts = list(range(1 << amt_width))
            x_vals, a_vals = zip(*itertools.product(xs, amts))
            n = len(x_vals)
            monkeypatch.setattr(ev, '_rotation_widths', lambda n=n: (16 * n, 8 * n))
            for x_enc, a_enc, out_enc, norm in (
                ('signed', 'boolean', 'boolean', 1),
                ('boolean', 'signed', 'signed', 1),
                ('boolean', 'boolean', 'signed', 2),
            ):
                x = ev.encrypt_integer(x_vals, width, signed=signed, encoding=x_enc)
                amt = ev.encrypt_integer(a_vals, amt_width, encoding=a_enc)
                if x_enc == 'boolean':
                    x.l1_norm = norm
                if a_enc == 'boolean':
                    amt.l1_norm = norm
                for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
                    res = getattr(integer, name)(ev, x, amt, output_encoding=out_enc)
                    assert (res.bit_width, res.signed, res.encoding) == (width, signed, out_enc)
                    assert not numpy.shares_memory(res.data, x.data)
                    expected = [_ref_shift_rotate(name, v, a, width, signed) for v, a in zip(x_vals, a_vals)]
                    assert ev.decrypt_integer(res).tolist() == expected

    # Aliasing (x is amount) across widths 1, 2, 4, 8 and width-1 default encoding under GPU widths.
    for width in (1, 2, 4, 8):
        vals = list(range(min(1 << width, 16)))
        n = len(vals)
        monkeypatch.setattr(ev, '_rotation_widths', lambda n=n: (16 * n, 8 * n))
        for enc in ('signed', 'boolean'):
            x = ev.encrypt_integer(vals, width, encoding=enc)
            for name in ('shift_left', 'shift_right', 'rotate_left', 'rotate_right'):
                res = getattr(integer, name)(ev, x, x)
                assert res.encoding is Encoding(enc) and res.l1_norm <= 1
                assert not numpy.shares_memory(res.data, x.data)
                expected = [_ref_shift_rotate(name, v, v, width, False) for v in vals]
                assert ev.decrypt_integer(res).tolist() == expected


# ---------------------------------------------------------------------------
# Encrypted table lookup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('size, idx_width, val_width', [
    (1, 1, 1), (1, 3, 4), (2, 1, 4), (3, 2, 4), (5, 4, 3), (8, 3, 4), (5, 64, 64)])
def test_encrypted_lookup_exhaustive(size, idx_width, val_width, signed):
    ev = PlaintextSignedEvaluator()
    rng = random.Random(size * 100 + idx_width * 10 + val_width + int(signed))
    low = -1 << (val_width - 1) if signed else 0
    high = low + (1 << val_width) - 1
    entries = [low, high, 0, -1 if signed else 1][:size]
    while len(entries) < size:
        entries.append(rng.randint(low, high))
    if idx_width <= 4:
        indices = list(range(1 << idx_width))
    else:
        needed = max(1, (size - 1).bit_length())
        indices = list(range(min(size + 3, 16))) + [1 << k | j for k in (needed, idx_width - 1) for j in (0, size - 1)]
        indices.append((1 << idx_width) - 1)
    expected = [entries[i] if i < size else 0 for i in indices]

    table = ev.encrypt_integer(entries, val_width, signed=signed)
    index = ev.encrypt_integer(indices, idx_width)
    for out_enc in ('signed', 'boolean'):
        res = integer.lookup(ev, table, index, output_encoding=out_enc)
        assert (res.bit_width, res.signed, res.encoding) == (val_width, signed, out_enc)
        assert ev.decrypt_integer(res).tolist() == expected
        # Public index into encrypted table matches encrypted index.
        pub_res = integer.lookup(ev, table, indices, output_encoding=out_enc)
        assert (pub_res.bit_width, pub_res.signed, pub_res.encoding) == (val_width, signed, out_enc)
        assert ev.decrypt_integer(pub_res).tolist() == expected


def test_encrypted_lookup_broadcast_alias_public_and_chaining():
    ev = PlaintextSignedEvaluator()
    # Leading table batch axes (2, 1, 4) broadcast with index (3,) -> (2, 3).
    vals = numpy.array([[[-8, 3, 7, -1]], [[5, -2, 0, 4]]])
    idx_vals = numpy.array([0, 2, 5])
    table = ev.encrypt_integer(vals, 4, signed=True, encoding='boolean')
    table.l1_norm = 2
    idx = ev.encrypt_integer(idx_vals, 3, encoding='boolean')
    idx.l1_norm = 2
    expected = numpy.array([[-8, 7, 0], [5, 0, 0]])
    for query in (idx, idx_vals):
        res = integer.lookup(ev, table, query)
        assert res.batch_shape == (2, 3) and res.signed and res.bit_width == 4
        numpy.testing.assert_array_equal(ev.decrypt_integer(res), expected)

    # Scalar public index (in range and out of range) uses zero bootstraps when encoding matches.
    ev.reset_stats()
    table_s = ev.encrypt_integer(vals, 4, signed=True)
    in_r = integer.lookup(ev, table_s, 1)
    out_r = integer.lookup(ev, table_s, 10)
    assert ev.stats['waves'] == []
    numpy.testing.assert_array_equal(ev.decrypt_integer(in_r), [[3], [-2]])
    numpy.testing.assert_array_equal(ev.decrypt_integer(out_r), [[0], [0]])

    # Both operands the same object: x[x[i]], then chained again.
    arr = numpy.array([2, 0, 4, 1])
    x = ev.encrypt_integer(arr, 4)
    first = integer.lookup(ev, x, x)
    numpy.testing.assert_array_equal(ev.decrypt_integer(first), [4, 2, 0, 0])
    second = integer.lookup(ev, x, first)
    numpy.testing.assert_array_equal(ev.decrypt_integer(second), [0, 4, 2, 2])


def test_encrypted_lookup_errors_and_limits(monkeypatch):
    ev = PlaintextSignedEvaluator()
    table = ev.encrypt_integer([10, 20, 30], 8)
    idx = ev.encrypt_integer([0, 1], 4)

    # Wide public indices and empty list succeed.
    assert ev.decrypt_integer(integer.lookup(ev, table, [0, 2**100])).tolist() == [10, 0]
    assert ev.decrypt_integer(integer.lookup(ev, table, [])).shape == (0,)

    # Empty table, 0D table, signed index, flag table, bad public index (incl. mixed bool), shapes.
    with pytest.raises(ValueError, match='at least one entry'):
        integer.lookup(ev, table[:0], idx)
    with pytest.raises(ValueError, match='batch axis'):
        integer.lookup(ev, table[0], 0)
    with pytest.raises(ValueError, match='index must be unsigned'):
        integer.lookup(ev, table, integer.cast(ev, idx, signed=True))
    with pytest.raises(TypeError, match='BitArray of integers'):
        integer.lookup(ev, ev.encrypt_bits([True, False]), idx)
    for bad_idx in (-1, [-1, 0], True, 1.5, '0', [False, 1], [1, True], (False, 1),
                    (1, True), [numpy.int32(1), numpy.bool_(False)], [[1, False]]):
        with pytest.raises(ValueError):
            integer.lookup(ev, table, bad_idx)
    table2d = ev.encrypt_integer([[1, 2], [3, 4]], 4)
    with pytest.raises(ValueError, match='Mismatched shapes'):
        integer.lookup(ev, table2d, ev.encrypt_integer([0, 1, 0], 2))

    # Limits and shape errors checked before unpacking/allocation; unreachable entries rejected.
    monkeypatch.setattr(ev, 'unpack_bits', None)
    monkeypatch.setattr(ev, 'trivial_constant', None)
    with pytest.raises(ValueError, match='Mismatched shapes'):
        integer.lookup(ev, table2d, [0, 1, 0])
    with pytest.raises(ValueError, match='reaches only 2'):
        integer.lookup(ev, table, ev.encrypt_integer([0], 1))
    huge_table = BitArray(numpy.broadcast_to(numpy.int32(SIGNED_THETA), (1 << 15, 4)), 'signed', bit_width=4)
    wide_idx = ev.encrypt_integer([0], 16)
    with pytest.raises(ValueError, match='limit is 65536'):
        integer.lookup(ev, huge_table, wide_idx)
    monkeypatch.setattr(PlaintextSignedEvaluator, '_bit_capacity', lambda self: 16)
    with pytest.raises(ValueError, match='device memory'):
        integer.lookup(ev, table, idx)


# ---------------------------------------------------------------------------
# Encrypted division
# ---------------------------------------------------------------------------


def _ref_divmod(a, b, width, signed):
    if b == 0:
        return (-1 if signed else (1 << width) - 1), a
    q, r = divmod(a, b)
    if signed:
        q = _wrap([q], width)[0]
    return q, r


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('width', [1, 2, 3, 4])
def test_encrypted_division_exhaustive(width, signed):
    ev = PlaintextSignedEvaluator()
    low = -1 << (width - 1) if signed else 0
    vals = list(range(low, low + (1 << width)))
    xs, ds = zip(*itertools.product(vals, vals))
    x = ev.encrypt_integer(xs, width, signed=signed)
    d = ev.encrypt_integer(ds, width, signed=signed)
    for out_enc in ('signed', 'boolean'):
        q, r = integer.divide(ev, x, d, output_encoding=out_enc)
        fq = integer.floor_divide(ev, x, d, output_encoding=out_enc)
        for arr in (q, r, fq):
            assert (arr.bit_width, arr.signed, arr.encoding) == (width, signed, out_enc)
        expected = [_ref_divmod(a, b, width, signed) for a, b in zip(xs, ds)]
        exp_q, exp_r = [p[0] for p in expected], [p[1] for p in expected]
        assert ev.decrypt_integer(q).tolist() == exp_q
        assert ev.decrypt_integer(r).tolist() == exp_r
        assert ev.decrypt_integer(fq).tolist() == exp_q
        # Identity: q * d + r == x (mod 2**width), including d == 0 and MIN_INT // -1.
        rebuilt = integer.add(ev, integer.mul(ev, q, d), r)
        assert ev.decrypt_integer(rebuilt).tolist() == list(xs)


@pytest.mark.parametrize('signed', [False, True])
@pytest.mark.parametrize('width', [8, 16, 32, 64])
def test_encrypted_division_wide(width, signed):
    ev, rng = PlaintextSignedEvaluator(), random.Random(width * 10 + int(signed))
    low = -1 << (width - 1) if signed else 0
    high = low + (1 << width) - 1
    edges = [low, low + 1, -1 if signed else 0, 0, 1, high]
    pairs = [(a, b) for a in edges[:4] for b in (0, 1, -1 if signed else high, low)]
    pairs += [(rng.randint(low, high), rng.randint(low, high)) for _ in range(12)]
    xs, ds = zip(*pairs)
    x = ev.encrypt_integer(xs, width, signed=signed)
    d = ev.encrypt_integer(ds, width, signed=signed)
    q, r = integer.divide(ev, x, d)
    fq = integer.floor_divide(ev, x, d)
    expected = [_ref_divmod(a, b, width, signed) for a, b in pairs]
    assert ev.decrypt_integer(q).tolist() == [p[0] for p in expected]
    assert ev.decrypt_integer(r).tolist() == [p[1] for p in expected]
    assert ev.decrypt_integer(fq).tolist() == [p[0] for p in expected]


def test_encrypted_division_broadcast_alias_public_and_errors():
    ev = PlaintextSignedEvaluator()
    # Broadcasting (2, 1) with (3,) -> (2, 3), mixed encodings and l1_norm=2.
    xs = numpy.array([[-128], [7]])
    ds = numpy.array([0, -3, 10])
    x = ev.encrypt_integer(xs, 8, signed=True, encoding='boolean')
    x.l1_norm = 2
    d = ev.encrypt_integer(ds, 8, signed=True)
    q, r = integer.divide(ev, x, d)
    assert q.batch_shape == r.batch_shape == (2, 3)
    xb, db = numpy.broadcast_arrays(xs, ds)
    for i in range(2):
        for j in range(3):
            eq, er = _ref_divmod(int(xb[i, j]), int(db[i, j]), 8, True)
            assert int(ev.decrypt_integer(q)[i, j]) == eq
            assert int(ev.decrypt_integer(r)[i, j]) == er

    # Public dividend with encrypted divisor.
    pq, pr = integer.divide(ev, -7, d)
    assert ev.decrypt_integer(pq).tolist() == [-1, 2, -1]
    assert ev.decrypt_integer(pr).tolist() == [-7, -1, 3]
    assert ev.decrypt_integer(integer.floor_divide(ev, -7, d)).tolist() == [-1, 2, -1]

    # Same object (x is divisor) and result reused as input.
    same_q, same_r = integer.divide(ev, d, d)
    assert ev.decrypt_integer(same_q).tolist() == [-1, 1, 1]
    assert ev.decrypt_integer(same_r).tolist() == [0, 0, 0]
    again = integer.floor_divide(ev, x, integer.add(ev, same_q, 4))
    assert again.batch_shape == (2, 3)
    assert ev.decrypt_integer(again).tolist() == [[-43, -26, -26], [2, 1, 1]]

    # Zero-divisor guard pattern using integer.eq.
    is_zero = integer.eq(ev, d, 0)
    safe_q = integer.select(ev, is_zero, 0, q)
    assert ev.decrypt_integer(safe_q)[:, 0].tolist() == [0, 0]

    # Errors: mixed sign, mismatched width, mismatched shape, flag operand.
    u = ev.encrypt_integer([1, 2, 3], 8)
    narrow = ev.encrypt_integer([1, 2, 3], 4, signed=True)
    for op in (integer.divide, integer.floor_divide):
        with pytest.raises(ValueError, match='use cast'):
            op(ev, d, u)
        with pytest.raises(ValueError, match='use cast'):
            op(ev, u, d)
        with pytest.raises(ValueError, match='Mismatched bit_width'):
            op(ev, d, narrow)
        with pytest.raises(ValueError, match='Mismatched shapes'):
            op(ev, d, ev.encrypt_integer([1, 2], 8, signed=True))
        with pytest.raises(ValueError, match='bit_width >= 1'):
            op(ev, ev.encrypt_bits([True]), ev.encrypt_bits([True]))


def test_invalid_encrypted_operands_fail_before_work(monkeypatch):
    ev = PlaintextSignedEvaluator()
    d2 = ev.encrypt_integer([1, 2], 4)
    flag = ev.encrypt_bits([True, False])
    valid_lwe_scalar = BitArray(_host_ciphertext((4,)), 'signed', bit_width=4)
    valid_bool_table = BitArray(_host_ciphertext((3, 4)), 'boolean', bit_width=4)
    bad_plaintext = ev.encrypt_integer([1, 2], 4)

    def trap(*args, **kwargs):
        raise AssertionError("device work before operand validation")

    for name in ('trivial_constant', 'copy_bit', 'linear_comb', 'pbs_wave'):
        monkeypatch.setattr(ev, name, trap)

    for op in (integer.divide, integer.floor_divide):
        with pytest.raises(ValueError, match='Mismatched shapes'):
            op(ev, [0, 1, 2], d2)
        with pytest.raises(ValueError, match='bit_width >= 1'):
            op(ev, 0, flag)

    # Simulate SignedIntegerEvaluator._ciphertext rejecting plaintext-backed BitArrays.
    monkeypatch.setattr(ev, '_ciphertext', lambda arr: arr.to_lwe(), raising=False)
    for op in (integer.divide, integer.floor_divide):
        with pytest.raises(TypeError, match='LweSampleArray'):
            op(ev, valid_lwe_scalar, bad_plaintext)
    with pytest.raises(TypeError, match='LweSampleArray'):
        integer.lookup(ev, valid_bool_table, bad_plaintext)


def test_prefix_add_sub_negative_absolute_and_planner(monkeypatch):
    ev = PlaintextSignedEvaluator()

    # Exhaustive check over all ordered pairs at widths 1..4 via rotated vectors with scaled
    # device widths so every pair exercises the single-lane prefix schedule.
    for width in (1, 2, 3, 4):
        mod = 1 << width
        monkeypatch.setattr(ev, '_rotation_widths', lambda m=mod: (16 * m, 8 * m))
        for signed in (False, True):
            lo = -(1 << (width - 1)) if signed else 0
            vals = list(range(lo, lo + mod))
            wrap = (lambda v: ((v - lo) % mod) + lo) if signed else (lambda v: v % mod)
            for enc, norm in (('signed', 1), ('boolean', 1), ('boolean', 2)):
                for out_enc in ('signed', 'boolean'):
                    a = ev.encrypt_integer(vals, width, signed=signed, encoding=enc)
                    a.l1_norm = norm
                    assert ev.decrypt_integer(integer.negative(ev, a, output_encoding=out_enc)).tolist() == [
                        wrap(-x) for x in vals]
                    abs_res = integer.absolute(ev, a, output_encoding=out_enc)
                    assert not abs_res.signed and abs_res.encoding == out_enc
                    assert ev.decrypt_integer(abs_res).tolist() == [abs(x) for x in vals]
                    for shift in range(mod):
                        rot = vals[shift:] + vals[:shift]
                        b = ev.encrypt_integer(rot, width, signed=signed, encoding=enc)
                        b.l1_norm = norm
                        assert ev.decrypt_integer(integer.add(ev, a, b, output_encoding=out_enc)).tolist() == [
                            wrap(x + y) for x, y in zip(vals, rot)]
                        assert ev.decrypt_integer(integer.sub(ev, a, b, output_encoding=out_enc)).tolist() == [
                            wrap(x - y) for x, y in zip(vals, rot)]
                    for k in (vals[0], vals[len(vals) // 2], vals[-1]):
                        assert ev.decrypt_integer(integer.add(ev, a, k, output_encoding=out_enc)).tolist() == [
                            wrap(x + k) for x in vals]
                        assert ev.decrypt_integer(integer.sub(ev, k, a, output_encoding=out_enc)).tolist() == [
                            wrap(k - x) for x in vals]

    # Random and edge values at 8, 16, 32 and 64 bits (batch 1 and 2 on (16, 8)).
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    rng = random.Random(202609)
    for width in (8, 16, 32, 64):
        mod = 1 << width
        for signed in (False, True):
            lo = -(1 << (width - 1)) if signed else 0
            hi = lo + mod - 1
            wrap = (lambda v: ((v - lo) % mod) + lo) if signed else (lambda v: v % mod)
            xs = [lo, hi, 0, rng.randint(lo, hi)]
            ys = [hi, 1, lo, rng.randint(lo, hi)]
            for xv, yv in ((xs[:1], ys[:1]), (xs[:2], ys[:2]), (xs[2:], ys[2:])):
                a = ev.encrypt_integer(xv, width, signed=signed)
                b = ev.encrypt_integer(yv, width, signed=signed)
                k = yv[-1]
                assert ev.decrypt_integer(integer.add(ev, a, b)).tolist() == [
                    wrap(x0 + y0) for x0, y0 in zip(xv, yv)]
                assert ev.decrypt_integer(integer.sub(ev, a, b)).tolist() == [
                    wrap(x0 - y0) for x0, y0 in zip(xv, yv)]
                assert ev.decrypt_integer(integer.negative(ev, a)).tolist() == [
                    wrap(-x0) for x0 in xv]
                assert ev.decrypt_integer(integer.absolute(ev, a)).tolist() == [
                    abs(x0) for x0 in xv]
                assert ev.decrypt_integer(integer.add(ev, a, k)).tolist() == [
                    wrap(x0 + k) for x0 in xv]
                assert ev.decrypt_integer(integer.sub(ev, k, a)).tolist() == [
                    wrap(k - x0) for x0 in xv]

    # Automatic selection by device wave widths (no hard-coded milliseconds):
    for lanes, want_waves, want_rot in ((1, 4, 25), (2, 5, 21), (3, 8, 15), (4, 8, 15)):
        a = ev.encrypt_integer([127] * lanes, 8)
        b = ev.encrypt_integer([129] * lanes, 8)
        ev.reset_stats()
        integer.add(ev, a, b)
        assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (want_waves, want_rot)
    # Smaller device (8, 4): batch 1 uses prefix, batch 2 falls back to ripple.
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (8, 4))
    for lanes, want_waves in ((1, 5), (2, 8)):
        a = ev.encrypt_integer([127] * lanes, 8)
        b = ev.encrypt_integer([129] * lanes, 8)
        ev.reset_stats()
        integer.add(ev, a, b)
        assert ev.stats['pbs_calls'] == want_waves
    # Public folding, negative, and absolute wave/rotation savings on (16, 8).
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    a1 = ev.encrypt_integer([127], 8)
    ev.reset_stats()
    integer.add(ev, a1, 100)
    assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (4, 11)
    s1 = ev.encrypt_integer([-7], 8, signed=True)
    ev.reset_stats()
    integer.negative(ev, s1)
    assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (4, 18)
    ev.reset_stats()
    integer.absolute(ev, s1)
    assert (ev.stats['pbs_calls'], ev.stats['pbs_per_lane']) == (4, 19)


def test_fa_plan_reductions_steps_and_tall_columns(monkeypatch):
    def device_steps(ws, lanes, sms, small):
        return sum(0.5 if lanes * w <= small else math.ceil(lanes * w / sms) for w in ws)

    ev = PlaintextSignedEvaluator()
    # 32 flags: FA-first uses 62 rotations instead of Dadda's 72.
    flags32 = ev.encrypt_bits([i % 3 == 0 for i in range(32)])
    ev.reset_stats()
    cnt32 = integer.count_ones(ev, flags32)
    assert int(ev.decrypt_integer(cnt32)) == sum(i % 3 == 0 for i in range(32))
    assert ev.stats['pbs_per_lane'] == 62

    # Never choose a plan with more device steps: 16 flags at batch 1 on (16, 8)
    # has 3.5 steps under Dadda (36 rot) vs 4.0 under FA (30 rot); batch 2 ties at 5.0 steps so FA wins.
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    f16_b1 = ev.encrypt_bits([[True]] * 16)
    ev.reset_stats()
    assert int(ev.decrypt_integer(integer.count_ones(ev, f16_b1))[0]) == 16
    assert device_steps(ev.stats['waves'], 1, 16, 8) == 3.5
    f16_b2 = ev.encrypt_bits([[True, False]] * 16)
    ev.reset_stats()
    assert ev.decrypt_integer(integer.count_ones(ev, f16_b2)).tolist() == [16, 0]
    assert ev.stats['pbs_per_lane'] == 30

    # Public product 7-bit * 89 full never takes more device steps than 0.8.0 (6.5 steps).
    for widths, lanes in (((16, 8), 2), ((8, 4), 1)):
        monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
        x7 = ev.encrypt_integer([3] * lanes, 7)
        ev.reset_stats()
        prod = integer.mul(ev, x7, 89, full=True)
        assert ev.decrypt_integer(prod).tolist() == [3 * 89] * lanes
        assert device_steps(ev.stats['waves'], lanes, *widths) <= 6.5

    # Tall column (4096 flags): per-depth queue planner reduces in 22 waves / 8190 rotations.
    waves4096, _ = integer._fa_plan((4096,) + (0,) * 12)
    assert len(waves4096) == 22
    assert sum(len(outputs) for wave in waves4096 for _, outputs in wave) == 8190
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (1, 0))
    bits4096 = ev.encrypt_bits([i % 5 == 0 for i in range(4096)])
    assert int(ev.decrypt_integer(integer.count_ones(ev, bits4096))) == sum(i % 5 == 0 for i in range(4096))


def test_sparse_weighted_sum_margin_and_trace(monkeypatch):
    from benchmarks.estimate_noise import TraceEvaluator

    # Reproducer from review finding 1 plus additional sparse column shapes:
    # every bootstrap must keep its claimed LUT decision radius.
    sparse_cases = [
        ([1, 1, 1, 4, 16, 16, 32, 64, 128, 256], 9),
        ([1, 1, 1, 4, 16], 5),
        ([2, 2, 2, 8, 32, 32, 64], 7),
        ([1, 1, 1, 1, 8, 32, 32, 64], 7),
        ([1, 1, 2, 8, 8, 8, 32, 64], 7),
        ([1, 1, 1, 1, 1, 8, 32], 6),
    ]
    for widths, bits_in in (((16, 8), [1]), ((48, 24), [1, 0, 1]), ((1, 0), [1, 0, 1])):
        ev = TraceEvaluator(2048)
        monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
        for weights, bit_width in sparse_cases:
            for mode in ('boolean', 'mixed', 'signed'):
                vals = [
                    ev.encrypt_integer(
                        bits_in, 1,
                        encoding='boolean' if (mode == 'boolean' or (mode == 'mixed' and j == 3)) else 'signed')
                    for j in range(len(weights))]
                res = integer.weighted_sum(
                    ev, vals, weights, bit_width=bit_width, output_encoding='boolean')
                want = sum(weights) % (1 << bit_width)
                assert ev.decrypt_integer(res).tolist() == [want if b else 0 for b in bits_in]


def test_encrypted_division_prefix_carry_out_and_conditional_negate(monkeypatch):
    ev = PlaintextSignedEvaluator()

    # Exhaustive widths 1..4 under prefix device widths so every pair exercises
    # direct subtraction carry-out and prefix conditional negation.
    for width in (1, 2, 3, 4):
        mod = 1 << width
        n_pairs = mod * mod
        monkeypatch.setattr(ev, '_rotation_widths', lambda m=n_pairs: (16 * m, 8 * m))
        for signed in (False, True):
            lo = -(1 << (width - 1)) if signed else 0
            vals = list(range(lo, lo + mod))
            xs, ds = zip(*itertools.product(vals, vals))
            expected = [_ref_divmod(a, b, width, signed) for a, b in zip(xs, ds)]
            exp_q, exp_r = [p[0] for p in expected], [p[1] for p in expected]
            for in_enc, norm in (('signed', 1), ('boolean', 2)):
                x = ev.encrypt_integer(xs, width, signed=signed, encoding=in_enc)
                d = ev.encrypt_integer(ds, width, signed=signed, encoding=in_enc)
                x.l1_norm = norm
                for out_enc in ('signed', 'boolean'):
                    q, r = integer.divide(ev, x, d, output_encoding=out_enc)
                    fq = integer.floor_divide(ev, x, d, output_encoding=out_enc)
                    for arr in (q, r, fq):
                        assert (arr.bit_width, arr.signed, arr.encoding, arr.l1_norm) == (
                            width, signed, out_enc, 1)
                    assert ev.decrypt_integer(q).tolist() == exp_q
                    assert ev.decrypt_integer(r).tolist() == exp_r
                    assert ev.decrypt_integer(fq).tolist() == exp_q
            # Aliased operands (x is d) under prefix schedule.
            same = ev.encrypt_integer(vals, width, signed=signed)
            sq, sr = integer.divide(ev, same, same)
            sfq = integer.floor_divide(ev, same, same)
            exp_same = [_ref_divmod(v, v, width, signed) for v in vals]
            assert ev.decrypt_integer(sq).tolist() == [p[0] for p in exp_same]
            assert ev.decrypt_integer(sr).tolist() == [p[1] for p in exp_same]
            assert ev.decrypt_integer(sfq).tolist() == [p[0] for p in exp_same]

    # 64-bit signed/unsigned edges (overflow, signed zero, alias) under prefix and ripple.
    u64_pairs = [(0, 0), (1, 0), ((1 << 64) - 1, 0), ((1 << 64) - 1, 1),
                 ((1 << 64) - 1, (1 << 64) - 1), (1 << 63, 3)]
    s64_pairs = [(-(1 << 63), -1), (-(1 << 63), 0), (-7, 0), (0, -3), (0, 0),
                 (7, -3), (-(1 << 63), 1), ((1 << 63) - 1, -((1 << 63) - 1))]
    for signed, pairs in ((False, u64_pairs), (True, s64_pairs)):
        xs64, ds64 = zip(*pairs)
        expected64 = [_ref_divmod(a, b, 64, signed) for a, b in pairs]
        x64 = ev.encrypt_integer(xs64, 64, signed=signed)
        d64 = ev.encrypt_integer(ds64, 64, signed=signed)
        for widths in ((16 * len(pairs), 8 * len(pairs)), (1, 0)):
            monkeypatch.setattr(ev, '_rotation_widths', lambda w=widths: w)
            q, r = integer.divide(ev, x64, d64)
            fq = integer.floor_divide(ev, x64, d64)
            assert ev.decrypt_integer(q).tolist() == [p[0] for p in expected64]
            assert ev.decrypt_integer(r).tolist() == [p[1] for p in expected64]
            assert ev.decrypt_integer(fq).tolist() == [p[0] for p in expected64]
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    alias64 = ev.encrypt_integer([-(1 << 63)], 64, signed=True)
    aq, ar = integer.divide(ev, alias64, alias64)
    assert ev.decrypt_integer(aq).tolist() == [1]
    assert ev.decrypt_integer(ar).tolist() == [0]

    # Recorded (Batch) execution matches direct results across widths 1, 8 and 64.
    monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8))
    for width, signed, xs, ds in (
        (1, True, [0, -1, 0, -1], [0, 0, -1, -1]),
        (1, False, [0, 1, 0, 1], [0, 0, 1, 1]),
        (8, True, [-128, -128, -7, 0, 7], [-1, 0, 0, -3, -3]),
        (64, True, [-(1 << 63), -7], [-1, 0]),
    ):
        x = ev.encrypt_integer(xs, width, signed=signed)
        d = ev.encrypt_integer(ds, width, signed=signed)
        out_encs = ('boolean',) if width == 64 else ('signed', 'boolean')
        for out_enc in out_encs:
            batch = ev.batch()
            bq, br = integer.divide(batch, x, d, output_encoding=out_enc)
            bfq = integer.floor_divide(batch, x, d, output_encoding=out_enc)
            rq, rr, rfq = batch.run(bq, br, bfq)
            dq, dr = integer.divide(ev, x, d, output_encoding=out_enc)
            dfq = integer.floor_divide(ev, x, d, output_encoding=out_enc)
            for got, want in ((rq, dq), (rr, dr), (rfq, dfq)):
                assert (got.encoding, got.l1_norm, got.bit_width, got.signed) == (
                    want.encoding, want.l1_norm, want.bit_width, want.signed)
                assert ev.decrypt_integer(got).tolist() == ev.decrypt_integer(want).tolist()

    # Quotient-only shortcut and prefix schedule keep wave/rotation budgets tight on (16, 8).
    u8_x, u8_d = ev.encrypt_integer([200], 8), ev.encrypt_integer([7], 8)
    ev.reset_stats()
    integer.divide(ev, u8_x, u8_d)
    div_u = (ev.stats['pbs_calls'], ev.stats['pbs_per_lane'])
    ev.reset_stats()
    integer.floor_divide(ev, u8_x, u8_d)
    fdiv_u = (ev.stats['pbs_calls'], ev.stats['pbs_per_lane'])
    assert fdiv_u[0] < div_u[0] and fdiv_u[1] < div_u[1]

    s8_x, s8_d = ev.encrypt_integer([-128], 8, signed=True), ev.encrypt_integer([-3], 8, signed=True)
    ev.reset_stats()
    integer.divide(ev, s8_x, s8_d)
    div_s = (ev.stats['pbs_calls'], ev.stats['pbs_per_lane'])
    ev.reset_stats()
    integer.floor_divide(ev, s8_x, s8_d)
    fdiv_s = (ev.stats['pbs_calls'], ev.stats['pbs_per_lane'])
    assert fdiv_s[0] < div_s[0] and fdiv_s[1] < div_s[1]
    assert div_u == (51, 189) and div_s == (77, 317)


def test_encrypted_division_trace_noise_margin(monkeypatch):
    from benchmarks.estimate_noise import TraceEvaluator

    for prefix in (True, False):
        ev = TraceEvaluator(2048)
        for width, signed, xs, ds in (
            (1, False, [0, 1, 0, 1], [0, 0, 1, 1]),
            (1, True, [0, -1, 0, -1], [0, 0, -1, -1]),
            (4, True, [-8, -8, -5, 0, 7], [-1, 0, 0, -3, -3]),
            (8, False, [0, 17, 255], [0, 5, 255]),
            (8, True, [-128, -7, 0, 7], [0, -3, -3, -3]),
            (64, True, [-(1 << 63), -7], [-1, 0]),
        ):
            w_cfg = (16 * len(xs), 8 * len(xs)) if prefix else (1, 0)
            monkeypatch.setattr(ev, '_rotation_widths', lambda w=w_cfg: w)
            combos = (('boolean', 2, 'boolean'),) if width == 64 else (
                ('signed', 1, 'signed'), ('boolean', 2, 'boolean'))
            for enc, norm, out_enc in combos:
                x = ev.encrypt_integer(xs, width, signed=signed, encoding=enc)
                d = ev.encrypt_integer(ds, width, signed=signed, encoding=enc)
                x.l1_norm = norm
                q, r = integer.divide(ev, x, d, output_encoding=out_enc)
                fq = integer.floor_divide(ev, x, d, output_encoding=out_enc)
                exp = [_ref_divmod(a, b, width, signed) for a, b in zip(xs, ds)]
                assert ev.decrypt_integer(q).tolist() == [p[0] for p in exp]
                assert ev.decrypt_integer(r).tolist() == [p[1] for p in exp]
                assert ev.decrypt_integer(fq).tolist() == [p[0] for p in exp]
        # Recorded batch trace check.
        monkeypatch.setattr(ev, '_rotation_widths', lambda: (16, 8) if prefix else (1, 0))
        x8 = ev.encrypt_integer([-128, -7, 7], 8, signed=True)
        d8 = ev.encrypt_integer([-1, 0, -3], 8, signed=True)
        batch = ev.batch()
        bq, br = integer.divide(batch, x8, d8, output_encoding='boolean')
        rq, rr = batch.run(bq, br)
        assert ev.decrypt_integer(rq).tolist() == [-128, -1, -3]
        assert ev.decrypt_integer(rr).tolist() == [0, -7, -2]
        assert ev.stats['max_gain_seen'] <= integer.DEFAULT_MAX_SIGNED_GAIN
