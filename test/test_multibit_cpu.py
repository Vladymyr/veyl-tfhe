"""CPU-only unit tests for the experimental multi-bit PBS prototype."""

from types import SimpleNamespace

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import integer
from veyl_tfhe.api_low_level import VeylParameters
from veyl_tfhe.experimental.multibit import (
    LAYOUT_1_1,
    LAYOUT_2_2,
    LAYOUT_3_3,
    MultibitEvaluator,
    PlaintextMultibitEvaluator,
    RESEARCH_PARAMETERS,
    add_uint,
    build_lut_polynomial,
    build_lut_table,
    combine_blocks_to_uint,
    cpu_pbs_lut_reference,
    decode_padded_t32,
    encode_padded_t32,
    expected_kernel_dispatch,
    init_blind_rotate_accumulator_lut_reference,
    lt_uint,
    make_research_parameters,
    mul_uint,
    multibit_noise_model,
    pattern_noise_proxy,
    phase_error_torus,
    split_uint_to_blocks,
    standard_luts,
    )
from veyl_tfhe.numeric_functions import Torus32
from veyl_tfhe.nvidia import estimate_cuda_fullstack_memory
from veyl_tfhe.polynomials_cpu import ShiftTorusPolynomialReference
from utils import compile_offline


def _extract_negacyclic_constant(poly: numpy.ndarray, r: int) -> int:
    N = poly.shape[0]
    r_mod = r % (2 * N)
    if r_mod < N:
        return int(poly[r_mod])
    val_u = int(poly[r_mod - N].view(numpy.uint32))
    return int(numpy.uint32((0 - val_u) & 0xFFFFFFFF).view(numpy.int32))


@pytest.mark.parametrize('layout', [LAYOUT_1_1, LAYOUT_2_2, LAYOUT_3_3])
def test_padded_encoding_decoding_and_phase_error(layout):
    p = layout.plaintext_modulus
    vals = numpy.arange(p, dtype=numpy.int64)
    encoded = encode_padded_t32(vals, layout)
    assert encoded.dtype == Torus32 and numpy.all(encoded >= 0)
    numpy.testing.assert_array_equal(decode_padded_t32(encoded, layout), vals)
    numpy.testing.assert_allclose(phase_error_torus(encoded, vals, layout), 0.0, atol=0.0)

    half = layout.half_delta_t32
    plus_edge = (encoded.view(numpy.uint32) + numpy.uint32(half - 1)).view(Torus32)
    minus_edge = (encoded.view(numpy.uint32) - numpy.uint32(half)).view(Torus32)
    numpy.testing.assert_array_equal(decode_padded_t32(plus_edge, layout), vals)
    numpy.testing.assert_array_equal(decode_padded_t32(minus_edge, layout), vals)

    with numpy.errstate(over='ignore'):
        small_neg = (encoded[0].view(numpy.uint32) - numpy.uint32(1234)).view(Torus32)
        flip_zero = (encoded[0].view(numpy.uint32) - numpy.uint32(half + 1)).view(Torus32)
        flip_top = (encoded[p - 1].view(numpy.uint32) + numpy.uint32(half)).view(Torus32)
    assert int(decode_padded_t32(small_neg, layout)) == 0
    assert float(phase_error_torus(small_neg, 0, layout)) == pytest.approx(-1234.0 / (1 << 32))
    assert int(decode_padded_t32(flip_zero, layout)) == 2 * p - 1
    assert int(decode_padded_t32(flip_top, layout)) == p


@pytest.mark.parametrize('layout,N', [(LAYOUT_1_1, 64), (LAYOUT_2_2, 4096)])
def test_negacyclic_lut_construction_all_bins_including_nonzero_f0(layout, N):
    p = layout.plaintext_modulus
    box = N // p
    half = box // 2
    table = [(j * 3 + 1) % p for j in range(p)]
    poly = build_lut_polynomial(table, N, layout)
    assert poly.shape == (N,) and poly.dtype == Torus32
    for j in range(p):
        want = int(encode_padded_t32(table[j], layout))
        for offset in (-half, -half + 1, -1, 0, 1, half - 1):
            r = (j * box + offset) % (2 * N)
            assert _extract_negacyclic_constant(poly, r) == want


def test_init_blind_rotate_accumulator_lut_matches_shift_reference_and_boolean_mu():
    rng = numpy.random.default_rng(7)
    N, B, n, k = 64, 11, 12, 1
    bara = rng.integers(0, 2 * N, size=(B, n), dtype=Torus32)
    barb = rng.integers(0, 2 * N, size=(B,), dtype=Torus32)
    barb[:4] = [0, 1, N, 2 * N - 1]

    lut_single = rng.integers(-(1 << 30), 1 << 30, size=(N,), dtype=Torus32)
    acc_shared, powers = init_blind_rotate_accumulator_lut_reference(bara, barb, lut_single, k + 1)
    numpy.testing.assert_array_equal(powers, bara)
    numpy.testing.assert_array_equal(acc_shared[:, 0, :], 0)
    expected_shift = numpy.empty((B, N), dtype=Torus32)
    ShiftTorusPolynomialReference(N, (B,), (B,), invert_powers=True)(
        expected_shift, numpy.broadcast_to(lut_single, (B, N)).copy(), barb, 0)
    numpy.testing.assert_array_equal(acc_shared[:, 1, :], expected_shift)

    lut_table = rng.integers(-(1 << 30), 1 << 30, size=(4, N), dtype=Torus32)
    lut_indices = rng.integers(0, 4, size=(B,), dtype=numpy.int32)
    per_sample = lut_table[lut_indices]
    acc_indexed, _ = init_blind_rotate_accumulator_lut_reference(bara, barb, lut_table, k + 1, lut_indices=lut_indices)
    acc_per_sample, _ = init_blind_rotate_accumulator_lut_reference(bara, barb, per_sample, k + 1)
    numpy.testing.assert_array_equal(acc_indexed, acc_per_sample)
    expected_per = numpy.empty((B, N), dtype=Torus32)
    ShiftTorusPolynomialReference(N, (B,), (B,), invert_powers=True)(expected_per, per_sample, barb, 0)
    numpy.testing.assert_array_equal(acc_indexed[:, 1, :], expected_per)

    mu = int(Torus32(1 << 29))
    acc_const, _ = init_blind_rotate_accumulator_lut_reference(bara, barb, numpy.full((N,), mu, dtype=Torus32), k + 1)
    coeffs = numpy.arange(N)
    for b in range(B):
        power = ((2 * N) - int(barb[b])) % (2 * N)
        negate = (coeffs < power) if power < N else (coeffs >= power - N)
        numpy.testing.assert_array_equal(acc_const[b, 1, :], numpy.where(negate, -mu, mu).astype(Torus32))


@pytest.mark.parametrize('layout,N', [(LAYOUT_1_1, 64), (LAYOUT_2_2, 256)])
def test_cpu_pbs_lut_reference_end_to_end(layout, N):
    p = layout.plaintext_modulus
    params = VeylParameters(
        transform_type='NTT', security_profile=None, lwe_dimension=16, tlwe_mask_size=1,
        tlwe_polynomial_degree=N, lwe_noise_stddev=2.0 ** -18, tlwe_noise_stddev=2.0 ** -24,
        bootstrap_decomp_length=4, bootstrap_log2_base=6, keyswitch_decomp_length=16,
    )
    inputs = numpy.arange(p, dtype=numpy.int64)
    custom_fn = [(j * 3 + 1) % p for j in range(p)]
    phases, _ = cpu_pbs_lut_reference(
        params, encode_padded_t32(inputs, layout), build_lut_polynomial(custom_fn, N, layout), seed=101 + p)
    numpy.testing.assert_array_equal(decode_padded_t32(phases, layout), numpy.asarray(custom_fn, dtype=numpy.int64))

    luts = standard_luts(layout)
    table = build_lut_table([luts['msg'], luts['carry'], custom_fn], N, layout)
    batched_in = numpy.concatenate([inputs, inputs, inputs])
    batched_idx = numpy.concatenate([numpy.full(p, i, dtype=numpy.int32) for i in range(3)])
    phases_b, _ = cpu_pbs_lut_reference(
        params, encode_padded_t32(batched_in, layout), table, lut_indices=batched_idx, seed=202 + p)
    want_b = numpy.concatenate([luts['msg'], luts['carry'], numpy.asarray(custom_fn, dtype=numpy.int64)])
    numpy.testing.assert_array_equal(decode_padded_t32(phases_b, layout), want_b)


def test_split_combine_and_l1_guard():
    rng = numpy.random.default_rng(11)
    for layout in (LAYOUT_1_1, LAYOUT_2_2):
        for bits in (8, 16):
            vals = rng.integers(0, 1 << bits, size=(64,), dtype=numpy.int64)
            blocks = split_uint_to_blocks(vals, bits, layout)
            assert blocks.shape == (64, bits // layout.message_bits)
            numpy.testing.assert_array_equal(combine_blocks_to_uint(blocks, bits, layout), vals)

    for value in (2**63, 2**64 - 1):
        for values in ([value], numpy.array([value], dtype=numpy.uint64)):
            blocks = split_uint_to_blocks(values, 64, LAYOUT_2_2)
            assert combine_blocks_to_uint(blocks, 64, LAYOUT_2_2).tolist() == [value]
    with pytest.raises(ValueError, match='<= 64'):
        split_uint_to_blocks([1], 66, LAYOUT_2_2)
    with pytest.raises(ValueError, match='must be in'):
        split_uint_to_blocks([256], 8, LAYOUT_2_2)
    with pytest.raises(ValueError, match='multiple'):
        split_uint_to_blocks(numpy.array([127]), 7, LAYOUT_2_2)
    with pytest.raises(ValueError, match='multiple'):
        combine_blocks_to_uint(numpy.zeros((2, 4), dtype=numpy.int64), 7, LAYOUT_2_2)
    with pytest.raises(ValueError, match='multiple'):
        combine_blocks_to_uint(numpy.zeros((2, 3), dtype=numpy.int64), 8, LAYOUT_3_3)
    with pytest.raises(ValueError, match='Expected 4 blocks'):
        combine_blocks_to_uint(numpy.zeros((2, 3), dtype=numpy.int64), 8, LAYOUT_2_2)

    stub = MultibitEvaluator.__new__(MultibitEvaluator)
    stub.layout, stub.max_l1 = LAYOUT_1_1, LAYOUT_1_1.max_bivariate_l1
    stub.reset_stats()
    assert stub._check_l1_budget(SimpleNamespace(_multibit_l1=3), 'msg') == 3 and stub.stats['max_l1_seen'] == 3
    ct_bad = SimpleNamespace(_multibit_l1=4)
    with pytest.raises(ValueError, match='L1 noise budget exceeded'):
        stub.pbs_wave([(ct_bad, 'msg')])
    with pytest.raises(ValueError, match='L1 noise budget exceeded'):
        stub.bootstrap_single(ct_bad, 'msg')
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key(security_profile=None, tlwe_polynomial_degree=64)
        ct = stub._set_l1(ctx.encrypt(secret_key, [True, False]), 4)
        joined, assigned = ctx.encrypt(secret_key, [True] * 4), ctx.encrypt(secret_key, [True, False])
    veyl_tfhe.concatenate([assigned, ct], out=joined)
    assigned[:1][...] = ct[1:]
    for copied in (ct.copy(), ct[1:].copy(), ct[[0]], ct[1:][[0]], joined, assigned,
                   veyl_tfhe.concatenate([ct[:1], ct[1:]])):
        with pytest.raises(ValueError, match='L1 noise budget exceeded'):
            stub.pbs_wave([(copied, 'msg')])

    # The highest count wins, ciphertexts without a count have 1, and views follow their owner.
    fresh = ct.copy()
    del fresh._multibit_l1
    zero = stub._set_l1(fresh.copy(), 0)
    get, stack = stub._get_l1, veyl_tfhe.lwe.stack
    assert get(fresh) == get(fresh.copy()) == get(stack([fresh, fresh], xp=numpy)) == 1
    assert get(zero.copy()) == get(veyl_tfhe.concatenate([zero, zero])) == 0
    assert get(veyl_tfhe.concatenate([zero, fresh])) == get(stack([zero, fresh], xp=numpy)) == 1
    assert get(stack([zero, ct], xp=numpy)) == 4
    partial, view = fresh.copy(), None
    partial[:1] = zero[:1]
    assert get(partial) == 1
    view = partial[:]
    view[...] = zero
    partial[...] = ct
    assert get(view) == get(view.copy()) == get(partial) == 4
    # A bootstrap into a view raises an owner without noise, and refreshes one that it fills.
    for owner_count, index, expected in ((0, slice(1), 1), (4, slice(1), 4), (4, slice(None), 1)):
        owner = stub._set_l1(fresh.copy(), owner_count)
        stub._set_written_l1(owner[index])
        assert get(owner) == get(owner[index]) == get(owner[1:]) == expected
    stub.stats['waves'].append(2)
    snap = stub.stats_snapshot()
    stub.stats['waves'].append(5)
    assert snap['waves'] == [2]


def test_plaintext_evaluator_keeps_recent_waves(monkeypatch):
    monkeypatch.setattr(integer, '_MAX_RECENT_WAVES', 2)
    ev = PlaintextMultibitEvaluator(LAYOUT_1_1)
    block = ev.encrypt_blocks([1])
    for size in (1, 2, 3):
        ev.pbs_wave([(block, 'msg')] * size)
    snap = ev.stats_snapshot()
    assert snap == {
        'pbs_calls': 3, 'pbs_per_lane': 6, 'waves': [2, 3], 'waves_dropped': 1, 'max_l1_seen': 1}


@pytest.mark.parametrize('layout,bits,add_mode', [
    (LAYOUT_1_1, 8, 'ripple'),
    (LAYOUT_1_1, 16, 'parallel'),
    (LAYOUT_2_2, 8, 'auto'),
    (LAYOUT_2_2, 16, 'parallel'),
    (LAYOUT_2_2, 16, 'ripple'),
])
def test_plaintext_add_and_lt_circuits_against_numpy(layout, bits, add_mode):
    ev = PlaintextMultibitEvaluator(layout, max_l1=3)
    mod = 1 << bits
    edges = [0, 1, 2, 3, 4, 15, 16, (mod // 2) - 1, mod // 2, mod - 2, mod - 1]
    ex_a, ex_b = numpy.meshgrid(edges, edges, indexing='ij')
    rng = numpy.random.default_rng(100 + bits + layout.total_bits)
    a_vals = numpy.concatenate([ex_a.ravel(), rng.integers(0, mod, size=(256,), dtype=numpy.int64)])
    b_vals = numpy.concatenate([ex_b.ravel(), rng.integers(0, mod, size=(256,), dtype=numpy.int64)])
    a_ct, b_ct = ev.encrypt_uint(a_vals, bits), ev.encrypt_uint(b_vals, bits)

    ev.reset_stats()
    numpy.testing.assert_array_equal(ev.decrypt_uint(add_uint(ev, a_ct, b_ct, mode=add_mode), bits), (a_vals + b_vals) % mod)
    assert ev.stats['max_l1_seen'] <= 3
    ev.reset_stats()
    lt_ct = lt_uint(ev, a_ct, b_ct)
    assert numpy.all((lt_ct.values == 0) | (lt_ct.values == 1)) and ev.stats['max_l1_seen'] <= 3
    numpy.testing.assert_array_equal(lt_ct.values, (a_vals < b_vals).astype(numpy.int64))


def test_full_product_of_one_bit_operands():
    ev = PlaintextMultibitEvaluator(LAYOUT_1_1)
    a, b = numpy.array([0, 0, 1, 1]), numpy.array([0, 1, 0, 1])
    product = mul_uint(ev, ev.encrypt_uint(a, 1), ev.encrypt_uint(b, 1), full=True)
    numpy.testing.assert_array_equal(ev.decrypt_uint(product, 2), a * b)


@pytest.mark.parametrize('layout', [LAYOUT_1_1, LAYOUT_2_2])
@pytest.mark.parametrize('full', [False, True])
def test_plaintext_mul8_circuits_against_numpy(layout, full):
    ev = PlaintextMultibitEvaluator(layout)
    edges = [0, 1, 2, 3, 4, 15, 16, 85, 127, 128, 170, 254, 255]
    ex_a, ex_b = numpy.meshgrid(edges, edges, indexing='ij')
    rng = numpy.random.default_rng(500 + layout.total_bits + int(full))
    a_vals = numpy.concatenate([ex_a.ravel(), rng.integers(0, 256, size=(256,), dtype=numpy.int64)])
    b_vals = numpy.concatenate([ex_b.ravel(), rng.integers(0, 256, size=(256,), dtype=numpy.int64)])

    ev.reset_stats()
    prod_ct = mul_uint(ev, ev.encrypt_uint(a_vals, 8), ev.encrypt_uint(b_vals, 8), full=full)
    want = (a_vals * b_vals) if full else ((a_vals * b_vals) & 0xFF)
    numpy.testing.assert_array_equal(ev.decrypt_uint(prod_ct, 16 if full else 8), want)
    assert ev.stats['max_l1_seen'] <= layout.max_bivariate_l1


def test_circuit_wave_structures_match_estimator():
    ev2 = PlaintextMultibitEvaluator(LAYOUT_2_2)
    a1, b1 = ev2.encrypt_uint(numpy.array([17]), 8), ev2.encrypt_uint(numpy.array([42]), 8)
    a32, b32 = ev2.encrypt_uint(numpy.arange(32), 8), ev2.encrypt_uint(numpy.arange(32), 8)
    a16, b16 = ev2.encrypt_uint(numpy.array([1234]), 16), ev2.encrypt_uint(numpy.array([5678]), 16)

    for call, want in (
        (lambda: add_uint(ev2, a1, b1, mode='auto'), [7, 2, 3]),
        (lambda: add_uint(ev2, a32, b32, mode='auto'), [2, 2, 2, 1]),
        (lambda: lt_uint(ev2, a1, b1), [4, 1, 1]),
        (lambda: lt_uint(ev2, a16, b16), [8, 3, 1, 1]),
        (lambda: mul_uint(ev2, a32, b32, full=False), [16, 6, 3, 1]),
    ):
        ev2.reset_stats()
        call()
        assert ev2.stats['waves'] == want

    ev2.reset_stats()
    mul_uint(ev2, a32, b32, full=True)
    assert len(ev2.stats['waves']) <= 8 and 60 <= sum(ev2.stats['waves']) <= 68

    ev1 = PlaintextMultibitEvaluator(LAYOUT_1_1)
    ev1.reset_stats()
    lt_uint(ev1, ev1.encrypt_uint(numpy.array([17]), 8), ev1.encrypt_uint(numpy.array([42]), 8))
    assert ev1.stats['waves'] == [1] * 8


def test_research_parameter_sets_noise_model_dispatch_and_public_api(monkeypatch):
    monkeypatch.delenv('VEYL_SEEDED_KEYSWITCH', raising=False)
    assert not hasattr(veyl_tfhe, 'multibit') and not hasattr(veyl_tfhe, 'bootstrap_lut')
    for name in (
            'w32_1_1_n2048_128', 'w32_1_1_n2048_64', 'w32_1_1_n4096_128',
            'w32_2_2_n4096_64', 'w32_2_2_n4096_128_add', 'w32_2_2_n4096_128_full'):
        spec = make_research_parameters(name)
        assert name in RESEARCH_PARAMETERS
        model = multibit_noise_model(spec.params, spec.layout)
        gain = 9 if spec.workload == 'chain_2x+y' else spec.layout.max_bivariate_l1 ** 2
        proxy = pattern_noise_proxy(model, gain_l1=gain, gain_l2=gain)
        assert proxy['log2_p_fail_l1'] <= -spec.target_failure_bits, (name, proxy['log2_p_fail_l1'])

        dispatch = expected_kernel_dispatch(spec.params)
        if name == 'w32_1_1_n2048_128':
            assert dispatch['small_batch_variant'] == 'generic'
        elif name == 'w32_1_1_n2048_64':
            assert '2048_coop2_fused_crt28' in dispatch['small_batch_variant']
        elif name == 'w32_1_1_n4096_128':
            assert 'generic_coop16_4096_fused' in dispatch['small_batch_variant']
        else:
            assert dispatch['small_batch_variant'] == 'generic_fused_4096'

        tlwe = spec.params.tgsw_params.tlwe_params
        estimate = estimate_cuda_fullstack_memory(
            tlwe.polynomial_degree, lwe_dimension=spec.params.in_out_params.size,
            tlwe_mask_size=tlwe.mask_size,
            bootstrap_decomp_length=spec.params.tgsw_params.decomp_length,
            keyswitch_decomp_length=spec.params.ks_decomp_length)
        assert dispatch['est_total_key_vram_mib'] == round(estimate.cloud_key_resident_bytes / 2**20, 1)


def test_offline_nvrtc_compile_primitives_kernel():
    pytest.importorskip('cupy')
    from veyl_tfhe.nvidia import primitives

    _, ptx = compile_offline(
        primitives._KERNEL_SOURCE, 'veyl_primitives.cu', '--gpu-architecture=compute_75', '--std=c++17')
    ptx_text = ptx.decode(errors='replace')
    assert '.entry modulus_switch_init_accum(' in ptx_text
    assert '.entry modulus_switch_init_accum_lut(' in ptx_text
