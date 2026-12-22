import io
import math
from types import SimpleNamespace

import numpy
import pytest

from benchmarks.estimate_noise import noise_budget
import veyl_tfhe.lwe as lwe_module
from veyl_tfhe import VeylParameters
from veyl_tfhe.lwe import LweKey, LweKeyswitchKey, LweParams, LweSampleArray
from veyl_tfhe.lwe_cpu import (
    LweKeyswitchReference,
    MakeLweKeyswitchKeyReference,
    centered_naf_masks,
    keyswitch_residuals,
    naf_digit_decompose,
    round_half_even_div2,
    )
from veyl_tfhe.numeric_functions import ErrorFloat, Int32, Torus32
from veyl_tfhe.numeric_functions_cpu import modulus_switch_phases_reference
from veyl_tfhe.nvidia.planner import estimate_cuda_fullstack_memory
from veyl_tfhe.parameter_tuning import BALANCED_128, recommended_decomposition_parameters
from veyl_tfhe.random_numbers import DeterministicRNG, _rand_gaussian_torus32
from veyl_tfhe.tgsw import TGswKey, TGswParams
from veyl_tfhe.tlwe import TLweKey, TLweParams
from utils import HostThread


def _wrap_t32(values):
    return numpy.asarray(values, dtype=numpy.int64).astype(numpy.uint32).view(numpy.int32)


def _lwe_phase_t32(a, b, s):
    inner = (numpy.asarray(a, dtype=numpy.int64) * numpy.asarray(s, dtype=numpy.int64)).sum(axis=-1)
    return _wrap_t32(numpy.asarray(b, dtype=numpy.int64) - inner)


# --- Parameters, keygen, serialization, and planner ---


def test_removed_keyswitch_knobs_and_invalid_decomp_rejected():
    for knob, value in (
            ('keyswitch_method', 'naf'),
            ('keyswitch_log2_base', 1),
            ('modulus_switch_mean_compensation', True),
            ('keyswitch_mean_compensation', True),
    ):
        with pytest.raises(TypeError):
            VeylParameters(**{knob: value})

    for bad_l in (0, -1, 32, True, 1.5, '14'):
        with pytest.raises(ValueError):
            VeylParameters(security_profile=None, keyswitch_decomp_length=bad_l)


def test_naf_keyswitch_keygen_and_serialization_cpu(monkeypatch):
    def make_host_rng(seed):
        gen = numpy.random.default_rng(seed)
        return SimpleNamespace(
            gauss=lambda shape, std_dev: gen.normal(0.0, std_dev, size=shape),
            uniform_torus32=lambda shape: gen.integers(-2**31, 2**31, size=shape, dtype=numpy.int32),
        )

    monkeypatch.setattr(lwe_module, 'cupy', numpy)
    out_params = LweParams(8, 1e-5, 0.01)
    out_key = LweKey(out_params, numpy.array([1, 0, 1, 1, 0, 1, 0, 0], dtype=numpy.int32))
    tlwe = TLweParams(16, 1, 1e-9, 0.01, 'NTT')
    in_bits = numpy.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0], dtype=numpy.int32)
    tgsw_key = TGswKey(TGswParams(tlwe, 2, 10), TLweKey(tlwe, SimpleNamespace(coeffs=in_bits.reshape(1, 16))))

    ks = LweKeyswitchKey.from_tgsw_key(HostThread(), make_host_rng(5555), 14, out_key, tgsw_key)
    assert (ks.input_size, ks.output_size, ks.decomp_length, ks.lwe.shape) == (16, 8, 14, (16, 14))

    phases = _lwe_phase_t32(ks.lwe.a, ks.lwe.b, out_key.key)
    for j in range(16):
        for lvl in range(14):
            expected_msg = (int(in_bits[j]) * (1 << (31 - lvl))) & 0xFFFFFFFF
            assert abs(int(_wrap_t32(int(phases[j, lvl]) - expected_msg))) < 10**6

    buf, buf_raw = io.BytesIO(), io.BytesIO()
    ks.dump(buf)
    ks.lwe.dump(buf_raw)
    assert buf.getvalue() == buf_raw.getvalue()
    buf.seek(0)
    assert LweKeyswitchKey.load(buf, HostThread()) == ks

    for bad_l in (0, -1, 32, True):
        with pytest.raises(ValueError):
            LweKeyswitchKey.from_tgsw_key(HostThread(), make_host_rng(1), bad_l, out_key, tgsw_key)
    with pytest.raises(ValueError, match=r"\[1, 31\]"):
        LweKeyswitchKey(LweSampleArray(
            out_params, numpy.zeros((2, 32, 8), dtype=Torus32),
            numpy.zeros((2, 32), dtype=Torus32), numpy.zeros((2, 32), dtype=ErrorFloat)))
    with pytest.raises(ValueError, match="2D shape"):
        LweKeyswitchKey(LweSampleArray(
            out_params, numpy.zeros((2, 5, 8, 8), dtype=Torus32),
            numpy.zeros((2, 5, 8), dtype=Torus32), numpy.zeros((2, 5, 8), dtype=ErrorFloat)))


def test_planner_memory_estimate_for_naf_keyswitch():
    est = estimate_cuda_fullstack_memory(
        2048, lwe_dimension=992, tlwe_mask_size=1,
        bootstrap_decomp_length=2, keyswitch_decomp_length=14)
    assert est.keyswitch_decomp_length == 14
    assert est.keyswitch_key_bytes == 2048 * 14 * (992 * 4 + 8)
    assert 2048 * 14 * 12 < est.keyswitch_temp_bytes < 2048 * 14 * 12 + 17 * 2**20


# --- Exact integer arithmetic & centered-NAF decomposition identities ---


def test_round_half_even_div2_and_decomp_guards():
    for x in range(-100, 101):
        got = int(round_half_even_div2(x))
        lo = x // 2
        expected = lo if (x % 2 == 0 or lo % 2 == 0) else lo + 1
        assert got == expected and abs(x / 2.0 - got) <= 0.5
    big = numpy.array([-(1 << 44) - 1, -(1 << 44) + 1, (1 << 44) + 1, (1 << 44) + 3], dtype=numpy.int64)
    assert numpy.array_equal(round_half_even_div2(big), numpy.array([-(1 << 43), -(1 << 43), 1 << 43, (1 << 43) + 2]))

    sample = numpy.zeros((4,), dtype=Torus32)
    for bad_l in (0, -1, 32, True):
        for fn in (
            lambda l=bad_l: keyswitch_residuals(sample, l),
            lambda l=bad_l: naf_digit_decompose(sample, l),
            lambda l=bad_l: MakeLweKeyswitchKeyReference(4, 4, l, 1e-4),
            lambda l=bad_l: LweKeyswitchReference(None, 4, 4, l),
        ):
            with pytest.raises(ValueError):
                fn()


def test_centered_naf_exhaustive_2_14_and_residual_boundaries():
    """Exhaustively check all 2^14 rounded values across residual boundaries and wraparound."""
    decomp_length = 14
    shift = 32 - decomp_length
    round_offset = 1 << (31 - decomp_length)

    xs = numpy.arange(-(1 << 13), 1 << 13, dtype=numpy.int32)
    pos, neg = centered_naf_masks(xs)
    assert numpy.all((pos & neg) == 0) and numpy.all(pos < (1 << decomp_length)) and numpy.all(neg < (1 << decomp_length))
    nz_mask = pos | neg
    assert numpy.all((nz_mask & (nz_mask >> numpy.uint32(1))) == 0)
    numpy.testing.assert_array_equal(pos.astype(numpy.int64) - neg.astype(numpy.int64), xs.astype(numpy.int64))

    a_exact = (xs.astype(numpy.int64) << shift).astype(numpy.uint32).view(Torus32)
    digits, residuals = naf_digit_decompose(a_exact, decomp_length)
    assert digits.shape == (1 << 14, decomp_length) and numpy.all(residuals == 0)
    assert numpy.all((digits == -1) | (digits == 0) | (digits == 1))
    assert numpy.all((digits[:, :-1] * digits[:, 1:]) == 0)
    weights = (digits != 0).sum(axis=-1)
    assert int(weights.max()) == 7 and 4.75 < float(weights.mean()) < 4.82
    pos_means = digits.sum(axis=0)
    assert int(pos_means[0]) == -1 and numpy.all(pos_means[1:] == 0)

    residual_boundaries = numpy.array([-round_offset, -round_offset + 1, -1, 0, 1, round_offset - 1], dtype=numpy.int64)
    a_grid = _wrap_t32((xs.astype(numpy.int64)[:, None] << shift) + residual_boundaries[None, :])
    grid_digits, grid_residuals = naf_digit_decompose(a_grid, decomp_length)
    assert numpy.array_equal(grid_residuals, numpy.broadcast_to(residual_boundaries[None, :], a_grid.shape))
    assert numpy.array_equal(grid_residuals, keyswitch_residuals(a_grid, decomp_length))
    for r_idx in range(residual_boundaries.size):
        numpy.testing.assert_array_equal(grid_digits[:, r_idx, :], digits)

    powers = numpy.array([1 << (31 - k) for k in range(decomp_length)], dtype=numpy.int64)
    reconstructed = _wrap_t32((grid_digits.astype(numpy.int64) * powers[None, None, :]).sum(axis=-1) + grid_residuals)
    numpy.testing.assert_array_equal(reconstructed, a_grid)

    d_ff, r_ff = naf_digit_decompose(numpy.array([-1], dtype=Torus32), decomp_length)
    assert numpy.all(d_ff == 0) and int(r_ff[0]) == -1
    tie_top = _wrap_t32((1 << 31) - round_offset)
    d_top, r_top = naf_digit_decompose(numpy.array([tie_top], dtype=Torus32), decomp_length)
    assert int(r_top[0]) == -round_offset and int(d_top[0, 0]) == -1 and numpy.all(d_top[0, 1:] == 0)
    assert int(_wrap_t32(int((d_top[0].astype(numpy.int64) * powers).sum()) + int(r_top[0]))) == int(tie_top)


@pytest.mark.parametrize('decomp_length', [1, 12, 14, 31])
def test_centered_naf_edge_decomp_lengths(decomp_length):
    rng = numpy.random.default_rng(8800 + decomp_length)
    round_offset = 1 << (31 - decomp_length)
    boundary = numpy.array(
        [0, 1, -1, round_offset - 1, round_offset, -round_offset, -round_offset - 1,
         (1 << 31) - 1, -(1 << 31), (1 << 31) - round_offset, -(1 << 31) + round_offset],
        dtype=Torus32)
    a = numpy.concatenate([boundary, rng.integers(-2**31, 2**31, size=2048, dtype=Torus32)])
    digits, residuals = naf_digit_decompose(a, decomp_length)
    assert digits.shape == (a.size, decomp_length)
    assert numpy.all((digits == -1) | (digits == 0) | (digits == 1))
    if decomp_length > 1:
        assert numpy.all((digits[:, :-1] * digits[:, 1:]) == 0)
    assert int((digits != 0).sum(axis=-1).max()) <= (decomp_length + 1) // 2
    assert numpy.array_equal(residuals, keyswitch_residuals(a, decomp_length))
    powers = numpy.array([1 << (31 - k) for k in range(decomp_length)], dtype=numpy.int64)
    reconstructed = _wrap_t32((digits.astype(numpy.int64) * powers[None, :]).sum(axis=-1) + residuals)
    numpy.testing.assert_array_equal(reconstructed, a)


@pytest.mark.parametrize('decomp_length', [1, 14, 31])
def test_keyswitch_phase_error_identity_bit_exact(decomp_length):
    rng = numpy.random.default_rng(777 + 7 * decomp_length)
    batch_shape, input_size, output_size, noise_std = (5, 4), 24, 13, 1e-4
    in_key = rng.integers(0, 2, size=input_size, dtype=numpy.int32)
    out_key = rng.integers(0, 2, size=output_size, dtype=numpy.int32)
    sample_a = rng.integers(-2**31, 2**31, size=batch_shape + (input_size,), dtype=Torus32)
    sample_b = rng.integers(-2**31, 2**31, size=batch_shape, dtype=Torus32)

    result_a = numpy.empty(batch_shape + (output_size,), dtype=Torus32)
    result_b = numpy.empty(batch_shape, dtype=Torus32)
    result_cv = numpy.empty(batch_shape, dtype=ErrorFloat)
    ks_a = numpy.empty((input_size, decomp_length, output_size), dtype=Torus32)
    ks_b = numpy.empty((input_size, decomp_length), dtype=Torus32)
    ks_cv = numpy.empty((input_size, decomp_length), dtype=ErrorFloat)
    noises_a = rng.integers(-2**31, 2**31, size=(input_size, decomp_length, output_size), dtype=Torus32)
    noises_b = rng.integers(-5000, 5001, size=(input_size, decomp_length), dtype=Torus32)
    MakeLweKeyswitchKeyReference(input_size, output_size, decomp_length, noise_std)(
        ks_a, ks_b, ks_cv, in_key, out_key, noises_a, noises_b)
    LweKeyswitchReference(None, input_size, output_size, decomp_length)(
        result_a, result_b, result_cv, ks_a, ks_b, ks_cv, sample_a, sample_b)
    digits, residuals = naf_digit_decompose(sample_a, decomp_length)
    key_noise_term = (digits.astype(numpy.int64) * noises_b.astype(numpy.int64)).sum(axis=(-2, -1))
    expected_cv = ((digits.astype(numpy.float64) ** 2) * ks_cv.astype(numpy.float64)).sum(axis=(-2, -1))

    phase_in = _lwe_phase_t32(sample_a, sample_b, in_key)
    phase_out = _lwe_phase_t32(result_a, result_b, out_key)
    actual_err = _wrap_t32(phase_out.astype(numpy.int64) - phase_in.astype(numpy.int64))
    approx_err = (residuals * in_key.astype(numpy.int64)).sum(axis=-1)
    r_sum = residuals.sum(axis=-1)
    delta = round_half_even_div2(r_sum)
    centered_half = ((2 * in_key.astype(numpy.int64) - 1) * residuals).sum(axis=-1)
    twice_delta_err = r_sum - 2 * delta
    assert numpy.all(numpy.abs(twice_delta_err) <= 1)
    assert numpy.array_equal(2 * (approx_err - delta), centered_half + twice_delta_err)
    numpy.testing.assert_array_equal(actual_err, _wrap_t32(approx_err - delta - key_noise_term))
    numpy.testing.assert_allclose(result_cv, expected_cv.astype(numpy.float32), rtol=1e-5, atol=1e-12)


@pytest.mark.parametrize('degree', [16, 2048])
def test_modulus_switch_phase_error_identity_bit_exact(degree):
    rng = numpy.random.default_rng(1234 + degree)
    mspace_size = 2 * degree
    interval, half_interval = 2**32 // mspace_size, 2**32 // mspace_size // 2
    batch_shape, lwe_size = (8, 7), 33

    a = rng.integers(-2**31, 2**31, size=batch_shape + (lwe_size,), dtype=Torus32)
    b = rng.integers(-2**31, 2**31, size=batch_shape, dtype=Torus32)
    s = rng.integers(0, 2, size=lwe_size, dtype=numpy.int32)
    bara, barb = modulus_switch_phases_reference(a, b, mspace_size)
    assert bara.dtype == Int32 and barb.dtype == Int32
    assert numpy.all((bara >= 0) & (bara < mspace_size)) and numpy.all((barb >= 0) & (barb < mspace_size))

    phi = _lwe_phase_t32(a, b, s).astype(numpy.int64)
    p = (barb.astype(numpy.int64) - (bara.astype(numpy.int64) * s.astype(numpy.int64)).sum(axis=-1)) % mspace_size
    a_shifted = (a.view(numpy.uint32).astype(numpy.uint64) + half_interval) & 0xFFFFFFFF
    e_a = (a_shifted % interval).astype(numpy.int64) - half_interval
    assert numpy.all((e_a >= -half_interval) & (e_a < half_interval))

    b_u64 = b.view(numpy.uint32).astype(numpy.uint64)
    num = ((b_u64 << 1).astype(numpy.int64) - e_a.sum(axis=-1) + interval) & ((1 << 33) - 1)
    two_eb_star = (num % (2 * interval)) - interval
    assert numpy.all((two_eb_star >= -interval) & (two_eb_star < interval))
    lhs = (2 * (p * interval - phi)) & ((1 << 33) - 1)
    rhs = (-two_eb_star + ((2 * s.astype(numpy.int64) - 1) * e_a).sum(axis=-1)) & ((1 << 33) - 1)
    numpy.testing.assert_array_equal(lhs, rhs)


# --- Statistical verification that MC removes conditional mean ---


def test_keyswitch_and_modulus_switch_mean_compensation_remove_bias():
    rng = numpy.random.default_rng(4242)
    input_size, decomp_length, trials = 256, 8, 4000
    half_step = 1 << (31 - decomp_length)

    desired_r = rng.integers(half_step // 2, half_step, size=input_size, dtype=numpy.int64)
    a_hat = rng.integers(0, 1 << decomp_length, size=input_size, dtype=numpy.int64) << (32 - decomp_length)
    sample_a = _wrap_t32(a_hat + desired_r)
    residuals = keyswitch_residuals(sample_a, decomp_length)
    numpy.testing.assert_array_equal(residuals, desired_r)

    secrets = rng.integers(0, 2, size=(trials, input_size), dtype=numpy.int64)
    raw_err = (secrets * residuals[None, :]).sum(axis=-1)
    mc_err = raw_err - int(round_half_even_div2(residuals.sum()))

    # Cross-check one sample through the full reference kernel with zero noise.
    output_size = 4
    out_key = rng.integers(0, 2, size=output_size, dtype=numpy.int32)
    sample_b = numpy.array(1234567, dtype=Torus32)
    res_a, res_b, res_cv = numpy.empty((output_size,), Torus32), numpy.empty((), Torus32), numpy.empty((), ErrorFloat)
    ks_a = numpy.empty((input_size, decomp_length, output_size), Torus32)
    ks_b = numpy.empty((input_size, decomp_length), Torus32)
    ks_cv = numpy.empty((input_size, decomp_length), ErrorFloat)
    MakeLweKeyswitchKeyReference(input_size, output_size, decomp_length, 0.0)(
        ks_a, ks_b, ks_cv, secrets[0].astype(numpy.int32), out_key,
        numpy.zeros_like(ks_a), numpy.zeros_like(ks_b))
    LweKeyswitchReference(None, input_size, output_size, decomp_length)(
        res_a, res_b, res_cv, ks_a, ks_b, ks_cv, sample_a, sample_b)
    phi_in = int(_lwe_phase_t32(sample_a, sample_b, secrets[0].astype(numpy.int32)))
    phi_out = int(_lwe_phase_t32(res_a, res_b, out_key))
    assert int(_wrap_t32(phi_out - phi_in)) == int(_wrap_t32(mc_err[0]))

    scale = 2.0**32
    expected_bias = 0.5 * float(residuals.sum()) / scale
    se = math.sqrt(float((residuals**2).sum()) / 4.0) / scale / math.sqrt(trials)
    assert abs(raw_err.mean() / scale - expected_bias) < 4.0 * se
    assert abs(expected_bias) > 20.0 * se and abs(mc_err.mean() / scale) < 4.0 * se

    # Modulus-switch mean compensation removes bias and halves variance.
    rng2 = numpy.random.default_rng(9090)
    mspace_size = 2048
    interval, half_interval = 2**32 // mspace_size, 2**32 // mspace_size // 2
    desired_e = rng2.integers(half_interval // 2, half_interval, size=input_size, dtype=numpy.int64)
    a = _wrap_t32(rng2.integers(0, mspace_size, size=input_size, dtype=numpy.int64) * interval + desired_e)
    b = numpy.int32(123456789)
    bara_mc, barb_mc = modulus_switch_phases_reference(a, b, mspace_size)
    barb_raw = numpy.int32((((int(numpy.uint32(b)) + half_interval) & 0xFFFFFFFF) // interval))
    secrets2 = rng2.integers(0, 2, size=(trials, input_size), dtype=numpy.int64)
    phi = _lwe_phase_t32(a[None, :], numpy.full(trials, b, dtype=Torus32), secrets2).astype(numpy.int64)

    def ms_err(barb_val):
        p = (int(barb_val) - (secrets2 * bara_mc[None, :].astype(numpy.int64)).sum(axis=-1)) % mspace_size
        return _wrap_t32(p * interval - phi).astype(numpy.float64) / float(interval)

    err_raw, err_mc = ms_err(barb_raw), ms_err(barb_mc)
    exp_bias_ms = 0.5 * float(desired_e.sum()) / float(interval)
    se_ms = math.sqrt(float((desired_e**2).sum()) / 4.0) / float(interval) / math.sqrt(trials)
    assert abs(err_raw.mean() - exp_bias_ms) < 1.0 + 4.0 * se_ms
    assert abs(exp_bias_ms) > 20.0 * se_ms and abs(err_mc.mean()) < 0.5 + 4.0 * se_ms

    a_rand = rng2.integers(-2**31, 2**31, size=(trials, input_size), dtype=Torus32)
    b_rand = rng2.integers(-2**31, 2**31, size=(trials,), dtype=Torus32)
    ba_m, bb_m = modulus_switch_phases_reference(a_rand, b_rand, mspace_size)
    bb_r = (((b_rand.view(numpy.uint32).astype(numpy.uint64) + half_interval) & 0xFFFFFFFF) // interval).astype(Int32)
    phi_r = _lwe_phase_t32(a_rand, b_rand, secrets2).astype(numpy.int64)
    dot = (secrets2 * ba_m.astype(numpy.int64)).sum(axis=-1)
    e_r = _wrap_t32(((bb_r.astype(numpy.int64) - dot) % mspace_size) * interval - phi_r).astype(numpy.float64)
    e_m = _wrap_t32(((bb_m.astype(numpy.int64) - dot) % mspace_size) * interval - phi_r).astype(numpy.float64)
    assert 1.75 < float(numpy.var(e_r) / numpy.var(e_m)) < 2.25


# --- Noise budget model ---


def test_noise_budget_model_naf_and_mc():
    b_bal = noise_budget(VeylParameters(security_profile='balanced-128'))
    bounds_bal = b_bal['conditional_log2_failure_upper_bound']
    assert math.isclose(bounds_bal['mux'], -194.82, abs_tol=0.01)
    assert math.isclose(bounds_bal['nand_and_or_nor'], -195.82, abs_tol=0.01)
    assert math.isclose(bounds_bal['xor_xnor'], -206.21, abs_tol=0.01)
    assert any('Centered-NAF' in text and 'ceil(l/2)' in text for text in b_bal['assumptions'])

    bounds_cons = noise_budget(VeylParameters(security_profile='conservative-128'))['conditional_log2_failure_upper_bound']
    assert math.isclose(bounds_cons['mux'], -185.67, abs_tol=0.01)
    assert math.isclose(bounds_cons['nand_and_or_nor'], -186.67, abs_tol=0.01)
    assert math.isclose(bounds_cons['xor_xnor'], -197.71, abs_tol=0.01)

    p_15 = VeylParameters(security_profile=None, **{**BALANCED_128, 'keyswitch_decomp_length': 15})
    lwe_sigma = p_15.in_out_params.min_noise + 2.0**-33
    expected_ks_15 = 2048 * 8 * lwe_sigma**2 + 2048 * (2.0**-17)**2
    assert math.isclose(noise_budget(p_15)['keyswitch_variance_proxy'], expected_ks_15, rel_tol=1e-12)

    for deg, l_chosen in {1024: 12, 2048: 12, 4096: 14, 8192: 14, 16384: 14}.items():
        assert recommended_decomposition_parameters(deg).keyswitch_decomp_length == l_chosen
        mux_by_l = {
            l: noise_budget(VeylParameters(
                security_profile=None, tlwe_polynomial_degree=deg,
                keyswitch_decomp_length=l))['conditional_log2_failure_upper_bound']['mux']
            for l in range(8, 21)
        }
        assert mux_by_l[l_chosen] <= min(mux_by_l.values()) + 1.0


# --- Key generation with fixed randomness ---


def test_keyswitch_encryption_preserves_sampled_noise(monkeypatch):
    class FixedRNG:
        def gauss(self, shape, std_dev):
            return numpy.full(shape, 123 / 2**32)

        def uniform_torus32(self, shape):
            return numpy.zeros(shape, dtype=numpy.int32)

    monkeypatch.setattr(lwe_module, 'cupy', numpy)
    out_params = LweParams(4, 1e-5, 0.01)
    out_key = LweKey(out_params, numpy.zeros(4, dtype=numpy.int32))
    tlwe = TLweParams(16, 1, 1e-9, 0.01, 'NTT')
    tlwe_key = TLweKey(tlwe, SimpleNamespace(coeffs=numpy.zeros((1, 16), dtype=numpy.int32)))
    key = LweKeyswitchKey.from_tgsw_key(
        HostThread(), FixedRNG(), 4, out_key, TGswKey(TGswParams(tlwe, 2, 10), tlwe_key))
    assert key.lwe.shape == (16, 4)
    assert numpy.all(key.lwe.b == 123)


def test_chunked_keyswitch_matches_full_draw_and_dot_product(monkeypatch):
    monkeypatch.setattr(lwe_module, 'cupy', numpy)
    monkeypatch.setattr(lwe_module, 'KEYSWITCH_CHUNK_BYTES', 1500)
    out_params = LweParams(7, 1e-5, 0.01)
    out_coeffs = numpy.array([1, 0, 1, 1, 0, 1, 1], dtype=numpy.int32)
    out_key = LweKey(out_params, out_coeffs)
    tlwe = TLweParams(8, 2, 1e-9, 0.01, 'NTT')
    in_coeffs = (numpy.arange(16, dtype=numpy.int32) % 2).reshape(2, 8)
    in_key = TLweKey(tlwe, SimpleNamespace(coeffs=in_coeffs))
    rng = DeterministicRNG(17)
    key = LweKeyswitchKey.from_tgsw_key(
        HostThread(), rng, 6, out_key, TGswKey(TGswParams(tlwe, 2, 10), in_key))

    reference_rng = DeterministicRNG(17)
    noise = _rand_gaussian_torus32(reference_rng, 0, out_params.min_noise, (16, 6))
    masks = reference_rng.uniform_torus32((16, 6, 7))
    gadget = numpy.array([1 << (31 - j) for j in range(6)], dtype=numpy.int64)
    messages = in_coeffs.reshape(16, 1) * gadget[None, :]
    dot_product = (masks.astype(numpy.int64) * out_coeffs).sum(axis=-1)

    numpy.testing.assert_array_equal(key.lwe.a, masks)
    numpy.testing.assert_array_equal(key.lwe.b, (messages + noise + dot_product).astype(numpy.int32))
    numpy.testing.assert_array_equal(key.lwe.current_variances, numpy.float32(out_params.min_noise**2))
    numpy.testing.assert_array_equal(rng.uniform_torus32((3,)), reference_rng.uniform_torus32((3,)))
