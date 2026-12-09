#!/usr/bin/env python3
"""Measure decrypted phase error in bounded Boolean and signed-bit integer circuits."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import veyl_tfhe
from veyl_tfhe.parameter_tuning import CONSERVATIVE_128

try:
    from .estimate_noise import noise_budget, signed_integer_noise_budget
    from .estimate_security import export_parameters
except ImportError:
    from estimate_noise import noise_budget, signed_integer_noise_budget
    from estimate_security import export_parameters


def parameter_kwargs(degree, security_profile=None, lwe_dimension=None, lwe_noise_stddev=None):
    if lwe_dimension is None and lwe_noise_stddev is None:
        return dict(tlwe_polynomial_degree=degree, security_profile=security_profile)
    if security_profile is not None or degree != 2048:
        raise ValueError('LWE overrides require degree 2048 and omission of --security-profile')
    values = dict(CONSERVATIVE_128, security_profile=None)
    if lwe_dimension is not None:
        values['lwe_dimension'] = lwe_dimension
    if lwe_noise_stddev is not None:
        values['lwe_noise_stddev'] = lwe_noise_stddev
    return values


def parameter_summary(params):
    tlwe = params.tgsw_params.tlwe_params
    return dict(degree=tlwe.polynomial_degree, lwe_dimension=params.in_out_params.size,
                tlwe_dimension=tlwe.mask_size * tlwe.polynomial_degree,
                modulus=2**32, secret_distribution='binary',
                lwe_noise_stddev_torus=params.in_out_params.min_noise,
                tlwe_noise_stddev_torus=tlwe.min_noise,
                bootstrap_decomp_length=params.tgsw_params.decomp_length,
                bootstrap_log2_base=params.tgsw_params.bs_log2_base,
                keyswitch_decomp_length=params.ks_decomp_length)


def make_key_pair(ctx, params):
    secret = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
    return secret, ctx.make_cloud_key(secret)


def phase_errors(secret_key, ciphertext, expected):
    secret = secret_key.lwe_key.key.get().astype(numpy.int64)
    dot = ciphertext.a.get().astype(numpy.int64) @ secret
    phase = (ciphertext.b.get().astype(numpy.int64) - dot).astype(numpy.uint32)
    phase = phase.view(numpy.int32).astype(numpy.float64) / 2**32
    target = numpy.where(expected, 0.125, -0.125)
    return (phase - target + 0.5) % 1.0 - 0.5


def check_degree(degree, keys, batch_size, depth, security_profile=None, gates=('nand',), *,
                 parameters=None):
    params = parameters if parameters is not None else veyl_tfhe.VeylParameters(
        **parameter_kwargs(degree, security_profile))
    records = []
    for key_index in range(keys):
        with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=params, batch_size=batch_size, reserved_memory_mb=512)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError(f'Memory plan rejected degree {degree}')
            secret_key, cloud_key = make_key_pair(ctx, params)
            vm = ctx.make_virtual_machine(cloud_key)
            rng = numpy.random.default_rng(2026 + key_index)
            lhs = rng.integers(0, 2, batch_size).astype(numpy.bool_)
            rhs = rng.integers(0, 2, batch_size).astype(numpy.bool_)
            lhs[:4] = [False, False, True, True]
            rhs[:4] = [False, True, False, True]
            initial = ctx.encrypt(secret_key, lhs)
            other = ctx.encrypt(secret_key, rhs)
            for gate in gates:
                current, expected = initial, lhs
                for step in range(depth):
                    if gate == 'nand':
                        expected = ~(expected & rhs)
                        current = vm.gate_nand(current, other)
                    elif gate == 'xor':
                        expected = expected ^ rhs
                        current = vm.gate_xor(current, other)
                    else:
                        expected = numpy.where(rhs, expected, lhs)
                        current = vm.gate_mux(other, current, initial)
                    actual = ctx.decrypt(secret_key, current)
                    errors = phase_errors(secret_key, current, expected)
                    failures = int(numpy.count_nonzero(actual != expected))
                    records.append({
                        'key_index': key_index, 'gate': gate, 'depth': step + 1,
                        'samples': batch_size, 'failures': failures,
                        'mean_error_torus': float(errors.mean()),
                        'stddev_error_torus': float(errors.std()),
                        'max_abs_error_torus': float(numpy.abs(errors).max()),
                    })
                    if failures:
                        raise RuntimeError(f'{gate} decryption failed at degree {degree}, depth {step + 1}')
        del secret_key, cloud_key, vm, initial, other, current
        veyl_tfhe.clear_nvidia_caches()
    return {'degree': degree, 'parameters': parameter_summary(params), 'records': records}


def _summarize_signed_phase(phases, expected_bits, encoding):
    from veyl_tfhe.integer import phase_error_signed_torus

    errs = phase_error_signed_torus(phases, expected_bits, encoding)
    dec = numpy.asarray(phases) > 0
    exp = numpy.asarray(expected_bits, dtype=numpy.bool_)
    return {
        'count': int(errs.size),
        'mean': float(errs.mean()),
        'mean_square': float(numpy.mean(errs * errs)),
        'variance': float(numpy.var(errs)),
        'max_abs': float(numpy.max(numpy.abs(errs))) if errs.size else 0.0,
        'failures': int(numpy.count_nonzero(dec != exp)),
    }


def _measure_ms_error(secret_key, ct, expected_centers_t32, degree):
    from veyl_tfhe.numeric_functions_cpu import modulus_switch_phases_reference

    two_n = 2 * degree
    a_host = ct.a.get()
    b_host = ct.b.get()
    s_host = secret_key.lwe_key.key.get()
    bara, barb = modulus_switch_phases_reference(a_host, b_host, two_n)
    tilde_phi = (
        barb.astype(numpy.int64)
        - (bara.astype(numpy.int64) * s_host.astype(numpy.int64)).sum(axis=-1)
    ) % two_n
    expected_bins = numpy.rint(
        (expected_centers_t32.view(numpy.uint32).astype(numpy.float64) / float(1 << 32)) * two_n
    ).astype(numpy.int64) % two_n
    diff = (tilde_phi - expected_bins + degree) % two_n - degree
    errs = diff.astype(numpy.float64) / float(two_n)
    return {
        'ms_mean': float(errs.mean()),
        'ms_mean_square': float(numpy.mean(errs * errs)),
        'ms_max_abs': float(numpy.max(numpy.abs(errs))) if errs.size else 0.0,
    }


def _measure_lwe_error_against_centers(thr, secret_key, ct, expected_centers_t32):
    from veyl_tfhe.lwe import lwe_decrypt

    phases = lwe_decrypt(thr, ct, secret_key.lwe_key)
    raw = phases.view(numpy.uint32)
    exp = expected_centers_t32.view(numpy.uint32)
    with numpy.errstate(over='ignore'):
        diff = (raw - exp).view(numpy.int32)
    errs = diff.astype(numpy.float64) / float(1 << 32)
    return {
        'lwe_mean': float(errs.mean()),
        'lwe_mean_square': float(numpy.mean(errs * errs)),
        'lwe_max_abs': float(numpy.max(numpy.abs(errs))) if errs.size else 0.0,
    }


def check_integer(args):
    from veyl_tfhe.bootstrap import BootstrapKey, bootstrap_lut
    from veyl_tfhe.integer import (
        Encoding,
        QUARTER_T32,
        SIGNED_THETA,
        add_uint,
        decrypt_signed_phases,
        decrypt_signed_uint,
        encrypt_signed_bits,
        encrypt_signed_uint,
        mul_uint,
        signed_sign_lut,
    )
    from veyl_tfhe.lwe import LweKey, LweKeyswitchKey, LweSampleArray, lwe_decrypt
    from veyl_tfhe.tgsw import TGswKey, _nvidia_tgsw_backend

    params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    full_budget = noise_budget(params)
    s_budget = signed_integer_noise_budget(params)
    b_proxy = full_budget['bootstrap_variance_proxy']
    k_proxy = full_budget['keyswitch_variance_proxy']
    v_out = s_budget['single_pbs_output_variance_proxy']
    m_proxy = full_budget['modulus_switch_variance_proxy']
    signed_gain9_log2 = s_budget['per_pbs_conditional_log2_failure_upper_bound']['signed_gain9_3input']

    print(
        f"profile={args.security_profile} keys={args.keys} samples={args.samples} "
        f"B={b_proxy:.3e} K={k_proxy:.3e} V_out={v_out:.3e} M={m_proxy:.3e} "
        f"signed_gain9_log2={signed_gain9_log2:.2f}",
        flush=True,
    )

    per_key = []
    observed_variant = None
    t_start = time.perf_counter()

    for key_idx in range(args.keys):
        t0 = time.perf_counter()
        seed = args.seed + 1000 * key_idx
        np_rng = numpy.random.default_rng(seed)

        with veyl_tfhe.Context(
                api='NVIDIA', rng=veyl_tfhe.SecureRNG(), enable_memory_pool=False) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=params, batch_size=args.samples, reserved_memory_mb=512)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError(
                    f'Memory plan rejected integer noise check at degree {degree}, samples={args.samples}')

            # Generate keys explicitly so we retain TGswKey for the pre-KS coeff-0 probe.
            sk = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
            tgsw_key = TGswKey.from_rng(ctx.thread, params.tgsw_params, ctx.rng)
            bk = BootstrapKey.from_rng(ctx.thread, ctx.rng, sk.lwe_key, tgsw_key)
            ks = LweKeyswitchKey.from_tgsw_key(
                ctx.thread, ctx.rng, params.ks_decomp_length, sk.lwe_key, tgsw_key)
            ck = veyl_tfhe.VeylCloudKey(params, bk, ks)
            ctx._retain_nvidia_backend(ck)
            extracted_key = LweKey.from_tlwe_key(
                params.tgsw_params.tlwe_params.extracted_lweparams, tgsw_key.tlwe_key)

            ev = ctx.make_integer_evaluator(ck)
            rec = {}

            # 0. Coeff-0 pre-KS (no_keyswitch=True) vs post-KS noise model check.
            x_v = np_rng.integers(0, 2, size=(args.samples,), dtype=numpy.bool_)
            x_ct = encrypt_signed_bits(ctx.thread, ctx.rng, sk, x_v, encoding=Encoding.SIGNED)
            sign_tv = signed_sign_lut(degree, Encoding.SIGNED)
            ext_out = LweSampleArray.empty(
                ctx.thread, params.tgsw_params.tlwe_params.extracted_lweparams, x_ct.shape)
            bootstrap_lut(
                ctx.thread, ext_out, ck.bootstrap_key, ck.keyswitch_key,
                sign_tv, x_ct.to_lwe(), no_keyswitch=True)
            ctx.thread.synchronize()
            ext_phases = lwe_decrypt(ctx.thread, ext_out, extracted_key)
            rec['coeff0_pre_ks'] = _summarize_signed_phase(ext_phases, x_v, Encoding.SIGNED)

            # 1. Fresh -> PBS -> post-KS (single PBS).
            (x1_ct,) = ev.pbs_wave([(ev.linear_comb([(1, x_ct)]), 'sign_s')])
            ctx.thread.synchronize()
            rec['fresh_pbs_post_ks'] = _summarize_signed_phase(
                decrypt_signed_phases(ctx.thread, sk, x1_ct), x_v, Encoding.SIGNED)

            # 2. Chained depth 4.
            cur = x1_ct
            for _ in range(3):
                (cur,) = ev.pbs_wave([(ev.linear_comb([(1, cur)]), 'sign_s')])
            ctx.thread.synchronize()
            rec['chain_depth4'] = _summarize_signed_phase(
                decrypt_signed_phases(ctx.thread, sk, cur), x_v, Encoding.SIGNED)

            # Independent chained signed bits a, b, c.
            a_v = np_rng.integers(0, 2, size=(args.samples,), dtype=numpy.bool_)
            b_v = np_rng.integers(0, 2, size=(args.samples,), dtype=numpy.bool_)
            c_v = np_rng.integers(0, 2, size=(args.samples,), dtype=numpy.bool_)
            a1, b1, c1 = ev.pbs_wave([
                (ev.linear_comb([(1, encrypt_signed_bits(ctx.thread, ctx.rng, sk, a_v))]), 'sign_s'),
                (ev.linear_comb([(1, encrypt_signed_bits(ctx.thread, ctx.rng, sk, b_v))]), 'sign_s'),
                (ev.linear_comb([(1, encrypt_signed_bits(ctx.thread, ctx.rng, sk, c_v))]), 'sign_s'),
            ])

            # 3. 3-input independent full adder (a + b + c, gain 9).
            fa_expr = ev.linear_comb([(1, a1), (1, b1), (1, c1)])
            fa_centers = (
                (2 * (a_v.astype(numpy.int64) + b_v.astype(numpy.int64) + c_v.astype(numpy.int64)) - 3)
                * SIGNED_THETA
            ).astype(numpy.int32)
            fa_pre_lwe = _measure_lwe_error_against_centers(ctx.thread, sk, fa_expr.data, fa_centers)
            fa_pre_ms = _measure_ms_error(sk, fa_expr.data, fa_centers, degree)
            s_out, c_out = ev.pbs_wave([(fa_expr, 'parity_s'), (fa_expr, 'sign_s')])
            ctx.thread.synchronize()
            want_s = a_v ^ b_v ^ c_v
            want_c = (a_v.astype(numpy.int64) + b_v.astype(numpy.int64) + c_v.astype(numpy.int64)) >= 2
            rec['fa_3in_indep'] = {
                **fa_pre_lwe,
                **fa_pre_ms,
                'sum': _summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, s_out), want_s, Encoding.SIGNED),
                'carry': _summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, c_out), want_c, Encoding.SIGNED),
            }

            # 4. 3-input correlated full adder: sum(fa) + carry(fa) + c1.
            corr_expr = ev.linear_comb([(1, s_out), (1, c_out), (1, c1)])
            corr_centers = (
                (2 * (want_s.astype(numpy.int64) + want_c.astype(numpy.int64) + c_v.astype(numpy.int64)) - 3)
                * SIGNED_THETA
            ).astype(numpy.int32)
            corr_pre_lwe = _measure_lwe_error_against_centers(
                ctx.thread, sk, corr_expr.data, corr_centers)
            corr_pre_ms = _measure_ms_error(sk, corr_expr.data, corr_centers, degree)
            cs_out, cc_out = ev.pbs_wave([(corr_expr, 'parity_s'), (corr_expr, 'sign_s')])
            ctx.thread.synchronize()
            rec['fa_3in_corr'] = {
                **corr_pre_lwe,
                **corr_pre_ms,
                'sum': _summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, cs_out),
                    want_s ^ want_c ^ c_v, Encoding.SIGNED),
                'carry': _summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, cc_out),
                    (want_s.astype(numpy.int64) + want_c.astype(numpy.int64) + c_v.astype(numpy.int64)) >= 2,
                    Encoding.SIGNED),
            }

            # 5. Mixed-amplitude (2*a_B + 3*b_S + 1/4) and (-(2*a_B + 2*b_B + 3*c_S)).
            ab_ct = encrypt_signed_bits(ctx.thread, ctx.rng, sk, a_v, encoding=Encoding.BOOLEAN)
            bb_ct = encrypt_signed_bits(ctx.thread, ctx.rng, sk, b_v, encoding=Encoding.BOOLEAN)
            ab1, bb1 = ev.pbs_wave([
                (ev.linear_comb([(1, ab_ct)], decision_radius=0.125), 'sign_b'),
                (ev.linear_comb([(1, bb_ct)], decision_radius=0.125), 'sign_b'),
            ])
            mxor_expr = ev.linear_comb(
                [(2, ab1), (3, b1)], constant_t32=QUARTER_T32, decision_radius=0.25)
            msum_expr = ev.linear_comb(
                [(-2, ab1), (-2, bb1), (-3, c1)], decision_radius=0.25)
            mxor_out, msum_out = ev.pbs_wave([(mxor_expr, 'sign_s'), (msum_expr, 'sign_s')])
            ctx.thread.synchronize()
            rec['mixed_xor_2B_3S'] = _summarize_signed_phase(
                decrypt_signed_phases(ctx.thread, sk, mxor_out), a_v ^ b_v, Encoding.SIGNED)
            rec['mixed_sum_2B_2B_3S'] = _summarize_signed_phase(
                decrypt_signed_phases(ctx.thread, sk, msum_out), a_v ^ b_v ^ c_v, Encoding.SIGNED)

            # 6. Full 8-bit add and full 8x8 Dadda multiply end-to-end.
            u8 = np_rng.integers(0, 256, size=(args.samples,), dtype=numpy.int64)
            v8 = np_rng.integers(0, 256, size=(args.samples,), dtype=numpy.int64)
            u_ct = encrypt_signed_uint(ctx.thread, ctx.rng, sk, u8, 8)
            v_ct = encrypt_signed_uint(ctx.thread, ctx.rng, sk, v8, 8)
            add_ct = add_uint(ev, u_ct, v_ct)
            mul_ct = mul_uint(ev, u_ct, v_ct, full=True, mode='dadda')
            ctx.thread.synchronize()
            add_dec = decrypt_signed_uint(ctx.thread, sk, add_ct)
            mul_dec = decrypt_signed_uint(ctx.thread, sk, mul_ct)
            rec['add8_e2e'] = {
                'int_failures': int(numpy.count_nonzero(add_dec != ((u8 + v8) & 0xFF))),
                **_summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, add_ct),
                    (((((u8 + v8) & 0xFF)[:, None] >> numpy.arange(8)) & 1) != 0),
                    Encoding.SIGNED),
            }
            rec['mul8_full_dadda_e2e'] = {
                'int_failures': int(numpy.count_nonzero(mul_dec != (u8 * v8))),
                **_summarize_signed_phase(
                    decrypt_signed_phases(ctx.thread, sk, mul_ct),
                    ((((u8 * v8)[:, None] >> numpy.arange(16)) & 1) != 0),
                    Encoding.SIGNED),
            }

            diag = _nvidia_tgsw_backend(params.tgsw_params, device_id=ctx.thread.device_id).diagnostics()
            observed_variant = diag['last_blind_rotate_variant']

        veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)
        dt = time.perf_counter() - t0
        per_key.append({'key_idx': key_idx, 'seed': seed, 'elapsed_s': round(dt, 2), 'patterns': rec})
        print(
            f"key={key_idx + 1}/{args.keys} elapsed_s={dt:.1f} "
            f"coeff0_msq={rec['coeff0_pre_ks']['mean_square']:.2e} "
            f"post_ks_msq={rec['fresh_pbs_post_ks']['mean_square']:.2e} "
            f"fa_indep_msq={rec['fa_3in_indep']['lwe_mean_square']:.2e} "
            f"add8_fails={rec['add8_e2e']['int_failures']} "
            f"mul8_fails={rec['mul8_full_dadda_e2e']['int_failures']}",
            flush=True,
        )

    coeff0_msq = float(numpy.mean([k['patterns']['coeff0_pre_ks']['mean_square'] for k in per_key]))
    post_ks_msq = float(numpy.mean([k['patterns']['fresh_pbs_post_ks']['mean_square'] for k in per_key]))
    fa_indep_lwe = float(numpy.mean([k['patterns']['fa_3in_indep']['lwe_mean_square'] for k in per_key]))
    fa_corr_lwe = float(numpy.mean([k['patterns']['fa_3in_corr']['lwe_mean_square'] for k in per_key]))
    total_failures = sum(
        k['patterns']['coeff0_pre_ks']['failures']
        + k['patterns']['fresh_pbs_post_ks']['failures']
        + k['patterns']['chain_depth4']['failures']
        + k['patterns']['fa_3in_indep']['sum']['failures']
        + k['patterns']['fa_3in_indep']['carry']['failures']
        + k['patterns']['fa_3in_corr']['sum']['failures']
        + k['patterns']['fa_3in_corr']['carry']['failures']
        + k['patterns']['mixed_xor_2B_3S']['failures']
        + k['patterns']['mixed_sum_2B_2B_3S']['failures']
        + k['patterns']['add8_e2e']['failures']
        + k['patterns']['mul8_full_dadda_e2e']['failures']
        for k in per_key
    )
    sources = sorted((ROOT / 'veyl_tfhe').rglob('*.py')) + [
        Path(__file__).resolve(), ROOT / 'benchmarks' / 'estimate_noise.py',
    ]
    summary = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
        'source_files_sha256': {
            str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sources
        },
        'security_profile': args.security_profile,
        'profile': args.security_profile,
        'parameters': parameter_summary(params),
        'rng': 'SecureRNG keys; seeded numpy plaintexts',
        'seed': args.seed,
        'keys': args.keys,
        'samples_per_key': args.samples,
        'elapsed_s': round(time.perf_counter() - t_start, 2),
        'observed_variant': observed_variant,
        'total_bit_failures': int(total_failures),
        'model': {
            'B_proxy': b_proxy,
            'K_proxy': k_proxy,
            'V_out_proxy': v_out,
            'M_proxy': m_proxy,
            'signed_gain9_per_pbs_log2': signed_gain9_log2,
        },
        'empirical_vs_model': {
            'coeff0_pre_ks_msq': coeff0_msq,
            'ratio_coeff0_vs_B': coeff0_msq / b_proxy,
            'post_ks_msq': post_ks_msq,
            'ratio_post_ks_vs_V_out': post_ks_msq / v_out,
            'fa_3in_indep_lwe_msq': fa_indep_lwe,
            'ratio_fa_indep_vs_9V': fa_indep_lwe / (9.0 * v_out),
            'fa_3in_corr_lwe_msq': fa_corr_lwe,
            'ratio_fa_corr_vs_9V': fa_corr_lwe / (9.0 * v_out),
        },
        'note': (
            'Samples within each key share keys and evaluation keys. '
            'This is empirical evidence, not a failure-probability bound.'
        ),
        'per_key': per_key,
    }
    print(
        f"aggregate keys={args.keys} samples={args.samples} "
        f"total_bit_failures={total_failures} "
        f"coeff0_over_B={summary['empirical_vs_model']['ratio_coeff0_vs_B']:.3f} "
        f"post_ks_over_V_out={summary['empirical_vs_model']['ratio_post_ks_vs_V_out']:.3f} "
        f"fa_indep_over_9V={summary['empirical_vs_model']['ratio_fa_indep_vs_9V']:.3f} "
        f"fa_corr_over_9V={summary['empirical_vs_model']['ratio_fa_corr_vs_9V']:.3f}",
        flush=True,
    )
    return summary


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--integer', action='store_true',
        help='check signed-bit integer phase error and end-to-end circuits (requires integer-128)')
    parser.add_argument(
        '--degrees', nargs='+', type=int, choices=[1024, 2048],
        help='ring degrees to check (1024 or 2048)')
    parser.add_argument(
        '--security-profile',
        choices=['balanced-128', 'conservative-128', 'integer-128'],
        help='security profile name; omit to use research parameters (default: integer-128 with --integer)')
    parser.add_argument(
        '--lwe-dimension', type=int,
        help='override LWE dimension; other values use conservative-128 without a profile')
    parser.add_argument(
        '--lwe-noise-stddev', type=float,
        help='override LWE noise stddev in torus units; other values use conservative-128')
    parser.add_argument(
        '--gates', nargs='+', choices=['nand', 'xor', 'mux'], default=['nand'],
        help='Boolean gates to check (default: nand)')
    parser.add_argument(
        '--keys', type=int,
        help='independent key sets to check (default: 2; 16 with --integer)')
    parser.add_argument(
        '--batch-size', type=int, default=32,
        help='batch size of ciphertext bits per Boolean circuit (default: 32)')
    parser.add_argument(
        '--samples', type=int,
        help='samples per key in --integer mode (default: 256)')
    parser.add_argument(
        '--depth', type=int, default=16,
        help='sequential circuit depth in gates for Boolean mode (default: 16)')
    parser.add_argument(
        '--seed', type=int, default=2026,
        help='random seed for synthetic plaintexts in --integer mode (default: 2026)')
    parser.add_argument(
        '--output', type=Path,
        help='output JSON report path (default: artifacts/noise.json; artifacts/integer-128-noise.json with --integer)')
    args = parser.parse_args(argv)
    if args.integer:
        if args.lwe_dimension is not None or args.lwe_noise_stddev is not None:
            parser.error('--integer cannot be combined with LWE overrides')
        if args.security_profile is None:
            args.security_profile = 'integer-128'
        elif args.security_profile != 'integer-128':
            parser.error('--integer requires --security-profile integer-128')
        if args.degrees and args.degrees != [2048]:
            parser.error('--integer requires degree 2048 only')
        args.degrees = [2048]
        args.keys = 16 if args.keys is None else args.keys
        args.samples = 256 if args.samples is None else args.samples
        args.output = Path('artifacts/integer-128-noise.json') if args.output is None else args.output
        if args.keys < 1 or args.samples < 1:
            parser.error('--keys and --samples must be positive')
        return args

    if args.samples is not None:
        parser.error('--samples requires --integer')
    args.keys = 2 if args.keys is None else args.keys
    args.output = Path('artifacts/noise.json') if args.output is None else args.output
    if args.keys < 1 or args.depth < 1 or args.batch_size < 4:
        parser.error('--keys and --depth must be positive; --batch-size must be at least 4')
    custom = args.lwe_dimension is not None or args.lwe_noise_stddev is not None
    args.degrees = args.degrees or ([2048] if args.security_profile or custom else [1024, 2048])
    try:
        for degree in args.degrees:
            veyl_tfhe.VeylParameters(**parameter_kwargs(
                degree, args.security_profile, args.lwe_dimension, args.lwe_noise_stddev))
    except ValueError as error:
        parser.error(str(error))
    return args


def main(argv=None):
    args = _parse_args(argv)
    if args.integer:
        report = check_integer(args)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
        print(f'Wrote {args.output}', flush=True)
        return

    parameters = [veyl_tfhe.VeylParameters(**parameter_kwargs(
        degree, args.security_profile, args.lwe_dimension, args.lwe_noise_stddev))
        for degree in args.degrees]
    exported = export_parameters([], args.security_profile)
    exported['instances'] = [parameter_summary(params) for params in parameters]
    sources = sorted((ROOT / 'veyl_tfhe').rglob('*.py')) + [Path(__file__).resolve()]
    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
        'source_files_sha256': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sources},
        'parameters': exported,
        'parameter_overrides': {'lwe_dimension': args.lwe_dimension,
                                'lwe_noise_stddev': args.lwe_noise_stddev},
        'rng': 'SecureRNG', 'gates': args.gates, 'security_profile': args.security_profile,
        'note': 'Samples within each circuit share keys and inputs. This is empirical evidence, not a failure-probability bound.',
        'results': [],
    }
    for degree, params in zip(args.degrees, parameters):
        result = check_degree(degree, args.keys, args.batch_size, args.depth,
                              args.security_profile, args.gates, parameters=params)
        report['results'].append(result)
        print(f'degree={degree} checked={args.keys * args.depth * args.batch_size * len(args.gates)} failures=0')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
