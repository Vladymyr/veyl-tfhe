#!/usr/bin/env python3
"""Measure decrypted phase error in bounded Boolean and signed-bit integer circuits."""

import argparse
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

_START = time.perf_counter()

import numpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import veyl_tfhe
from veyl_tfhe import integer
from veyl_tfhe.lwe import lwe_decrypt
from veyl_tfhe.parameter_tuning import CONSERVATIVE_128

try:
    from .estimate_noise import (
        TraceEvaluator, batched_forms, mixed_forms, noise_budget, signed_integer_noise_budget)
    from .estimate_security import export_parameters
except ImportError:
    from estimate_noise import (
        TraceEvaluator, batched_forms, mixed_forms, noise_budget, signed_integer_noise_budget)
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


def make_key_pair(ctx, params, *, compact=False):
    secret = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
    key = ctx.make_cloud_key(secret, compact=compact)
    return secret, key.expand(ctx) if compact else key


def phase_errors(secret_key, ciphertext, expected):
    secret = secret_key.lwe_key.key.get().astype(numpy.int64)
    dot = ciphertext.a.get().astype(numpy.int64) @ secret
    phase = (ciphertext.b.get().astype(numpy.int64) - dot).astype(numpy.uint32)
    phase = phase.view(numpy.int32).astype(numpy.float64) / 2**32
    target = numpy.where(expected, 0.125, -0.125)
    return (phase - target + 0.5) % 1.0 - 0.5


def check_degree(degree, keys, batch_size, depth, security_profile=None, gates=('nand',), *,
                 parameters=None, compact=False):
    params = parameters if parameters is not None else veyl_tfhe.VeylParameters(
        **parameter_kwargs(degree, security_profile))
    records = []
    for key_index in range(keys):
        with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=params, batch_size=batch_size, reserved_memory_mb=512)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError(f'Memory plan rejected degree {degree}')
            secret_key, cloud_key = make_key_pair(ctx, params, compact=compact)
            vm = ctx.make_virtual_machine(cloud_key)
            rng = numpy.random.default_rng(2026 + key_index)
            lhs = rng.integers(0, 2, batch_size).astype(numpy.bool_)
            rhs = rng.integers(0, 2, batch_size).astype(numpy.bool_)
            lhs[:4] = [False, False, True, True]
            rhs[:4] = [False, True, False, True]
            initial = ctx.encrypt(secret_key, lhs, compact=compact)
            other = ctx.encrypt(secret_key, rhs, compact=compact)
            if compact:
                initial, other = initial.expand(ctx), other.expand(ctx)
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


def _statistics(errors, prefix=''):
    return {
        f'{prefix}mean': float(errors.mean()),
        f'{prefix}mean_square': float(numpy.mean(errors * errors)),
        f'{prefix}max_abs': float(numpy.abs(errors).max()),
    }


def _bit_statistics(errors, wrong):
    return {'count': int(errors.size), **_statistics(errors), 'variance': float(numpy.var(errors)),
            'failures': int(numpy.count_nonzero(wrong))}


def _summarize_signed_phase(phases, expected_bits, encoding):
    expected = numpy.asarray(expected_bits, dtype=numpy.bool_)
    return _bit_statistics(
        integer.phase_error_signed_torus(phases, expected, encoding), (phases > 0) != expected)


def _ms_errors(secret_key, ct, centers, degree):
    """Phase errors after modulus switching. They include the errors of the input."""
    from veyl_tfhe.numeric_functions_cpu import modulus_switch_phases_reference

    two_n = 2 * degree
    secret = secret_key.lwe_key.key.get().astype(numpy.int64)
    bara, barb = modulus_switch_phases_reference(ct.a.get(), ct.b.get(), two_n)
    phase = barb.astype(numpy.int64) - bara.astype(numpy.int64) @ secret
    expected = numpy.rint(centers.view(numpy.uint32) / 2.0**32 * two_n).astype(numpy.int64)
    return ((phase - expected + degree) % two_n - degree) / float(two_n)


def _phase_errors(thr, secret_key, ct, centers):
    """Return the errors of the phases, and where a phase has the wrong sign."""
    phases = lwe_decrypt(thr, ct, secret_key.lwe_key)
    errors = (phases.astype(numpy.int64) - centers).astype(numpy.int32) / 2.0**32
    return errors, (phases > 0) != (centers > 0)


def _merge(records, samples):
    """Combine the statistics of separate samples, given the sample count of each record."""
    weights = [record.get('count', count) for record, count in zip(records, samples)]
    merged = {}
    for name in records[0]:
        values = [record[name] for record in records]
        if isinstance(values[0], dict):
            merged[name] = _merge(values, weights)
        elif name in ('count', 'failures', 'int_failures'):
            merged[name] = sum(values)
        elif name.startswith('max_') or name.endswith('_max_abs'):
            merged[name] = max(values)
        elif name != 'variance':
            merged[name] = float(numpy.average(values, weights=weights))
    if 'variance' in records[0]:
        merged['variance'] = merged['mean_square'] - merged['mean']**2
    return merged


def _total(record, name):
    return sum(_total(value, name) if isinstance(value, dict) else value * (key == name)
               for key, value in record.items() if isinstance(value, (dict, int)))


def _integer_cases(rng, samples):
    """Return ``{name: (operands, circuit, expected results)}``.

    An operand is ``(kind, values, bit_width, signed)``. The kind is an encoding, or ``'mux'``
    for outputs of a Boolean MUX gate, which have two bootstraps of noise.
    """
    def draw(low, high, *shape, edges=(0, 1, 0, 1)):
        values = rng.integers(low, high, (samples, *shape))
        for index, edge in zip(range(samples), edges):
            values[index] = high - 1 if edge else low
        return values

    def wrap(values, width):
        half = 1 << (width - 1)
        return (values + half) % (2 * half) - half

    u, v = rng.integers(0, 256, (2, samples))
    a, b = draw(-128, 128), draw(-128, 128, edges=(0, 0, 1, 1))
    m, n, s = draw(-8, 8), rng.integers(-8, 8, samples), rng.integers(-8, 8, samples)
    x, y, eight = draw(-8, 8), rng.integers(0, 16, samples), draw(0, 256, 8)
    total, other = eight.sum(axis=1), rng.integers(0, 2048, samples)
    flags = rng.integers(0, 2, (samples, 16)).astype(bool)
    flags[0] = False
    weights, offset = [7, -5, -7, 3, 6], -11
    score = 6 * x - 5 * y + 3 * (x >> 3) + offset
    table = numpy.array([12, -5, 0, 100, 127, 3, 3, 77, -128, 9, 31, 64, 1, -2, 100, 17])
    entry = rng.integers(0, 64, samples)
    entry[::2] %= 16
    found = numpy.where(entry < 16, table[entry % 16], 0)
    m_bits = ((m[:, None] >> numpy.arange(4)) & 1).astype(bool)

    def signed(ev, a, b):
        return [integer.negative(ev, a), integer.absolute(ev, a), integer.minimum(ev, a, b, mode='tree'),
                integer.lt(ev, a, b, mode='ripple')]

    def mux(ev, m, n, s):
        # The same ciphertext twice, two ciphertexts, and both encodings.
        return [integer.bitwise_and(ev, m, m), integer.eq(ev, m, m), integer.eq(ev, m, n),
                integer.eq(ev, m, s), integer.mul(ev, m, n, full=True), integer.add(ev, m, n),
                integer.any_of(ev, m), integer.all_of(ev, m)]

    def weighted(ev, x, y):
        sign = integer.shift_right(ev, x, 3)
        score = integer.weighted_sum(ev, [x, y, x, sign, integer.cast(ev, x, 6)], weights, offset=offset)
        return [score, integer.select(ev, integer.lt(ev, 0, score), score, 0)]

    def division(ev, a, m):
        return [*integer.divide(ev, a, 10), *integer.divide(ev, m, 3)]

    def tables(ev, entry):
        value = integer.lookup(ev, table, entry)
        return [value, integer.add(ev, value, value)]

    def totals(ev, eight, other):
        total = integer.sum_of(ev, eight, axis=1)
        return [total, integer.le(ev, 1000, total), integer.maximum(ev, total, other)]

    signed_bits, boolean_bits, mux_bits = u % 8, v % 8, m % 8
    form_inputs = [('signed', signed_bits, 3, False), ('boolean', boolean_bits, 3, False),
                   ('mux', mux_bits, 3, False)]
    zero = numpy.zeros_like(signed_bits)
    mixed = (signed_bits + boolean_bits) % 8
    form_results = [
        zero, zero, zero, boolean_bits, boolean_bits, zero, mux_bits == 0,
        boolean_bits & mux_bits, boolean_bits == mux_bits, boolean_bits, signed_bits, mixed,
        (mixed + signed_bits) % 8, mixed]
    return {
        'mixed_forms': (form_inputs, mixed_forms, form_results),
        'batched_forms': (form_inputs, batched_forms, form_results),
        'add8_e2e': ([('signed', u, 8, False), ('signed', v, 8, False)],
                     lambda ev, u, v: [integer.add(ev, u, v)], [(u + v) % 256]),
        'mul8_full_dadda_e2e': ([('signed', u, 8, False), ('signed', v, 8, False)],
                                lambda ev, u, v: [integer.mul(ev, u, v, full=True)], [u * v]),
        'signed8': ([('signed', a, 8, True), ('signed', b, 8, True)], signed,
                    [wrap(-a, 8), abs(a), numpy.minimum(a, b), a < b]),
        'signed_mul8_full': ([('signed', a, 8, True), ('signed', b, 8, True)],
                             lambda ev, a, b: [integer.mul(ev, a, b, full=True)], [a * b]),
        'mux_inputs4': ([('mux', m, 4, True), ('mux', n, 4, True), ('signed', s, 4, True)], mux,
                        [m, m == m, m == n, m == s, m * n, wrap(m + n, 4),
                         m_bits.any(axis=1), m_bits.all(axis=1)]),
        'weighted_sum_select': ([('signed', x, 4, True), ('boolean', y, 4, False)], weighted,
                                [score, numpy.maximum(score, 0)]),
        'sum_of_eight8_compare': ([('signed', eight, 8, False), ('signed', other, 11, False)], totals,
                                  [total, total >= 1000, numpy.maximum(total, other)]),
        'flags16': ([('signed', flags, None, False)],
                    lambda ev, x: [integer.count_ones(ev, x, 1), integer.any_of(ev, x, 1), integer.all_of(ev, x, 1)],
                    [flags.sum(axis=1), flags.any(axis=1), flags.all(axis=1)]),
        'divide_public': ([('signed', a, 8, True), ('mux', m, 4, True)], division,
                          [a // 10, a % 10, m // 3, m % 3]),
        'lookup16': ([('signed', entry, 6, False)], tables, [found, wrap(2 * found, 8)]),
    }


def _encode_operand(operand, encrypt_bits):
    kind, values, bit_width, signed = operand
    bits = values if bit_width is None else integer._split_integers(values, bit_width, signed)
    return replace(encrypt_bits(bits, kind), l1_norm=2 if kind == 'mux' else 1,
                   bit_width=bit_width, signed=signed)


def _run_exact(operands, circuit, degree, rotation_widths=(1, 0)):
    ev = TraceEvaluator(degree)
    ev._rotation_widths = lambda: rotation_widths
    inputs = [_encode_operand(operand, lambda bits, kind: ev.encrypt_bits(
        bits, encoding='boolean' if kind == 'mux' else kind)) for operand in operands]
    return ev, inputs, circuit(ev, *inputs)


def _check_circuit(ctx, secret_key, cloud_key, operands, circuit, expected):
    """Run a circuit and compare every phase with an exact evaluation of the same circuit."""
    ev, vm = ctx.make_integer_evaluator(cloud_key), ctx.make_virtual_machine(cloud_key)
    exact, exact_inputs, exact_results = _run_exact(
        operands, circuit, ev.polynomial_degree, ev._rotation_widths())

    def encrypt_bits(bits, kind):
        if kind != 'mux':
            return integer.encrypt_signed_bits(ctx.thread, ctx.rng, secret_key, bits, encoding=kind)
        condition = numpy.random.default_rng(bits.size).integers(0, 2, bits.shape).astype(bool)
        # The branch that the gate does not select holds the wrong bit.
        ciphertext = vm.gate_mux(*(
            ctx.encrypt(secret_key, value) for value in (condition, bits == condition, bits != condition)))
        return integer.BitArray.from_boolean_ciphertext(ciphertext, l1_norm=2)

    def errors_of(ciphertext, centers):
        return [part.ravel() for part in _phase_errors(ctx.thread, secret_key, ciphertext, centers)]

    def summary(parts):
        return _bit_statistics(*map(numpy.concatenate, zip(*parts)))

    inputs = [_encode_operand(operand, encrypt_bits) for operand in operands]
    trace, before, bootstraps = iter(exact.trace), defaultdict(list), []
    submit = ev.pbs_wave

    def pbs_wave(items):
        results = submit(items)
        ctx.wait_current_stream()  # Decryption waits with a busy CPU core, which heats a laptop.
        for (expr, lut), result in zip(items, results):
            centers, l1_norm, radius, exact_lut, output = next(trace)
            if (expr.l1_norm, lut) != (l1_norm, exact_lut):
                raise RuntimeError('The GPU and the exact evaluator ran different circuits')
            before[l1_norm, radius].append((
                errors_of(expr.data, centers)[0],
                _ms_errors(secret_key, expr.data, centers, ev.polynomial_degree).ravel()))
            bootstraps.append(errors_of(result.to_lwe(), output))
        return results

    ev.pbs_wave = pbs_wave
    results = circuit(ev, *inputs)
    del ev.pbs_wave
    if next(trace, None) is not None:
        raise RuntimeError('The GPU and the exact evaluator ran different circuits')

    int_failures = 0
    for result, plain, want in zip(results, exact_results, expected, strict=True):
        decrypt = ctx.decrypt if result.bit_width is None else ctx.decrypt_integer
        check = exact.decrypt_bits if result.bit_width is None else exact.decrypt_integer
        if not numpy.array_equal(check(plain), want):
            raise RuntimeError('The exact evaluation of the circuit is wrong')
        int_failures += int(numpy.count_nonzero(decrypt(secret_key, result) != want))
    record = {
        'int_failures': int_failures,
        **summary(errors_of(x.to_lwe(), plain.data) for x, plain in zip(results, exact_results)),
        'bootstraps': summary(bootstraps),
        'before_bootstrap': {},
    }
    for (l1_norm, radius), parts in sorted(before.items()):
        lwe, switched = map(numpy.concatenate, zip(*parts))
        record['before_bootstrap'][f'l1={l1_norm} radius={radius!r}'] = {
            'count': int(lwe.size), **_statistics(lwe, 'lwe_'), **_statistics(switched, 'ms_'),
            'max_ms_error_over_radius': float(numpy.abs(switched).max() / radius)}
    mux = [errors_of(x.to_lwe(), plain.data) for operand, x, plain in zip(operands, inputs, exact_inputs)
           if operand[0] == 'mux']
    if mux:
        record['mux_outputs'] = summary(mux)
    return record


def _check_primitives(ctx, sk, ck, extracted_key, np_rng, samples):
    """Measure single bootstraps, full adders and mixed forms. ``extracted_key`` is the TLWE key."""
    from veyl_tfhe.bootstrap import bootstrap_lut
    from veyl_tfhe.integer import (
        Encoding, QUARTER_T32, SIGNED_THETA, decrypt_signed_phases, encrypt_signed_bits, signed_sign_lut)
    from veyl_tfhe.lwe import LweSampleArray

    thr, params, rec = ctx.thread, ck.params, {}
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    ev = ctx.make_integer_evaluator(ck)

    # 0. Coeff-0 pre-KS (no_keyswitch=True) vs post-KS noise model check.
    x_v = np_rng.integers(0, 2, size=samples, dtype=numpy.bool_)
    x_ct = encrypt_signed_bits(thr, ctx.rng, sk, x_v, encoding=Encoding.SIGNED)
    sign_tv = signed_sign_lut(degree, Encoding.SIGNED)
    ext_out = LweSampleArray.empty(
        thr, params.tgsw_params.tlwe_params.extracted_lweparams, x_ct.shape)
    bootstrap_lut(
        thr, ext_out, ck.bootstrap_key, ck.keyswitch_key,
        sign_tv, x_ct.to_lwe(), no_keyswitch=True)
    thr.synchronize()
    ext_phases = lwe_decrypt(thr, ext_out, extracted_key)
    rec['coeff0_pre_ks'] = _summarize_signed_phase(ext_phases, x_v, Encoding.SIGNED)

    # 1. Fresh -> PBS -> post-KS (single PBS).
    (x1_ct,) = ev.pbs_wave([(ev.linear_comb([(1, x_ct)]), 'sign_s')])
    thr.synchronize()
    rec['fresh_pbs_post_ks'] = _summarize_signed_phase(
        decrypt_signed_phases(thr, sk, x1_ct), x_v, Encoding.SIGNED)

    # 2. Chained depth 4.
    cur = x1_ct
    for _ in range(3):
        (cur,) = ev.pbs_wave([(ev.linear_comb([(1, cur)]), 'sign_s')])
    thr.synchronize()
    rec['chain_depth4'] = _summarize_signed_phase(
        decrypt_signed_phases(thr, sk, cur), x_v, Encoding.SIGNED)

    # Independent chained signed bits a, b, c.
    a_v = np_rng.integers(0, 2, size=samples, dtype=numpy.bool_)
    b_v = np_rng.integers(0, 2, size=samples, dtype=numpy.bool_)
    c_v = np_rng.integers(0, 2, size=samples, dtype=numpy.bool_)
    a1, b1, c1 = ev.pbs_wave([
        (ev.linear_comb([(1, encrypt_signed_bits(thr, ctx.rng, sk, a_v))]), 'sign_s'),
        (ev.linear_comb([(1, encrypt_signed_bits(thr, ctx.rng, sk, b_v))]), 'sign_s'),
        (ev.linear_comb([(1, encrypt_signed_bits(thr, ctx.rng, sk, c_v))]), 'sign_s'),
    ])

    # 3. 3-input independent full adder (a + b + c, gain 9).
    fa_expr = ev.linear_comb([(1, a1), (1, b1), (1, c1)])
    fa_centers = (
        (2 * (a_v.astype(numpy.int64) + b_v.astype(numpy.int64) + c_v.astype(numpy.int64)) - 3)
        * SIGNED_THETA
    ).astype(numpy.int32)
    fa_pre_lwe = _statistics(_phase_errors(thr, sk, fa_expr.data, fa_centers)[0], 'lwe_')
    fa_pre_ms = _statistics(_ms_errors(sk, fa_expr.data, fa_centers, degree), 'ms_')
    s_out, c_out = ev.pbs_wave([(fa_expr, 'parity_s'), (fa_expr, 'sign_s')])
    thr.synchronize()
    want_s = a_v ^ b_v ^ c_v
    want_c = (a_v.astype(numpy.int64) + b_v.astype(numpy.int64) + c_v.astype(numpy.int64)) >= 2
    rec['fa_3in_indep'] = {
        **fa_pre_lwe,
        **fa_pre_ms,
        'sum': _summarize_signed_phase(
            decrypt_signed_phases(thr, sk, s_out), want_s, Encoding.SIGNED),
        'carry': _summarize_signed_phase(
            decrypt_signed_phases(thr, sk, c_out), want_c, Encoding.SIGNED),
    }

    # 4. 3-input correlated full adder: sum(fa) + carry(fa) + c1.
    corr_expr = ev.linear_comb([(1, s_out), (1, c_out), (1, c1)])
    corr_centers = (
        (2 * (want_s.astype(numpy.int64) + want_c.astype(numpy.int64) + c_v.astype(numpy.int64)) - 3)
        * SIGNED_THETA
    ).astype(numpy.int32)
    corr_pre_lwe = _statistics(_phase_errors(thr, sk, corr_expr.data, corr_centers)[0], 'lwe_')
    corr_pre_ms = _statistics(_ms_errors(sk, corr_expr.data, corr_centers, degree), 'ms_')
    cs_out, cc_out = ev.pbs_wave([(corr_expr, 'parity_s'), (corr_expr, 'sign_s')])
    thr.synchronize()
    rec['fa_3in_corr'] = {
        **corr_pre_lwe,
        **corr_pre_ms,
        'sum': _summarize_signed_phase(
            decrypt_signed_phases(thr, sk, cs_out),
            want_s ^ want_c ^ c_v, Encoding.SIGNED),
        'carry': _summarize_signed_phase(
            decrypt_signed_phases(thr, sk, cc_out),
            (want_s.astype(numpy.int64) + want_c.astype(numpy.int64) + c_v.astype(numpy.int64)) >= 2,
            Encoding.SIGNED),
    }

    # 5. Mixed-amplitude (2*a_B + 3*b_S + 1/4) and (-(2*a_B + 2*b_B + 3*c_S)).
    ab_ct = encrypt_signed_bits(thr, ctx.rng, sk, a_v, encoding=Encoding.BOOLEAN)
    bb_ct = encrypt_signed_bits(thr, ctx.rng, sk, b_v, encoding=Encoding.BOOLEAN)
    ab1, bb1 = ev.pbs_wave([
        (ev.linear_comb([(1, ab_ct)], decision_radius=0.125), 'sign_b'),
        (ev.linear_comb([(1, bb_ct)], decision_radius=0.125), 'sign_b'),
    ])
    mxor_expr = ev.linear_comb(
        [(2, ab1), (3, b1)], constant_t32=QUARTER_T32, decision_radius=integer.MIXED_QUARTER_RADIUS)
    msum_expr = ev.linear_comb(
        [(-2, ab1), (-2, bb1), (-3, c1)], decision_radius=integer.MIXED_QUARTER_RADIUS)
    mxor_out, msum_out = ev.pbs_wave([(mxor_expr, 'sign_s'), (msum_expr, 'sign_s')])
    thr.synchronize()
    rec['mixed_xor_2B_3S'] = _summarize_signed_phase(
        decrypt_signed_phases(thr, sk, mxor_out), a_v ^ b_v, Encoding.SIGNED)
    rec['mixed_sum_2B_2B_3S'] = _summarize_signed_phase(
        decrypt_signed_phases(thr, sk, msum_out), a_v ^ b_v ^ c_v, Encoding.SIGNED)
    return rec


def _write_json(path, value):
    """Replace a file as a whole, so a stopped run leaves no partial file."""
    partial = path.with_suffix('.partial')
    partial.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    os.replace(partial, path)


def _integer_keys(ctx, params, path):
    """Return the secret, cloud and TLWE keys of one key set. A later part loads them again."""
    from veyl_tfhe.bootstrap import BootstrapKey
    from veyl_tfhe.lwe import LweKey, LweKeyswitchKey
    from veyl_tfhe.tgsw import TGswKey

    if path.exists():
        with path.open('rb') as file:
            return ctx.load_secret_key(file), ctx.load_cloud_key(file), LweKey.load(file, ctx.thread)
    # Generate the keys explicitly to keep the TGSW key for the probe before the key switch.
    secret_key = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
    tgsw_key = TGswKey.from_rng(ctx.thread, params.tgsw_params, ctx.rng)
    cloud_key = veyl_tfhe.VeylCloudKey(
        params, BootstrapKey.from_rng(ctx.thread, ctx.rng, secret_key.lwe_key, tgsw_key),
        LweKeyswitchKey.from_tgsw_key(
            ctx.thread, ctx.rng, params.ks_decomp_length, secret_key.lwe_key, tgsw_key))
    ctx._retain_nvidia_backend(cloud_key)
    extracted_key = LweKey.from_tlwe_key(
        params.tgsw_params.tlwe_params.extracted_lweparams, tgsw_key.tlwe_key)
    partial = path.with_suffix('.partial')
    with partial.open('wb') as file:
        for key in (secret_key, cloud_key, extracted_key):
            key.dump(file)
    os.replace(partial, path)
    return secret_key, cloud_key, extracted_key


def _source_state():
    sources = sorted((ROOT / 'veyl_tfhe').rglob('*.py')) + [
        Path(__file__).resolve(), ROOT / 'benchmarks' / 'estimate_noise.py']
    return {
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True, cwd=ROOT).strip(),
        'source_dirty': bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True, cwd=ROOT).strip()),
        'source_files_sha256': {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
    }


PART_SAMPLES = 16  # samples of one saved measurement, a few seconds of work


def check_integer(args):
    """Measure the parts that are still missing. Return the report, or None if time runs out."""
    params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
    folder = args.output.with_suffix('.parts')
    folder.mkdir(parents=True, exist_ok=True)
    settings = {
        **_source_state(), 'security_profile': args.security_profile, 'profile': args.security_profile,
        'parameters': parameter_summary(params), 'seed': args.seed, 'keys': args.keys,
        'samples_per_key': args.samples}
    settings_path = folder / 'settings.json'
    if not settings_path.exists():
        _write_json(settings_path, settings)
    elif json.loads(settings_path.read_text()) != settings:
        raise SystemExit(f'{folder} belongs to other code or settings. Use another --output.')

    def part_path(key, first, name):
        return folder / f'key{key}-{first}-{name}.json'

    names = ['primitives', *_integer_cases(numpy.random.default_rng(0), 4)]
    parts = [(key, first, name) for key in range(args.keys)
             for first in range(0, args.samples, PART_SAMPLES) for name in names]
    seconds = [json.loads(part_path(*part).read_text())['seconds']
               for part in parts if part_path(*part).exists()]
    print(f'{len(seconds)} of {len(parts)} parts are in {folder}', flush=True)
    measured = 0
    for key in range(args.keys):
        missing = [part for part in parts if part[0] == key and not part_path(*part).exists()]
        key_path = folder / f'key{key}.bin'
        if missing:
            with veyl_tfhe.Context(
                    api='NVIDIA', rng=veyl_tfhe.SecureRNG(), enable_memory_pool=False) as ctx:
                plan = ctx.plan_cuda_fullstack(
                    parameters=params, batch_size=PART_SAMPLES, reserved_memory_mb=512)
                if not plan.can_build_keys or not plan.fits_requested_batch:
                    raise RuntimeError('Memory plan rejected the integer noise check')
                keys = _integer_keys(ctx, params, key_path)
                for _, first, name in missing:
                    # Stop while the slowest part, or 5 seconds, still fits.
                    needed = args.pause + max([5.0, *seconds])
                    if args.max_seconds and measured and (
                            time.perf_counter() - _START + needed > args.max_seconds):
                        print(f'{len(seconds)} of {len(parts)} parts are done. '
                              'Run the same command again.', flush=True)
                        return None
                    if measured:
                        time.sleep(args.pause)
                    seconds.append(_measure_part(
                        ctx, keys, args.seed, key, first, name, min(PART_SAMPLES, args.samples - first),
                        part_path(key, first, name)))
                    measured += 1
                del keys
            veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)
        key_path.unlink(missing_ok=True)
    return _integer_report(params, settings, [
        (key, name, json.loads(part_path(key, first, name).read_text())) for key, first, name in parts])


def _measure_part(ctx, keys, seed, key, first, name, samples, path):
    from veyl_tfhe.tgsw import _nvidia_tgsw_backend

    start = time.perf_counter()
    secret_key, cloud_key, extracted_key = keys
    rng = numpy.random.default_rng([seed, key, first])
    if name == 'primitives':
        record = _check_primitives(ctx, secret_key, cloud_key, extracted_key, rng, samples)
    else:
        record = {name: _check_circuit(ctx, secret_key, cloud_key, *_integer_cases(rng, samples)[name])}
    device = ctx.thread.device_id
    diagnostics = _nvidia_tgsw_backend(cloud_key.params.tgsw_params, device_id=device).diagnostics()
    seconds = time.perf_counter() - start
    _write_json(path, {
        'samples': samples, 'seconds': round(seconds, 2), 'variant': diagnostics['last_blind_rotate_variant'],
        'device': str(veyl_tfhe.find_devices()[device]), 'patterns': record})
    print(f"key={key} samples={first}-{first + samples - 1} {name} seconds={seconds:.1f} "
          f"bit_failures={_total(record, 'failures')} int_failures={_total(record, 'int_failures')}", flush=True)
    return seconds


def _integer_report(params, settings, parts):
    budget, signed_budget = noise_budget(params), signed_integer_noise_budget(params)
    bootstrap, keyswitch = budget['bootstrap_variance_proxy'], budget['keyswitch_variance_proxy']
    output = signed_budget['single_pbs_output_variance_proxy']
    modulus_switch = budget['modulus_switch_variance_proxy']

    per_key = []
    for key in range(settings['keys']):
        patterns = {}
        for name in dict.fromkeys(name for _, name, _ in parts):
            chosen = [part for number, part_name, part in parts if (number, part_name) == (key, name)]
            patterns.update(_merge([part['patterns'] for part in chosen], [part['samples'] for part in chosen]))
        per_key.append({
            'key_idx': key,
            'elapsed_s': round(sum(part['seconds'] for number, _, part in parts if number == key), 2),
            'patterns': patterns})

    def mean_square(pattern, name='mean_square'):
        return float(numpy.mean([entry['patterns'][pattern][name] for entry in per_key]))

    circuits = [pattern for entry in per_key for pattern in entry['patterns'].values()
                if 'before_bootstrap' in pattern]
    classes = defaultdict(list)
    for circuit in circuits:
        for name, record in circuit['before_bootstrap'].items():
            classes[name].append(record)
    before = {}
    for name, records in sorted(classes.items()):
        record = _merge(records, [1] * len(records))
        gain = int(name.split()[0].removeprefix('l1='))**2
        if gain:  # noiseless public inputs have no input noise
            record['ratio_lwe_vs_model'] = record['lwe_mean_square'] / (gain * output)
        record['ratio_ms_vs_model'] = record['ms_mean_square'] / (gain * output + modulus_switch)
        before[name] = record
    bootstraps = _merge([circuit['bootstraps'] for circuit in circuits], [1] * len(circuits))
    mux_records = [circuit['mux_outputs'] for circuit in circuits if 'mux_outputs' in circuit]
    mux = _merge(mux_records, [1] * len(mux_records))
    coeff0, post_ks = mean_square('coeff0_pre_ks'), mean_square('fresh_pbs_post_ks')
    independent = mean_square('fa_3in_indep', 'lwe_mean_square')
    correlated = mean_square('fa_3in_corr', 'lwe_mean_square')
    return {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        **settings,
        'rng': 'SecureRNG keys; plaintexts from numpy default_rng([seed, key, first sample])',
        'elapsed_s': round(sum(part['seconds'] for _, _, part in parts), 2),
        'devices': sorted({part['device'] for _, _, part in parts}),
        'observed_variants': sorted({part['variant'] for _, _, part in parts}),
        'total_bit_failures': sum(_total(entry, 'failures') for entry in per_key),
        'total_int_failures': sum(_total(entry, 'int_failures') for entry in per_key),
        'model': {
            'B_proxy': bootstrap, 'K_proxy': keyswitch, 'V_out_proxy': output, 'M_proxy': modulus_switch,
            'signed_gain9_per_pbs_log2':
                signed_budget['per_pbs_conditional_log2_failure_upper_bound']['signed_gain9_3input'],
        },
        'empirical_vs_model': {
            'coeff0_pre_ks_msq': coeff0, 'ratio_coeff0_vs_B': coeff0 / bootstrap,
            'post_ks_msq': post_ks, 'ratio_post_ks_vs_V_out': post_ks / output,
            'fa_3in_indep_lwe_msq': independent, 'ratio_fa_indep_vs_9V': independent / (9.0 * output),
            'fa_3in_corr_lwe_msq': correlated, 'ratio_fa_corr_vs_9V': correlated / (9.0 * output),
            'circuit_bootstraps': {
                **bootstraps, 'ratio_vs_V_out': bootstraps['mean_square'] / output},
            'mux_outputs': {**mux, 'ratio_vs_4B_plus_K': mux['mean_square'] / (4 * bootstrap + keyswitch)},
            'before_circuit_bootstraps': before,
        },
        'note': (
            'Samples within each key share keys and evaluation keys. '
            'total_bit_failures counts a wrong output bit of a circuit as a result and as a bootstrap. '
            'This is empirical evidence, not a failure-probability bound.'
        ),
        'per_key': per_key,
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--compact', action='store_true',
        help='expand compact cloud keys and inputs before checking Boolean gates')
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
        '--max-seconds', type=float,
        help='stop in --integer mode before this time since the start. The same command continues')
    parser.add_argument(
        '--pause', type=float, default=0.0,
        help='seconds to cool between the parts in --integer mode (default: 0)')
    parser.add_argument(
        '--output', type=Path,
        help='output JSON report path (default: artifacts/noise.json; artifacts/integer-128-noise.json with --integer)')
    args = parser.parse_args(argv)
    if args.integer:
        if args.compact:
            parser.error('--compact is available for Boolean checks only')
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
        if args.pause < 0:
            parser.error('--pause must not be negative')
        return args

    if args.samples is not None or args.max_seconds is not None or args.pause:
        parser.error('--samples, --max-seconds and --pause require --integer')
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
        if report is None:
            return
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
    if args.compact:
        report['compact'] = True
    for degree, params in zip(args.degrees, parameters):
        result = check_degree(degree, args.keys, args.batch_size, args.depth,
                              args.security_profile, args.gates, parameters=params, compact=args.compact)
        report['results'].append(result)
        print(f'degree={degree} checked={args.keys * args.depth * args.batch_size * len(args.gates)} failures=0')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
