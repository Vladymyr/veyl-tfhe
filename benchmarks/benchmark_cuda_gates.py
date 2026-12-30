#!/usr/bin/env python3

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import numpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import veyl_tfhe
from veyl_tfhe._keygen import SEEDED_KEYSWITCH_ENV
from veyl_tfhe.bootstrap import BootstrapKey
from veyl_tfhe.lwe import LweKeyswitchKey
from veyl_tfhe.nvidia.ntt2048_crt import (
    NTT2048_FIELD_CRT28,
    NTT2048_FIELD_ENV,
    NTT2048_FIELD_GOLDILOCKS,
    normalize_ntt2048_field,
)
from veyl_tfhe.tgsw import (
    TGswKey,
    TGswSampleArray,
    _nvidia_tgsw_backend,
    nvidia_transform_tgsw_samples,
    tgsw_encrypt_int,
)
from benchmarks.profile_gate_stages import CONTROLS, command, static_attributes, telemetry, write_report
from benchmarks.collect_cuda_report import _MemorySampler
from benchmarks.check_noise import make_key_pair, parameter_kwargs, parameter_summary

try:
    import cupy
except Exception:  # pragma: no cover - optional at import time
    cupy = None


_MIB = 1024 * 1024


def _reference(gate: str, *inputs):
    if gate == 'mux':
        cond, lhs, rhs = inputs
        return numpy.where(cond, lhs, rhs)
    lhs, rhs = inputs
    if gate == 'nand':
        return numpy.logical_not(numpy.logical_and(lhs, rhs))
    if gate == 'and':
        return numpy.logical_and(lhs, rhs)
    if gate == 'or':
        return numpy.logical_or(lhs, rhs)
    if gate == 'xor':
        return numpy.logical_xor(lhs, rhs)
    raise ValueError(f"Unsupported gate {gate!r}")


def _gate_lane_multiplier(gate: str) -> int:
    return 2 if gate == 'mux' else 1


def _gate_callable(vm, gate: str):
    return getattr(vm, f'gate_{gate}')


def _print_plan(plan):
    estimate = plan.estimate
    print(
        f"plan degree={estimate.tlwe_polynomial_degree} "
        f"can_build_keys={plan.can_build_keys} "
        f"fits_batch={plan.fits_requested_batch} "
        f"recommended_max_batch_size={plan.recommended_max_batch_size} "
        f"cloud_key_mb={estimate.cloud_key_resident_bytes / _MIB:.1f} "
        f"keygen_peak_mb={estimate.keygen_peak_bytes / _MIB:.1f} "
        f"active_workspace_mb={estimate.gate_workspace_bytes(plan.batch_size) / _MIB:.1f} "
        f"cached_workspace_budget_mb={estimate.workspace_cache_budget_bytes / _MIB:.1f} "
        f"ntt_tables_mb={estimate.ntt_table_bytes / _MIB:.1f} "
        f"graph_overhead_mb={estimate.expected_graph_runtime_overhead_bytes / _MIB:.1f} "
        f"safety_reserve_mb={plan.reserved_bytes / _MIB:.1f}")


def _percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(numpy.ceil(fraction * len(ordered))) - 1)]


def _profile_summary(samples):
    by_stage = {}
    for sample in samples:
        entry = by_stage.setdefault(sample['stage'], {'times': [], 'launches': 0})
        entry['times'].append(sample['milliseconds'])
        entry.setdefault('host_times', []).append(sample['host_milliseconds'])
        entry['launches'] += sample['launches']
    return {
        name: {
            'median_ms': statistics.median(entry['times']),
            'min_ms': min(entry['times']),
            'p90_ms': _percentile(entry['times'], 0.9),
            'median_host_ms': statistics.median(entry['host_times']),
            'launches': entry['launches'],
            'samples_ms': entry['times'],
            }
        for name, entry in by_stage.items()
        }


def _stats(values):
    return {
        'min': min(values),
        'median': statistics.median(values),
        'p90': _percentile(values, 0.9),
        'samples': values,
        }


def _check_dispatch(args, backend, variant, *, batch_size=None):
    if backend is None:
        return None
    diagnostic = backend.diagnostics()
    selected = {name: diagnostic[name] for name in (
        'last_blind_rotate_variant', 'last_blind_rotate_mode',
        'last_blind_rotate_fallback', 'grouped_2048_failures')}
    if args.ab_env == 'VEYL_NVIDIA_GROUPED_2048':
        value = (args.ab_baseline_value, args.ab_candidate_value)[variant]
        enabled = value.lower() not in ('0', 'false', 'no', 'off')
        required = '2048_grouped' if enabled else '2048'
        if (selected['last_blind_rotate_variant'] != required
                or selected['last_blind_rotate_mode'] != 'graph'
                or selected['last_blind_rotate_fallback']
                or selected['grouped_2048_failures']):
            raise RuntimeError(f'A/B dispatch mismatch: requested {required}, got {selected}')
    elif args.ab_env == 'VEYL_NVIDIA_COOP_2048' or args.ab_security_profile:
        # A profile A/B runs each key on its own field; classic env A/Bs pin Goldilocks.
        crt28 = selected['last_blind_rotate_variant'].endswith('_crt28')
        fused = crt28 or selected['last_blind_rotate_variant'].endswith('_fused')
        cap = diagnostic['coop_2048_crt28_tile_batch' if crt28 else
                         'coop_2048_fused_tile_batch' if fused else 'coop_2048_tile_batch']
        value = '1' if args.ab_security_profile else (args.ab_baseline_value, args.ab_candidate_value)[variant]
        on = value.lower() not in ('0', 'false', 'no', 'off')
        cooperative = on and batch_size is not None and 0 < batch_size <= cap
        if getattr(args, 'sweep_cooperative', False) and (not crt28 or batch_size > cap):
            raise RuntimeError(f'Cannot compare CRT28 cooperative dispatch at {batch_size} lanes (cap {cap})')
        if crt28:
            sm_count = diagnostic.get('device_attributes', {}).get('MultiProcessorCount', 0)
            use_g256 = (
                not cooperative
                and diagnostic.get('grouped256_2048_crt28_available', False)
                and batch_size is not None
                and sm_count > 0
                and batch_size > sm_count)
            required = (
                '2048_coop2_fused_crt28' if cooperative
                else '2048_grouped256_fused_crt28' if use_g256
                else '2048_grouped_fused_crt28')
        else:
            suffix = '_fused' if fused else ''
            required = ('2048_coop2' if cooperative else '2048_grouped') + suffix
        mode = 'cooperative' if cooperative else 'graph'
        # Only the cooperative-control comparison needs cooperative capacity.
        needs_cap = args.ab_env == 'VEYL_NVIDIA_COOP_2048'
        if ((needs_cap and cap < 1) or selected['last_blind_rotate_variant'] != required
                or selected['last_blind_rotate_mode'] != mode
                or selected['last_blind_rotate_fallback'] or selected['grouped_2048_failures']
                or diagnostic['coop_2048_failures']):
            raise RuntimeError(f'A/B dispatch mismatch: requested {required}, got {selected}')
    elif args.ab_env == NTT2048_FIELD_ENV and diagnostic.get('ring_degree', 2048) == 2048:
        field_val = normalize_ntt2048_field((args.ab_baseline_value, args.ab_candidate_value)[variant])
        coop_enabled = os.getenv('VEYL_NVIDIA_COOP_2048', '1').lower() not in (
            '0', 'false', 'no', 'off')
        if field_val == NTT2048_FIELD_CRT28:
            cap = diagnostic.get('coop_2048_crt28_tile_batch', 0)
            cooperative = coop_enabled and batch_size is not None and 0 < batch_size <= cap
            sm_count = diagnostic.get('device_attributes', {}).get('MultiProcessorCount', 0)
            use_g256 = (
                not cooperative
                and diagnostic.get('grouped256_2048_crt28_available', False)
                and batch_size is not None
                and sm_count > 0
                and batch_size > sm_count)
            required = (
                '2048_coop2_fused_crt28' if cooperative
                else '2048_grouped256_fused_crt28' if use_g256
                else '2048_grouped_fused_crt28')
        else:
            cap = diagnostic.get('coop_2048_fused_tile_batch', 0)
            cooperative = coop_enabled and batch_size is not None and 0 < batch_size <= cap
            required = '2048_coop2_fused' if cooperative else '2048_grouped_fused'
        mode = 'cooperative' if cooperative else 'graph'
        if (selected['last_blind_rotate_variant'] != required
                or selected['last_blind_rotate_mode'] != mode
                or selected['last_blind_rotate_fallback']
                or selected['grouped_2048_failures']
                or diagnostic.get('coop_2048_failures', 0)):
            raise RuntimeError(f'A/B dispatch mismatch: requested {required}, got {selected}')
    elif args.ab_env == SEEDED_KEYSWITCH_ENV and selected['last_blind_rotate_fallback']:
        raise RuntimeError(f'Unexpected blind-rotation fallback during keyswitch A/B: {selected}')
    return selected


@contextmanager
def _env_value(name, value):
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _make_ntt2048_field_ab_states(ctx, params, field_values):
    """Generate one secret/TGSW/KS key set and transform the bootstrap key for each field."""
    keygen_start = time.perf_counter()
    secret = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
    tgsw_key = TGswKey.from_rng(ctx.thread, params.tgsw_params, ctx.rng)
    raw_bk = TGswSampleArray.empty(ctx.thread, params.tgsw_params, (params.in_out_params.size,))
    tgsw_encrypt_int(
        ctx.thread, ctx.rng, raw_bk, secret.lwe_key.key,
        params.tgsw_params.tlwe_params.min_noise, tgsw_key)
    ctx.thread.synchronize()
    base_ms = (time.perf_counter() - keygen_start) * 1000.0

    bks = []
    transform_times = []
    for value in field_values:
        with _env_value(NTT2048_FIELD_ENV, value):
            t0 = time.perf_counter()
            transformed = nvidia_transform_tgsw_samples(
                raw_bk, device_id=ctx.thread.device_id, return_device=True)
            ctx.thread.synchronize()
            transform_times.append((time.perf_counter() - t0) * 1000.0)
            bks.append(BootstrapKey(params.in_out_params, transformed))

    del raw_bk
    ks_start = time.perf_counter()
    ks = LweKeyswitchKey.from_tgsw_key(
        ctx.thread, ctx.rng, params.ks_decomp_length, secret.lwe_key, tgsw_key)
    ctx.thread.synchronize()
    ks_ms = (time.perf_counter() - ks_start) * 1000.0

    states = []
    for bk, tr_ms in zip(bks, transform_times):
        cloud = veyl_tfhe.VeylCloudKey(params, bk, ks)
        vm = ctx.make_virtual_machine(cloud)
        backend = _nvidia_tgsw_backend(
            cloud.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
        states.append(dict(
            secret=secret,
            cloud=cloud,
            vm=vm,
            backend=backend,
            keygen_ms=base_ms + ks_ms + tr_ms,
            transform_ms=tr_ms,
            ntt_field=getattr(cloud.bootstrap_key.tgsw, 'ntt_field', None),
        ))
    return states


def _make_keyswitch_ab_states(ctx, params, values):
    """Share the secret, transformed bootstrap key and ciphertexts across the two switches."""
    start = time.perf_counter()
    secret = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
    tgsw = TGswKey.from_rng(ctx.thread, params.tgsw_params, ctx.rng)
    bk = BootstrapKey.from_rng(ctx.thread, ctx.rng, secret.lwe_key, tgsw)
    ctx.thread.synchronize()
    common_ms = (time.perf_counter() - start) * 1000
    backend = _nvidia_tgsw_backend(params.tgsw_params, device_id=ctx.thread.device_id)
    states = []
    for value in values:
        start = time.perf_counter()
        ks = LweKeyswitchKey.from_tgsw_key(
            ctx.thread, ctx.rng, params.ks_decomp_length, secret.lwe_key, tgsw, seeded=value == '1')
        ctx.thread.synchronize()
        keygen_ms = common_ms + (time.perf_counter() - start) * 1000
        cloud = veyl_tfhe.VeylCloudKey(params, bk, ks)
        states.append(dict(secret=secret, cloud=cloud, vm=ctx.make_virtual_machine(cloud),
                           backend=backend, keygen_ms=keygen_ms, keyswitch=type(ks).__name__))
    return states


def _benchmark_ab(args, ctx, vm, secret_key, gate_fn, ct_lhs, ct_rhs, expected, *,
                  emit=True, backend=None, candidate=None, ct_cond=None):
    baseline_inputs = (ct_cond, ct_lhs, ct_rhs) if ct_cond is not None else (ct_lhs, ct_rhs)
    output_shape = numpy.broadcast_shapes(*(ct.shape for ct in baseline_inputs))
    baseline = dict(vm=vm, secret=secret_key, gate=gate_fn, inputs=baseline_inputs, backend=backend)
    if candidate is None:
        candidate_state = baseline
    else:
        candidate_inputs = candidate.get('inputs')
        if candidate_inputs is None:
            candidate_inputs = (
                (candidate['cond'], candidate['lhs'], candidate['rhs'])
                if 'cond' in candidate else (candidate['lhs'], candidate['rhs'])
            )
        candidate_state = dict(candidate, inputs=candidate_inputs)
    variants = [baseline, candidate_state]
    destinations = [variant['vm'].empty_ciphertext(output_shape) for variant in variants]
    ab_profile = getattr(args, 'ab_security_profile', None)
    values = ((ab_profile, 'custom') if ab_profile
              else (args.ab_baseline_value, args.ab_candidate_value))
    gate_name = getattr(args, 'gate', 'nand')

    def run(variant):
        state = variants[variant]
        if args.ab_env and args.ab_env != SEEDED_KEYSWITCH_ENV:
            os.environ[args.ab_env] = values[variant]
        ctx.thread.synchronize()
        start_event = cupy.cuda.Event()
        end_event = cupy.cuda.Event()
        start_event.record()
        host_start = time.perf_counter()
        state['gate'](*state['inputs'], dest=destinations[variant])
        end_event.record()
        ctx.thread.synchronize()
        timings = (
            (time.perf_counter() - host_start) * 1000.0,
            float(cupy.cuda.get_elapsed_time(start_event, end_event)),
            )
        if not numpy.array_equal(ctx.decrypt(state['secret'], destinations[variant]), expected):
            raise RuntimeError(f"A/B correctness failure for {values[variant]}")
        return (*timings, _check_dispatch(
            args, state['backend'], variant,
            batch_size=int(numpy.size(expected)) * _gate_lane_multiplier(gate_name)))

    forced = ({'VEYL_NVIDIA_COOP_2048': '1', 'VEYL_NVIDIA_GROUPED_2048': '1'}
              if ab_profile else
              {'VEYL_NVIDIA_GROUPED_2048': '1', 'VEYL_NVIDIA_FUSED_2048': '1'}
              if args.ab_env == NTT2048_FIELD_ENV else
              {'VEYL_NVIDIA_COOP_2048': '0'} if args.ab_env == 'VEYL_NVIDIA_GROUPED_2048' else {})
    controls = ((args.ab_env,) if args.ab_env else ()) + tuple(forced)
    previous = {name: os.environ.get(name) for name in controls}
    try:
        os.environ.update(forced)
        warmup_start = time.perf_counter()
        warmup = 0
        while (warmup < args.warmups or
               time.perf_counter() - warmup_start < getattr(args, 'warmup_seconds', 0)):
            order = (0, 1) if warmup % 2 == 0 else (1, 0)
            for variant in order:
                run(variant)
            warmup += 1
        warmup_seconds = time.perf_counter() - warmup_start

        host_samples = [[], []]
        event_samples = [[], []]
        pairs = []
        before = telemetry() if backend is not None else None
        block_start = time.perf_counter()
        for iteration in range(args.iterations):
            order = (0, 1) if iteration % 2 == 0 else (1, 0)
            pair = {'index': iteration, 'order': list(order), 'calls': {}}
            for variant in order:
                host_ms, event_ms, dispatch = run(variant)
                host_samples[variant].append(host_ms)
                event_samples[variant].append(event_ms)
                pair['calls'][str(variant)] = {
                    'host_ms': host_ms, 'event_ms': event_ms, 'dispatch': dispatch}
            pairs.append(pair)
        block_seconds = time.perf_counter() - block_start
        after = telemetry() if backend is not None else None
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value

    for state, output in zip(variants, destinations):
        if not numpy.array_equal(ctx.decrypt(state['secret'], output), expected):
            raise RuntimeError('A/B correctness failure')

    host_stats = [_stats(samples) for samples in host_samples]
    event_stats = [_stats(samples) for samples in event_samples]
    result = {
        'environment_variable': args.ab_env, 'values': values,
        'forced_controls': forced,
        'host_ms': {'baseline': host_stats[0], 'candidate': host_stats[1]},
        'event_ms': {'baseline': event_stats[0], 'candidate': event_stats[1]},
        'host_speedup': host_stats[0]['median'] / host_stats[1]['median'],
        'event_speedup': event_stats[0]['median'] / event_stats[1]['median'],
        'paired_host_speedup': _stats([a / b for a, b in zip(*host_samples)]),
        'paired_event_speedup': _stats([a / b for a, b in zip(*event_samples)]),
        'warmup': {'pairs': warmup, 'wall_seconds': warmup_seconds},
        'telemetry_before': before, 'telemetry_after': after,
        'timed_block_wall_seconds': block_seconds, 'pairs': pairs,
        'correctness': 'every output verified',
    }
    if args.ab_env == SEEDED_KEYSWITCH_ENV:
        # Separate diagnostic calls keep profiling events out of the paired gate timings.
        from veyl_tfhe.nvidia import profiling
        previous_profile = profiling.enabled()
        try:
            profiling.set_enabled(True)
            result['profiled_keyswitch_ms'] = {}
            for variant, label in enumerate(('baseline', 'candidate')):
                profiling.clear()
                run(variant)
                samples = profiling.snapshot(reset=True)
                result['profiled_keyswitch_ms'][label] = [
                    s['milliseconds'] for s in samples if s['stage'] == 'key_switch_kernels']
        finally:
            profiling.clear()
            profiling.set_enabled(previous_profile)
    if emit:
        print(f"ab_env={args.ab_env} baseline={values[0]} candidate={values[1]}")
        print(f"ab_host_ms={result['host_ms']}")
        print(f"ab_event_ms={result['event_ms']}")
        print(f"ab_speedup_host={result['host_speedup']:.4f}x ab_speedup_event={result['event_speedup']:.4f}x")
    return result


def _parameter_kwargs(args, degree):
    return parameter_kwargs(degree, args.security_profile, args.lwe_dimension, args.lwe_noise_stddev)


def _acceptance(batch, result, *, cooperative=False, parameter_comparison=False, measure_only=False):
    limit = (0.95 if parameter_comparison and batch in (1, 4, 32)
             else 0.85 if cooperative and batch == 1 else 0.90 if batch in (1, 4)
             else 1.05 if batch == 32 else None)
    ratio = result['host_ms']['candidate']['median'] / result['host_ms']['baseline']['median']
    if measure_only:
        limit = None
    return {'candidate_over_baseline': ratio, 'maximum_ratio': limit,
            'passed': ratio <= limit if limit is not None else None}


def _benchmark_degree(args, degree: int, keyset=0):
    if cupy is not None:
        cupy.get_default_memory_pool().free_all_blocks()
        cupy.get_default_pinned_memory_pool().free_all_blocks()

    ctx = veyl_tfhe.Context(api='NVIDIA', rng=veyl_tfhe.SecureRNG(), enable_memory_pool=False)
    all_kwargs = [_parameter_kwargs(args, degree)]
    if args.ab_security_profile:
        all_kwargs.insert(0, dict(tlwe_polynomial_degree=degree,
                                 security_profile=args.ab_security_profile))
    all_parameters = [veyl_tfhe.VeylParameters(**kwargs) for kwargs in all_kwargs]
    plan_batch = max(args.batches) * _gate_lane_multiplier(args.gate)
    try:
        plan_env = (_env_value(SEEDED_KEYSWITCH_ENV, '0')
                    if args.ab_env == SEEDED_KEYSWITCH_ENV else nullcontext())
        with plan_env:
            plans = [ctx.plan_cuda_fullstack(
                parameters=params, batch_size=plan_batch, memory_fraction=args.memory_fraction,
                reserved_memory_mb=args.reserved_memory_mb) for params in all_parameters]
        for plan in plans:
            _print_plan(plan)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError('Actual parameter memory plan does not fit; no keys generated')
        if args.ab_security_profile:
            peak = max(plans[0].estimate.keygen_peak_bytes,
                       plans[0].estimate.cloud_key_resident_bytes + plans[1].estimate.keygen_peak_bytes,
                       sum(p.estimate.total_resident_bytes(plan_batch) for p in plans))
            if peak > min(p.usable_bytes for p in plans):
                raise RuntimeError('Combined A/B key generation or resident memory does not fit; no keys generated')
        elif args.ab_env == NTT2048_FIELD_ENV:
            est = plans[0].estimate
            peak = max(
                est.keygen_peak_bytes + est.bootstrap_key_bytes,
                # The estimate holds one bootstrap key; the second field adds one more.
                est.total_resident_bytes(plan_batch) + est.bootstrap_key_bytes)
            if peak > plans[0].usable_bytes:
                raise RuntimeError('Combined A/B key generation or resident memory does not fit; no keys generated')
        if args.ab_env == SEEDED_KEYSWITCH_ENV:
            est = plans[0].estimate
            params = all_parameters[0]
            tlwe = params.tgsw_params.tlwe_params
            seeded_bytes = tlwe.extracted_lweparams.size * params.ks_decomp_length * 4 + 32
            peak = max(est.keygen_peak_bytes, est.total_resident_bytes(plan_batch)) + seeded_bytes
            if peak > plans[0].usable_bytes:
                raise RuntimeError('Combined expanded and seeded keys exceed available memory')
            states = _make_keyswitch_ab_states(
                ctx, params, (args.ab_baseline_value, args.ab_candidate_value))
        elif args.ab_env == NTT2048_FIELD_ENV:
            states = _make_ntt2048_field_ab_states(
                ctx, all_parameters[0], (args.ab_baseline_value, args.ab_candidate_value))
        else:
            states = []
            for params in all_parameters:
                keygen_start = time.perf_counter()
                secret, cloud = make_key_pair(ctx, params)
                ctx.thread.synchronize()
                keygen_ms = (time.perf_counter() - keygen_start) * 1000.0
                states.append(dict(secret=secret, cloud=cloud, vm=ctx.make_virtual_machine(cloud),
                                   backend=_nvidia_tgsw_backend(
                                       cloud.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id),
                                   keygen_ms=keygen_ms))
    except Exception:
        ctx.close()
        raise
    kwargs, parameters, plan = all_kwargs[0], all_parameters[0], plans[0]
    state = states[0]
    secret_key, cloud_key, vm, backend = (state[name] for name in ('secret', 'cloud', 'vm', 'backend'))
    keygen_ms = state['keygen_ms']

    if args.ab_env or args.ab_security_profile:
        tlwe = parameters.tgsw_params.tlwe_params
        record = {'degree': degree, 'keyset': keyset, 'keygen_ms': keygen_ms,
                  'planner': asdict(plan), 'parameter_kwargs': kwargs,
                  'parameters': {'lwe_dimension': parameters.in_out_params.size,
                                 'lwe_noise': parameters.in_out_params.min_noise,
                                 'tlwe_degree': tlwe.polynomial_degree,
                                 'tlwe_mask_size': tlwe.mask_size, 'tlwe_noise': tlwe.min_noise,
                                 'bootstrap_levels': parameters.tgsw_params.decomp_length,
                                 'bootstrap_log2_base': parameters.tgsw_params.bs_log2_base,
                                 'keyswitch_levels': parameters.ks_decomp_length},
                  'batches': []}
        if args.ab_security_profile:
            record['variants'] = {
                label: dict(parameter_kwargs=values, parameters=parameter_summary(params),
                            planner=asdict(p), keygen_ms=s['keygen_ms'])
                for label, values, params, p, s in zip(
                    ('baseline', 'candidate'), all_kwargs, all_parameters, plans, states)}
        elif args.ab_env == SEEDED_KEYSWITCH_ENV:
            record['variants'] = {
                label: dict(keyswitch=s['keyswitch'], keygen_ms=s['keygen_ms'])
                for label, s in zip(('baseline', 'candidate'), states)}
        elif args.ab_env == NTT2048_FIELD_ENV:
            record['variants'] = {
                label: dict(
                    requested_field=value,
                    ntt_field=s.get('ntt_field'),
                    transform_ms=s.get('transform_ms'),
                    keygen_ms=s['keygen_ms'])
                for label, value, s in zip(
                    ('baseline', 'candidate'),
                    (args.ab_baseline_value, args.ab_candidate_value),
                    states)}
        try:
            if args.sweep_cooperative:
                from veyl_tfhe.nvidia.planner import bootstrap_lane_limit
                limit = bootstrap_lane_limit(cloud_key.bootstrap_key, cloud_key.keyswitch_key, ctx.thread.device_id)
                if plan_batch > limit:
                    raise RuntimeError(f'Sweep needs {plan_batch} lanes per launch, device limit is {limit}')
            for batch in args.batches:
                rng = numpy.random.default_rng(args.seed + degree + 1000 * keyset + batch)
                if args.gate == 'mux':
                    cond = rng.integers(0, 2, size=batch).astype(numpy.bool_)
                    lhs = rng.integers(0, 2, size=batch).astype(numpy.bool_)
                    rhs = rng.integers(0, 2, size=batch).astype(numpy.bool_)
                    ct_cond = ctx.encrypt(secret_key, cond)
                    ct_lhs = ctx.encrypt(secret_key, lhs)
                    ct_rhs = ctx.encrypt(secret_key, rhs)
                    expected = _reference(args.gate, cond, lhs, rhs)
                else:
                    cond = None
                    lhs = rng.integers(0, 2, size=batch).astype(numpy.bool_)
                    rhs = rng.integers(0, 2, size=batch).astype(numpy.bool_)
                    ct_cond = None
                    ct_lhs = ctx.encrypt(secret_key, lhs)
                    ct_rhs = ctx.encrypt(secret_key, rhs)
                    expected = _reference(args.gate, lhs, rhs)
                candidate = None
                if args.ab_security_profile:
                    cand_inputs = (
                        (ctx.encrypt(states[1]['secret'], cond),
                         ctx.encrypt(states[1]['secret'], lhs),
                         ctx.encrypt(states[1]['secret'], rhs))
                        if args.gate == 'mux'
                        else (ctx.encrypt(states[1]['secret'], lhs),
                              ctx.encrypt(states[1]['secret'], rhs))
                    )
                    candidate = dict(states[1], gate=_gate_callable(states[1]['vm'], args.gate),
                                     inputs=cand_inputs)
                elif args.ab_env in (NTT2048_FIELD_ENV, SEEDED_KEYSWITCH_ENV):
                    cand_inputs = (ct_cond, ct_lhs, ct_rhs) if args.gate == 'mux' else (ct_lhs, ct_rhs)
                    candidate = dict(states[1], gate=_gate_callable(states[1]['vm'], args.gate),
                                     inputs=cand_inputs)
                result = _benchmark_ab(
                    args, ctx, vm, secret_key, _gate_callable(vm, args.gate),
                    ct_lhs, ct_rhs, expected, backend=backend, candidate=candidate, ct_cond=ct_cond)
                entry = {'batch_size': batch, 'result': result,
                         'acceptance': _acceptance(
                             batch, result, cooperative=args.ab_env == 'VEYL_NVIDIA_COOP_2048',
                             parameter_comparison=bool(args.ab_security_profile),
                             measure_only=args.sweep_cooperative or args.ab_env == SEEDED_KEYSWITCH_ENV),
                         'backend': backend.diagnostics()}
                record['batches'].append(entry)
                print(f"keyset={keyset} batch={batch} acceptance={entry['acceptance']}")
            record['static_kernel_attributes'] = static_attributes(
                backend, parameters, ctx.thread.device_id)
            return record
        finally:
            ctx.close()

    rng = numpy.random.default_rng(args.seed + degree + keyset * 1000)
    if args.gate == 'mux':
        cond = rng.integers(0, 2, size=args.batch_size, dtype=numpy.int8).astype(numpy.bool_)
        lhs = rng.integers(0, 2, size=args.batch_size, dtype=numpy.int8).astype(numpy.bool_)
        rhs = rng.integers(0, 2, size=args.batch_size, dtype=numpy.int8).astype(numpy.bool_)
        expected = _reference(args.gate, cond, lhs, rhs)
        gate_inputs = (
            ctx.encrypt(secret_key, cond),
            ctx.encrypt(secret_key, lhs),
            ctx.encrypt(secret_key, rhs),
        )
    else:
        lhs = rng.integers(0, 2, size=args.batch_size, dtype=numpy.int8).astype(numpy.bool_)
        rhs = rng.integers(0, 2, size=args.batch_size, dtype=numpy.int8).astype(numpy.bool_)
        expected = _reference(args.gate, lhs, rhs)
        gate_inputs = (ctx.encrypt(secret_key, lhs), ctx.encrypt(secret_key, rhs))
    gate_fn = _gate_callable(vm, args.gate)

    def run_once():
        ctx.thread.synchronize()
        start = time.perf_counter()
        out = gate_fn(*gate_inputs)
        ctx.thread.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        dec = ctx.decrypt(secret_key, out)
        if not numpy.array_equal(dec, expected):
            raise RuntimeError(
                f"Correctness failure for degree={degree}, gate={args.gate}, "
                f"variant={backend._last_blind_rotate_variant}")
        return elapsed_ms

    warmup_start = time.perf_counter()
    warmups = 0
    while warmups < args.warmups or time.perf_counter() - warmup_start < args.warmup_seconds:
        run_once()
        warmups += 1
    warmup_seconds = time.perf_counter() - warmup_start

    if args.profile:
        from veyl_tfhe.nvidia.profiling import clear
        clear()

    times = [run_once() for _ in range(args.iterations)]
    diagnostics = backend.diagnostics()
    pool = cupy.get_default_memory_pool() if cupy is not None else None

    print(
        f"result degree={degree} gate={args.gate} batch={args.batch_size} "
        f"variant={diagnostics['last_blind_rotate_variant']} "
        f"mode={diagnostics['last_blind_rotate_mode']} "
        f"use_monolithic={diagnostics['use_monolithic_blind_rotate']} "
        f"coop_tile_batch={diagnostics.get('coop_large_tile_batch', 0)} "
        f"keygen_ms={keygen_ms:.2f} avg_ms={sum(times)/len(times):.2f} "
        f"min_ms={min(times):.2f} median_ms={statistics.median(times):.2f} "
        f"p90_ms={_percentile(times, 0.9):.2f} "
        f"throughput={args.batch_size / (statistics.median(times) / 1000.0):.2f}")
    print(f"times_ms={[round(t, 2) for t in times]}")
    print(f"diagnostics={diagnostics}")
    if pool is not None:
        print(f"cupy_pool={{'used_bytes': {pool.used_bytes()}, 'total_bytes': {pool.total_bytes()}}}")
    if args.profile:
        from veyl_tfhe.nvidia.profiling import snapshot
        print(f"profile={_profile_summary(snapshot(reset=True))}")

    ctx.close()
    return {'degree': degree, 'keyset': keyset, 'keygen_ms': keygen_ms,
            'parameter_kwargs': kwargs, 'parameters': parameter_summary(parameters),
            'planner': asdict(plan), 'host_ms': _stats(times),
            'warmup': {'iterations': warmups, 'wall_seconds': warmup_seconds},
            'verified_samples': len(times), 'backend': diagnostics}


def _cooperative_batches(sm_count, gate):
    """Sample both sides of the old caps, then continue to half the SM count."""
    lanes = _gate_lane_multiplier(gate)
    limit = (sm_count // 2) // lanes
    if limit < 1:
        raise ValueError('Too few SMs for a cooperative comparison')
    sizes = {1, 4, limit, *range(8 // lanes, limit, 8 // lanes)}
    for cap in (8, 32):
        sizes.update((cap // lanes, cap // lanes + 1))
    return sorted(size for size in sizes if size <= limit)


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Benchmark full-stack CUDA Boolean gates across supported ring degrees.')
    parser.add_argument(
        '--degrees', nargs='+', type=int,
        help='ring degrees to benchmark')
    parser.add_argument('--security-profile',
                        choices=['balanced-128', 'conservative-128', 'integer-128'],
                        help='security profile name; omit to use research parameters')
    parser.add_argument('--lwe-dimension', type=int,
                        help='override LWE dimension; other values use conservative-128 without a profile')
    parser.add_argument('--lwe-noise-stddev', type=float,
                        help='override LWE noise stddev in torus units; other values use conservative-128')
    parser.add_argument('--ab-security-profile',
                        choices=['balanced-128', 'conservative-128', 'integer-128'],
                        help='baseline security profile interleaved with custom LWE parameters using independent keys')
    parser.add_argument('--batches', nargs='+', type=int,
                        help='batch sizes for A/B mode; reuse each key set across these batches')
    parser.add_argument('--keysets', type=int, default=1,
                        help='independent key sets generated sequentially (default: 1)')
    parser.add_argument('--warmup-seconds', type=float, default=0,
                        help='minimum wall-time warmup per batch size in seconds (default: 0)')
    parser.add_argument('--output', type=Path, help='output JSON report path')
    parser.add_argument(
        '--gate', choices=['nand', 'and', 'or', 'xor', 'mux'], default='nand',
        help='Boolean gate to benchmark (default: nand)')
    batch_mode = parser.add_mutually_exclusive_group()
    batch_mode.add_argument(
        '--batch-size', type=int, default=32,
        help='batch size of ciphertext bits per timed gate call (default: 32)')
    parser.add_argument(
        '--warmups', type=int, default=1,
        help='warmup iterations per ring degree (default: 1)')
    parser.add_argument(
        '--iterations', type=int, default=5,
        help='timed iterations per ring degree (default: 5)')
    parser.add_argument(
        '--memory-fraction', type=float, default=0.9,
        help='fraction of free VRAM available to the memory planner (default: 0.9)')
    parser.add_argument(
        '--reserved-memory-mb', type=int, default=512,
        help='VRAM reserved for driver and display in MiB (default: 512)')
    parser.add_argument(
        '--seed', type=int, default=123,
        help='random seed for synthetic plaintexts (default: 123)')
    parser.add_argument(
        '--profile', action='store_true',
        help='collect CUDA-event timings for NVIDIA gate stages')
    batch_mode.add_argument(
        '--sweep-cooperative', action='store_true',
        help='compare fused CRT28 cooperative and grouped kernels on a named profile across device sizes')
    parser.add_argument(
        '--ab-env',
        help='environment variable alternated between two values in-process')
    parser.add_argument(
        '--ab-baseline-value', default='0',
        help='baseline value for --ab-env (default: 0)')
    parser.add_argument(
        '--ab-candidate-value', default='1',
        help='candidate value for --ab-env (default: 1)')
    parser.add_argument(
        '--same-process', action='store_true',
        help='benchmark multiple ring degrees in one process instead of isolated subprocesses')
    args = parser.parse_args(argv)
    if args.ab_env == 'VEYL_NVIDIA_COOP_2048_MAX_BATCH':
        parser.error('The cooperative cap is set at backend creation. Use --sweep-cooperative instead')
    if args.sweep_cooperative:
        if not args.security_profile or args.ab_env or args.ab_security_profile or args.batches:
            parser.error('--sweep-cooperative requires a named security profile and selects its own A/B batches')
        if (args.ab_baseline_value, args.ab_candidate_value) != ('0', '1'):
            parser.error('--sweep-cooperative requires the default baseline and candidate')
        args.ab_env = 'VEYL_NVIDIA_COOP_2048'
    custom = args.lwe_dimension is not None or args.lwe_noise_stddev is not None
    args.degrees = args.degrees or ([2048] if args.security_profile or custom else [1024, 2048])
    args.batches = args.batches or [args.batch_size]
    if args.security_profile and args.degrees != [2048]:
        parser.error(f'--security-profile {args.security_profile} requires degree 2048 only')
    if args.ab_security_profile and (not custom or args.ab_env):
        parser.error('--ab-security-profile requires LWE overrides and cannot be combined with --ab-env')
    if args.profile and (args.ab_env or args.ab_security_profile):
        parser.error('--profile cannot be combined with an A/B mode')
    if not (args.ab_env or args.ab_security_profile) and args.batches != [args.batch_size]:
        parser.error('--batches requires an A/B mode')
    if args.warmup_seconds < 0 or not numpy.isfinite(args.warmup_seconds):
        parser.error('--warmup-seconds must be finite and non-negative')
    if args.keysets < 1:
        parser.error('--keysets must be at least 1')
    if any(batch < 1 for batch in args.batches):
        parser.error('--batches must be positive')

    if args.iterations < 1:
        parser.error('--iterations must be at least 1')
    if args.warmups < 0:
        parser.error('--warmups must be non-negative')
    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1')
    if args.reserved_memory_mb < 0:
        parser.error('--reserved-memory-mb must be non-negative')
    if (args.ab_env == SEEDED_KEYSWITCH_ENV
            and {args.ab_baseline_value, args.ab_candidate_value} != {'0', '1'}):
        parser.error('Seeded keyswitch A/B requires values 0 and 1')
    if args.ab_env == NTT2048_FIELD_ENV:
        if set(args.degrees) != {2048}:
            parser.error(f'{NTT2048_FIELD_ENV} A/B requires degree 2048 only')
        try:
            args.ab_baseline_value = normalize_ntt2048_field(args.ab_baseline_value)
            args.ab_candidate_value = normalize_ntt2048_field(args.ab_candidate_value)
        except ValueError as error:
            parser.error(str(error))
    try:
        for degree in args.degrees:
            veyl_tfhe.VeylParameters(**_parameter_kwargs(args, degree))
    except ValueError as error:
        parser.error(str(error))
    return args


def _report(args):
    paths = [ROOT / 'pyproject.toml', Path(__file__)]
    paths.extend(sorted((ROOT / 'veyl_tfhe').rglob('*.py')))
    paths.extend((ROOT / 'benchmarks' / name for name in (
        'profile_gate_stages.py', 'collect_cuda_report.py', 'check_noise.py', 'estimate_security.py')))
    packages = {}
    for name in ('numpy', 'cupy-cuda12x', 'cuda-bindings', 'nvidia-cuda-nvrtc-cu12'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    is_ab = bool(args.ab_env or args.ab_security_profile)
    if is_ab:
        method = {
            'keygen': 'SecureRNG; plaintext seed does not seed keys; '
                      'independent keys per parameter variant',
            'pair_order': 'baseline first on even pairs; candidate first on odd pairs',
            'timing': 'host includes gate dispatch, end event and synchronization; '
                      'CUDA events are diagnostic; decryption is outside timing',
            'destinations': 'one preallocated output per variant',
            'verification': 'every warmup and timed output decrypted',
            'acceptance': ('Measure seeded keyswitch latency at each batch' if args.ab_env == SEEDED_KEYSWITCH_ENV else
                           ('host median: >=5% lower b1/b4/b32; '
                           if args.ab_security_profile else
                           ('host median: >=15% lower b1, >=10% lower b4, '
                           if args.ab_env == 'VEYL_NVIDIA_COOP_2048' else
                           'host median: >=10% lower b1/b4, ') + '<=5% regression b32; ') +
                          'each of two independent key sets; no fallback'),
            'limits': 'One device; no rare-failure estimate. Sampled memory peak.',
        }
    else:
        method = {
            'keygen': 'SecureRNG; plaintext seed does not seed keys; key generation and encryption outside timing',
            'timing': 'host wall clock around allocating gate call and synchronization; decryption is outside timing',
            'destinations': 'allocating gate call per iteration',
            'verification': 'every warmup and timed output decrypted',
            'limits': 'One device; no rare-failure estimate. Sampled memory peak.',
        }
    if args.sweep_cooperative:
        method['acceptance'] = 'Measure paired host latency at each size and require both intended kernels'
    return {'schema_version': 1, 'status': 'running',
            'started_at_utc': datetime.now(timezone.utc).isoformat(),
            'source_commit': command(['git', 'rev-parse', 'HEAD']),
            'source_status': command(['git', 'status', '--porcelain']),
            'source_files_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(
                path.read_bytes()).hexdigest() for path in paths},
            'python': sys.version, 'platform': platform.platform(), 'packages': packages,
            'executable': os.path.relpath(sys.executable, ROOT),
            'arguments': {key: str(value) if isinstance(value, Path) else value
                          for key, value in vars(args).items()},
            'environment': {name: os.getenv(name) for name in CONTROLS},
            'method': method,
            'runs': []}


def _child_command(args, degree, output=None):
    child = [sys.executable, str(Path(__file__)), '--degrees', str(degree),
             '--gate', args.gate,
             '--warmups', str(args.warmups), '--iterations', str(args.iterations),
             '--memory-fraction', str(args.memory_fraction),
             '--reserved-memory-mb', str(args.reserved_memory_mb), '--seed', str(args.seed),
             '--keysets', str(args.keysets), '--warmup-seconds', str(args.warmup_seconds),
             '--same-process']
    if not args.sweep_cooperative:
        child.extend(['--batch-size', str(args.batch_size)])
    if args.security_profile:
        child.extend(['--security-profile', args.security_profile])
    for name in ('lwe_dimension', 'lwe_noise_stddev', 'ab_security_profile'):
        value = getattr(args, name)
        if value is not None:
            child.extend(['--' + name.replace('_', '-'), str(value)])
    if args.profile:
        child.append('--profile')
    if args.sweep_cooperative:
        child.append('--sweep-cooperative')
    elif args.ab_env or args.ab_security_profile:
        child.extend(['--batches', *map(str, args.batches)])
    if args.ab_env and not args.sweep_cooperative:
        child.extend(['--ab-env', args.ab_env,
                      '--ab-baseline-value', args.ab_baseline_value,
                      '--ab-candidate-value', args.ab_candidate_value])
    if output:
        child.extend(['--output', str(output)])
    return child


def main(argv=None):
    args = _parse_args(argv)
    # The classic grouped/cooperative controls compare Goldilocks kernels; pin the key
    # field before key generation so an automatic CRT28 key cannot bypass them.
    pinned = ({NTT2048_FIELD_ENV: NTT2048_FIELD_GOLDILOCKS, 'VEYL_NVIDIA_FUSED_2048': '0',
               'VEYL_NVIDIA_FUSED_COOP_2048': '0', 'VEYL_NVIDIA_FUSED_GROUPED_2048': '0'}
              if args.ab_env in ('VEYL_NVIDIA_GROUPED_2048', 'VEYL_NVIDIA_COOP_2048') else {})
    if args.sweep_cooperative:
        from veyl_tfhe.nvidia import NvidiaRuntime
        args.batches = _cooperative_batches(NvidiaRuntime.get_device_info().multiprocessors, args.gate)
        pinned = {NTT2048_FIELD_ENV: NTT2048_FIELD_CRT28, 'VEYL_NVIDIA_FUSED_2048': '1',
                  'VEYL_NVIDIA_FUSED_COOP_2048': '1', 'VEYL_NVIDIA_COOP_2048_MAX_BATCH': 'auto'}
    previous = {name: os.environ.get(name) for name in pinned}
    os.environ.update(pinned)
    try:
        _main(args)
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _main(args):
    from veyl_tfhe.nvidia.profiling import set_enabled
    set_enabled(args.profile)
    report = _report(args)

    if len(args.degrees) > 1 and not args.same_process:
        for degree in args.degrees:
            output = (args.output.with_name(f'{args.output.stem}-{degree}{args.output.suffix}')
                      if args.output else None)
            subprocess.run(_child_command(args, degree, output), check=True)
            if output:
                report['runs'].extend(json.loads(output.read_text())['runs'])
        report['status'] = 'complete'
        if args.output:
            write_report(args.output, report)
        return

    print(f"VEYL_NVIDIA_COOP_LARGE={os.getenv('VEYL_NVIDIA_COOP_LARGE', '')}")
    print(f"VEYL_MONOLITHIC_CHUNK_SIZE={os.getenv('VEYL_MONOLITHIC_CHUNK_SIZE', '')}")
    print(f"VEYL_NVIDIA_LOG={os.getenv('VEYL_NVIDIA_LOG', '')}")
    print()

    try:
        for degree in args.degrees:
            for keyset in range(args.keysets):
                with _MemorySampler(0) as memory:
                    result = _benchmark_degree(args, degree, keyset)
                result['memory'] = memory.metrics()
                report['runs'].append(result)
                gc.collect()
                veyl_tfhe.clear_nvidia_caches()
                if args.output:
                    write_report(args.output, report)
        report['status'] = 'complete'
        checks = [entry['acceptance']['passed'] for run in report['runs']
                  for entry in run.get('batches', [])
                  if entry['acceptance']['maximum_ratio'] is not None]
        report['acceptance'] = {
            'passed': (all(check is True for check in checks)
                       if checks and (args.ab_security_profile or (
                           args.ab_env in ('VEYL_NVIDIA_GROUPED_2048', 'VEYL_NVIDIA_COOP_2048')
                           and args.ab_baseline_value == '0' and args.ab_candidate_value == '1'))
                       and args.gate == 'nand' and args.keysets >= 2
                       and {1, 4, 32}.issubset(args.batches) else None)}
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if args.output:
            write_report(args.output, report)


if __name__ == '__main__':
    main()
