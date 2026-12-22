#!/usr/bin/env python3
"""Benchmark signed-bit integer operations on CUDA."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import PackageNotFoundError, version
import os
from pathlib import Path
import platform
import sys
import time

import numpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import veyl_tfhe
from veyl_tfhe import integer
from veyl_tfhe.tgsw import _nvidia_tgsw_backend
from benchmarks.benchmark_cuda_gates import _stats
from benchmarks.check_noise import parameter_summary
from benchmarks.profile_gate_stages import CONTROLS, command, write_report


def _case_definitions(width: int, x: numpy.ndarray, y: numpy.ndarray):
    mask = (1 << width) - 1
    cases = [
        ('add', integer.add_uint, (x + y) & mask, integer.decrypt_signed_uint),
        ('lt', integer.lt_uint, x < y, integer.decrypt_signed_bits),
    ]
    if width == 8:
        cases.extend([
            ('sub', integer.sub_uint, (x - y) & mask, integer.decrypt_signed_uint),
            ('eq', integer.eq_uint, x == y, integer.decrypt_signed_bits),
            ('mul-low', partial(integer.mul_uint, full=False, mode='dadda'),
             (x * y) & mask, integer.decrypt_signed_uint),
            ('mul-full', partial(integer.mul_uint, full=True, mode='dadda'),
             x * y, integer.decrypt_signed_uint),
            ('lt-public', lambda ev, a, b: integer.lt_uint(ev, a, 100), x < 100,
             integer.decrypt_signed_bits),
            ('eq-public', lambda ev, a, b: integer.eq_uint(ev, a, 100), x == 100,
             integer.decrypt_signed_bits),
            ('min-public', lambda ev, a, b: integer.min_uint(ev, a, 100), numpy.minimum(x, 100),
             integer.decrypt_signed_uint),
            ('mul-public', lambda ev, a, b: integer.mul_uint(ev, a, 100), (x * 100) & mask,
             integer.decrypt_signed_uint),
            ('square', lambda ev, a, b: integer.mul_uint(ev, a, a), (x * x) & mask,
             integer.decrypt_signed_uint),
        ])
    return cases


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Benchmark signed-bit integer operations on CUDA.')
    parser.add_argument(
        '--security-profile', choices=['integer-128'], default='integer-128',
        help='security profile name (default: integer-128)')
    parser.add_argument(
        '--batches', nargs='+', type=int, default=[1, 32],
        help='batch sizes to benchmark (default: 1 32)')
    parser.add_argument(
        '--operations', nargs='+', metavar='NAME',
        help='operations to benchmark, such as add or mul-public (default: all)')
    parser.add_argument(
        '--warmups', type=int, default=2,
        help='minimum warmup iterations per case (default: 2)')
    parser.add_argument(
        '--warmup-seconds', type=float, default=5.0,
        help='minimum wall-time warmup per case in seconds (default: 5.0)')
    parser.add_argument(
        '--iterations', type=int, default=5,
        help='timed iterations per case (default: 5)')
    parser.add_argument(
        '--memory-fraction', type=float, default=0.9,
        help='fraction of free VRAM available to the memory planner (default: 0.9)')
    parser.add_argument(
        '--reserved-memory-mb', type=int, default=512,
        help='VRAM reserved for driver and display in MiB (default: 512)')
    parser.add_argument(
        '--seed', type=int, default=3411,
        help='random seed for synthetic plaintexts (default: 3411)')
    parser.add_argument(
        '--output', type=Path,
        help='output JSON report path')
    args = parser.parse_args(argv)

    names = [case[0] for case in _case_definitions(8, numpy.zeros(1, int), numpy.zeros(1, int))]
    if args.operations and not set(args.operations) <= set(names):
        parser.error(f"--operations must be from {', '.join(names)}")
    if any(batch < 1 for batch in args.batches):
        parser.error('--batches must be positive')
    if args.warmups < 0:
        parser.error('--warmups must be non-negative')
    if args.warmup_seconds < 0 or not numpy.isfinite(args.warmup_seconds):
        parser.error('--warmup-seconds must be finite and non-negative')
    if args.iterations < 1:
        parser.error('--iterations must be at least 1')
    if not (0.0 < args.memory_fraction <= 1.0):
        parser.error('--memory-fraction must be in (0, 1]')
    if args.reserved_memory_mb < 0:
        parser.error('--reserved-memory-mb must be non-negative')
    return args


def _initial_report(args, params):
    paths = [ROOT / 'pyproject.toml', Path(__file__).resolve()]
    paths.extend(sorted((ROOT / 'veyl_tfhe').rglob('*.py')))
    paths.extend(ROOT / 'benchmarks' / name for name in (
        'benchmark_cuda_gates.py', 'check_noise.py', 'profile_gate_stages.py'))
    packages = {}
    for name in ('numpy', 'cupy-cuda12x', 'cuda-bindings', 'nvidia-cuda-nvrtc-cu12'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        'schema_version': 1,
        'status': 'running',
        'started_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': command(['git', 'rev-parse', 'HEAD']),
        'source_status': command(['git', 'status', '--porcelain']),
        'source_files_sha256': {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in paths
        },
        'python': sys.version,
        'platform': platform.platform(),
        'packages': packages,
        'executable': os.path.relpath(sys.executable, ROOT),
        'arguments': {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        'environment': {name: os.getenv(name) for name in CONTROLS},
        'security_profile': args.security_profile,
        'parameters': parameter_summary(params),
        'encoding': 'signed',
        'rng': 'SecureRNG keys; seeded numpy plaintexts',
        'method': {
            'keygen': 'SecureRNG; plaintext seed does not seed keys; key generation and encryption outside timing',
            'timing': 'host wall clock around operation call and synchronization; decryption is outside timing',
            'verification': 'every warmup and timed output decrypted',
            'limits': 'One device; no rare-failure estimate.',
        },
        'rows': [],
    }


def _time_case(ctx, ev, call, verify, args):
    def run_once():
        ev.reset_stats()
        ctx.thread.synchronize()
        start = time.perf_counter()
        out = call()
        ctx.thread.synchronize()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        verify(out)
        return elapsed_ms

    warmup_start = time.perf_counter()
    warmups = 0
    while warmups < args.warmups or time.perf_counter() - warmup_start < args.warmup_seconds:
        run_once()
        warmups += 1
    warmup_seconds = time.perf_counter() - warmup_start

    samples = [run_once() for _ in range(args.iterations)]
    return {
        'host_ms': _stats(samples),
        'warmup': {'iterations': warmups, 'wall_seconds': warmup_seconds},
        'verified_samples': len(samples),
        'circuit_stats': ev.stats_snapshot(),
    }


def main(argv=None):
    args = _parse_args(argv)
    params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
    report = _initial_report(args, params)

    try:
        with veyl_tfhe.Context(
                api='NVIDIA', rng=veyl_tfhe.SecureRNG(), enable_memory_pool=False) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=params, batch_size=max(args.batches),
                memory_fraction=args.memory_fraction,
                reserved_memory_mb=args.reserved_memory_mb)
            report['planner'] = asdict(plan)
            if not (plan.can_build_keys and plan.fits_requested_batch):
                raise RuntimeError('Memory plan rejected the requested integer workload; no keys generated')

            keygen_start = time.perf_counter()
            secret_key, cloud_key = ctx.make_key_pair(security_profile=args.security_profile)
            ctx.thread.synchronize()
            report['keygen_ms'] = (time.perf_counter() - keygen_start) * 1000.0

            evaluator = ctx.make_integer_evaluator(cloud_key)
            backend = _nvidia_tgsw_backend(
                cloud_key.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
            rng = numpy.random.default_rng(args.seed)

            for batch in args.batches:
                for width in (8, 16):
                    x, y = rng.integers(0, 1 << width, (2, batch), dtype=numpy.int64)
                    ct_x = integer.encrypt_signed_uint(ctx.thread, ctx.rng, secret_key, x, width)
                    ct_y = integer.encrypt_signed_uint(ctx.thread, ctx.rng, secret_key, y, width)
                    for name, op, expected, decrypt_fn in _case_definitions(width, x, y):
                        if args.operations and name not in args.operations:
                            continue

                        def verify(out, expected=expected, decrypt_fn=decrypt_fn,
                                   name=name, width=width, batch=batch):
                            actual = decrypt_fn(ctx.thread, secret_key, out)
                            if not numpy.array_equal(actual, expected):
                                raise RuntimeError(
                                    f'Correctness failure for {name} width={width} batch={batch}')

                        result = _time_case(
                            ctx, evaluator, partial(op, evaluator, ct_x, ct_y), verify, args)
                        median_ms = result['host_ms']['median']
                        stats = result['circuit_stats']
                        diag = backend.diagnostics()
                        row = {
                            'operation': name,
                            'width': width,
                            'batch': batch,
                            'host_ms': result['host_ms'],
                            'ms_per_lane': median_ms / batch,
                            'lanes_per_second': batch * 1000.0 / median_ms,
                            'pbs_per_lane': stats['pbs_per_lane'],
                            'waves': len(stats['waves']),
                            'circuit_stats': stats,
                            'warmup': result['warmup'],
                            'verified_samples': result['verified_samples'],
                            'dispatch': {
                                'last_blind_rotate_variant': diag['last_blind_rotate_variant'],
                                'last_blind_rotate_mode': diag['last_blind_rotate_mode'],
                            },
                        }
                        report['rows'].append(row)
                        print(
                            f"result op={name} width={width} batch={batch} "
                            f"median_ms={median_ms:.2f} p90_ms={row['host_ms']['p90']:.2f} "
                            f"ms_per_lane={row['ms_per_lane']:.2f} "
                            f"pbs_per_lane={row['pbs_per_lane']} waves={row['waves']} "
                            f"variant={row['dispatch']['last_blind_rotate_variant']}",
                            flush=True,
                        )
            report['backend'] = backend.diagnostics()
        report['status'] = 'complete'
    except Exception as error:
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        if args.output:
            write_report(args.output, report)


if __name__ == '__main__':
    main()
