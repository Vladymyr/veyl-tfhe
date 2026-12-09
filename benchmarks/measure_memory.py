#!/usr/bin/env python3
"""Measure CUDA device memory for key generation, gates, and serialized cloud keys."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile

import numpy

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import veyl_tfhe
from veyl_tfhe._keygen import SEEDED_KEYSWITCH_ENV
from benchmarks.check_noise import parameter_summary
from benchmarks.collect_cuda_report import _MemorySampler
from benchmarks.profile_gate_stages import CONTROLS, command, write_report

_MIB = 1 << 20


def _bytes_to_mib(num_bytes: int) -> float:
    return num_bytes / _MIB


def _expected_keyswitch_class(seeded: bool) -> str:
    return 'SeededLweKeyswitchKey' if seeded else 'LweKeyswitchKey'


def _resolve_seeded(mode: str, env_value: str | None) -> bool:
    if mode == 'expanded':
        return False
    if mode == 'seeded':
        return True
    if mode == 'env':
        return env_value == '1'
    raise ValueError(f'Unsupported single-process keyswitch mode {mode!r}')


def _device_used_bytes(ctx) -> int:
    from veyl_tfhe.nvidia import NvidiaRuntime

    ctx.thread.synchronize()
    info = NvidiaRuntime.get_memory_info(ctx.thread.device_id)
    return int(info.total_bytes - info.free_bytes)


def _measure_single(args, seeded: bool) -> dict[str, object]:
    previous = os.environ.get(SEEDED_KEYSWITCH_ENV)
    os.environ[SEEDED_KEYSWITCH_ENV] = '1' if seeded else '0'
    try:
        params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
        with veyl_tfhe.Context(
                api='NVIDIA', rng=veyl_tfhe.SecureRNG(), enable_memory_pool=True) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=params,
                batch_size=max(args.batches),
                memory_fraction=args.memory_fraction,
                reserved_memory_mb=args.reserved_memory_mb,
            )
            if not (plan.can_build_keys and plan.fits_requested_batch):
                raise RuntimeError('Memory plan rejected the requested workload; no keys generated')

            baseline = _device_used_bytes(ctx)
            with _MemorySampler(ctx.thread.device_id) as sampler:
                secret_key, cloud_key = ctx.make_key_pair(security_profile=args.security_profile)
                after_keys = _device_used_bytes(ctx)

            metrics = sampler.metrics()
            if metrics['error'] or not metrics['samples']:
                raise RuntimeError(f'Device memory sampler failed: {metrics}')

            actual_ksk = type(cloud_key.keyswitch_key).__name__
            expected_ksk = _expected_keyswitch_class(seeded)
            if actual_ksk != expected_ksk:
                raise RuntimeError(
                    f'Keyswitch key class mismatch: expected {expected_ksk}, got {actual_ksk}')

            cloud_key_serialized_bytes = len(cloud_key.dumps())
            vm = ctx.make_virtual_machine(cloud_key)
            rows = []
            for batch in args.batches:
                lhs = ctx.encrypt(secret_key, numpy.ones(batch, dtype=numpy.bool_))
                rhs = ctx.encrypt(secret_key, numpy.zeros(batch, dtype=numpy.bool_))
                expected = numpy.ones(batch, dtype=numpy.bool_)
                out = None
                for _ in range(args.iterations):
                    out = vm.gate_nand(lhs, rhs)
                    if not numpy.array_equal(ctx.decrypt(secret_key, out), expected):
                        raise RuntimeError(f'NAND correctness failure at batch={batch}')
                resident_bytes = _device_used_bytes(ctx) - baseline
                rows.append({
                    'batch': batch,
                    'resident_minus_context_bytes': resident_bytes,
                    'verified_iterations': args.iterations,
                })
                del lhs, rhs, out

            return {
                'seeded_keyswitch': seeded,
                'keyswitch_type': actual_ksk,
                'context_bytes': baseline,
                'keygen_sample': metrics,
                'sampled_keygen_peak_minus_context_bytes': (
                    metrics['peak_observed_used_bytes'] - baseline
                ),
                'after_keygen_minus_context_bytes': after_keys - baseline,
                'cloud_key_serialized_bytes': cloud_key_serialized_bytes,
                'planner': asdict(plan),
                'rows': rows,
            }
    finally:
        if previous is None:
            os.environ.pop(SEEDED_KEYSWITCH_ENV, None)
        else:
            os.environ[SEEDED_KEYSWITCH_ENV] = previous


def _print_summary(profile: str, result: dict[str, object]) -> None:
    print(
        f"memory profile={profile} keyswitch={result['keyswitch_type']} "
        f"context_mib={_bytes_to_mib(result['context_bytes']):.1f} "
        f"after_keygen_mib={_bytes_to_mib(result['after_keygen_minus_context_bytes']):.1f} "
        f"sampled_keygen_peak_mib={_bytes_to_mib(result['sampled_keygen_peak_minus_context_bytes']):.1f} "
        f"cloud_key_serialized_mib={_bytes_to_mib(result['cloud_key_serialized_bytes']):.1f}",
        flush=True,
    )
    for row in result['rows']:
        print(
            f"memory keyswitch={result['keyswitch_type']} batch={row['batch']} "
            f"resident_minus_context_mib={_bytes_to_mib(row['resident_minus_context_bytes']):.1f}",
            flush=True,
        )


def _run_child_mode(args, mode: str) -> dict[str, object]:
    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = Path(tmpdir) / f'{mode}.json'
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            '--security-profile', args.security_profile,
            '--batches', *(str(batch) for batch in args.batches),
            '--iterations', str(args.iterations),
            '--keyswitch', mode,
            '--memory-fraction', str(args.memory_fraction),
            '--reserved-memory-mb', str(args.reserved_memory_mb),
            '--output', str(out_path),
            '--child-mode',
        ]
        env = os.environ.copy()
        env[SEEDED_KEYSWITCH_ENV] = '1' if mode == 'seeded' else '0'
        subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
        return json.loads(out_path.read_text(encoding='utf-8'))


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description='Measure CUDA device memory for key generation, gates, and serialized cloud keys.')
    parser.add_argument(
        '--security-profile',
        choices=['balanced-128', 'conservative-128', 'integer-128'],
        default='balanced-128',
        help='security profile name (default: balanced-128)')
    parser.add_argument(
        '--batches', nargs='+', type=int, default=[1, 32, 256],
        help='batch sizes to grow through without trimming (default: 1 32 256)')
    parser.add_argument(
        '--iterations', type=int, default=3,
        help='verified NAND iterations per batch size (default: 3)')
    parser.add_argument(
        '--keyswitch', choices=['env', 'expanded', 'seeded', 'both'], default='env',
        help='keyswitch mode: env, expanded, seeded, or both in fresh processes (default: env)')
    parser.add_argument(
        '--memory-fraction', type=float, default=0.9,
        help='fraction of free VRAM available to the memory planner (default: 0.9)')
    parser.add_argument(
        '--reserved-memory-mb', type=int, default=512,
        help='VRAM reserved for driver and display in MiB (default: 512)')
    parser.add_argument(
        '--output', type=Path,
        help='output JSON report path')
    parser.add_argument(
        '--child-mode', action='store_true',
        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if any(batch < 1 for batch in args.batches):
        parser.error('--batches must be positive')
    if args.iterations < 1:
        parser.error('--iterations must be at least 1')
    if not (0.0 < args.memory_fraction <= 1.0):
        parser.error('--memory-fraction must be in (0, 1]')
    if args.reserved_memory_mb < 0:
        parser.error('--reserved-memory-mb must be non-negative')
    if args.child_mode and args.keyswitch == 'both':
        parser.error('--child-mode cannot be combined with --keyswitch both')
    if args.child_mode and args.output is None:
        parser.error('--child-mode requires --output')
    return args


def _initial_report(args, params) -> dict[str, object]:
    paths = [ROOT / 'pyproject.toml', Path(__file__).resolve()]
    paths.extend(sorted((ROOT / 'veyl_tfhe').rglob('*.py')))
    paths.extend(ROOT / 'benchmarks' / name for name in (
        'check_noise.py', 'collect_cuda_report.py', 'profile_gate_stages.py'))
    packages = {}
    for name in ('numpy', 'cupy-cuda12x', 'cuda-bindings', 'nvidia-cuda-nvrtc-cu12'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    env_controls = (*CONTROLS, SEEDED_KEYSWITCH_ENV)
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
        'environment': {name: os.getenv(name) for name in env_controls},
        'security_profile': args.security_profile,
        'parameters': parameter_summary(params),
        'batches': args.batches,
        'mib_bytes': _MIB,
        'method': {
            'context': 'default Context memory pool and CuPy caches enabled',
            'scope': 'whole-device memory deltas include other processes; 10 ms sampler can miss short peaks',
            'batches': 'single process grows through requested batch sizes without trimming',
            'verification': 'every NAND output decrypted before measuring resident memory',
        },
    }


def main(argv=None):
    args = _parse_args(argv)
    if args.child_mode:
        seeded = _resolve_seeded(args.keyswitch, os.getenv(SEEDED_KEYSWITCH_ENV))
        result = _measure_single(args, seeded)
        write_report(args.output, result)
        return

    params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
    report = _initial_report(args, params)
    try:
        if args.keyswitch == 'both':
            modes = {}
            for mode in ('expanded', 'seeded'):
                modes[mode] = _run_child_mode(args, mode)
                _print_summary(args.security_profile, modes[mode])
            report['modes'] = modes
        else:
            seeded = _resolve_seeded(args.keyswitch, os.getenv(SEEDED_KEYSWITCH_ENV))
            result = _measure_single(args, seeded)
            report.update(result)
            _print_summary(args.security_profile, result)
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
