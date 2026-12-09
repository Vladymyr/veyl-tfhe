#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
import threading
import time
import traceback


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return numerator / denominator


def _timing_metrics(times_ms: list[float], batch_size: int) -> dict[str, float | None]:
    avg_ms = sum(times_ms) / len(times_ms)
    median_ms = statistics.median(times_ms)
    return {
        'avg_ms': avg_ms,
        'median_ms': median_ms,
        'min_ms': min(times_ms),
        'max_ms': max(times_ms),
        'p90_ms': sorted(times_ms)[max(0, math.ceil(0.9 * len(times_ms)) - 1)],
        'ms_per_sample': _safe_ratio(median_ms, batch_size),
        'samples_per_second': _safe_ratio(batch_size * 1000.0, median_ms),
    }


def _default_output_path() -> Path:
    timestamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    return Path(f'artifacts/veyl-tfhe-cuda-report-{timestamp}.json')


class _MemorySampler:
    """Sample global device use. This includes other processes and driver state."""

    def __init__(self, device_id=0):
        from veyl_tfhe.nvidia import NvidiaRuntime
        self._query = lambda: NvidiaRuntime.get_memory_info(device_id)
        self._stop = threading.Event()
        self.peak_used_bytes = 0
        self.samples = 0
        self.error = None

    def _sample(self):
        try:
            memory = self._query()
            self.peak_used_bytes = max(
                self.peak_used_bytes, memory.total_bytes - memory.free_bytes)
            self.samples += 1
        except Exception as exc:
            self.error = str(exc)

    def _run(self):
        while not self._stop.wait(0.01):
            self._sample()

    def __enter__(self):
        self._sample()
        self.baseline_used_bytes = self.peak_used_bytes
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *args):
        self._stop.set()
        self._thread.join()
        self._sample()

    def metrics(self):
        return {
            'baseline_used_bytes': self.baseline_used_bytes,
            'peak_observed_used_bytes': self.peak_used_bytes,
            'sampling_interval_ms': 10, 'samples': self.samples,
            'error': self.error,
            'scope': 'whole device; sampled peak can miss short allocations',
        }


def _json_default(value):
    if is_dataclass(value):
        return asdict(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _run_subprocess(command, *, env=None, cwd=None):
    try:
        completed = subprocess.run(
            command,
            cwd=cwd,
            env=env,
            text=True,
            capture_output=True)
        return {
            'command': command,
            'returncode': completed.returncode,
            'stdout': completed.stdout,
            'stderr': completed.stderr,
        }
    except Exception:
        return {
            'command': command,
            'returncode': None,
            'stdout': '',
            'stderr': traceback.format_exc(),
        }


def _summarize_status_output(output: str, *, preview_limit: int = 50) -> dict[str, object]:
    lines = [line for line in output.splitlines() if line.strip()]
    return {
        'is_dirty': bool(lines),
        'entry_count': len(lines),
        'preview': lines[:preview_limit],
        'preview_truncated': len(lines) > preview_limit,
    }


def _replace_parsed_stdout(subprocess_payload: dict[str, object]) -> None:
    stdout = subprocess_payload.get('stdout')
    if not isinstance(stdout, str):
        return
    subprocess_payload['stdout'] = (
        f"<parsed child JSON omitted; original_stdout_chars={len(stdout)}>")


def _report_status(report):
    tests = report.get('cuda_test_subset')
    if tests is not None and tests['returncode'] != 0:
        return 'failed'
    children = [report['stable']]
    children.extend(report.get('chunk_sweep', []))
    if any(child['subprocess']['returncode'] != 0 or 'report' not in child
           or child['report']['errors'] for child in children):
        return 'failed'
    if any(entry.get('skipped') for child in children
           for entry in child['report']['gate_benchmarks']):
        return 'partial'
    return 'complete'


def _child_process_env(args):
    env = os.environ.copy()
    env['VEYL_CHILD_REPORT_MODE'] = '1'
    return env


def _run_child(script_path: Path, args):
    command = [
        sys.executable,
        str(script_path),
        '--child-mode',
        '--primitive-degrees',
        *[str(degree) for degree in args.primitive_degrees],
        '--gate-degrees',
        *[str(degree) for degree in args.gate_degrees],
        '--gate-batch-sizes',
        *[str(size) for size in args.gate_batch_sizes],
        '--primitive-batch-size',
        str(args.primitive_batch_size),
        '--iterations',
        str(args.iterations),
        '--warmups',
        str(args.warmups),
        '--memory-fraction',
        str(args.memory_fraction),
        '--reserved-memory-mb',
        str(args.reserved_memory_mb),
        '--seed',
        str(args.seed),
    ]
    if args.skip_primitives:
        command.append('--skip-primitives')
    if args.skip_gates:
        command.append('--skip-gates')
    completed = _run_subprocess(
        command,
        env=_child_process_env(args),
        cwd=str(script_path.parent.parent))

    payload = {
        'mode': 'stable',
        'subprocess': completed,
    }
    if completed['returncode'] == 0:
        try:
            payload['report'] = json.loads(completed['stdout'])
            _replace_parsed_stdout(payload['subprocess'])
        except Exception:
            payload['parse_error'] = traceback.format_exc()
    return payload


def _run_chunk_sweep(script_path: Path, args):
    if not args.chunk_sweep:
        return []

    results = []
    for chunk_size in args.chunk_sweep:
        command = [
            sys.executable,
            str(script_path),
            '--child-mode',
            '--skip-primitives',
            '--primitive-degrees',
            '1024',
            '--gate-degrees',
            *[str(degree) for degree in args.chunk_sweep_degrees],
            '--gate-batch-size',
            str(args.gate_batch_size),
            '--primitive-batch-size',
            str(args.primitive_batch_size),
            '--iterations',
            str(args.iterations),
            '--warmups',
            str(args.warmups),
            '--memory-fraction',
            str(args.memory_fraction),
            '--reserved-memory-mb',
            str(args.reserved_memory_mb),
            '--seed',
            str(args.seed),
        ]
        env = _child_process_env(args)
        env['VEYL_MONOLITHIC_CHUNK_SIZE'] = str(chunk_size)
        completed = _run_subprocess(
            command,
            env=env,
            cwd=str(script_path.parent.parent))
        payload = {
            'chunk_size': chunk_size,
            'subprocess': completed,
        }
        if completed['returncode'] == 0:
            try:
                payload['report'] = json.loads(completed['stdout'])
                _replace_parsed_stdout(payload['subprocess'])
            except Exception:
                payload['parse_error'] = traceback.format_exc()
        results.append(payload)
    return results


def _read_testkit_metadata(repo_root: Path) -> dict[str, object] | None:
    path = repo_root / 'TESTKIT_VERSION'
    if not path.exists():
        return None

    metadata = {'path': str(path)}
    for raw_line in path.read_text(encoding='utf-8').splitlines():
        line = raw_line.strip()
        if not line or line.startswith('#') or '=' not in line:
            continue
        key, value = line.split('=', 1)
        metadata[key.strip()] = value.strip()
    return metadata


def _collect_parent_report(args) -> dict[str, object]:
    script_path = Path(__file__).resolve()
    repo_root = script_path.parent.parent
    git_head = _run_subprocess(
        ['git', 'rev-parse', 'HEAD'],
        cwd=str(repo_root))
    git_status = _run_subprocess(
        ['git', 'status', '--porcelain'],
        cwd=str(repo_root))
    testkit_metadata = _read_testkit_metadata(repo_root)

    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'host': {
            'python': sys.version,
            'platform': platform.platform(),
            'uname': dict(zip(platform.uname()._fields, platform.uname())),
            'cwd': str(repo_root),
        },
        'testkit': testkit_metadata,
        'environment': {
            'CUDA_PATH': os.getenv('CUDA_PATH', ''),
            'VEYL_NVIDIA_LOG': os.getenv('VEYL_NVIDIA_LOG', ''),
            'VEYL_MONOLITHIC_CHUNK_SIZE': os.getenv('VEYL_MONOLITHIC_CHUNK_SIZE', ''),
        },
        'git': {
            'head': {
                'returncode': git_head['returncode'],
                'stdout': git_head['stdout'].strip(),
                'stderr': git_head['stderr'],
            },
            'dirty_check': {
                'returncode': git_status['returncode'],
                'stderr': git_status['stderr'],
                'summary': _summarize_status_output(git_status['stdout']),
            },
        },
        'source_files_sha256': {
            str(path.relative_to(repo_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in ('veyl_tfhe', 'benchmarks')
            for path in sorted((repo_root / directory).rglob('*.py'))
        },
        'system_commands': {
            'nvidia_smi': _run_subprocess(['nvidia-smi'], cwd=str(repo_root)),
            'nvidia_smi_query': _run_subprocess([
                'nvidia-smi',
                '--query-gpu=name,driver_version,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,memory.total,memory.free',
                '--format=csv',
            ], cwd=str(repo_root)),
            'pip_freeze': _run_subprocess(
                [sys.executable, '-m', 'pip', 'freeze'],
                cwd=str(repo_root)),
            'python_package_versions': _run_subprocess([
                sys.executable,
                '-c',
                (
                    'import importlib.util\n'
                    'for name in ("cupy", "numpy", "cuda", "nvmath"):\n'
                    '    spec = importlib.util.find_spec(name)\n'
                    '    if spec is None:\n'
                    '        print(f"{name}=not-installed")\n'
                    '        continue\n'
                    '    module = __import__(name)\n'
                    '    print(f"{name}={getattr(module, \'__version__\', \'unknown\')}")\n'
                ),
            ], cwd=str(repo_root)),
        },
        'notes': [
            'This collector continues after test or benchmark failures and stores partial results.',
            'The included test run covers the NVIDIA backend.',
        ],
    }

    if not args.skip_tests:
        report['cuda_test_subset'] = _run_subprocess(
            [
                sys.executable,
                '-m',
                'pytest',
                '-q',
                'test/test_nvidia_primitives.py',
                'test/test_nvidia_context.py',
                'test/test_nvidia_tgsw.py',
                'test/test_nvidia_ntt.py',
                'test/test_nvidia_fft.py',
                'test/test_nvidia_planner.py',
                'test/test_transform_batch.py',
                'test/test_transform_choice.py',
                '-k', 'not large_polynomial and not 4096_two_level',
            ],
            cwd=str(repo_root))

    report['stable'] = _run_child(script_path, args)
    if args.chunk_sweep:
        report['chunk_sweep'] = _run_chunk_sweep(script_path, args)

    return report


def _benchmark_child(args) -> dict[str, object]:
    report = {
        'mode': 'stable',
        'environment': {
            'CUDA_PATH': os.getenv('CUDA_PATH', ''),
            'VEYL_NVIDIA_LOG': os.getenv('VEYL_NVIDIA_LOG', ''),
            'VEYL_MONOLITHIC_CHUNK_SIZE': os.getenv('VEYL_MONOLITHIC_CHUNK_SIZE', ''),
        },
        'device': None,
        'memory': None,
        'primitive_benchmarks': [],
        'gate_benchmarks': [],
        'errors': [],
    }

    try:
        import numpy

        import veyl_tfhe
        from veyl_tfhe.nvidia import NegacyclicCuFFTMultiplier, NegacyclicNTT, NvidiaRuntime, RingConfig
        from veyl_tfhe.tgsw import _nvidia_tgsw_backend

        try:
            import cupy
        except Exception as exc:  # pragma: no cover - runtime optional during import
            report['errors'].append({
                'kind': 'environment',
                'message': f'cupy import failed: {exc}',
                'traceback': traceback.format_exc(),
            })
            return report

        try:
            report['device'] = asdict(NvidiaRuntime.get_device_info(0))
            report['memory'] = asdict(NvidiaRuntime.get_memory_info(0))
        except Exception:
            report['errors'].append({
                'kind': 'environment',
                'message': 'Failed to query CUDA device or memory information',
                'traceback': traceback.format_exc(),
            })
            return report

        def benchmark_primitive(method: str, degree: int):
            rng = numpy.random.default_rng(args.seed + degree + (0 if method == 'ntt' else 100000))
            ring = RingConfig(degree=degree)
            runtime = NvidiaRuntime()
            multiplier = NegacyclicNTT(ring) if method == 'ntt' else NegacyclicCuFFTMultiplier(ring)

            lhs_host = rng.integers(
                -32, 33, size=(args.primitive_batch_size, degree), dtype=numpy.int64)
            rhs_host = rng.integers(
                -32, 33, size=(args.primitive_batch_size, degree), dtype=numpy.int64)
            lhs = cupy.asarray(lhs_host)
            rhs = cupy.asarray(rhs_host)

            multiplier.multiply(lhs, rhs, return_device=True)
            runtime.synchronize()
            checked = cupy.asnumpy(multiplier.multiply(lhs[:1], rhs[:1], return_device=True))
            reference = numpy.convolve(lhs_host[0], rhs_host[0])
            reference[:degree - 1] -= reference[degree:]
            numpy.testing.assert_array_equal(checked[0], reference[:degree])

            times = []
            for _ in range(args.warmups):
                multiplier.multiply(lhs, rhs, return_device=True)
            runtime.synchronize()

            for _ in range(args.iterations):
                start_perf = time.perf_counter()
                multiplier.multiply(lhs, rhs, return_device=True)
                runtime.synchronize()
                elapsed_ms = (time.perf_counter() - start_perf) * 1000.0
                times.append(elapsed_ms)

            return {
                'degree': degree,
                'method': method,
                'batch_size': args.primitive_batch_size,
                'times_ms': times,
                'correctness': 'first polynomial checked against exact integer convolution',
                **_timing_metrics(times, args.primitive_batch_size),
            }

        def benchmark_gate(degree: int):
            cupy.get_default_memory_pool().free_all_blocks()
            cupy.get_default_pinned_memory_pool().free_all_blocks()
            results = []
            with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=False) as ctx:
                parameters = veyl_tfhe.VeylParameters(
                    security_profile=None, tlwe_polynomial_degree=degree)
                plan = ctx.plan_cuda_fullstack(
                    parameters=parameters, batch_size=max(args.gate_batch_sizes),
                    memory_fraction=args.memory_fraction,
                    reserved_memory_mb=args.reserved_memory_mb)
                if not plan.can_build_keys or not plan.fits_requested_batch:
                    return [{"degree": degree, "planner": asdict(plan), "skipped": "memory"}]
                with _MemorySampler(ctx.thread.device_id) as key_memory:
                    keygen_start = time.perf_counter()
                    secret_key, cloud_key = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=degree)
                    ctx.thread.synchronize()
                    keygen_ms = (time.perf_counter() - keygen_start) * 1000.0
                vm = ctx.make_virtual_machine(cloud_key)
                backend = _nvidia_tgsw_backend(
                    cloud_key.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
                params = secret_key.params
                parameter_record = {
                    "lwe_dimension": params.in_out_params.size,
                    "tlwe_degree": degree,
                    "lwe_noise_stddev_torus": params.in_out_params.min_noise,
                    "tlwe_noise_stddev_torus": params.tgsw_params.tlwe_params.min_noise,
                    "bootstrap_decomp_length": params.tgsw_params.decomp_length,
                    "bootstrap_log2_base": params.tgsw_params.bs_log2_base,
                    "keyswitch_decomp_length": params.ks_decomp_length,
                }
                key_sizes = {
                    "secret_key_serialized_bytes": len(secret_key.dumps()),
                    "cloud_key_serialized_bytes": len(cloud_key.dumps()),
                }
                for batch_size in args.gate_batch_sizes:
                    rng = numpy.random.default_rng(args.seed + degree + batch_size)
                    lhs = rng.integers(0, 2, size=batch_size, dtype=numpy.int8).astype(numpy.bool_)
                    rhs = rng.integers(0, 2, size=batch_size, dtype=numpy.int8).astype(numpy.bool_)
                    expected = ~(lhs & rhs)
                    ct_lhs = ctx.encrypt(secret_key, lhs)
                    ct_rhs = ctx.encrypt(secret_key, rhs)

                    def run_once():
                        ctx.thread.synchronize()
                        start = time.perf_counter()
                        result = vm.gate_nand(ct_lhs, ct_rhs)
                        ctx.thread.synchronize()
                        elapsed_ms = (time.perf_counter() - start) * 1000.0
                        if not numpy.array_equal(ctx.decrypt(secret_key, result), expected):
                            raise RuntimeError(f"NAND correctness failure at degree={degree}, batch={batch_size}")
                        return elapsed_ms

                    with _MemorySampler(ctx.thread.device_id) as gate_memory:
                        first_call_ms = run_once()
                        for _ in range(args.warmups):
                            run_once()
                        times = [run_once() for _ in range(args.iterations)]
                    results.append({
                        "degree": degree, "gate": "nand", "batch_size": batch_size,
                        "planner": asdict(plan), "parameters": parameter_record,
                        "backend": backend.diagnostics(), "rng": type(ctx.rng).__name__,
                        "keygen_ms": keygen_ms, "first_call_ms": first_call_ms,
                        "first_call_scope": "first call for this batch; shared kernels may already be compiled",
                        "key_sizes": key_sizes, "keygen_memory": key_memory.metrics(),
                        "gate_memory": gate_memory.metrics(), "correctness": "passed",
                        "times_ms": times, **_timing_metrics(times, batch_size),
                    })
            return results

        if not args.skip_primitives:
            for degree in args.primitive_degrees:
                for method in ('ntt', 'fft'):
                    try:
                        report['primitive_benchmarks'].append(benchmark_primitive(method, degree))
                    except Exception:
                        report['errors'].append({
                            'kind': 'primitive',
                            'degree': degree,
                            'method': method,
                            'traceback': traceback.format_exc(),
                        })

        if not args.skip_gates:
            for degree in args.gate_degrees:
                try:
                    report['gate_benchmarks'].extend(benchmark_gate(degree))
                except Exception:
                    report['errors'].append({
                        'kind': 'gate',
                        'degree': degree,
                        'traceback': traceback.format_exc(),
                    })
    except Exception:
        report['errors'].append({
            'kind': 'unexpected',
            'message': 'Unexpected top-level failure in child benchmark process',
            'traceback': traceback.format_exc(),
        })
    return report


def main():
    parser = argparse.ArgumentParser(
        description='Collect a CUDA diagnostics and benchmark report.')
    parser.add_argument(
        '--output', type=Path, default=_default_output_path(),
        help='output JSON report path')
    parser.add_argument(
        '--skip-tests', action='store_true',
        help='skip the CUDA pytest subset')
    parser.add_argument(
        '--primitive-degrees', nargs='+', type=int, default=[1024, 2048],
        help='ring degrees for primitive arithmetic benchmarks (default: 1024 2048)')
    parser.add_argument(
        '--gate-degrees', nargs='+', type=int, default=[1024, 2048],
        help='ring degrees for full-stack gate benchmarks (default: 1024 2048)')
    parser.add_argument(
        '--primitive-batch-size', type=int, default=64,
        help='batch size for primitive arithmetic benchmarks (default: 64)')
    batch_group = parser.add_mutually_exclusive_group()
    batch_group.add_argument(
        '--gate-batch-size', type=int,
        help='single batch size for full-stack gate benchmarks')
    batch_group.add_argument(
        '--gate-batch-sizes', nargs='+', type=int,
        help='batch sizes for full-stack gate benchmarks (default: 1 4 32)')
    parser.add_argument(
        '--warmups', type=int, default=1,
        help='warmup iterations per benchmark (default: 1)')
    parser.add_argument(
        '--iterations', type=int, default=5,
        help='timed iterations per benchmark (default: 5)')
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
        '--chunk-sweep', nargs='+', type=int, default=[],
        help='monolithic chunk sizes to sweep and store in the JSON report')
    parser.add_argument(
        '--chunk-sweep-degrees', nargs='+', type=int, default=[1024, 2048],
        help='ring degrees included in --chunk-sweep (default: 1024 2048)')
    parser.add_argument(
        '--child-mode', action='store_true',
        help=argparse.SUPPRESS)
    parser.add_argument(
        '--skip-primitives', action='store_true',
        help='skip primitive arithmetic benchmarks')
    parser.add_argument(
        '--skip-gates', action='store_true',
        help='skip full-stack gate benchmarks')
    args = parser.parse_args()
    args.gate_batch_sizes = args.gate_batch_sizes or (
        [args.gate_batch_size] if args.gate_batch_size is not None else [1, 4, 32])
    args.gate_batch_size = max(args.gate_batch_sizes)

    if args.iterations < 1:
        parser.error('--iterations must be at least 1')
    if args.warmups < 0:
        parser.error('--warmups must be non-negative')
    if args.primitive_batch_size < 1:
        parser.error('--primitive-batch-size must be at least 1')
    if any(size < 1 for size in args.gate_batch_sizes):
        parser.error('Gate batch sizes must be at least 1')
    if args.reserved_memory_mb < 0:
        parser.error('--reserved-memory-mb must be non-negative')
    if any(chunk_size < 1 for chunk_size in args.chunk_sweep):
        parser.error('--chunk-sweep values must be at least 1')
    if any(degree < 2 for degree in args.chunk_sweep_degrees):
        parser.error('--chunk-sweep-degrees values must be at least 2')

    if args.child_mode:
        report = _benchmark_child(args)
        json.dump(report, sys.stdout, indent=2, default=_json_default)
        sys.stdout.write('\n')
        return

    report = _collect_parent_report(args)
    report['status'] = _report_status(report)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', encoding='utf-8') as fh:
        json.dump(report, fh, indent=2, default=_json_default)
        fh.write('\n')

    print(args.output)
    if report['status'] == 'failed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
