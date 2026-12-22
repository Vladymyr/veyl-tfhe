#!/usr/bin/env python3
"""Compare degree-1024 single-block and cooperative gates on the same inputs."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import subprocess

import numpy
import veyl_tfhe
from cuda.bindings import driver
from veyl_tfhe.nvidia import NvidiaRuntime
from veyl_tfhe.nvidia._driver import check_cuda
from veyl_tfhe.nvidia.tgsw import _COOP_1024_BLOCK_SIZE, _COOP_1024_BLOCKS_PER_SAMPLE
from veyl_tfhe.tgsw import _nvidia_tgsw_backend

from benchmark_cuda_gates import _benchmark_ab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--batches', nargs='+', type=int, default=[1, 4, 5, 6, 7, 8, 32],
        help='batch sizes to compare (default: 1 4 5 6 7 8 32)')
    parser.add_argument(
        '--iterations', type=int, default=40,
        help='timed pairs per batch size (default: 40)')
    parser.add_argument(
        '--warmups', type=int, default=2,
        help='warmup pairs per batch size (default: 2)')
    parser.add_argument(
        '--keysets', type=int, default=3,
        help='independent key sets to benchmark (default: 3)')
    parser.add_argument(
        '--output', type=Path, default=Path('artifacts/cooperative.json'),
        help='output JSON report path (default: artifacts/cooperative.json)')
    args = parser.parse_args()
    if min(args.batches) < 1 or args.iterations < 1 or args.warmups < 1 or args.keysets < 1:
        parser.error('Batch sizes, iterations, warmups, and keysets must be positive')
    args.ab_env = 'VEYL_NVIDIA_COOP_BLIND_ROTATE'
    args.ab_baseline_value = '0'
    args.ab_candidate_value = '1'
    root = Path(__file__).resolve().parents[1]
    report = {
        'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'device': asdict(NvidiaRuntime.get_device_info()),
        'source_dirty': bool(subprocess.check_output(
            ['git', 'status', '--porcelain'], text=True).strip()),
        'source_files_sha256': {
            str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for directory in ('veyl_tfhe', 'benchmarks')
            for path in sorted((root / directory).rglob('*.py'))
        },
        'python': platform.python_version(),
        'packages': {name: version(name) for name in (
            'numpy', 'cuda-python', 'cupy-cuda12x', 'nvmath-python')},
        'device_conditions': subprocess.check_output([
            'nvidia-smi', '--query-gpu=name,driver_version,temperature.gpu,power.draw,clocks.current.sm,clocks.current.memory',
            '--format=csv,noheader'], text=True).strip(),
        'degree': 1024, 'iterations': args.iterations, 'warmups': args.warmups,
        'keysets': args.keysets, 'candidate_max_batch': 8,
        'rng': 'SecureRNG', 'results': [],
    }
    for keyset in range(args.keysets):
        with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
            plan = ctx.plan_cuda_fullstack(
                parameters=veyl_tfhe.VeylParameters(security_profile=None),
                batch_size=max(args.batches), reserved_memory_mb=512)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError('The requested batches do not fit the memory plan')
            secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
            vm = ctx.make_virtual_machine(cloud_key)
            backend = _nvidia_tgsw_backend(cloud_key.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
            if (backend._monolithic_blind_rotate_variant != '1024'
                    or not backend.diagnostics()['device_attributes']['CooperativeLaunch']):
                raise RuntimeError('The device does not support the cooperative degree-1024 path')
            blocks = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                backend._external_product_kernel.blind_rotate_1024_2x2_coop2_fused,
                _COOP_1024_BLOCK_SIZE, 0)
            check_cuda(blocks, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
            capacity = (blocks[1] * report['device']['multiprocessors']
                        // _COOP_1024_BLOCKS_PER_SAMPLE)
            backend._coop_1024_fused_tile_batch = min(capacity, 8)
            for batch in args.batches:
                rng = numpy.random.default_rng(123 + keyset + batch)
                lhs = rng.integers(0, 2, batch).astype(numpy.bool_)
                rhs = rng.integers(0, 2, batch).astype(numpy.bool_)
                if batch >= 4:
                    lhs[:4] = [False, False, True, True]
                    rhs[:4] = [False, True, False, True]
                result = _benchmark_ab(
                    args, ctx, vm, secret_key, vm.gate_nand,
                    ctx.encrypt(secret_key, lhs), ctx.encrypt(secret_key, rhs),
                    ~(lhs & rhs), emit=False)
                if backend._coop_1024_fused_tile_batch != min(capacity, 8):
                    raise RuntimeError('Cooperative launch failed during the comparison')
                extra_bytes = sum(
                    array.nbytes
                    for (_, length, _, _), workspace in backend._blind_rotate_workspace_cache.items()
                    if length == batch
                    for array in (workspace.coop_exchange_u64, workspace.coop_barrier_counter)
                    if array is not None)
                result.update(keyset=keyset, batch=batch,
                              cooperative_eligible=batch <= backend._coop_1024_fused_tile_batch,
                              physical_capacity=capacity,
                              cooperative_workspace_bytes=extra_bytes)
                report['results'].append(result)
                print(f"keyset={keyset} batch={batch} speedup={result['host_speedup']:.3f}x", flush=True)
        veyl_tfhe.clear_nvidia_caches()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
