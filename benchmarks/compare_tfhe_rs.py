#!/usr/bin/env python3
"""Compare veyl-tfhe CUDA and TFHE-rs CPU with the same Boolean parameters."""

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time

import numpy
import veyl_tfhe

try:
    from .collect_cuda_report import _MemorySampler, _timing_metrics
    from .estimate_security import export_parameters
except ImportError:
    from collect_cuda_report import _MemorySampler, _timing_metrics
    from estimate_security import export_parameters


# Key-switch decomposition is not a security parameter; each library keeps its own
# (TFHE-rs: 5 levels of base 2^3; veyl-tfhe: centered-NAF base 2, 14 levels).
CPU_KEYSWITCH = {'ks_base_log': 3, 'ks_level': 5}


def matched_parameters(cpu, params):
    tlwe = params.tgsw_params.tlwe_params
    actual = {
        'lwe_dimension': params.in_out_params.size,
        'glwe_dimension': tlwe.mask_size, 'polynomial_size': tlwe.polynomial_degree,
        'pbs_base_log': params.tgsw_params.bs_log2_base,
        'pbs_level': params.tgsw_params.decomp_length,
        **CPU_KEYSWITCH,
        'encryption_key_choice': 'Small',
        'lwe_noise_distribution': {'Gaussian': {'mean': 0.0, 'std': params.in_out_params.min_noise}},
        'glwe_noise_distribution': {'Gaussian': {'mean': 0.0, 'std': tlwe.min_noise}},
    }
    if cpu != actual:
        raise ValueError(f'CPU and GPU parameters differ: {cpu} != {actual}')


def exchange(process, request=None):
    if request is not None:
        process.stdin.write(json.dumps(request) + '\n')
        process.stdin.flush()
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f'CPU benchmark exited: {process.poll()}')
    return json.loads(line)


def compare(args, keyset):
    veyl_tfhe.clear_nvidia_caches()
    process = subprocess.Popen([str(args.cpu_binary.resolve())], stdin=subprocess.PIPE,
                               stdout=subprocess.PIPE, text=True)
    try:
        cpu_setup = exchange(process)
        if not set(args.cpu_workers).issubset(cpu_setup['worker_counts']):
            raise ValueError('CPU binary does not support the requested worker counts')
        if cpu_setup['tfhe_rs_version'] != '1.8.1':
            raise ValueError('Expected TFHE-rs 1.8.1')
        params = veyl_tfhe.VeylParameters(security_profile='conservative-128')
        matched_parameters(cpu_setup['parameters'], params)
        records = []
        with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx, _MemorySampler() as memory:
            plan = ctx.plan_cuda_fullstack(parameters=params, batch_size=max(args.batches),
                                           reserved_memory_mb=512)
            if not plan.can_build_keys or not plan.fits_requested_batch:
                raise RuntimeError('The matched parameter set does not fit the GPU memory plan')
            start = time.perf_counter()
            secret, cloud = ctx.make_key_pair(security_profile='conservative-128')
            ctx.thread.synchronize()
            keygen_ms = (time.perf_counter() - start) * 1000
            vm = ctx.make_virtual_machine(cloud)
            for batch in args.batches:
                indices = numpy.arange(batch)
                lhs, rhs, exempt = ((indices >> shift & 1).astype(numpy.bool_) for shift in (1, 0, 2))
                cpu_encryption = exchange(process, {'op': 'prepare', 'lhs': lhs.tolist(),
                    'rhs': rhs.tolist(), 'exempt': exempt.tolist()})
                start = time.perf_counter()
                ct_lhs, ct_rhs, ct_exempt = (ctx.encrypt(secret, bits) for bits in (lhs, rhs, exempt))
                ctx.thread.synchronize()
                encryption_ms = (time.perf_counter() - start) * 1000
                for workload in args.workloads:
                    expected = ~(lhs & rhs)
                    gates = 1
                    if workload == 'eligibility':
                        expected = (lhs & rhs) | exempt
                        gates = 2
                    elif workload == 'chain':
                        expected = lhs
                        for _ in range(args.depth):
                            expected = ~(expected & rhs)
                        gates = args.depth

                    def run(setting):
                        if setting != 'gpu':
                            result = exchange(process, {'op': 'run', 'workload': workload,
                                'threads': int(setting.removeprefix('cpu_')), 'depth': args.depth})
                            if result['correctness'] != 'passed':
                                raise RuntimeError('CPU output failed verification')
                            return result
                        ctx.thread.synchronize()
                        start = time.perf_counter()
                        if workload == 'nand':
                            output = vm.gate_nand(ct_lhs, ct_rhs)
                        elif workload == 'eligibility':
                            output = vm.gate_or(vm.gate_and(ct_lhs, ct_rhs), ct_exempt)
                        else:
                            output = ct_lhs
                            for _ in range(args.depth):
                                output = vm.gate_nand(output, ct_rhs)
                        ctx.thread.synchronize()
                        elapsed_ms = (time.perf_counter() - start) * 1000
                        start = time.perf_counter()
                        numpy.testing.assert_array_equal(ctx.decrypt(secret, output), expected)
                        return {'elapsed_ms': elapsed_ms, 'correctness': 'passed',
                                'decryption_ms': (time.perf_counter() - start) * 1000}

                    settings = ['gpu'] + [f'cpu_{workers}' for workers in args.cpu_workers]
                    cold = {setting: run(setting) for setting in settings}
                    for iteration in range(args.warmups):
                        offset = iteration % len(settings)
                        for setting in settings[offset:] + settings[:offset]:
                            run(setting)
                    samples = {setting: [] for setting in settings}
                    for iteration in range(args.iterations):
                        offset = iteration % len(settings)
                        for setting in settings[offset:] + settings[:offset]:
                            samples[setting].append(run(setting))
                    timings = {}
                    for setting, values in samples.items():
                        times = [v['elapsed_ms'] for v in values]
                        timings[setting] = {**_timing_metrics(times, batch),
                            'samples_ms': times,
                            'decryption_samples_ms': [v['decryption_ms'] for v in values],
                            'bootstrapped_gates_per_second': batch * gates * 1000 / numpy.median(times)}
                    record = {'keyset': keyset, 'batch': batch, 'workload': workload,
                        'depth': args.depth if workload == 'chain' else None,
                        'bootstrapped_gates_per_item': gates, 'first_call': cold,
                        'encryption_ms': {'gpu': encryption_ms, 'cpu': cpu_encryption['encryption_ms']},
                        'timings': timings, 'correctness': 'every output verified',
                        **{f'gpu_speedup_over_cpu_{workers}': timings[f'cpu_{workers}']['median_ms'] / timings['gpu']['median_ms']
                           for workers in args.cpu_workers},
                        'gpu_speedup_over_best_cpu': min(timings[f'cpu_{workers}']['median_ms']
                            for workers in args.cpu_workers) / timings['gpu']['median_ms']}
                    records.append(record)
                    print(f"keyset={keyset} batch={batch} workload={workload} "
                          f"gpu_ms={timings['gpu']['median_ms']:.2f} "
                          + ' '.join(f"cpu_{workers}_ms={timings[f'cpu_{workers}']['median_ms']:.2f}"
                                     for workers in args.cpu_workers), flush=True)
        cpu_memory = next(line.strip() for line in Path(f'/proc/{process.pid}/status').read_text().splitlines()
                          if line.startswith('VmHWM:'))
        return {'cpu_setup': cpu_setup, 'gpu_keygen_ms': keygen_ms,
                'gpu_memory': memory.metrics(), 'cpu_peak_rss': cpu_memory,
                'plan': asdict(plan), 'results': records}
    finally:
        process.stdin.close()
        try:
            if process.wait(timeout=10) != 0:
                raise RuntimeError('CPU benchmark exited with an error')
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        veyl_tfhe.clear_nvidia_caches()


def main():
    from veyl_tfhe.nvidia import NvidiaRuntime

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--cpu-binary', type=Path, required=True,
        help='path to the TFHE-rs CPU benchmark binary')
    parser.add_argument(
        '--batches', nargs='+', type=int, default=[1, 4, 32],
        help='batch sizes to compare (default: 1 4 32)')
    parser.add_argument(
        '--workloads', nargs='+', choices=['nand', 'eligibility', 'chain'],
        default=['nand', 'eligibility', 'chain'],
        help='workloads to benchmark (default: nand eligibility chain)')
    parser.add_argument(
        '--depth', type=int, default=4,
        help='sequential NAND depth for chain workload in gates (default: 4)')
    parser.add_argument(
        '--cpu-workers', nargs='+', type=int, choices=[1, 4, 8], default=[1, 4, 8],
        help='CPU worker thread counts to benchmark (default: 1 4 8)')
    parser.add_argument(
        '--iterations', type=int, default=12,
        help='timed iterations per workload and batch size (default: 12)')
    parser.add_argument(
        '--warmups', type=int, default=2,
        help='warmup iterations per workload and batch size (default: 2)')
    parser.add_argument(
        '--keysets', type=int, default=2,
        help='independent key sets to benchmark (default: 2)')
    parser.add_argument(
        '--output', type=Path, default=Path('artifacts/cpu-comparison.json'),
        help='output JSON report path (default: artifacts/cpu-comparison.json)')
    args = parser.parse_args()
    if min(*args.batches, args.depth, args.iterations, args.warmups, args.keysets) < 1:
        parser.error('Batch sizes, depth, iterations, warmups, and keysets must be positive')
    if len(set(args.cpu_workers)) != len(args.cpu_workers):
        parser.error('CPU worker counts must be distinct')
    root = Path(__file__).resolve().parents[1]
    sources = [p for folder in ('veyl_tfhe', 'benchmarks') for p in (root / folder).rglob('*')
               if p.is_file() and p.suffix in ('.py', '.rs', '.toml', '.lock')]
    report = {'generated_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        'source_dirty': bool(subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip()),
        'source_files_sha256': {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                                for p in sorted(sources)},
        'cpu_binary_sha256': hashlib.sha256(args.cpu_binary.read_bytes()).hexdigest(),
        'cpu': subprocess.check_output(['lscpu', '-J'], text=True),
        'gpu': asdict(NvidiaRuntime.get_device_info()), 'python': platform.python_version(),
        'rustc': subprocess.check_output(['rustc', '--version'], text=True).strip(),
        'cpu_build': 'TFHE-rs =1.8.1; boolean only; --release; -Ctarget-cpu=native; Cargo.lock',
        'parameters': export_parameters([2048], 'conservative-128'),
        'iterations': args.iterations, 'warmups': args.warmups, 'cpu_workers': args.cpu_workers,
        'method': 'Persistent CPU process. Rotating CPU-worker/GPU order. Evaluation timings exclude IPC, encryption, and verification. Each output is verified.',
        'cpu_keyswitch': CPU_KEYSWITCH,
        'limits': 'Same LWE/GLWE parameters, encoding, and plaintexts. Independent secure keys. '
                  'Each library uses its own key-switch decomposition; equal implementation '
                  'failure rates are not established.',
        'runs': []}
    for keyset in range(args.keysets):
        report['runs'].append(compare(args, keyset))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    main()
