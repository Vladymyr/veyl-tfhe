#!/usr/bin/env python3

import argparse
import time

import numpy

from veyl_tfhe.nvidia import NegacyclicCuFFTMultiplier, NegacyclicNTT, NvidiaRuntime, RingConfig
import cupy


def build_multiplier(method: str, ring: RingConfig):
    if method == 'fft':
        return NegacyclicCuFFTMultiplier(ring)
    if method == 'ntt':
        return NegacyclicNTT(ring)
    raise ValueError(f"Unsupported method {method!r}")


def benchmark_degree(
        method: str,
        degree: int,
        iterations: int,
        coeff_limit: int,
        batch_size: int,
        input_mode: str):
    rng = numpy.random.default_rng(12345)
    ring = RingConfig(degree=degree)
    multiplier = build_multiplier(method, ring)
    runtime = NvidiaRuntime()

    lhs_host = rng.integers(
        -coeff_limit, coeff_limit + 1, size=(batch_size, degree), dtype=numpy.int64)
    rhs_host = rng.integers(
        -coeff_limit, coeff_limit + 1, size=(batch_size, degree), dtype=numpy.int64)

    if input_mode == 'host':
        lhs = lhs_host
        rhs = rhs_host
    elif input_mode == 'device':
        lhs = cupy.asarray(lhs_host)
        rhs = cupy.asarray(rhs_host)
    else:  # pragma: no cover - argparse constrains this
        raise ValueError(f"Unsupported input mode {input_mode!r}")

    multiplier.multiply(lhs, rhs, return_device=True)
    runtime.synchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        multiplier.multiply(lhs, rhs, return_device=True)
    runtime.synchronize()
    elapsed = time.perf_counter() - start

    return elapsed / iterations * 1000.0


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark the NVIDIA negacyclic polynomial multiplier.')
    parser.add_argument(
        '--method', choices=['fft', 'ntt', 'both'], default='both',
        help='kernel family to benchmark (default: both)')
    parser.add_argument(
        '--degrees', nargs='+', type=int, default=[1024, 2048, 4096, 8192, 16384],
        help='ring degrees to benchmark (default: 1024 2048 4096 8192 16384)')
    parser.add_argument(
        '--iterations', type=int, default=20,
        help='timed iterations per ring degree (default: 20)')
    parser.add_argument(
        '--batch-size', type=int, default=1,
        help='batch size of polynomials per iteration (default: 1)')
    parser.add_argument(
        '--input-mode', choices=['host', 'device'], default='host',
        help='host NumPy inputs or preloaded device CuPy inputs (default: host)')
    parser.add_argument(
        '--coeff-limit', type=int, default=32,
        help='maximum absolute coefficient for exact complex128 FFT results (default: 32)')
    args = parser.parse_args()

    device = NvidiaRuntime.get_device_info(0)
    print(f"Device: {device.name} (sm_{device.major}{device.minor})")
    print(f"SMs: {device.multiprocessors}, max threads per block: {device.max_threads_per_block}")
    print(f"Batch size: {args.batch_size}, input mode: {args.input_mode}")
    print()

    methods = ['fft', 'ntt'] if args.method == 'both' else [args.method]
    for degree in args.degrees:
        for method in methods:
            ms = benchmark_degree(
                method,
                degree,
                args.iterations,
                args.coeff_limit,
                args.batch_size,
                args.input_mode)
            print(
                f"method={method:3s}  degree={degree:5d}  batch={args.batch_size:4d}"
                f"  mode={args.input_mode:6s}  avg_ms={ms:8.3f}")


if __name__ == '__main__':
    main()
