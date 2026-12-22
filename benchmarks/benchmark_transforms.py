#!/usr/bin/env python3
"""
Standalone benchmark script for polynomial transform performance.

This script provides a command-line tool for benchmarking FFT and NTT transforms
used in the veyl-tfhe library. It can output results to stdout or a CSV file.

Usage:
    python benchmark_transforms.py --size 1024 --backend cuda --repeat 10 --output results.csv
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from veyl_tfhe.transform_bench import benchmark_fft_ntt


def format_time(mean_us: float, stddev_us: float) -> str:
    """Format timing results for display."""
    if mean_us == float('inf'):
        return "not supported"
    return f"{mean_us:.2f} us +/- {stddev_us:.2f} us"


def benchmark_and_print(size: int, backend: str, repeat: int = 100, output: str = None) -> None:
    """
    Run benchmarks and display results.

    :param size: Ring degree
    :param backend: Backend to use ('cuda' for NVIDIA)
    :param repeat: Number of repetitions for benchmarking
    :param output: Optional CSV output file path
    """
    print(f"Benchmarking polynomial transforms (ring degree={size}, backend={backend}, repeat={repeat})")

    # Run benchmark
    results = benchmark_fft_ntt(size, backend, repeat)

    optimal = min(results, key=lambda name: results[name][0])
    if results[optimal][0] == float('inf'):
        optimal = None

    title = "Transform benchmark results"
    print(f"\n{title}")
    print("-" * len(title))
    print(f"Ring degree: {size}")
    print(f"Backend: {backend}")
    print(f"Repetitions: {repeat}")
    print(f"Optimal transform: {optimal.upper() if optimal else 'not supported'}\n")

    print(f"{'Transform':<10}  {'Time':<26}  {'Status'}")
    print(f"{'-' * 10}  {'-' * 26}  {'-' * 7}")

    for transform, (mean_us, stddev_us) in results.items():
        status = "optimal" if transform == optimal else ""
        print(f"{transform:<10}  {format_time(mean_us, stddev_us):<26}  {status}")

    # Save to CSV if requested
    if output:
        with open(output, 'w', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['transform', 'size', 'backend', 'mean_us', 'stddev_us', 'optimal'])

            for transform, (mean_us, stddev_us) in results.items():
                writer.writerow([
                    transform, size, backend, mean_us, stddev_us,
                    transform == optimal
                ])

        print(f"\nResults saved to {output}")


def main():
    """Process command line arguments and run benchmark."""
    parser = argparse.ArgumentParser(description="Benchmark polynomial transforms for veyl-tfhe.")

    parser.add_argument('--size', type=int, default=1024,
                        help='ring degree (default: 1024)')

    parser.add_argument('--backend', type=str, choices=['cuda'], default='cuda',
                        help='backend to benchmark (default: cuda)')

    parser.add_argument('--repeat', type=int, default=100,
                        help='number of timed repetitions (default: 100)')

    parser.add_argument('--output', type=str, default=None,
                        help='output CSV file path')

    args = parser.parse_args()

    try:
        benchmark_and_print(args.size, args.backend, args.repeat, args.output)
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
