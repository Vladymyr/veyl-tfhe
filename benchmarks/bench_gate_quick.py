"""Quick NAND-gate benchmark.

Measures single-bit latency, batched throughput, and process GPU memory growth
over repeated gate applications (regression check for allocator leaks).
"""

import argparse
import time

import cupy
import numpy

from veyl_tfhe import Context, DeterministicRNG


def measure(vm, ctx, batch, iterations):
    rng = numpy.random.RandomState(123)
    bits_a = rng.randint(0, 2, size=batch).astype(bool)
    bits_b = rng.randint(0, 2, size=batch).astype(bool)
    a = ctx.encrypt(secret_key, bits_a)
    b = ctx.encrypt(secret_key, bits_b)

    # Warmup (compilation, graph capture)
    result = vm.gate_nand(a, b)
    cupy.cuda.runtime.deviceSynchronize()

    start = time.perf_counter()
    for _ in range(iterations):
        vm.gate_nand(a, b, dest=result)
    cupy.cuda.runtime.deviceSynchronize()
    elapsed = time.perf_counter() - start

    return elapsed / iterations, result, bits_a, bits_b


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Benchmark NAND gate latency and GPU memory delta across default batch sizes.')
    parser.add_argument(
        '--iterations', type=int, default=20,
        help='timed iterations per batch size (default: 20)')
    args = parser.parse_args()

    ctx = Context(rng=DeterministicRNG(42), api='NVIDIA')
    secret_key, cloud_key = ctx.make_key_pair()
    vm = ctx.make_virtual_machine(cloud_key)

    free0, total = cupy.cuda.runtime.memGetInfo()

    for batch in (1, 32, 256):
        per_call, result, bits_a, bits_b = measure(vm, ctx, batch, args.iterations)
        decrypted = ctx.decrypt(secret_key, result)
        ok = numpy.array_equal(decrypted, ~(bits_a & bits_b))
        print(f"batch={batch:4d}  {per_call * 1000:8.2f} ms/call  "
              f"{batch / per_call:9.1f} bits/s  correct={ok}")

    free1, _ = cupy.cuda.runtime.memGetInfo()
    print(f"GPU memory delta: {(free0 - free1) / 1e6:.1f} MB")
