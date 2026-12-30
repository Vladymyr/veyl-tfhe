# GPU performance

## Measure a gate

To time the default Boolean profile, run the gate benchmark from the repository
root. It checks the memory plan before generating keys, warms GPU clocks, and
verifies every warm-up and timed output by decrypting it.

```bash
python benchmarks/benchmark_cuda_gates.py --security-profile balanced-128 \
  --gate nand --batch-size 32 --warmups 2 --warmup-seconds 5 --iterations 20
```

Record the GPU, driver, source commit, profile, and batch size with each result.
Latency for a batch is the wall time to evaluate all its inputs and synchronize.
Throughput is `1000 * batch / median_ms` in outputs/s.

## Recorded measurements

- [Hardware, software, and run conditions](performance-history.md#run-conditions)
- [Boolean gate latency and throughput](performance-history.md#boolean-gates)
- [Integer operation timings](performance-history.md#integer-128-operations)
- [Key generation peaks and resident device memory](performance-history.md#device-memory)
- [Matched TFHE-rs CPU comparison](performance-history.md#matched-cpu-comparison)

For a different GPU or a larger ring, start with the
[workload memory planner](development.md#plan-before-large-ring-key-generation).

## Broadcast and batch latency

For a MUX with a scalar selector, keep the input column and row at their
original shapes. For example, a 64 by 64 output needs only 64 rotations
per branch if both branches fit the rotation limit. The key switch still
processes all 4,096 outputs.

| Work on `balanced-128` | Previous path (ms) | New path (ms) | Trials per path |
| --- | ---: | ---: | ---: |
| Broadcast MUX, 32 by 32 | 226.4 | 111.8 | 6 |
| Broadcast MUX, 64 by 64 | 1107.7 | 318.6 | 6 |
| `gate_many`, 8 scalar AND and XOR gates | 13.0 | 11.8 | 12 |
| `gate_many`, 32 scalar AND and XOR gates | 36.6 | 32.9 | 12 |
| `gate_many`, 128 scalar AND and XOR gates | 150.1 | 131.0 | 12 |
| NAND, shape (2, 2, 337) with a singleton input | 1335.0 | 1298.9 | 4 |
| NAND, shape (8, 17) with a forced limit of 16 lanes | 224.1 | 158.9 | 4 |

These are median wall times on a GTX 1650 Ti with driver 595.99.02.
The default rotation limit was 672 lanes. The last row tests frequent
tile boundaries. It does not predict performance on a larger GPU.

The comparison used local changes on `37fa136` before and after branch
reuse, fused gate packing and contiguous tiling. Both paths used the
same keys and inputs in one process. Each path ran once before timing.
The trial order alternated. Timings include synchronization and exclude
decryption. Each output passed the decryption check.

## First run

The first run compiles the GPU kernels for the ring degree of the key. CUDA and
CuPy keep the result on disk for later processes. In a container, keep the
folders set by `CUDA_CACHE_PATH` and `CUPY_CACHE_DIR`.

Time from process start to the first correct result, with the key loaded from a
file:

| Profile and operation | Caches | 0.6.0 kernels | Now |
| --- | --- | ---: | ---: |
| `balanced-128`, one NAND | empty | 14.95 s | 6.06, 6.21 s |
| `integer-128`, one 8-bit add | empty | 14.92 s | 7.56 s |
| `balanced-128`, one NAND | full | 0.98 s | 0.90 s |

The backend compiles only the kernels of its degree, and compiles the gate
primitives at the same time on a second CPU core. A process that uses two
degrees compiles two modules. At degree 2048, the first gate of a key in the
`goldilocks` field compiles the rotations of that field. Keys in the default
`crt28` field do not need them.

Conditions: GTX 1650 Ti, driver 595.99.02, 2026-12-22, source `f749ddf` with the
0.7.0 working changes. Each value is one run. CPU temperature changes them by
about a second.

Later, the backend stopped compiling the `goldilocks` rotations for keys in the
`crt28` field. With a saved `integer-128` key on the same GPU, one NAND then took
4.50, 4.59 and 4.71 s with empty caches, against 5.87, 6.82 and 6.97 s before
this change (source `8e7205f` against `162c2c5`, 2026-12-23). With full caches,
it took 0.98 to 1.00 s.

## Independent small jobs

A small rotation leaves most of the GPU idle. Independent small gates or integer
operations can finish sooner when each runs on its own CUDA stream. Calls return
before the GPU finishes, so one host thread is enough. Follow the
[stream rules](development.md#resource-lifetime) when another stream reads a
result. If the jobs are the same gate under one key, join them into one batch
instead.

Here `jobs` contains pairs of ciphertexts created on the current stream.
Wait for the keys and inputs before submitting work on other streams.

```python
import cupy

cupy.cuda.get_current_stream().synchronize()
streams = [cupy.cuda.Stream(non_blocking=True) for _ in jobs]
results = []
for stream, (left, right) in zip(streams, jobs):
    with stream:
        results.append(vm.gate_nand(left, right))
for stream in streams:
    stream.synchronize()
```

Each stream and batch size needs its own prepared workspace. The backend keeps
up to 64 of them (8 before 0.7.0) within the unchanged memory budget. Medians of
12 calls in alternating blocks, every result decrypted, `integer-128` key:

| Work | One stream, limit 64 | Own streams, limit 8 | Own streams, limit 64 |
| --- | ---: | ---: | ---: |
| 8 NAND gates of batch 1 | 87.3 ms | 51.5 ms | 22.8 ms |
| 8 NAND gates of batch 1 to 8 | 110.1 ms | 107.7 ms | 87.5 ms |
| 4 8-bit adds | 359.5 ms | 211.9 ms | 188.7 ms |
| 8-bit multiply and minimum | 272.5 ms | 258.2 ms | 274.8 ms |

The last row is 6% slower with the larger limit. The cause is not proven. The
result changed with the order of the operations and with their start times, and
the limit also changes when graphs are captured again. Keep the default, and
measure your own mix in its real order before you change
`VEYL_WORKSPACE_CACHE_GROUPS`.

Captured CUDA graphs are not part of the memory budget. In a test with 64
prepared workspaces (batches 9 to 12 on 16 streams, one key), device use was
382.9 MiB, against 328.9 MiB with 8. Batches 1 to 8 captured no graphs on this
GPU. Conditions are the same as for the first run.

## Different integer operations in one batch

`evaluator.batch()` records integer operations and computes them in shared
bootstrapping waves. Pass the batch to the functions of `veyl_tfhe.integer` in
place of the evaluator. A recorded result can be an operand of a later operation,
also before the first one has finished all its bits.

```python
from veyl_tfhe import integer

batch = evaluator.batch()
total = integer.add(batch, price, tax)
allowed = integer.le(batch, total, limit)
total, allowed = batch.run(total, allowed)
```

One integer per operand, 8 bits, `integer-128` key:

| Work | Direct calls | One batch for each level | One batch |
| --- | ---: | ---: | ---: |
| 8 mixed operations | 480.5 ms | 192.6 ms | 193.1 ms |
| `a + b + c + d` | 232.6 ms | 233.2 ms | 109.7 ms |
| One add | 82.1 ms | 82.3 ms | 82.3 ms |
| One multiply | 142.7 ms | 143.5 ms | 143.8 ms |
| 8 mixed operations, 16 integers per operand | 2203.8 ms | 2069.6 ms | 2056.4 ms |

The mixed operations are two adds, a subtraction, `lt`, `le`, `eq`, a minimum and
a maximum of different inputs. "One batch for each level" runs a batch before each
operation that needs its result.

- A batch helps with different small operations and with chains.
- It does not help with one operation, or with many integers per operand. They
  fill the GPU already. Put equal operations into one array instead.
- Only bootstraps with the same batch shape share waves.
- A chain gains nothing where an operation needs all bits of the former result
  first, such as the tree comparison.

Conditions: GTX 1650 Ti, driver 595.99.02, 2026-12-23, source `c203f11` with the
batch changes. Medians of 5 to 9 calls (3 for the last row) in alternating order,
every result decrypted. Times include recording and completion.

## Wait without a busy CPU core

`decrypt` and `ctx.thread.synchronize()` keep one CPU core busy until the GPU
finishes. `ctx.wait_current_stream()` lets the host thread sleep. Call it before
`decrypt`, or before a result is saved. It is opt-in because it returns later.

| Work, `integer-128` key | Wait | Wall time | CPU time |
| --- | --- | ---: | ---: |
| NAND, batch 1 | `ctx.thread.synchronize()` | 10.01 ms | 10.01 ms |
| NAND, batch 1 | `ctx.wait_current_stream()` | 10.27 ms | 0.92 ms |
| NAND, batch 1 | `decrypt` | 10.18 ms | 10.19 ms |
| NAND, batch 1 | `ctx.wait_current_stream()`, then `decrypt` | 10.77 ms | 1.48 ms |
| 8-bit add | `ctx.thread.synchronize()` | 78.40 ms | 77.60 ms |
| 8-bit add | `ctx.wait_current_stream()` | 78.90 ms | 10.56 ms |
| 8-bit add | `decrypt` | 78.57 ms | 78.01 ms |
| 8-bit add | `ctx.wait_current_stream()`, then `decrypt` | 79.42 ms | 10.96 ms |

Medians of 40 NAND and 16 add calls, with the variants alternating in one process
and every result decrypted. Times include submission. Measured on a GTX 1650 Ti
with driver 595.99.02, on the 0.8.0 development source after commit `d7785db`.

The wait covers the current stream only. `ctx.thread.synchronize()` still waits
for all work on the device.

## Measure a change

Verify decrypted results first. On AC power with an idle GPU, warm the clocks
(`--warmup-seconds 5`) and alternate both variants in one process with the
same keys, inputs, and batch size. Record medians, device conditions, and the
source commit.
Warm-up and call spacing affect timings, as in the
[matched CPU comparison](performance-history.md#matched-cpu-comparison).

For gate changes, time the full gate at batches 1, 4, and 32 where applicable.
Use `--ab-env` for switches read on each call and `--profile` for stage timings.
Profiling adds overhead. Gate dispatch uses the backend cached by
`(params, device_id)`. Instrument the instance for the device running the gate.
See [CUDA controls](development.md#cuda-controls) and
[batch chunking](architecture.md#batch-chunking).

Before changing a kernel, check the
[measured dead ends](performance-history.md#measured-dead-ends).
The [benchmark guide](../benchmarks/README.md) covers stage profiling and
parameter selection.
