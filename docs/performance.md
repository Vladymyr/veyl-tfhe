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
degrees compiles two modules.

Conditions: GTX 1650 Ti, driver 595.99.02, 2026-12-22, source `f749ddf` with the
0.7.0 working changes. Each value is one run. CPU temperature changes them by
about a second.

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

The last row is 6% slower with the larger limit. For such a mix,
`VEYL_WORKSPACE_CACHE_GROUPS=8` restores the old limit.

Captured CUDA graphs are not part of the memory budget. In a test with 64
prepared workspaces (batches 9 to 12 on 16 streams, one key), device use was
382.9 MiB, against 328.9 MiB with 8. Batches 1 to 8 captured no graphs on this
GPU. Conditions are the same as for the first run.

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
