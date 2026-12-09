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
