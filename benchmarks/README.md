# Benchmark tools

Run from the repository root after installing the [NVIDIA extra](../README.md#install).
To measure a gate on your GPU, start with the
[verified gate benchmark](../docs/performance.md). Pass
`--security-profile balanced-128` to measure the Python API default.
Without a named profile, `benchmark_cuda_gates.py` measures research parameters.

To compare a per-call CUDA switch, alternate the baseline and candidate in
one process with the same keys and inputs.

```bash
python benchmarks/benchmark_cuda_gates.py --security-profile balanced-128 \
  --batches 1 4 32 --warmups 2 --iterations 20 \
  --ab-env VEYL_NVIDIA_FUSED_GATE_PHASES
```

See [CUDA controls](../docs/development.md#cuda-controls) for the read timing
of each switch. Use `--help` for script options.

## Measure cooperative batches on a server

Run this command on the target GPU in a fresh process. Use the same security
profile as the application.

```bash
python benchmarks/benchmark_cuda_gates.py --security-profile balanced-128 \
  --sweep-cooperative --keysets 2 --warmups 2 --iterations 20 \
  --output artifacts/server-cooperative.json
```

The benchmark sets the cooperative cap to `auto` for this run. It alternates
the grouped and cooperative CRT28 kernels with the same keys and inputs.
It checks kernel selection and decrypts every result. Each MUX output uses
two rotation lanes. The other gates use one.

Read `runs[].batches[].result.host_speedup` in the report. A value above 1
means the cooperative kernel took less time. Check each key set and repeat
the run. Keep the default cap of 8 lanes unless larger batches consistently
run faster. To test a higher cap, set `VEYL_NVIDIA_COOP_2048_MAX_BATCH` to
the lane count before you start the application. Check the application under
its expected load. The benchmark uses one stream.

## Choose a tool

| Measurement | Tool |
| --- | --- |
| Gate latency, stage timings, interleaved comparisons | [benchmark_cuda_gates.py](benchmark_cuda_gates.py) plans memory and verifies decrypted results (`nand`, `and`, `or`, `xor`, `mux`). |
| Signed-bit integer operation latency | [benchmark_integer.py](benchmark_integer.py) times 8/16-bit signed-bit integer operations on `integer-128` and records PBS counts and waves. |
| Device memory and keyswitch modes | [measure_memory.py](measure_memory.py) records device bytes (reporting MiB with `2**20`) for keygen, NAND batches, and serialized cloud keys across expanded or seeded keyswitch modes. |
| Quick default-profile NAND timing | [bench_gate_quick.py](bench_gate_quick.py) reuses the output buffer at batches 1, 32, and 256. Its memory delta includes caches. |
| CUDA environment, correctness checks, timings, and device memory | [collect_cuda_report.py](collect_cuda_report.py) saves partial results on failure. Install `.[nvidia,dev]` for its tests. The 10 ms memory sampler can miss short peaks. |
| Degree-1024 cooperative dispatch | [benchmark_cooperative.py](benchmark_cooperative.py) compares kernel variants across independent keys. |
| Blind-rotation kernel counters | [profile_gate_stages.py](profile_gate_stages.py) records the selected kernel. [ncu_phase_split.py](ncu_phase_split.py) attributes Nsight Compute source samples. |
| Polynomial multiplication and transform selection | [benchmark_nvidia_negacyclic.py](benchmark_nvidia_negacyclic.py) times NTT or FFT with host or device inputs. [benchmark_transforms.py](benchmark_transforms.py) times transform selection. |
| CUDA versus TFHE-rs CPU circuits | [compare_tfhe_rs.py](compare_tfhe_rs.py) checks matching parameters. The CPU harness requires Rust and Cargo. |
| Observed gate and integer noise | [check_noise.py](check_noise.py) decrypts NAND, XOR, and MUX chains, or signed-bit integer circuits with `--integer`, on the GPU. |
| Modeled noise or attack cost | [estimate_noise.py](estimate_noise.py) computes conditional bounds on CPU. [estimate_security.py](estimate_security.py) exports parameters for the pinned SageMath estimator. See [reproduction commands](../docs/security.md#reproduce-the-estimates). |

## Integer noise in short parts

`check_noise.py --integer` saves each measurement in a folder next to the report.
With `--max-seconds` it stops before that time. Run the same command until the report exists.
`--pause 2` lets a laptop cool for two seconds between the measurements.

```bash
until [ -e artifacts/integer-128-noise.json ]; do
  python benchmarks/check_noise.py --integer --keys 16 --samples 256 --seed 2026 \
    --max-seconds 45 --output artifacts/integer-128-noise.json || break
done
```

A stopped or failed part is measured again. Changed code or settings need another
`--output`. The folder keeps the keys of one unfinished key set and deletes them after
its last measurement. Never use these keys for data.

## Stage and counter profiles

Capture stage timings and the blind-rotation kernel selected on your GPU.
Choose a fresh output filename for each run.
`benchmarks/profile_gate_stages.py` reads `CUDA_VISIBLE_DEVICES` (along with the `VEYL_*` controls) to record it in the report's `environment` metadata.

```bash
python benchmarks/profile_gate_stages.py --security-profile balanced-128 \
  --batches 1 4 32 --pairs 40 --warmup-seconds 5 \
  --output artifacts/profile/balanced-2048.json
```

For Nsight Compute, use `rotation_path.kernel` and `rotation_path.kernel_nodes`
in that report to select the kernel name and launch index. The following
batch-one capture applies when the report selects
`blind_rotate_2048_2x2_coop2_fused_crt28`. Start a fresh process for `--lineinfo`.

<details>
<summary>Capture and attribute one kernel launch</summary>

```bash
ncu --profile-from-start off --replay-mode kernel --graph-profiling node \
  --kernel-name-base function --kernel-name 'regex:^blind_rotate_2048_2x2_coop2_fused_crt28$' \
  --launch-skip 0 --launch-count 1 --clock-control none --cache-control all \
  --warp-sampling-max-passes 5 --section WarpStateStats --section SourceCounters \
  --section ComputeWorkloadAnalysis --section MemoryWorkloadAnalysis \
  --section Occupancy --section LaunchStats --section SchedulerStats \
  --import-source yes --import-sass yes --export artifacts/profile/ncu-2048-b1.ncu-rep \
  python benchmarks/profile_gate_stages.py --mode counters --lineinfo \
    --security-profile balanced-128 --batches 1 --warmup-seconds 5 \
    --output artifacts/profile/ncu-2048-b1.json
ncu --import artifacts/profile/ncu-2048-b1.ncu-rep --page source \
  --print-source cuda,sass --csv > artifacts/profile/cs-ncu-2048-b1.csv
python benchmarks/ncu_phase_split.py artifacts/profile/cs-ncu-2048-b1.csv \
  artifacts/profile/ncu-2048-b1-sources/veyl_tgsw_external_product.cu \
  blind_rotate_2048_2x2_coop2_fused_crt28 --output artifacts/profile/phase-2048-b1.json
```

</details>

## TFHE-rs CPU comparison

Build the locked TFHE-rs harness on the machine you want to measure, then run
the matched `conservative-128` comparison.

```bash
CARGO_TARGET_DIR=/tmp/veyl-tfhe-rs-target RUSTFLAGS=-Ctarget-cpu=native \
  cargo build --locked --release --manifest-path benchmarks/tfhe_rs_cpu/Cargo.toml
python benchmarks/compare_tfhe_rs.py \
  --cpu-binary /tmp/veyl-tfhe-rs-target/release/veyl-tfhe-cpu-comparison \
  --output artifacts/cpu-comparison.json
```
