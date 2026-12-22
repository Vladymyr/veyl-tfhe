# Performance measurements

## Run conditions

The benchmarks ran on 2026-12-03 with the library and benchmark code released
as 0.1.0. The second table of integer operations ran on 2026-12-22 with the
code of 0.6.0 under the same conditions, except for the idle temperature.

- Hardware included an NVIDIA GeForce GTX 1650 Ti laptop GPU (4 GiB VRAM,
  16 SMs, 50 W power limit) and an Intel Core i5-10300H (4 cores / 8 threads).
- Software included Linux, NVIDIA driver `595.99.02`, CUDA runtime `12.9`
  (`nvidia-cuda-nvrtc-cu12 12.9.86`), CuPy `14.1.1`, NumPy `2.5.0`, and
  Python `3.12.3`. All `VEYL_*` and `CUDA_VISIBLE_DEVICES` controls were
  unset (default dispatch).
- The system ran on AC power with no other GPU work. Before and after the
  timing session, the idle GPU temperature was 52 C (6 MiB idle VRAM).

The gate benchmark used a fresh `SecureRNG` key set per cell. Integer timing
used one `SecureRNG` key set. Both benchmarks warmed up for at least 5 s wall
clock and at least 2 calls before timing.
Gate runs took 20 timed calls per cell and integer runs took 5 timed calls per
cell. Each run decrypted and verified every warm-up and timed output. Reported
times are medians of host wall time for the call and device synchronization.
Key generation, encryption, and decryption took place outside the timed interval.
See the [performance guide](performance.md) to benchmark a circuit or measure a
change.

## Boolean gates

All three profiles use the two-prime CRT28 degree-2048 path.
Batches 1 and 4 used `2048_coop2_fused_crt28` (cooperative launch). Batch 32
used `2048_grouped256_fused_crt28` (CUDA graph). There were zero fallbacks.
Each row uses an independent key set, so rows are unpaired absolute baselines.
[Throughput calculation](performance.md#measure-a-gate), [raw data](evidence/boolean-gates.json)

| Profile | Gate | Batch | Median (ms) | P90 (ms) | Outputs/s |
| --- | --- | ---: | ---: | ---: | ---: |
| `balanced-128` | NAND | 1 | 8.75 | 8.82 | 114.2 |
| `balanced-128` | NAND | 4 | 9.42 | 9.54 | 424.5 |
| `balanced-128` | NAND | 32 | 32.07 | 32.18 | 997.7 |
| `balanced-128` | XOR | 1 | 8.81 | 8.93 | 113.5 |
| `balanced-128` | XOR | 4 | 9.43 | 9.54 | 424.0 |
| `balanced-128` | XOR | 32 | 32.15 | 32.44 | 995.3 |
| `balanced-128` | MUX | 1 | 8.87 | 8.94 | 112.7 |
| `balanced-128` | MUX | 4 | 11.36 | 11.49 | 352.2 |
| `balanced-128` | MUX | 32 | 61.14 | 61.84 | 523.4 |
| `conservative-128` | NAND | 1 | 10.18 | 10.36 | 98.2 |
| `conservative-128` | NAND | 4 | 10.92 | 11.05 | 366.4 |
| `conservative-128` | NAND | 32 | 37.25 | 37.61 | 859.0 |
| `conservative-128` | XOR | 1 | 10.19 | 10.21 | 98.2 |
| `conservative-128` | XOR | 4 | 10.92 | 10.98 | 366.2 |
| `conservative-128` | XOR | 32 | 37.19 | 37.62 | 860.4 |
| `conservative-128` | MUX | 1 | 10.22 | 10.27 | 97.9 |
| `conservative-128` | MUX | 4 | 13.16 | 13.25 | 303.9 |
| `conservative-128` | MUX | 32 | 71.31 | 71.48 | 448.7 |
| `integer-128` | NAND | 1 | 9.68 | 9.69 | 103.3 |
| `integer-128` | NAND | 4 | 10.43 | 10.48 | 383.5 |
| `integer-128` | NAND | 32 | 35.60 | 35.92 | 898.8 |
| `integer-128` | XOR | 1 | 9.69 | 9.77 | 103.2 |
| `integer-128` | XOR | 4 | 10.46 | 10.50 | 382.2 |
| `integer-128` | XOR | 32 | 35.58 | 36.03 | 899.3 |
| `integer-128` | MUX | 1 | 9.71 | 9.72 | 103.0 |
| `integer-128` | MUX | 4 | 12.49 | 12.60 | 320.3 |
| `integer-128` | MUX | 32 | 67.97 | 68.49 | 470.8 |

## Integer-128 operations

Unsigned integer operations use signed-bit encoding on both operands and outputs
under `integer-128`. Batch 1 dispatches to `2048_coop2_fused_crt28` and batch 32
to `2048_grouped256_fused_crt28`.
Per-lane time is `median_ms / batch`. [Raw data](evidence/integer-128-timing.json)

| Operation | Batch 1 (ms) | B1 PBS/lane | B1 waves | Batch 32 (ms) | B32 ms/lane | B32 PBS/lane | B32 waves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit `add` | 78.30 | 15 | 8 | 528.15 | 16.50 | 15 | 8 |
| 8-bit `sub` | 78.41 | 15 | 8 | 528.75 | 16.52 | 15 | 8 |
| 8-bit `eq` | 34.49 | 12 | 3 | 417.20 | 13.04 | 12 | 3 |
| 8-bit `mul-low` | 164.68 | 85 | 8 | 2921.73 | 91.30 | 85 | 8 |
| 8-bit `mul-full` | 310.31 | 176 | 15 | 6026.84 | 188.34 | 176 | 15 |
| 16-bit `add` | 156.41 | 31 | 16 | 1089.04 | 34.03 | 31 | 16 |

Comparisons, one public value for the whole batch (100), and squares. For `lt`
with two encrypted operands, automatic circuit selection picked the prefix tree
at batch 1 and ripple comparison at batch 32. In the 0.1.0 run, `lt` at batch 1
took 55.09 ms (8-bit) and 95.06 ms (16-bit). Up to 0.5.0, public values and
squares used the circuits for two encrypted operands.
[Raw data](evidence/integer-128-public-timing.json)

| Operation | Batch 1 (ms) | B1 PBS/lane | B1 waves | Batch 32 (ms) | B32 ms/lane | B32 PBS/lane | B32 waves |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8-bit `lt` | 42.49 | 12 | 4 | 283.75 | 8.87 | 8 | 8 |
| 16-bit `lt` | 65.44 | 27 | 5 | 576.99 | 18.03 | 16 | 16 |
| 8-bit `lt`, public | 29.82 | 5 | 3 | 175.23 | 5.48 | 5 | 3 |
| 8-bit `eq`, public | 20.42 | 4 | 2 | 140.67 | 4.40 | 4 | 2 |
| 8-bit `min`, public | 42.13 | 13 | 4 | 448.67 | 14.02 | 13 | 4 |
| 8-bit `mul-low`, public | 31.34 | 8 | 3 | 278.81 | 8.71 | 8 | 3 |
| 8-bit `mul-low`, square | 89.37 | 33 | 7 | 1139.59 | 35.61 | 33 | 7 |

## Device memory

Measured on `balanced-128` in a fresh process per key-switch mode (`LweKeyswitchKey`
by default, `SeededLweKeyswitchKey` with `VEYL_SEEDED_KEYSWITCH=1`), with
default memory pools and caches enabled and batches growing `1 -> 32 -> 256`
without trimming. Every NAND output was decrypted before recording resident
device memory. [Raw data](evidence/memory.json)

| Metric (MiB, `2**20` bytes) | Expanded key switch | Seeded key switch |
| --- | ---: | ---: |
| Pre-key CUDA context | 64.7 | 64.7 |
| Key generation peak above context (10 ms sampler) | 256.0 | 200.0 |
| Resident after key generation above context | 238.0 | 128.0 |
| Resident after NAND batch 1 above context | 240.0 | 130.0 |
| Resident after NAND batch 32 above context | 242.0 | 132.0 |
| Resident after NAND batch 256 above context | 264.0 | 154.0 |
| Serialized cloud key size | 232.7 | 124.1 |

Device deltas measure whole-device used VRAM and can reflect unrelated process
allocations. The 10 ms sampler reported zero errors but can miss shorter
transient peaks.

## Matched CPU comparison

The comparison ran veyl-tfhe on the GTX 1650 Ti and TFHE-rs 1.8.1 on the
Intel Core i5-10300H with 1, 4, and 8 CPU workers. The TFHE-rs build used
the Boolean feature, `rustc 1.93.1`, `--release`, and `-Ctarget-cpu=native`.
Both libraries used matching
[`conservative-128`](security.md#attack-cost-estimates) LWE/GLWE parameters,
encoding, and plaintexts. Each library kept its own key-switch decomposition
(`ks_base_log=3`, `ks_level=5` in TFHE-rs vs 14-level centered NAF in
veyl-tfhe). Equal implementation failure rates are not established.

The runs used 2 independent `SecureRNG` key sets. For each key set, every
setting (GPU and the 3 CPU worker counts) ran one cold call, then 2 warm-up
rounds and 3 timed rounds. Each round ran all settings in a rotated order.
Every output was verified. GPU times were higher
than in the warmed [gate table](#boolean-gates). Batch-1 `conservative-128`
NAND took 14.30 ms here and 10.18 ms after the 5 s gate warm-up.
Compare medians only within the CPU comparison table.

Values are pooled medians across both key sets (6 samples per cell).
`eligibility` evaluates `(member AND paid) OR exempt` (2 gates).
`chain` evaluates a depth-4 NAND chain (4 gates).
[Raw data](evidence/cpu-comparison.json)

| Workload | Batch | GPU (ms) | CPU 1w (ms) | CPU 4w (ms) | CPU 8w (ms) | GPU vs best CPU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `nand` | 1 | 14.30 | 30.77 | 33.42 | 31.53 | 2.15x |
| `eligibility` | 1 | 28.31 | 62.11 | 67.45 | 64.94 | 2.19x |
| `chain` | 1 | 54.39 | 123.32 | 139.42 | 126.42 | 2.27x |
| `nand` | 4 | 14.86 | 123.98 | 35.68 | 66.23 | 2.40x |
| `eligibility` | 4 | 29.22 | 248.04 | 80.77 | 112.27 | 2.76x |
| `chain` | 4 | 57.91 | 496.66 | 171.82 | 193.97 | 2.97x |
| `nand` | 32 | 41.55 | 992.71 | 356.69 | 363.33 | 8.58x |
| `eligibility` | 32 | 82.88 | 1973.77 | 707.95 | 713.58 | 8.54x |
| `chain` | 32 | 161.55 | 4322.19 | 1429.85 | 1469.88 | 8.85x |

## Measured dead ends

- Tried capping CRT28 `coop2` at 128 registers; not shipped because small batches slowed by 6-9%.
- Tried register-generated twiddles; not shipped because batches 1-4 slowed and the grouped kernel spilled registers.
- Tried a 256-thread grouped kernel at batch 16; not shipped because it ran at 0.82x the speed of the 512-thread kernel.
- Tried plain signed digits for small-batch key switching; not shipped because batch-1 isolated time rose from 0.40 to 0.45 ms and memory reads rose from 36.3 to 56.7 MB.
- Tried capping the 146-register fused `coop2` kernel at 128 registers; not shipped because measured latency was unchanged.
- Tried narrow add/sub in Goldilocks `coop2`; not shipped because batches 1-8 took 1.5-2.7% longer.
- Tried a 124-step grouped chunk as the default; not shipped because batch 9 slowed by 3-4% for a 1.5-2% gain at batches 16 and 32.
- Tried a one-value-per-lane shuffle radix-2 core; not shipped because it was 2.1x slower than the shared-memory core.
- Tried the register core alone with 256 threads; not shipped because halving packing and MAC threads produced no step-time gain.
- Tried trimming shared memory to fit two 512-thread blocks per SM; not shipped because 126 registers/thread still exceeded the 64K register file.
- Tried generic multi-kernel blind rotation at small degree-1024 batches; not shipped because batch 1 took about 27 ms versus 13-14 ms and retained about 90 MB more memory.
- Tried prefetching the next bootstrap-key row; not shipped because speedups ranged from 0.80x at batch 1 to 0.98x at batch 32.
- Tried extracting TLWE during key switching (distinct from extraction inside rotation); not shipped because degree-1024 batch-32 NAND rose from 38.66 to 41.63 ms.
- Tried special-casing inverse roots 144 and 168; not shipped because full NAND ratios were 0.981-1.005 against an A/A range of 0.993-1.008 and root 48 raised spills to 152 bytes.
- Tried a single deferred fold for two cooperative MAC products; not shipped because NAND was 10-15% slower at batches 1-8.
- Tried an entry-transpose warp sync; not shipped because ratios were 0.996-1.007 at batches 1-8 and 1.010 at batch 9 despite removing 24 static fallback calls.
- Tried a mad-form modular add; not shipped because NAND was 2-5% slower at both degrees 1024 and 2048.
- Tried four cooperative blocks per sample; not shipped because the relay cost an extra 3.4 us/step at batch 1 and 5.2 us/step at batch 4.
