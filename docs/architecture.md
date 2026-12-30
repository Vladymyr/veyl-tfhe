# Architecture and source map

`veyl-tfhe` evaluates Boolean circuits over encrypted arrays using TFHE-style
bootstrapping. The CUDA backend uses CuPy arrays and compiled kernels.

## Data and execution

| Object family | Role | Source |
| --- | --- | --- |
| LWE | Boolean ciphertexts exposed by the API; encryption, decryption, key switching | [`lwe.py`](../veyl_tfhe/lwe.py) |
| TLWE | Polynomial accumulator during bootstrapping; extraction back to LWE | [`tlwe.py`](../veyl_tfhe/tlwe.py) |
| TGSW | Bootstrap-key samples and transformed external-product representation | [`tgsw.py`](../veyl_tfhe/tgsw.py) |

`Context` selects a device and provides key creation, encryption, and decryption.
With `api='CPU'` it uses a `CpuThread` and keeps all arrays in NumPy. Both backends
run the same key generation and encryption code. The separate parts are the
product with the ring key and the bodies of the key-switch key. A cloud key made on the CPU stores `int32` torus
coefficients, and `VeylCloudKey.load` transforms them on the GPU in chunks.
It creates a `VirtualMachine` from a cloud key.
The VM dispatches `gate_*` calls to [`gates.py`](../veyl_tfhe/gates.py).
That module checks output shapes and broadcasting. Gates can reuse a `dest` buffer.
`NOT`, `COPY`, and `CONSTANT` do not bootstrap.
Bootstrapped linear gates follow this NVIDIA flow:

```mermaid
flowchart LR
    A[LWE gate inputs] --> B[Compute rotation phases and initialize TLWE accumulator]
    B --> C[Blind rotate with transformed TGSW key and extract LWE sample]
    C --> D[Key switch to output LWE key]
```

Each blind-rotation step shifts and decomposes the accumulator.
It applies exact negacyclic NTTs and multiplies against a bootstrap-key row.
It then applies inverse transforms and updates the accumulator.
The fast path fuses phase generation with accumulator setup. Degree-2048 CRT28
kernels also write the extracted LWE sample during rotation. `MUX` rotates both
branches in one batch per chunk, using two lanes per output. It adds the
extracted branches and key-switches the sum. A one-lane cap rotates the branches
separately.

The fused phase path and direct accumulator initializer have diagnostic switches
documented in [Development](development.md#cuda-controls). The materialized
NVIDIA accumulator path uses more intermediates.

### Batch chunking

The host splits oversized gate and programmable bootstrap (PBS) batches and slices operands and
destinations without changing their broadcasting or strides. Integer and
multibit PBS waves group work into bounded sub-batches. Key switching and linear
LWE operations use their own memory and launch limits.

For contiguous arrays, tiles can cross row boundaries. Only the last tile
can be short. Strided arrays, partial broadcasts and per-lane lookup tables
keep their original axes. Views keep their pooled buffers alive.

`vm.gate_many` packs consecutive gates into one bootstrap batch. Each gate
uses one lane per output bit. The gates can have different broadcast shapes.
The VM returns independent ciphertexts in the original order and shapes.
For a broadcast MUX, the VM can compute the two branches separately if this
reduces the estimated number of rotation steps by at least one third.
If both branches fit the rotation limit together, all output tiles can
reuse them. Each tile still has its own key switch.

The automatic ceiling for linear operations, key switching and bootstrapping
is `max(4096, 64 * SM count)` lanes. An SM is a streaming multiprocessor.
The planner divides half the workspace cache budget by the workspace bytes
per rotation lane. It rounds down to a multiple of twice the SM count for the
monolithic path or the SM count for the generic path when a full multiple fits.
The rotation limit allows at least one lane per SM and stays even where
possible. Signed 32-bit index and grid bounds take precedence.

For example, the planner allows 5,280 lanes for a monolithic `balanced-128`
bootstrap on a GPU with 132 SMs and 80 GiB of memory. This calculation uses
the default workspace budget. It does not predict execution time.

The cache budget is total device memory divided by 64, clamped to 64-512 MiB.
`VEYL_WORKSPACE_CACHE_MB` overrides the budget. `VEYL_MAX_GATE_LANES` overrides
automatic lane sizing within kernel bounds. See [CUDA controls](development.md#cuda-controls).

## Find implementation by responsibility

All paths below are relative to the repository root.

| Responsibility | Files and useful entry points |
| --- | --- |
| Public exports | `veyl_tfhe/__init__.py` |
| Context, VM, device selection, lifetime | `veyl_tfhe/api_high_level.py`: `Context`, `VirtualMachine`, `NvidiaDeviceID` |
| Client without a GPU | `veyl_tfhe/cpu_client.py`: `CpuThread`, `binary_key_multiplier` |
| Scheme parameters, keys, serialization | `veyl_tfhe/api_low_level.py`: `VeylParameters`, `VeylSecretKey`, `VeylCloudKey`, `make_key_pair` |
| Reading and writing key and ciphertext files | `veyl_tfhe/_serialization.py`: `load_object`, `load_array`, `dump_object` |
| Gates and bootstrap orchestration | `veyl_tfhe/gates.py`: `_bootstrap_linear_gate`, `gate_mux`; `veyl_tfhe/bootstrap.py`: `BootstrapKey`, `bootstrap`, `bootstrap_lut`, `blind_rotate_and_extract` |
| Signed-bit integer arithmetic | `veyl_tfhe/integer.py`: `Encoding`, `BitArray`, `SignedIntegerEvaluator`, `PlaintextSignedEvaluator`, `add`, `sub`, `lt`, `le`, `eq`, `mul`, `minimum`, `maximum`, `select`, `bitwise_gate`, `cast`, `weighted_sum`, `count_ones`, `divide`, `lookup` |
| Integer operations in shared waves | `veyl_tfhe/integer_batch.py`: `Batch` |
| NVIDIA TGSW dispatch and ownership | `veyl_tfhe/tgsw.py`: `_nvidia_tgsw_backend`, retention/release helpers, `clear_nvidia_caches`, `nvidia_cache_diagnostics` |
| Main CUDA hot path | `veyl_tfhe/nvidia/tgsw.py`: `NvidiaTGswNTT`, `NvidiaTransformedTGswSampleArray`, `decompose_tlwe_samples`, `external_product`, `blind_rotate` |
| CUDA primitive kernels | `veyl_tfhe/nvidia/primitives.py`: `NvidiaKernelPrimitives`, `lwe_keyswitch_cuda`, `fused_gate_phases_cuda`, `negacyclic_shift_cuda` |
| Device/runtime abstraction | `veyl_tfhe/nvidia/runtime.py`: `NvidiaRuntime`; `veyl_tfhe/nvidia/thread.py`: `NvidiaAPI`, `NvidiaThread`, `NvidiaDeviceParams` |
| CUDA compilation and launches | `veyl_tfhe/nvidia/_driver.py`: NVRTC/driver helpers, ordinary and cooperative launches |
| Exact polynomial arithmetic | `veyl_tfhe/nvidia/ntt.py`: `NegacyclicNTT`; `veyl_tfhe/nvidia/field_arithmetic.py`: Goldilocks field device functions |
| Approximate polynomial arithmetic | `veyl_tfhe/nvidia/fft.py`: `NegacyclicCuFFTMultiplier`, `CuFFTPlanCache`, CPU convolution reference |
| Ring bounds and memory planning | `veyl_tfhe/nvidia/config.py`: `RingConfig`; `veyl_tfhe/nvidia/planner.py`: estimates and plans |
| Degree-aware decomposition | `veyl_tfhe/parameter_tuning.py`: `recommended_decomposition_parameters` |
| Profiling | `veyl_tfhe/nvidia/profiling.py`: opt-in CUDA-event stage collection |
| Batch multiplication and transform choice | `veyl_tfhe/transform/batch.py`, `veyl_tfhe/performance.py`, `veyl_tfhe/transform_bench.py` |
| Library buffer pooling | `veyl_tfhe/memory_management.py`: `GPUMemoryPool`, managed buffer reuse |
| Randomness, integer helpers, setup | `veyl_tfhe/random_numbers.py`, `veyl_tfhe/operators_integer.py`, `veyl_tfhe/cuda_env.py` |

## Backend boundaries

Production kernels are in [`veyl_tfhe/nvidia/`](../veyl_tfhe/nvidia/).
The `*_cpu.py` modules provide reference implementations for LWE, TLWE, TGSW,
and polynomial arithmetic. The [transform modules](../veyl_tfhe/transform/)
contain CPU reference routines and the batch wrapper for NVIDIA operations.
See the [transform mathematics](source/implementation_details.rst) for the
negacyclic convolution used in polynomial multiplication.

NVIDIA allocations use CuPy pooling. The optional `Context.memory_pool` also
manages library buffers.
TGSW workspaces and captured graphs have bounded caches.
Contexts retain shared backend ownership and release it on `close()`.
See [lifetime and diagnostics](development.md#resource-lifetime).

For tests and build commands, see the [development guide](development.md).
For kernel benchmarks, see the [performance record](performance.md).
