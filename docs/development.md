# Development workflow

## Set up for development

From the repository root, activate a Python 3.10+ virtual environment and install
the CUDA runtime dependencies and development tools. Then check device discovery
and run a gate.

```bash
python -m pip install -e '.[nvidia,dev]'
python -c 'import veyl_tfhe; print([str(d) for d in veyl_tfhe.find_devices()])'
python examples/quick_start.py
```

For the Python 3.12 package versions used in validation, pass
`-c constraints/nvidia-py312.txt` to the install command. For CPU reference
tests, client tests and documentation builds, install `.[dev]`.

## Tests

The [test fixtures](../test/conftest.py) select NVIDIA for GPU tests. These
tests skip when CUDA is unavailable, so report both passes and skips.

For a quick CPU check of ring parameters, memory planning, and the pool, run

```bash
python -m pytest -q \
  test/test_nvidia_config.py test/test_nvidia_planner.py \
  test/test_memory_pool.py::TestGPUMemoryPool
```

Key generation, encryption and decryption without a GPU:

```bash
python -m pytest -q test/test_cpu_client.py
```

With a GPU, the same file also compares CPU and GPU keys bit by bit.

Focused NVIDIA regression:

```bash
python -m pytest -q \
  test/test_nvidia_primitives.py test/test_nvidia_context.py \
  test/test_nvidia_tgsw.py test/test_nvidia_ntt.py test/test_nvidia_planner.py
```

For changes across the public API and transform layers, also run:

```bash
python -m pytest -q \
  test/test_nvidia_fft.py test/test_api_high_level.py \
  test/test_transform_batch.py test/test_transform_choice.py
```

`test_nvidia_context.py` includes large-ring cases. Select individual tests for
small changes. Use `test/test_nvidia_ntt_large_core.py` for deliberate large-ring
validation. Exclude tests marked `perf` from routine correctness checks.

For a wider gate regression, run the [NVIDIA context tests](../test/test_nvidia_context.py)
with the default settings and with `VEYL_NVIDIA_FUSED_GATE_PHASES=0`. Run GPU
jobs in sequence so they have access to the same memory budget.

## Plan before large-ring key generation

Call `ctx.plan_cuda_fullstack(batch_size=...)` to check the default profile
against the selected GPU. Inspect `can_build_keys` and `fits_requested_batch`
before starting key generation. The planner estimates memory without reserving
it. Pass the actual parameters for a custom workload, as in this degree-4096
example.

```python
import veyl_tfhe

with veyl_tfhe.Context() as ctx:
    params = veyl_tfhe.VeylParameters(security_profile=None, tlwe_polynomial_degree=4096)
    plan = ctx.plan_cuda_fullstack(
        parameters=params, batch_size=32, reserved_memory_mb=512)
    print(plan.can_build_keys, plan.fits_requested_batch,
          plan.recommended_max_batch_size)
```

Use `ctx.supported_cuda_fullstack_ring_degrees(candidate_degrees=(2048, 4096, 8192))`
to compare research parameter plans. Larger rings need their own noise and
security analysis. [Parameter evidence](security.md)

## Resource lifetime

Use `with Context(...) as ctx:` or call `ctx.close()`. Closing a context clears
its pool and releases its retained NVIDIA backends.
A shared backend stays alive until its last owner releases it.
A thread supplied by the caller stays open. Do not use a VM after its context closes.

Use `with ctx.make_integer_evaluator(cloud_key) as ev:` to release the
evaluator tables before the context closes. Calling `ev.close()` more than
once is safe. Results and the cloud key remain usable. Later operations on
the evaluator or its recorded batches raise `RuntimeError`.

```python
import veyl_tfhe

print(veyl_tfhe.nvidia_cache_diagnostics())
veyl_tfhe.clear_nvidia_caches()
```

Cache clearing closes unowned backends and destroys their graphs.
It clears shared NTT tables when no backend owners remain.
It also frees available CuPy pool blocks.
Owned backends and live key/ciphertext allocations remain.

`Context.memory_pool` and `get_memory_pool_statistics()` describe the optional
library buffer pool. They do not show all CuPy allocations or total device use.
CuPy has its own pool. Changing `enable_memory_pool` alone does not optimize
NVIDIA gate speed. On a memory allocation failure the library pool can release
idle storage whose stream events have completed, then retry once. Other CUDA
errors propagate with their original type.

Caller-captured CUDA graphs around gates are unsupported. Workspace eviction
can release their buffers, and replay bypasses the key layout check.

Host threads can submit independent gates and integer PBS waves to shared or
separate CUDA streams. Rotation holds its workspace through extraction submission. Each stream reuses
its own workspaces, graphs, and library-pool buffers, keyed by device and a
lifetime-scoped stream token (including borrowed `ExternalStream` wrappers and
per-thread default streams). Context, VM, pool, and explicit-device backend
calls scope allocations and launches to their owning device and restore the
caller's current device on exit. When passing keys or ciphertexts between
streams, order the producer and consumer with a CUDA event or stream
synchronization. veyl-tfhe tracks pooled operands through submission, including copies,
gathers and integer stacks. Integer evaluators retire their device LUTs and cached
index arrays behind consumer-stream completion events, including after partial
submission failures. Keep keys, unpooled inputs and owners of raw CuPy
arrays used outside veyl-tfhe alive until their last consumer finishes. Pooled operands retire behind completion events, and idle per-stream pool buckets and slabs are reclaimed
once their completion events finish under the pool's retained stream and byte
caps.

### Concurrency contract

- Finish host submissions and explicit context or backend closes before calling
  `GPUMemoryPool.clear()` or `clear_nvidia_caches()`, and start none until it
  returns. Garbage collection may continue; a contended buffer return can wait
  for the next pool operation, clear, or pool destruction. Clear synchronizes
  the affected device(s) outside the registry, workspace, and pool locks before
  freeing, keeps live pool allocations tracked so later foreign-stream uses stay
  fenced, and leaves storage owned if the barrier fails. External streams
  require a live owning CUDA context, and a device barrier can wait for
  unrelated work in that context.
- A `KeyboardInterrupt` or other asynchronous `BaseException` during GPU
  submission or teardown is not recoverable; exit the process instead of calling
  clear. Applications that need cancellation should check a stop flag between
  complete calls.
- An integer batch (`evaluator.batch()`) records without GPU work. `run()` submits
  everything to the current stream of the calling thread, so order it after the
  streams that produced the inputs, as for a direct call. Use a batch from one
  host thread at a time. Do not change its inputs, or arrays that share memory
  with them, from recording until the GPU finishes `run()`. After a `MemoryError`,
  the same recorded results can run again, also on another stream.
- Each `GPUMemoryPool` binds to one CUDA device at construction; all
  allocations, raw accesses, and external-stream uses on that pool belong to
  that device.
- `nvidia_cache_diagnostics()` returns a point-in-time snapshot of the active
  backend registry without draining deferred cleanup.

The workspace budget covers cached buffers across streams, including retired
workspaces waiting for their last use to finish. A single operation can require
more memory than the retention budget.

### Several customers and full GPU memory

To release one cloud key while keeping a context open for others, stop other
threads from using it and call `ctx.unload_cloud_key(cloud_key)`. The key must
be held only by `ctx`. The call synchronizes `ctx.thread`, drops its cached
graphs (closing the backend on the last key), and marks it unloaded so later
public uses raise `RuntimeError`. Independent ciphertexts remain usable; shallow
key copies and saved raw arrays retain storage until dropped. It does not trim
CuPy's pool or `ctx.memory_pool`; CuPy reuses freed blocks here, and
`cupy.get_default_memory_pool().free_all_blocks()` returns free blocks to the
device once no references remain.

Or use one context per customer:

1. Stop new submissions with this key and call `ctx.thread.synchronize()`.
2. Close the context.
3. Delete every reference to its keys, virtual machines, evaluators and ciphertexts.

An `integer-128` key takes about 272 MiB. Its memory stays in use while a
reference to its arrays exists, also after the context closes.

When an allocation finds no free GPU memory, the call raises `MemoryError`.
CuPy's `OutOfMemoryError` is a subclass. Keys that are already loaded stay
valid. Release memory, then repeat the whole call. If its `dest` was also an
input, use a new copy of that input, because the failed call can have changed
part of it. Do not repeat a call after another CUDA error. Start a new process.

### Long-running evaluators

An integer evaluator keeps exact totals since the last `reset_stats()`, and the
sizes of the last 1024 waves in `stats['waves']`. `stats['waves_dropped']` counts
the older waves. Use `stats['pbs_calls']` for the number of waves, and
`stats_snapshot()` when several threads use the evaluator. The evaluator also
caches up to 256 LUT index arrays, at most 4 MiB. Work beyond these limits uploads
its index array for each wave.

## CUDA controls

Set initialization controls before importing `veyl_tfhe` and creating backends.
Use the benchmark's `--ab-env` option only for controls read on each call.
When the NVIDIA backend loads, `veyl_tfhe/cuda_env.py` reads `CUDA_PATH`, then `CUDA_HOME`, and finally probes `/usr/local/cuda` and `/usr` to set `CUDA_PATH`.

| Variable | Default / effect | Read timing |
| --- | --- | --- |
| `VEYL_NVIDIA_LOG` | Unset: quiet; `info`/`debug`: diagnostics | Cached on first logging check |
| `VEYL_NVIDIA_PROFILE` | Off; `1`: CUDA-event stage profiling | Import; adjustable through `profiling.set_enabled()` |
| `VEYL_NVIDIA_FUSED_GATE_PHASES` | On. Set to `0` to separate gate expressions from phase generation and disable fused linear pairs in gate batches and integer expressions. | Per call |
| `VEYL_NVIDIA_DIRECT_ACCUMULATOR` | On; `0`: materialized accumulator path | Per call |
| `VEYL_NVIDIA_COOP_BLIND_ROTATE` | On when eligible; `0`: disable small-batch degree-1024 cooperative dispatch | Per call |
| `VEYL_NVIDIA_FUSED_1024` | On; `0`: classic degree-1024 NTT core in both kernels | Per call |
| `VEYL_NVIDIA_FUSED_COOP_1024`, `VEYL_NVIDIA_FUSED_CHUNK_1024` | Unset: follow `VEYL_NVIDIA_FUSED_1024`; `0`/`1` per kernel | Per call |
| `VEYL_NVIDIA_GROUPED_2048` | On when eligible; `0`: use the non-grouped degree-2048 64 KiB kernel (Goldilocks keys only) | Once per blind rotation |
| `VEYL_NVIDIA_NTT2048_FIELD` | Unset: two-prime `crt28` when the decomposition fits, else `goldilocks`; set `crt28` or `goldilocks` to force one | Key transform |
| `VEYL_NVIDIA_FUSED_2048` | On; `0`: classic degree-2048 NTT core in both kernels for Goldilocks keys, no two-block dispatch for CRT28 keys | Per call |
| `VEYL_NVIDIA_FUSED_COOP_2048`, `VEYL_NVIDIA_FUSED_GROUPED_2048` | Unset: follow `VEYL_NVIDIA_FUSED_2048`; `0`/`1` per kernel. For CRT28 keys only the first one matters: `0` disables two-block dispatch | Per call |
| `VEYL_NVIDIA_COOP_2048` | On when eligible; `0`: disable two-block degree-2048 dispatch; default batch cap is 8 | Once per blind rotation |
| `VEYL_NVIDIA_COOP_2048_MAX_BATCH` | Experimental. The default is 8 lanes. On GPUs with more than 16 SMs, `auto` permits up to half the SM count. A positive integer sets a cap within that limit. Kernel occupancy can lower it. [Measure on the target GPU](../benchmarks/README.md#measure-cooperative-batches-on-a-server) first. | Set before planning and backend creation |
| `VEYL_NVIDIA_FUSED_LARGE_NTT` | On; `0`: per-stage NTT kernels at degrees 4096 and 8192 | Per call |
| `VEYL_NVIDIA_COOP_LARGE` | On; `0`: two-kernel fused path at small batches for degrees 4096 and 8192 | Per call |
| `VEYL_SEEDED_KEYSWITCH` | `1` creates an experimental ChaCha20-seeded key-switch key on an NVIDIA GPU. The default creates the expanded key. The loader selects the representation stored in the file. No effect on files made with `compact=True`. | Key generation and memory planning |
| `VEYL_NVIDIA_KEYSWITCH_BATCH_TILED` | On; `0`: flat key switch instead of the batch-tiled kernels | Per call |
| `VEYL_MONOLITHIC_CHUNK_SIZE` | `4` at degree 1024, `16` at 2048, else `1`; positive integer override | Import |
| `VEYL_WORKSPACE_CACHE_MB` | Retention budget defaults to total VRAM / 64, clamped to 64-512 MiB. A nonnegative integer sets the budget in MiB | Backend creation and lane planning |
| `VEYL_MAX_GATE_LANES` | A positive integer replaces [automatic lane sizing](architecture.md#batch-chunking) for rotation, key switching, and linear LWE within signed 32-bit kernel and grid bounds | Per call |
| `VEYL_WORKSPACE_CACHE_GROUPS` | `64` workspace groups; secondary cap | Backend creation |
| `VEYL_POOL_MAX_STREAMS` | `8` idle streams retained by `GPUMemoryPool` before LRU reclamation | Pool creation |
| `VEYL_BATCH_SIZE` | `32` for transform batch helpers | Helper call |

Large-ring defaults use three bootstrap decomposition levels.
Do not select two levels only to activate a specialized kernel.
First establish correctness and suitable noise bounds.

## Documentation and package checks

Install the checkout with the `dev` extra before building the API and mathematics
reference. Run the same strict build as CI after documentation changes.

```bash
python -m sphinx -b html -n -W --keep-going docs/source /tmp/veyl-tfhe-docs
```

The programs in the README and the [recipes](recipes.md) are tests. Run them after
you change one, or the API that they use. Without a GPU, only the integer programs
run, on exact phases:

```bash
python -m pytest -q test/test_documentation.py
```

CI also checks [a correct and a wrong user program](../test/typing/) with mypy
against the built wheel. In the wrong program, each line with `# type: ignore` must
have an error. Add a line to both when you add a public function. The shared types
are in [`_typing.py`](../veyl_tfhe/_typing.py).

For packaging changes, build the wheel and source distribution. Check that the
source distribution includes the guides, tests, examples, and benchmark tools.

```bash
python -m pip install build
python -m build --outdir /tmp/veyl-tfhe-dist
```

## Release validation

The [CPU workflow](../.github/workflows/ci.yml) runs CPU reference and API
tests on Python 3.10 and 3.12, builds the documentation, and checks the
distributions:

- [`check_distributions.py`](../test/distribution/check_distributions.py) compares
  the wheel and the source distribution with the files that Git tracks. It also
  compares the version in `pyproject.toml`, `.bumpversion.cfg` and the package
  metadata. A new type of file needs a line in `MANIFEST.in`.
- [`check_installed_wheel.py`](../test/distribution/check_installed_wheel.py) uses
  the wheel as a client without a GPU, in a new environment outside the checkout.

To run the first check locally, stage new files, build into an empty directory and
pass that directory to the script.

The CI requirements in `constraints/ci-py3.10.txt` and `constraints/ci-py3.12.txt`
pin Linux x86-64 wheels for each Python version. To update them, run the following
on each interpreter in a clean environment. Review the resolved versions and
wheel sources. For each entry in the report, record the name, version and
`download_info.archive_info.hashes.sha256` in the matching file. Test with
`pip install --require-hashes --only-binary=:all: -r` and the file path.

```bash
python -m pip install --dry-run --ignore-installed --only-binary=:all: --report wheels.json \
    '.[dev]' 'setuptools>=77.0.3' build twine mypy==2.5.0
```

Exclude the local project from the list. CI builds it with the pinned tools.

Before a release, also run the focused NVIDIA suite at 1024 and 2048,
the noise checks, the eligibility example at both research degrees, and the
[gate benchmarks](../benchmarks/README.md). Record the GPU, driver, parameters,
and batch size with each result. Keep local reports under `artifacts/`.

## Publish a release

The [publish workflow](../.github/workflows/publish.yml) starts only by hand, on a
release tag. It runs the CPU workflow, builds the distributions once, and checks
them and the tag. After approval, a separate job uploads the same files to PyPI
with a short-lived identity token. No PyPI token is stored.

Set it up once, in this order:

1. Verify the pinned action commits and the hashes in the CI requirements.
2. In the GitHub repository settings, create the environment `pypi`. Add a required
   reviewer. Turn off the option that lets administrators bypass the rules. Allow
   deployments only from tags that match `v*`. If you are the only maintainer, do
   not turn on the option that prevents self-review.
3. Add a tag ruleset for `v*` that blocks updates and deletions.
4. In the PyPI project settings, add a GitHub trusted publisher with owner
   `Vladymyr`, repository `veyl-tfhe`, workflow `publish.yml` and environment `pypi`.
   Do this after step 2, because GitHub creates a missing environment without any
   protection.
5. After the first successful release, revoke old PyPI API tokens.

For each release:

1. Finish the [release validation](#release-validation), set the version in
   `pyproject.toml` and `.bumpversion.cfg`, and add its section to `CHANGELOG.md`.
2. Push the tag `vX.Y.Z`. It must match the version.
3. Start the workflow on the tag, in the Actions tab or with
   `gh workflow run publish.yml --ref vX.Y.Z`.
4. Read the check results and the file hashes in the run summary. Then approve the
   `pypi` deployment.

PyPI does not accept a changed file under a version that it already has. If a
published release is wrong, publish a new version.
