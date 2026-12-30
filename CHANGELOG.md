# Release notes

## 0.10.0

### File handling and keys

- Set `max_bytes` to limit reads of full keys, ciphertexts and integers. Full
  files keep their unlimited default. Compact and decrypt-only files keep
  their 2 GiB default. Loaders can also check the expected shape, bit width
  and signedness. See [file handling](docs/security.md#serialized-data).
- `VeylSecretKey.save_private` creates a new file with mode `0600` on POSIX.
  The file contains the plaintext key. Loading rejects nonbinary key values.
- `DeterministicRNG` emits `InsecureRNGWarning` for key generation and
  encryption with parameters matching a named profile.
- A [CPU example](examples/authenticated_results.py) authenticates results
  and matches them to a client, key version and pending request.

### Evaluation and performance

- `vm.gate_many` batches independent two-input gates with different result
  shapes. CUDA kernels combine pairs of terms for gates and integer operations.
  Broadcast MUX can reuse each branch across output tiles.
- `integer.min_with_index` and `integer.max_with_index` return the value
  and the first matching index from one reduction.
- Integer circuits use GPU batch widths to schedule comparisons, encrypted
  shifts, multiplication and sums. Division reuses the subtraction carry.
  Simple public lookup columns use direct bit operations.
- Recorded batches track dependencies by input wire. CPU clients tile large
  encryptions and reduce copying when packing and loading finished results.
- Integer evaluators support `close()` and `with`. The GPU pool retries an
  allocation once if it can release completed idle storage. Other allocator
  errors keep their original types.
- CUDA backends defer unused transform tables and workspace buffers. GPUs with
  more than 64 SMs can process larger batches within the same workspace budget.
  Use the [server benchmark](benchmarks/README.md#measure-cooperative-batches-on-a-server)
  before you raise the cooperative batch limit at degree 2048.

### Release checks

- The CPU workflow uses hash-pinned tools, checks both distributions against
  the checkout and runs a NumPy-only client from the installed wheel.
  The manual [publishing workflow](docs/development.md#publish-a-release)
  requires PyPI Trusted Publishing and a protected GitHub environment.

## 0.9.0

### Integers

- `shift_left`, `shift_right`, `rotate_left` and `rotate_right` accept an encrypted
  unsigned amount. Shifting an 8-bit integer by a 3-bit amount took 83 to 93 ms on a
  GTX 1650 Ti.
- `divide` and `floor_divide` accept an encrypted divisor and round as Python does.
  They are slow: 0.6 seconds for unsigned 8-bit integers, 0.9 seconds for signed ones
  and 1.6 seconds for unsigned 16-bit integers. An encrypted zero cannot raise an
  error. The quotient then has all bits set and the remainder is the dividend.
- `lookup` also reads a table of encrypted integers, at a public or an encrypted
  index. An index beyond the table gives 0.
- `gt`, `ge` and `ne` complete the comparisons. `constant_bit` wraps public booleans.
- `min_of`, `max_of`, `argmin` and `argmax` reduce a batch axis or a list. Equal
  values give the first index. Eight 8-bit integers took 0.32 seconds.

### Download and GPU memory

- `to_decrypt_only()` makes files of finished results about 2.5 times smaller. The
  client loads them with `load_decrypt_only_integer` or `load_decrypt_only_ciphertext`,
  also without a GPU, and can only save or decrypt them. Both sides need 0.9.0. Read
  [Decrypt-only results](docs/security.md#decrypt-only-results) first.
- `Context.unload_cloud_key` frees the GPU memory of one key while the context and its
  other keys stay in use. Stop other uses of the key first.
- An integer evaluator can be deleted while another CUDA stream still uses it. Its
  tables stay allocated until that stream has finished.

### Speed

- Small batches of `add`, `sub`, `negative` and `absolute` use parallel carries. Times
  for one integer in continuous work on a GTX 1650 Ti:

  | Operation | 8-bit | 16-bit |
  | --- | ---: | ---: |
  | `add` | 49 ms, was 79 | 89 ms, was 156 |
  | `add` of a public number | 41 ms, was 79 | 73 ms, was 157 |
  | `absolute` | 45 ms, was 106 | 79 ms, was 195 |

  After a pause the GPU clock is lower, and one 8-bit `add` takes 63 ms, was 83. The
  gain shrinks with the batch. From four integers on, `add` and `sub` of encrypted
  integers take the same time as before. Recorded batches keep the earlier circuits.
- `count_ones` of 32 bits is 8 to 11 percent faster and `sum_of` 1 to 5 percent.

### Changed behavior

- The number of bootstraps of an operation can depend on the GPU and the batch shape. A
  direct and a recorded call can give different ciphertexts of the same value.
- `==` on two `BitArray` objects of the CPU simulation compares the stored data and
  returns one Python boolean, as for real ciphertexts. Before, it could raise an error.
  Use `integer.eq` or `integer.ne` to compare encrypted values.
- Integer functions check all operands before any GPU work. The errors for compact files,
  recorded values, different widths and negative numbers say what to do.
- `to_lwe(require_boolean=True)` checks that a flag fits Boolean gates.
- The example for two GPUs no longer waits forever if one worker fails, and the feature
  demo ends with an error if a result is wrong.

### Compatibility

- Files of all earlier versions load. Keys and full ciphertext files did not change.

## 0.8.0

### Integers

- Signed integers: `encrypt_integer(..., signed=True)` accepts negative numbers.
  The ciphertext and its file keep the type, and `decrypt_integer` returns `int64`.
- `integer.add`, `sub`, `mul`, `lt`, `le`, `eq`, `minimum`, `maximum`, `negative`
  and `absolute` read the type of the operands. The `*_uint` functions stay and
  accept unsigned integers only.
- `integer.sum_of` and `weighted_sum` add encrypted integers along a batch axis or
  from a list, with public integer weights and an offset. The default result width
  holds every possible sum, up to 64 bits. On a GTX 1650 Ti, eight 8-bit integers
  modulo 256 took 168 ms, down from 542 ms with separate additions.
- `integer.count_ones`, `any_of` and `all_of` reduce encrypted bits.
- `integer.divide` and `floor_divide` divide by a public positive integer and round
  as Python does. `integer.lookup` reads a public table at an encrypted index.
- `integer.cast` changes the width or the type. `shift_left`, `shift_right`,
  `rotate_left` and `rotate_right` move bits by a public amount. They need no
  bootstrap.
- `concatenate` also joins encrypted integers.
- `evaluator.batch()` records operations and runs them in shared steps. Eight
  different 8-bit operations took 193 ms instead of 480 ms, and `a + b + c + d`
  took 110 ms instead of 233 ms. It does not help one operation or large arrays.
  [When a batch helps](docs/performance.md#different-integer-operations-in-one-batch)

### Compact files

- `compact=True` for `make_key_pair`, `make_cloud_key`, `encrypt` and
  `encrypt_integer` creates much smaller files. A `balanced-128` cloud key takes
  33 MB instead of 179 MB, and 256 encrypted bits take 1.2 kB instead of 1 MB. The
  usual load methods read them. They depend on an additional assumption about
  public seeds, so read [Compact files and public masks](docs/security.md#compact-files-and-public-masks)
  first. Both sides need 0.8.0.

### Changed behavior

- `if`, `not`, `and` and `or` on a ciphertext raise `TypeError`. Before, a
  ciphertext was always true, so `if integer.lt_uint(...)` always took the branch.
  Use `integer.select` for conditions and `is not None` for `None` checks.
- NumPy functions such as `numpy.sum` raise `TypeError` for ciphertexts. Before,
  many returned their input or a wrong value.
- `RingConfig`, `NegacyclicNTT`, `NegacyclicCuFFTMultiplier` and
  `negacyclic_convolution_reference` reject coefficients that are not integers or do
  not fit `int64`. Before, they silently returned wrong products.
- `from veyl_tfhe import *` imports only the documented names, no longer
  submodules such as `lwe`.
- Integer evaluators keep exact totals and the sizes of the last 1024 waves.
  `stats['waves_dropped']` counts the older ones.
- Unused internal functions, kernels and the `VEYL_BENCH_WARMUP` setting are gone.
  Two undocumented methods of `NvidiaTGswNTT` went with them:
  `blind_rotate_from_mu` and `blind_rotate_from_test_vector`. The modules
  `polynomial_transform`, `polynomial_transform_fft` and `polynomial_transform_ntt`
  are gone too. The reference transforms are in `veyl_tfhe.transform.fft` and
  `veyl_tfhe.transform.ntt`.
- `dump` writes everything to raw files and pipes that accept only a part of the
  data in one call. Before, the file could be incomplete without an error.

### Speed and memory

- The first NAND with a saved key and empty kernel caches took 4.6 seconds on a GTX
  1650 Ti, down from 6.8. Keys in the older `goldilocks` field compile their kernels
  at the first gate.
- Key creation with `api='CPU'` takes about half the time and memory. A
  `balanced-128` key pair took 0.5 seconds and 187 MiB, down from 1.2 seconds and
  403 MiB.
- Saving and loading large keys in memory is about 1.7 times faster, with less
  memory. A false array size in a file no longer reserves memory.
- Loading a full key made with `api='CPU'` keeps 234 MiB of GPU memory for
  `balanced-128`, down from 296 MiB.
- `Context.wait_current_stream()` waits for the GPU without keeping a CPU core busy.

### Compatibility

- Files of all earlier versions load. Files with signed integers and compact files
  need 0.8.0; older versions reject them. 0.7.0 reads all other new files. Versions
  0.5.0 and 0.6.0 with `api='CPU'` load new ciphertexts as read-only.

### Documentation and tools

- Type annotations for editors and type checkers (`py.typed`), and
  `veyl_tfhe.__version__`.
- [Recipes](docs/recipes.md): tested short programs for totals, decisions, batches,
  tables, signed numbers, and a client and server.
- The noise calculator counts bootstraps from the circuits. `check_noise.py` covers
  the new integer operations and can run in short parts.

## 0.7.0

### Security

- The key, ciphertext and integer loaders now validate records before building
  arrays and parameters. Crafted files could crash the process or disrupt
  later loads in versions 0.4.0 through 0.6.0. The file format is unchanged.
  [Handling files from other parties](docs/security.md#serialized-data)
- The low-level examples use the default profile and secure random numbers.
  The serialization example keeps the secret key in a private temporary file.
- Tests check for missing randomness in keys, masks and noise, and for errors
  from the operating system's random number generator.

### Performance and correctness

- The first run compiles GPU kernels for the key's ring degree and compiles
  gate primitives in parallel. On a GTX 1650 Ti, the first NAND with a saved
  key and empty caches took about 6 seconds, down from 15.
- The default workspace cache holds up to 64 groups under the same byte
  budget. This speeds up many small jobs on separate streams. One mixed
  integer workload took 6% longer. Set `VEYL_WORKSPACE_CACHE_GROUPS=8` to
  restore the old limit. [Timings and memory use](docs/performance.md#independent-small-jobs)
- For small batches, `mul_uint` can move independent work to later GPU
  launches to use more of the device in each launch.
- The GPU memory pool rounds allocations above 1 MiB in smaller steps and
  can reuse larger free buffers within the same power-of-two range.
- `batch_poly_mul` rejects unsigned coefficients of `2**63` or more. Its CPU
  fallback raises `ValueError` when it cannot guarantee an exact int64
  product. Int32 results still wrap modulo `2**32`.
- Experimental multibit memory estimates no longer count the bootstrap key
  twice. `expected_kernel_dispatch` no longer returns `prepared_bsk_mib`.
- Updated the cooperative, transform and gate profiling tools and expanded
  the CPU checks on GitHub.

## 0.6.0

Corrections:

- Encrypting text, bytes, `None`, a dictionary, a time difference or an
  encrypted integer raises `TypeError`, also in `gate_constant`. Before, it
  silently encrypted a wrong bit. Numbers are still converted to booleans.
- `concatenate` with an `out` that overlaps an input, and assignments such as
  `x[:-1] = x[1:]` on a GPU, no longer return wrong ciphertexts.
- Two threads that use the same new key in one context no longer keep its GPU
  memory after the context closes.
- Experimental multibit integers: 64-bit values from `2**63` decode correctly
  (as `uint64`) and the full product of one-block integers no longer fails.
  Copies, joined arrays and assignments keep the highest noise count. Integers
  outside the bit width raise `ValueError` instead of wrapping, and so do
  nonempty floating-point and boolean arrays. Splitting and decoding support at
  most 64 bits.

Faster integers:

These changes apply to integers from `encrypt_integer` and to results of integer
operations. Other encodings and noise counts can use the previous circuits.

- Operations with a public scalar such as `100` use smaller circuits. This
  applies to comparisons, `select`, `min_uint`, `max_uint`, `mul_uint` and the
  bitwise functions. Bitwise functions with a public scalar need no bootstrap
  unless they change the encoding. Arrays of several public values do not use
  these smaller circuits.
- `mul_uint(evaluator, x, x)` uses a smaller circuit for squares.
- The tree mode of `lt_uint` and `le_uint` needs about half the bootstraps. The
  automatic mode now selects it for up to four integers of at least four bits
  instead of one. `min_uint` and `max_uint` use the same comparison.
- For public scalars and squares, `mode` no longer selects the circuit.
- [Timings](docs/performance-history.md#integer-128-operations)

Easier to use:

- `Context.encrypt_integer` and `Context.decrypt_integer`. `Context.decrypt`
  accepts comparison results.
- `select` accepts a ciphertext from `Context.encrypt` or a gate as condition.
- `BitArray` supports indexing over its batch axes. Keys, ciphertexts and
  `BitArray` have readable reprs without key data.
- The `load_*` methods also accept `bytearray` and `memoryview`.
- The `gate_*` methods of `VirtualMachine` have signatures and documentation, so
  editors can complete them.
- Swapped keys, wrong files, file paths instead of open files, ciphertexts from
  other profiles and plain values in gates raise errors that name the mistake.
  Some of them were `AttributeError` or `ValueError` and are now `TypeError`.
- `Context(api=...)` ignores letter case.
- [Example with encrypted integers](examples/encrypted_integers.py) and new
  operations in `benchmarks/benchmark_integer.py`

## 0.5.0

- `Context(api='CPU')` creates keys, encrypts and decrypts without a GPU. It
  needs only NumPy. Evaluating gates and integer operations still needs an
  NVIDIA GPU.
- Cloud keys made on the CPU have a new file form that stores untransformed
  coefficients. The evaluator needs this version or later to load them. Files
  from earlier versions still load on a GPU. `Context(api='CPU')` loads their
  secret keys and ciphertexts, but not cloud keys made on a GPU.
- Loading rejects cloud keys whose parts have inconsistent parameters.
- The error for a missing GPU or missing CUDA packages names `api='CPU'`.

## 0.4.0

Security:

- Loading a key or ciphertext file no longer runs code from the file. The `load`
  and `loads` methods accept only parameters, arrays and plain values. They also
  check parameters, array types and cloud key dimensions. The file format did
  not change.

Integers:

- `select`, `min_uint` and `max_uint`.
- Integer operations accept public integers and arrays as operands and broadcast
  batch shapes. `constant_uint` wraps public values explicitly.
- `BitArray.dump`, `dumps`, `load` and `loads`, and `Context.load_integer`, keep
  the encoding, bit width and noise count with the ciphertext.
- An integer evaluator raises `RuntimeError` after its `Context` closes.

Other changes:

- Encryption and decryption work in chunks. Encrypting 40,000 bits on a GTX
  1650 Ti went from 468 to 146 ms, and the device memory peak from 910 to
  216 MiB.
- Large reads of operating system randomness use up to four threads. This also
  shortens key generation.
- Missing CUDA packages and driver errors have their own messages instead of
  `No NVIDIA CUDA devices found`. The exception is still a `ValueError`.
- Gates accept operands with axes of size 1 for a larger `dest`, as documented.
- The attack-cost estimates and GPU noise measurements were run again. The
  attack costs did not change.

## 0.3.0

Correctness:

- The degree-4096 blind rotation with two decomposition levels returns correct
  results. Before, gates on that path decrypted to wrong bits.
- An empty batch no longer turns off the CRT28 kernels for later gates on the
  same backend.
- `ct[..., i]` and other indexes that use `...` select ciphertext axes only.
  Before, they could return a corrupted ciphertext.
- Integer `add_uint`, `sub_uint`, `lt_uint` and `le_uint` accept `gate_mux`
  outputs passed with `l1_norm=2`.
- `bitarray_to_uintarray` decodes bit arrays of narrow integer types correctly.
- cuFFT multiplication wraps results modulo 2**32 like the NTT. Its precision
  limit now leaves room for rounding error, so `max_exact_coefficient` is
  lower.
- `batch_poly_mul` raises `ValueError` when inputs exceed the transform bounds,
  instead of returning overflowed CPU results. `uint32` inputs keep their high
  bit.

Input checks. These calls now raise instead of returning wrong results:

- Gates, `decrypt`, item assignment, `concatenate` and `stack` raise
  `ValueError` when ciphertext or key parameters differ.
- `VeylParameters` raises `ValueError` for invalid custom parameters, including
  decompositions that overflow the NTT arithmetic. It no longer uses `assert`.
- `Context` methods and its virtual machines raise `RuntimeError` after
  `close()`.
- `encrypt` rejects ciphertexts and device arrays. `concatenate` rejects
  `axis=None`. `roll` rejects invalid axes. `find_devices` rejects a single
  string as a filter. `BitArray` rejects a non-integer `l1_norm`.
- `NegacyclicNTT.forward` and `inverse` write into `out=` or reject it. Before,
  they could ignore it.

Other fixes:

- `concatenate` supports negative axes.
- Ciphertexts from a memory pool can be pickled.
- `VirtualMachine.load_ciphertext` accepts bytes.
- The memory pool releases completed buffers to stay within `pool_size_mb`.
- `estimate_cuda_fullstack_memory` counts the cooperative kernel workspace for
  degrees 1024 and 2048.
- Empty `CUDA_PATH`, `VEYL_MAX_GATE_LANES` and kernel mode variables count as
  unset.
- NTT calls split batches that exceed 32-bit indexing.
- Kernel helpers, runtime synchronization and bootstrap key loading run on the
  requested device when more than one GPU is present.
- A directly created `NvidiaTGswNTT` releases its CUDA graphs when it is
  garbage-collected.

## 0.2.1

- `vm.gate_constant` rejects invalid inputs before it allocates a ciphertext.

## 0.2.0

- Breaking change. `encrypt_signed_uint`, `PlaintextSignedEvaluator.encrypt_uint`
  and `split_uint_to_bits` raise `ValueError` for integers outside
  `[0, 2**bit_width)`. To keep wrapping, apply `value & ((1 << bit_width) - 1)`
  before encryption. Ciphertext arithmetic stays modular.
- Import `veyl_tfhe` on systems without a CUDA installation, such as Windows and
  macOS. The import no longer sets `CUDA_PATH`; the NVIDIA backend sets it on
  first use.
- `estimate_cuda_fullstack_memory` works without `cuda-python`.
  `plan_cuda_fullstack` raises `ModuleNotFoundError` when the bindings are
  missing.
- `plan_cuda_fullstack` reports a maximum batch size of 0 when one lane does
  not fit.
- Preserve empty Boolean array shapes during phase conversion.
- Infer the shape of scalar and tuple constants in `vm.gate_constant`.

## 0.1.1

- Import `veyl_tfhe` without the CUDA extras. The NVIDIA backend loads on first
  use, so the CPU reference code works with NumPy alone.
- Document installing from PyPI with `pip install 'veyl-tfhe[nvidia]'`.

## 0.1.0

- Evaluate Boolean gates on encrypted arrays with NumPy-style broadcasting.
- Add, subtract, multiply, compare, and apply bitwise operations to encrypted
  unsigned integers with the `integer-128` profile.
- Generate keys and evaluate circuits on NVIDIA GPUs. Estimate the memory needed
  by the key set and batch with `Context.plan_cuda_fullstack()`.
- Save keys and ciphertexts for use across trusted processes.
  [Serialization and trust requirements](docs/security.md#serialized-data)

See the [examples](examples/README.md) for usage and the
[performance record](docs/performance-history.md) for current GPU measurements.
