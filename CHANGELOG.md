# Release notes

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
