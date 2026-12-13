# Release notes

## Unreleased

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
