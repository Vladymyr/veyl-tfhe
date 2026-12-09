# Release notes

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
