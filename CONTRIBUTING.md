# Contributing

## Start here

Work from the repository root. Import the package as `veyl_tfhe`.

- [README.md](README.md): setup and scope.
- [docs/architecture.md](docs/architecture.md): source map by task.
- [docs/development.md](docs/development.md): tests and CUDA controls.
- [docs/performance.md](docs/performance.md): performance measurements and method.
- [docs/security.md](docs/security.md): security claims and parameter changes.

## Constraints

- Target CUDA-capable NVIDIA GPUs, including devices with more memory and SMs
  than the GTX 1650 Ti used for local validation. Keep single-GPU use supported.
- Keep key generation, encryption and decryption working with NumPy only.
- Degrees `1024` and `2048` have specialized kernels. Plan larger workloads
  against the available device memory before generating keys.
- Use `veyl_tfhe/nvidia/` for GPU execution. Keep CPU reference implementations
  and their NVIDIA comparisons.
- Preserve gate semantics, broadcasting, and key/ciphertext serialization.
  Parameter changes require noise/security reasoning.
- Verify correctness before timing. Compare variants with interleaved,
  in-process A/B measurements. Do not run the heavy benchmark suite by default.
- Blind rotation is the main gate bottleneck. Read the
  [measured dead ends](docs/performance-history.md#measured-dead-ends) before
  changing occupancy, bootstrap-key streaming, or dispatch.
- The backend cache is keyed by `(params, device_id)`. Gate flow normally uses
  device `0`. Modify the instance used by the real gate flow.

## Editing and validation

Use short sentences, simple words, and explicit technical wording.
Follow YAGNI. Reuse existing code and dependencies.
Add comments only when the code cannot say it.

Select tests for the changed layer from the [development guide](docs/development.md#tests).

For documentation changes, check local links and run the strict Sphinx build in
[docs/development.md](docs/development.md#documentation-and-package-checks).

Use Conventional Commits with specific descriptions.

## Information ownership

- `pyproject.toml` owns metadata, dependencies, and version.
  `veyl_tfhe.__version__` reads the metadata of the installed package. In a
  source tree it can be `unknown` or the version of another installed copy.
  `setup.py` is a compatibility shim.
- README owns entry-point instructions. The Markdown guides own
  architecture, workflow, and performance evidence.
  The generated reference covers API signatures and transform mathematics.
  The security guide owns parameter evidence and cryptographic limitations.
  Link to explanations instead of duplicating them.
- Record measurements with hardware, conditions, method, and source commit.
- Keep tests in `test/`, timing tools in `benchmarks/`, and examples in `examples/`.
  Write generated reports under ignored `artifacts/`.
- Preserve useful CPU reference code and recorded measurement evidence.
  Remove generated artifacts and redundant one-off scripts.
