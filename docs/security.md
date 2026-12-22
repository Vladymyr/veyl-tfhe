# Parameters and security evidence

## Named profiles

Named profiles use exact NTT at ring degree 2048. `Context()` defaults to
`SecureRNG`; use `DeterministicRNG(seed)` only for reproducible tests and
benchmarks.

| `security_profile` | Use | LWE dim | LWE stddev (torus) | KS levels |
| --- | --- | ---: | ---: | ---: |
| `balanced-128` (default) | Boolean circuits | 992 | `1.0124143130077958e-5` | 14 |
| `conservative-128` | Higher modeled LWE cost | 1152 | `3.374714376692653e-6` | 14 |
| `integer-128` | Unsigned integers and Boolean gates | 1088 | `2**-18.5` | 16 |

The named profiles use uniform binary secrets, modulus `2**32`, one TLWE mask,
TLWE stddev `2**-30`, and two 10-bit bootstrap decomposition levels (base `2**10`).
Use matching keys and parameters throughout a circuit. Conflicting overrides
raise `ValueError`. The `128` in each name refers to the modeled 128-bit target.
The construction, implementation, and parameters still need independent security
review.

## Attack-cost estimates

Estimates use SageMath 10.7 and the
[pinned Lattice Estimator](https://github.com/malb/lattice-estimator/tree/53da5982597709ba0fdf94ea37a84d822310fd84)
(`53da5982597709ba0fdf94ea37a84d822310fd84`, Python tree SHA-256
`11fc323e05f163626ee738fe1ae2d81a1b4619e306291a54c246a4e1adcc2bb0`).
The model uses uniform binary secrets, discrete Gaussian error scaled by
`2**32`, and unbounded samples. Estimates use the ADPS16 classical/quantum
models and require finite costs from `LWE.estimate` for every default attack
(`bkw`, `usvp`, `bdd`, `bdd_hybrid`, `bdd_mitm_hybrid`, `dual`, `dual_hybrid`).

The table gives the lowest modeled log2 operation counts across all seven
attacks, rounded to the nearest hundredth. The reports give full precision and
per-attack costs. The three profiles have the same flattened TLWE instance.

| Profile and report | LWE classical | LWE quantum | Flattened TLWE classical | Flattened TLWE quantum |
| --- | ---: | ---: | ---: | ---: |
| [balanced-128](evidence/balanced-128-security.json) | 145.52 | 133.33 | 187.32 | 170.94 |
| [conservative-128](evidence/conservative-security.json) | 158.60 | 145.22 | 187.32 | 170.94 |
| [integer-128](evidence/integer-128-security.json) | 145.31 | 132.82 | 187.32 | 170.94 |

All observed minima exceed 132 log2 operations. Regression thresholds are
132 bits for `balanced-128`/`integer-128` and 128 bits for `conservative-128`.
Flattened TLWE omits ring-structure attacks. The estimates also exclude
evaluation-key assumptions, sampler fidelity, side channels, and
full-construction security.

## Noise and decryption failure

The [noise calculator](../benchmarks/estimate_noise.py)
([bootstrap model](https://eprint.iacr.org/2018/421.pdf)) models decryption
failure assuming correct prior outputs, ideal Gaussian sampling, exact NTT, and
centered independent subgaussian decomposition/key-noise terms across
bootstrapping, key switching, and modulus switching. It bounds input correlation
with squared L1 norms. Reusing an evaluation key can introduce dependencies, and
these assumptions remain unproved for this implementation. For `G` gate events
each with conditional failure bound at most `p`, the union bound gives total
failure probability at most `G * p`, even when failures are dependent.

### Boolean gates

The table gives key-averaged conditional log2 failure upper bounds. Fixed
deployed keys need separate analysis. Empirical per-key checks do not establish
a per-key tail bound. Exponents round up toward zero to two decimal places so
each entry remains an upper bound. The reports give unrounded values. For
`balanced-128`, the MUX bound covers two branch decisions and one final decode.
The exponent is `-194.8149...`, so the bound is about `2.26e-59` and at most
`2**-194.81`.

| Profile and noise budget | MUX | NAND / AND / OR / NOR | XOR / XNOR |
| --- | ---: | ---: | ---: |
| [balanced-128](evidence/balanced-128-noise-budget.json) | -194.81 | -195.81 | -206.21 |
| [conservative-128](evidence/conservative-noise-budget.json) | -185.66 | -186.66 | -197.71 |
| [integer-128](evidence/integer-128-noise-budget.json) | -203.63 | -204.63 | -217.16 |

Key switching uses signed base-2 centered NAF (at most `ceil(l / 2)` nonzero
unit digits per input coefficient). Modulus and key switching apply
[mean compensation](https://eprint.iacr.org/2025/809) (subtracting the public
half-sum of rounding residuals). Before Hoeffding's bound, the calculator
deducts body rounding (`1 / (4N)`) and half-unit decomposition/rounding biases
with alias-dependent L1 scaling.

Fresh GPU checks (`SecureRNG` keys) decrypted 9,216 lane outputs per profile (3
keys x 3 chains x 32 depths x 32 lanes across NAND, XOR, MUX) with zero
failures. Chains reuse keys and overlapping inputs. These bounded observations
cannot establish a rare-failure rate.
[Balanced](evidence/balanced-128-noise.json),
[Conservative](evidence/conservative-noise.json),
[Integer Boolean](evidence/integer-128-boolean-noise.json)

### Integer circuits

Use `ctx.make_key_pair(security_profile="integer-128")` with
`ctx.make_integer_evaluator()`, which checks cloud parameters because PBS noise
depends on encoding and linear-combination gain (`allow_unaudited_params=True`
bypasses this for research). Signed bits encode 0 and 1 at `+/-round(2**32 / 12)`
(`+/-357913941` in `Torus32`). In `BitArray.from_boolean_ciphertext(ct, l1_norm=...)`,
pass `1` for fresh or single-bootstrap ciphertexts and `2` for MUX outputs so
the evaluator converts inputs before carry chains when needed.

For signed inputs on `integer-128`, key-averaged conditional log2 failure upper
bounds (rounded up toward zero) are `-147.06` per three-input signed PBS,
`-143.15` for 8-bit ripple addition (15 PBS), `-144.06` for an 8-bit `select`
(16 PBS), `-142.81` for 8-bit `min_uint` and `max_uint` with either comparison
circuit, and `-139.60` for a full 8x8 to 16-bit Dadda product (176 PBS). Fresh GPU checks across 16 `SecureRNG` keys x
256 samples/key recorded zero bit and integer failures across all tested
patterns, including 8-bit addition and full 8x8 Dadda multiplication. Samples
within a key share keys and evaluation keys. The report does not derive a
failure-probability bound from these observations.
[Integer noise budget](evidence/integer-128-noise-budget.json),
[Integer measurements](evidence/integer-128-noise.json)

`BitArray.to_lwe()` preserves the input encoding. A signed bit has a smaller
amplitude than a Boolean bit. Request `output_encoding='boolean'` on the
integer operation before passing its result to Boolean gates.

## Research parameters

`security_profile=None` allows custom parameters. Raising ring degree alone does
not harden the small LWE key: dimension-500 research defaults score 68.18
classical / 62.13 quantum bits at both degrees 1024 and 2048, while flattened
TLWE rises from 86.73 classical / 79.12 quantum (1024) to 209.69 classical /
191.77 quantum (2048). Research defaults have no verified circuit failure bound.
Full FHE keygen requires `transform_type="NTT"`; FFT remains for polynomial
primitives and CPU references. [Research estimates](evidence/security-estimates.json)

## Reproduce the estimates

Exports and noise budgets use standard Python; attack estimation also requires
SageMath 10.7 and the pinned Lattice Estimator. Reports embed commit, profile,
parameters, and timestamps; record exact commands and model assumptions with new
runs. Pass `--reuse-estimates artifacts/balanced-128-security.json` for
`conservative-128` or `integer-128` to reuse matching flattened TLWE records.

```bash
python benchmarks/estimate_security.py --export --security-profile balanced-128 --output artifacts/balanced-128-parameters.json
sage -python benchmarks/estimate_security.py --input artifacts/balanced-128-parameters.json --estimator-path /path/to/lattice-estimator --output artifacts/balanced-128-security.json
python benchmarks/estimate_noise.py --security-profile balanced-128 --output artifacts/balanced-128-noise-budget.json
python benchmarks/check_noise.py --security-profile balanced-128 --keys 3 --depth 32 --batch-size 32 --gates nand xor mux --output artifacts/balanced-128-noise.json
python benchmarks/check_noise.py --integer --security-profile integer-128 --keys 16 --samples 256 --seed 2026 --output artifacts/integer-128-noise.json
```

[estimate_security.py](../benchmarks/estimate_security.py),
[estimate_noise.py](../benchmarks/estimate_noise.py),
[check_noise.py](../benchmarks/check_noise.py),
[Benchmark guide](../benchmarks/README.md)

## Serialized data

Files use the Python [`pickle`](https://docs.python.org/3/library/pickle.html)
format. The `load` and `loads` methods accept only parameters, NumPy arrays and
plain values. They read records first, then build arrays and parameter objects
from checked values. A crafted file could crash the process or disrupt later
loads in versions 0.4.0 through 0.6.0. Do not load files from other parties
with those versions. Never substitute `pickle.load` for the library loaders.
It can run code from the file.

Authenticate the source before loading files. Loading does not prove who made
a file or that a ciphertext is valid. The loaders do not limit memory use.
If you accept files from clients, limit file sizes and isolate loading in a
process with memory and time limits.

## What the evaluator and others can learn

- The security model assumes an evaluator that follows the protocol. A result
  does not prove that the evaluator performed the requested computation.
- **Do not give decrypted results to the evaluator**, or to anyone who can
  influence the ciphertexts. This includes reactions that depend on a result,
  such as a retry. This feedback can compromise the secret key.
- Never publish phases from `decrypt_signed_phases` or `lwe_decrypt`. They
  contain the noise.
- The library does not guarantee circuit privacy. Encrypt confidential
  thresholds and prices. Public operands can appear in the clear.
- Use `DeterministicRNG` only for tests and reproducible benchmarks.
- Python does not erase keys from memory after use. Error reports that record
  local variables can contain a secret key.

## Report a problem

Use GitHub's [private reporting form](https://github.com/Vladymyr/veyl-tfhe/security/advisories/new).
Leave secret keys and sensitive data out of reports.

## Client without a GPU

`Context(api='CPU')` uses the same parameters, `SecureRNG` and noise as the GPU.
Only the polynomial product differs: a floating-point FFT on 16-bit halves of the
coefficients, rounded to the exact integer result. For a fixed random stream, the
tests compare its keys and ciphertexts with the GPU bit by bit. Seeded key-switch
keys can only be created on a GPU. The secret key is never written to the cloud
key file. Neither implementation was reviewed for timing or other side channels.

Across processes, keep the secret key on the client and send
only the cloud key and ciphertexts to the evaluator. Stored objects embed their
parameters; regenerate unsupported cloud key formats from a compatible secret
key, and generate a new key pair and re-encrypt inputs when switching profiles.

Opt-in seeded key switching stores a public 256-bit ChaCha20 seed (eight
`uint32` words) and one torus body per input coefficient and level, sampling
body noise separately. Mask expansion relies on ChaCha20 pseudorandomness, which
the Lattice Estimator does not validate. See
[device memory measurements](performance-history.md#device-memory).
