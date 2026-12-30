# Parameters and security evidence

## Named profiles

Named profiles use exact NTT at ring degree 2048. `Context()` defaults to
`SecureRNG`; use `DeterministicRNG(seed)` only for reproducible tests and
benchmarks.

| `security_profile` | Use | LWE dim | LWE stddev (torus) | KS levels |
| --- | --- | ---: | ---: | ---: |
| `balanced-128` (default) | Boolean circuits | 992 | `1.0124143130077958e-5` | 14 |
| `conservative-128` | Higher modeled LWE cost | 1152 | `3.374714376692653e-6` | 14 |
| `integer-128` | Integers and Boolean gates | 1088 | `2**-18.5` | 16 |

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
`ctx.make_integer_evaluator(cloud_key)`, which checks cloud parameters because PBS noise
depends on encoding and linear-combination gain (`allow_unaudited_params=True`
bypasses this for research). Signed bits encode 0 and 1 at `+/-round(2**32 / 12)`
(`+/-357913941` in `Torus32`). In `BitArray.from_boolean_ciphertext(ct, l1_norm=...)`,
pass `1` for fresh or single-bootstrap ciphertexts and `2` for MUX outputs so
the evaluator converts inputs before carry chains when needed.

For inputs in the signed-bit encoding on `integer-128`, key-averaged conditional
log2 failure upper bounds (rounded up toward zero) are `-147.06` per three-input
signed PBS, `-143.15` for 8-bit ripple addition (15 PBS), `-144.06` for an 8-bit
`select` (16 PBS), `-142.81` for 8-bit `min_uint` and `max_uint` with either
comparison circuit, and `-139.60` for a full 8x8 to 16-bit Dadda product (176
PBS), signed or unsigned. The bounds for `select`, `min_uint` and `max_uint` add
the two-input and three-input PBS separately. These example counts belong to the
named schedules recorded in the 0.8.0 noise budget; automatic planning for small
batches on a GPU can choose a parallel-carry schedule with more bootstraps (for
example, 25 PBS for 8-bit single-lane addition instead of 15).

Boolean inputs that are MUX outputs use larger combinations at a larger decision
radius. Their bounds per PBS are `-198.02` for products (L1 norm 4 at 1/8),
`-209.74` for equality (8 at 1/4) and `-273.21` for equality with a signed
operand (7 at `1/4 - 2**-32`).

A simpler bound for the bootstrap contribution for a circuit under this model is
its actual number of bootstraps times the bound of the three-input PBS: for the
0.8.0 reference schedules, `-140.20` for the exact sum of eight 8-bit integers
(116 PBS), `-139.22` for a weighted sum of eight signed 8-bit integers (228 PBS)
and `-141.35` for a signed 8-bit division by 10 (52 PBS). Count all rotations
across operations and lanes. If every bootstrap uses the same number of lanes,
multiply the increase in `evaluator.stats["pbs_per_lane"]` by that number. If
shapes vary, sum the lane counts of the individual bootstraps, including
intermediate results. The aggregate per-lane counter cannot give this total. Up
to 546,708 rotations stay below `2**-128` in this model. Account separately for
decoding copied inputs and for the final decode of each decrypt-only bit.

GPU checks with 16 `SecureRNG` keys x 256 samples/key on a GTX 1650 Ti recorded
zero bit and integer failures in 4.6 million circuit bootstraps. They cover
addition, full unsigned and signed 8x8 products, negation, absolute values, MUX
outputs, weighted sums, totals that feed a comparison and a selection, counts,
division by a public number, table lookups and batches. The largest error before
a decision was 12% of its radius. The noise variance after a bootstrap was 0.24
times the model value. Samples within a key share keys and evaluation keys. The
report does not derive a failure-probability bound from these observations.
[Integer noise budget](evidence/integer-128-noise-budget.json),
[Integer measurements](evidence/integer-128-noise.json)

`BitArray.to_lwe()` preserves the input encoding. A signed bit has a smaller
amplitude than a Boolean bit. Request `output_encoding='boolean'` on the
integer operation (or call `integer.to_encoding(ev, x, 'boolean')`) and export
with `flag.to_lwe(require_boolean=True)` before passing its result to Boolean
gates.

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

File headers and full records use the Python [`pickle`](https://docs.python.org/3/library/pickle.html)
format. The `load` and `loads` methods accept only parameters, NumPy arrays and
plain values. They read records first, then build arrays and parameter objects
from checked values. A crafted file could crash the process or disrupt later
loads in versions 0.4.0 through 0.6.0. Do not load files from other parties
with those versions. Never substitute `pickle.load` for the library loaders.
It can run code from the file.

Authenticate the complete file before loading it. Set `max_bytes` on every
loader that accepts external data. For full keys and ciphertexts this limits
input bytes, including headers. For a full CPU cloud key loaded on a GPU
it also limits the size of the transformed key and key-switch arrays together.
It does not cap total process memory or temporary allocations. Full files have
no default limit. A stream
reads one record. For bytes-like input the limit covers the entire buffer.
The compact and decrypt-only loaders also check memory budgets and default
to 2 GiB. Limit the incoming transfer before buffering it. Isolate loading in
a process with memory and time limits.

Pass `expected_shape` for Boolean ciphertexts. For integers pass
`expected_batch_shape` (without the bit axis), `expected_bit_width` and
`expected_signed`. Set `expected_bit_width=None` to require comparison flags.
A full file stores the shape after the mask data, so the loader can allocate
host memory before it detects a mismatch.

### Bind results to requests

Two clients can use identical parameters and different secret keys. The
metadata checks cannot identify the key. Use authenticated transport and
bind the complete result to the authenticated client, key version, operation
and a fresh request ID. Keep the expected values on the client. Accept an
authenticated response only once. The [local example](../examples/authenticated_results.py)
uses a separate result key per client and key version. It assumes correct
job routing by a trusted evaluator. It cannot verify the computation.

For a service, authenticate requests too. Select the registered cloud key and
result key from the authenticated account. Keep request state across workers
and restarts or invalidate outstanding jobs. Never send local decryption
errors, plaintext or decisions based on the plaintext back to the evaluator.

### Secret keys

`secret_key.save_private(path)` creates a new file exclusively with mode
`0600` on POSIX. Use a private, trusted directory and protect the plaintext
file at rest. On systems without POSIX mode bits configure an owner-only ACL.
The loader checks that secret key coefficients are binary.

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
- Use `DeterministicRNG` only for tests and reproducible benchmarks. With
  parameters matching a named profile it emits `InsecureRNGWarning` during
  key generation and encryption. Keep the default `SecureRNG` in applications.
- Python does not erase keys from memory after use. Error reports that record
  local variables can contain a secret key.

## Report a problem

Use GitHub's [private reporting form](https://github.com/Vladymyr/veyl-tfhe/security/advisories/new).
Leave secret keys and sensitive data out of reports.

## Client without a GPU

`Context(api='CPU')` uses the same parameters, `SecureRNG` and noise as the GPU. Two
products have their own implementation. The product with the ring key is a
floating-point FFT on 16-bit halves of the coefficients, rounded to the exact
integer result. The bodies of the key-switch key use NumPy integer arithmetic. For a
fixed random stream, the tests compare its keys and ciphertexts with the GPU bit by
bit. The older on-demand seeded key-switch mode still requires a GPU for key
generation. The secret key is never written to the cloud key file. Neither
implementation was reviewed for timing or other side channels.

Across processes, keep the secret key on the client and send
only the cloud key and ciphertexts to the evaluator. Stored objects embed their
parameters; regenerate unsupported cloud key formats from a compatible secret
key, and generate a new key pair and re-encrypt inputs when switching profiles.

## Compact files and public masks

A compact file exposes its type, parameters, shape, integer metadata, bodies
and public seeds. Anyone can reconstruct all the masks. Full files also
expose masks and bodies. The seed gives observers a linkable identifier
and tells them how the masks were generated.

**Additional assumption.** We assume the samples remain suitable with the
seed disclosed, including samples in evaluation keys. The joint distribution
of seed and masks differs from independent uniform masks. The usual
pseudorandomness argument for a secret stream key does not establish this
assumption. Neither the parameter estimates nor successful decryption tests
prove it. The [evaluator trust rules](#what-the-evaluator-and-others-can-learn)
still apply. Keep secret keys, private sampling state and noise confidential.
There is no new guarantee of circuit privacy or side-channel resistance.

### Version 1 mask expansion

Use the 20-round [ChaCha20 block function](https://www.rfc-editor.org/rfc/rfc8439.html#section-2.3).
Read the 32-byte seed as eight little-endian uint32 words. State words 12
through 15 hold the block counter, domain, item and part, in that order.
Each row starts at counter zero. Take successive blocks of 16 words modulo
`2**32` and discard unused words at the end of the row. All indices start at
zero. Body words use little-endian int32 in C order.

| Domain | Item | Part | Words per row |
| --- | --- | --- | --- |
| KSK1 `0x314b534b` | Extracted coefficient | Level | LWE dimension |
| BSK1 `0x314b5342` | Input bit index | Gadget row times level count plus level | Mask count times degree, polynomial order |
| LWE1 `0x3145574c` | Flattened bit index in C order | 0 | LWE dimension |

This keeps the [on-demand key-switch layout](performance-history.md#device-memory).
Coordinates depend only on row order. For a mask-row gadget increment `D`,
the ordinary row has mask `A + D` and body `A*s + e`. With mask `A' = A + D`,
the same body is `A'*s + e - D*s` in the negacyclic ring. Subtract the
scaled secret polynomial for that row. Add the body-row term at coefficient
zero. This preserves the phase. Translation preserves the distribution for
independent uniform masks conditional on the secrets. Seeded masks need the
additional assumption above.

### Seed lifetime and file handling

Compact creation requires `SecureRNG`. Each operation requests independent
OS randomness for public seeds, secret bits and errors. A cloud key uses
two seeds, one for each half. A batch of bits or integers uses one. Domains
separate coordinates, but never share seeds across objects, batches,
profiles or key generations. A public seed must never generate private
values or another seed. With `q` independent draws the collision probability
is at most `q*(q-1)/2**257`. There is no global uniqueness check.

Start generation after a fork. Never copy pending seeds or resume partial
work in another process. Discard partial state on failure or process change.
Ensure restored clones have independent OS entropy. Retry with fresh draws,
or retransmit the identical completed bytes. Expansion only reconstructs
that object. Editing, slicing and evaluation use ordinary arrays. Saving
a loaded object writes full data. A file cannot tell you which RNG produced it.

Authenticate files and check the expected shape separately. Markers,
dimensions and the restricted reader cannot establish origin, freshness or
correct computation. The default 2 GiB limit applies separately to compact
input, estimated host arrays and estimated device arrays. Available GPU
memory can lower the device limit. The estimates include expansion scratch
and deferred CPU key-switch masks. They cannot bound the Python unpickler,
allocator caches, concurrent use or total process memory. Isolate external
file processing in a resource-limited process.

### Decrypt-only results

Calling `to_decrypt_only()` on a finished `LweSampleArray` or `BitArray` produces
a `DecryptOnlyCiphertext` or `DecryptOnlyInteger` whose mask payload is about
2.46x smaller (`32/13`; small records include headers) for download. It is a
deterministic, lossy transformation with no new key, secret, public seed or
randomization; dropped low mask bits cannot be restored. It exposes the type,
LWE parameters, shape, integer metadata, rounded masks and adjusted bodies, and
provides no authentication, proof of computation, circuit privacy or
unlinkability.

Each 32-bit mask coefficient `a_i` is rounded to its top 13 bits with
round-half-to-even (`r_i = tilde_a_i - a_i` in `[-2**18, 2**18]`), and the body
uses public mean compensation:
`tilde_b = b + round_half_even(sum(r_i) / 2) mod 2**32`. For every binary secret
`s in {0, 1}^n` and any mask `a`, the added phase magnitude is at most
`n * 2**-15 + 2**-33` (at most `0.03028` for `balanced-128`, `0.03516` for
`conservative-128`, `0.03321` for `integer-128`). Deducting this bound from the
decision margin under the `benchmarks/estimate_noise.py` model gives per-bit log2
final decryption failure upper bounds (rounded toward zero) of:

- `balanced-128`: `-486.3` (MUX), `-1355.7` (single-PBS Boolean gate)
- `conservative-128`: `-420.3` (MUX), `-1485.7` (single-PBS Boolean gate)
- `integer-128`: `-482.2` (MUX), `-1875.6` (single-PBS Boolean gate),
  `-556.0` (single-PBS signed-bit integer output)

These bounds cover fresh bits, standard Boolean gate outputs (including `gate_mux`),
standard single-PBS signed-bit outputs on `integer-128`, and copies, negations,
shifts or casts of them, assuming correct prior decisions; count one final decode
per returned bit. Unrefreshed linear combinations, arbitrary phases and custom
`security_profile=None` parameters have no general bound; refresh first if the
margin is uncertain.

Decrypt-only objects raise `TypeError` in gates, virtual machines, integer
evaluators and batches. Authenticate and frame the complete download and bind it
to the expected key, type, shape, width and signedness before decrypting; the
loader cannot detect a different key with matching parameters or tampered payload
bytes. Decryption runs on the host even with a CUDA context, copying a device
secret key to host memory for that call. The default 2 GiB `max_bytes` limit
applies separately to the estimated record and host allocations; keep external
resource limits in place.
