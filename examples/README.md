# Examples

After [installing the checkout](../README.md#install), run these commands from
the repository root:

```bash
python examples/quick_start.py
python examples/encrypted_integers.py
python examples/encrypted_eligibility.py
```

[quick_start.py](quick_start.py) uses `gate_nand` as a minimal single-gate
example: it encrypts four pairs of bits, evaluates NAND, and verifies the
result. It prints `[False  True  True  True]`.

[encrypted_integers.py](encrypted_integers.py) adds encrypted prices and
shipping costs, compares the totals with a public limit, and caps them. The
client uses the CPU and the server uses an NVIDIA GPU. They exchange bytes.

[encrypted_eligibility.py](encrypted_eligibility.py) evaluates
`(member AND paid) OR exempt` in separate local processes. The client runs on
the CPU (`Context(api='CPU')`) and keeps the secret key. The evaluator runs on
an NVIDIA GPU, receives the cloud key and three encrypted arrays, and returns
an encrypted answer. The client prints and verifies all eight truth-table rows.
The example removes its temporary files when it finishes.

To run the stages separately or inspect the files between them, use fresh local
directories. The `prepare` and `verify` client commands need only
`pip install veyl-tfhe` and work without a GPU. The `evaluate` command needs
an NVIDIA GPU and the `nvidia` extra (`pip install 'veyl-tfhe[nvidia]'`). See
[the limits for files from other parties](../docs/security.md#serialized-data):

```bash
python examples/encrypted_eligibility.py prepare --client-dir client --evaluator-dir evaluator
python examples/encrypted_eligibility.py evaluate --evaluator-dir evaluator
python examples/encrypted_eligibility.py verify --client-dir client --evaluator-dir evaluator
```

## More examples

| To try | Use |
| --- | --- |
| Evaluate AND, OR, XOR, NAND, and MUX gates | [Boolean gates walkthrough](../README.md#evaluate-encrypted-boolean-gates) |
| Add and compare encrypted integers | [Integer walkthrough](../README.md#work-with-integers) |
| Total, count, decide, join jobs, or use signed numbers | [Recipes](../docs/recipes.md) |
| Evaluate NAND on a batch of 32 bit pairs | [gate_nand.py](gate_nand.py) |
| Run a gate with an explicit CUDA thread and memory pool | [gate_nand_low_level.py](gate_nand_low_level.py) |
| Save and reload a key and ciphertext | [serialization.py](serialization.py) keeps the secret key in a private temporary file and exchanges the other files in a temporary directory. |
| Try NAND, AND, OR, XOR, and in-memory serialization | [demo_all_features.py](demo_all_features.py) |
| Split a batch across two NVIDIA GPUs | [multi_gpu.py](multi_gpu.py) skips when fewer than two devices are available. |

## Verify a returned result on the CPU

[authenticated_results.py](authenticated_results.py) simulates an encrypted
score returned to one client. It requires the development extra or
`python -m pip install 'cryptography>=42'`. Run it with
`python examples/authenticated_results.py`. It prints `[42]`.

Provision a distinct result key for each account and TFHE key version.
The example uses a temporary key and keeps pending jobs in memory. Read
[the service assumptions](../docs/security.md#bind-results-to-requests) before
using this pattern across processes.
