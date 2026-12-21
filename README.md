# veyl-tfhe

veyl-tfhe is a Python library for fully homomorphic encryption on NVIDIA GPUs.
A client encrypts its inputs and gives the evaluator a cloud key. The evaluator
runs Boolean gates or unsigned integer arithmetic on the ciphertexts without
the secret key. The client uses its secret key to decrypt the result.

## Install

Use Python 3.10 or later and an NVIDIA GPU with a driver compatible with the
CUDA 12 libraries in the `nvidia` extra:

```bash
python -m pip install 'veyl-tfhe[nvidia]'
```

For a source checkout, run `python -m pip install '.[nvidia]'` from the
repository root.

## Evaluate encrypted Boolean gates

`VirtualMachine` evaluates Boolean gates elementwise across encrypted bit
arrays with NumPy broadcasting rules:

| Operation | Method | Result |
| --- | --- | --- |
| AND | `vm.gate_and(lhs, rhs)` | `lhs and rhs` |
| OR | `vm.gate_or(lhs, rhs)` | `lhs or rhs` |
| XOR | `vm.gate_xor(lhs, rhs)` | `lhs != rhs` |
| NAND | `vm.gate_nand(lhs, rhs)` | `not (lhs and rhs)` |
| MUX | `vm.gate_mux(cond, if_true, if_false)` | `if_true if cond else if_false` |

`VirtualMachine` also supports `gate_not`, `gate_nor`, `gate_xnor`,
`gate_andny`, `gate_andyn`, `gate_orny`, `gate_oryn`, `gate_copy`, and
`gate_constant`.

Each index in `lhs` and `rhs` holds one pair of input bits, and `vm.gate_mux`
selects from `and_bits` where `selector` is `True` and from `or_bits` where
`selector` is `False`:

```python
import veyl_tfhe

with veyl_tfhe.Context() as ctx:
    secret_key, cloud_key = ctx.make_key_pair()
    lhs = ctx.encrypt(secret_key, [True, False, True, False])
    rhs = ctx.encrypt(secret_key, [True, True, False, False])
    selector = ctx.encrypt(secret_key, [True, True, False, False])

    vm = ctx.make_virtual_machine(cloud_key)
    and_bits = vm.gate_and(lhs, rhs)
    or_bits = vm.gate_or(lhs, rhs)
    xor_bits = vm.gate_xor(lhs, rhs)
    nand_bits = vm.gate_nand(lhs, rhs)
    mux_bits = vm.gate_mux(selector, and_bits, or_bits)

    results = {
        "AND": and_bits,
        "OR": or_bits,
        "XOR": xor_bits,
        "NAND": nand_bits,
        "MUX": mux_bits,
    }
    for name, ciphertext in results.items():
        print(f"{name}: {ctx.decrypt(secret_key, ciphertext)}")
```

Output:

```text
AND: [ True False False False]
OR: [ True  True  True False]
XOR: [False  True  True False]
NAND: [False  True  True  True]
MUX: [ True False  True False]
```

Run `python examples/encrypted_eligibility.py` to start the client and evaluator
in separate local processes. See
[more examples](https://github.com/Vladymyr/veyl-tfhe/blob/main/examples/README.md).

## Work with unsigned integers

Boolean gates use the default `balanced-128` profile. For addition, subtraction,
multiplication, comparisons, or bitwise operations on encrypted integers, create
keys with `integer-128`. These keys also work with Boolean gates.

```python
import veyl_tfhe
from veyl_tfhe import integer

with veyl_tfhe.Context() as ctx:
    secret_key, cloud_key = ctx.make_key_pair(security_profile="integer-128")
    evaluator = ctx.make_integer_evaluator(cloud_key)
    lhs = integer.encrypt_signed_uint(
        ctx.thread, ctx.rng, secret_key, [250], bit_width=8
    )
    rhs = integer.encrypt_signed_uint(
        ctx.thread, ctx.rng, secret_key, [10], bit_width=8
    )

    total = integer.add_uint(evaluator, lhs, rhs)
    print(integer.decrypt_signed_uint(ctx.thread, secret_key, total))  # [4]
```

The functions encode each bit with a signed amplitude. The integer itself is
unsigned, so eight-bit addition wraps modulo 256.

| Operation | Function |
| --- | --- |
| Add, subtract, multiply | `add_uint`, `sub_uint`, `mul_uint` |
| Compare | `lt_uint`, `le_uint`, `eq_uint` |
| Minimum, maximum | `min_uint`, `max_uint` |
| Choose by an encrypted bit | `select(evaluator, cond, if_true, if_false)` |

Operands follow NumPy broadcasting rules. One operand can be a public integer
or array, which the evaluator can read. A public value must fit the bit width.
For example, `256` or `-1` with eight-bit operands raises `ValueError`. If both
branches of `select` are public, wrap one with
`constant_uint(evaluator, value, bit_width)`. This continues the example above:

```python
    over_limit = integer.lt_uint(evaluator, 100, lhs)
    capped = integer.select(evaluator, over_limit, 100, lhs)  # same as min_uint
    print(integer.decrypt_signed_uint(ctx.thread, secret_key, capped))  # [100]
```

Use `dumps()` and `ctx.load_integer()` to send encrypted integers between
processes. They keep the bit width and encoding with the ciphertext.

## Parameters and GPU memory

The named profiles use a degree-2048 ring. Their names describe a modeled
attack-cost target. The construction and implementation still need independent
security review; see [parameter estimates and limits](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/security.md).

For larger batches or custom ring degrees, estimate key and workspace memory on
the GPU that will run the circuit. The CUDA backend has specialized paths for
degrees 1024 and 2048, and full gate evaluations have also been checked at 4096
and 8192 with research parameters. See
[workload planning](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/development.md#plan-before-large-ring-key-generation).

## Documentation

- [Examples](https://github.com/Vladymyr/veyl-tfhe/blob/main/examples/README.md)
- [Source map](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/architecture.md)
- [Test and build instructions](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/development.md)
- [Benchmark guide](https://github.com/Vladymyr/veyl-tfhe/blob/main/benchmarks/README.md)
