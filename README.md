# veyl-tfhe

veyl-tfhe is a Python library for fully homomorphic encryption on NVIDIA GPUs.
A client encrypts its inputs and gives the evaluator a cloud key. The evaluator
runs Boolean gates or integer arithmetic on the ciphertexts without the secret
key. The client uses its secret key to decrypt the result.

Only the evaluator needs a GPU. A client can create its keys, encrypt and decrypt
on a computer without one.

## Install

Use Python 3.10 or later. The evaluator needs an NVIDIA GPU with a driver
compatible with the CUDA 12 libraries in the `nvidia` extra:

```bash
python -m pip install 'veyl-tfhe[nvidia]'
```

A client without a GPU needs only NumPy:

```bash
python -m pip install veyl-tfhe
```

For a source checkout, run `python -m pip install '.[nvidia]'` from the
repository root. The `gate_many` example below requires the source checkout
until the next release.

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
`gate_constant`. Use `gate_many` for independent two-input gates. Results
come back in input order. Gates with different result shapes can share a batch.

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
    and_bits, or_bits, xor_bits, nand_bits = vm.gate_many([
        ("and", lhs, rhs), ("or", lhs, rhs), ("xor", lhs, rhs), ("nand", lhs, rhs)
    ])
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

The first run compiles GPU kernels. With a saved key on a GTX 1650 Ti, the
first gate took about 5 seconds from process start and about 1 second on later
runs. In a container, set `CUDA_CACHE_PATH` and `CUPY_CACHE_DIR` to folders
that persist. [First-run timings](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/performance.md#first-run)

Run `python examples/encrypted_eligibility.py` to start the client and evaluator
in separate local processes. See
[more examples](https://github.com/Vladymyr/veyl-tfhe/blob/main/examples/README.md).

### Batch independent gates

Join independent inputs and evaluate them in one call. On the same GPU with
0.6.0, 20 one-bit NAND gates took 173 ms one by one and 29 ms as a batch.
To batch two AND gates, add these lines inside the `with` block above.

```python
    left = veyl_tfhe.concatenate([lhs, selector])
    right = veyl_tfhe.concatenate([rhs, xor_bits])
    joined = vm.gate_and(left, right)
    first, second = joined[:4], joined[4:]
    print(ctx.decrypt(secret_key, first))  # [ True False False False]
    print(ctx.decrypt(secret_key, second))  # [False  True False False]
```

## Work with integers

Boolean gates use the default `balanced-128` profile. For integers, create keys
with `integer-128`. These keys also work with Boolean gates.

```python
import veyl_tfhe
from veyl_tfhe import integer

with veyl_tfhe.Context() as ctx:
    secret_key, cloud_key = ctx.make_key_pair(security_profile="integer-128")
    evaluator = ctx.make_integer_evaluator(cloud_key)
    prices = ctx.encrypt_integer(secret_key, [120, 80, 250], bit_width=8)
    shipping = ctx.encrypt_integer(secret_key, [10, 10, 10], bit_width=8)

    to_pay = integer.add(evaluator, prices, shipping)
    print(ctx.decrypt_integer(secret_key, to_pay))  # [130  90   4]
```

Integers have 1 to 64 bits. Results wrap modulo `2**bit_width`, so 250 + 10 gives
4 with eight bits. Pass `signed=True` to `encrypt_integer` for negative numbers.

| Operation | Function in `integer` |
| --- | --- |
| Add, subtract, multiply | `add`, `sub`, `mul` |
| Negate, absolute value | `negative`, `absolute` |
| Compare | `lt`, `le`, `gt`, `ge`, `eq`, `ne` |
| Minimum, maximum | `minimum`, `maximum` |
| Choose by an encrypted bit | `select(evaluator, cond, if_true, if_false)` |
| Public constants | `constant`, `constant_bit` |
| Bitwise | `bitwise_and`, `bitwise_or`, `bitwise_xor`, `bitwise_not` |
| Reduce a batch | `sum_of`, `weighted_sum`, `min_of`, `max_of`, `argmin`, `argmax`, `count_ones`, `any_of`, `all_of` |
| Change width or signedness | `cast` |
| Shift or rotate by a public or encrypted unsigned amount | `shift_left`, `shift_right`, `rotate_left`, `rotate_right` |
| Divide by a positive public integer or an encrypted integer | `divide`, `floor_divide` |
| Read a public or encrypted table | `lookup` |
| Join batches | `concatenate([first, second])` |

Operands follow NumPy broadcasting rules. Arithmetic and comparisons use matching
widths and signedness for two encrypted integers. Shift amounts and table indices
are unsigned and can have a different width. At least one of the table and index
must be encrypted. One operand can be a public integer or array, which the
evaluator can read. It must fit the type of the encrypted operand, except as a
divisor, a weight or a table entry. For example, adding `256` or `-1` to unsigned
eight-bit integers raises `ValueError`.
If both branches of `select` are public, wrap one with
`constant(evaluator, value, bit_width)`. Python `==` and `!=` compare
representation structurally and return one host `bool`; use
`integer.eq` or `integer.ne` to compare encrypted integers, and `bitwise_xnor`
or `bitwise_xor` to compare encrypted single-bit flags. The names from
earlier versions, such as `add_uint`, still work for unsigned integers.

This continues the example above:

```python
    total = integer.sum_of(evaluator, prices)
    over_limit = integer.lt(evaluator, 100, prices)
    capped = integer.select(evaluator, over_limit, 100, prices)  # same as minimum
    print(ctx.decrypt_integer(secret_key, total))  # 450
    print(ctx.decrypt(secret_key, over_limit))  # [ True False  True]
    print(ctx.decrypt_integer(secret_key, capped))  # [100  80 100]
```

`sum_of` returns enough bits for the exact total. If that takes more than 64
bits, pass `bit_width` to get the total modulo `2**bit_width`. With 0.8.0 on a
GTX 1650 Ti, the sum of eight 8-bit integers modulo 256 took 168 ms, and separate
additions took 542 ms.

A single public number such as `100` makes multiplication, comparisons,
`minimum`, `maximum`, `select` and the bitwise functions faster. With 0.6.0, one
8-bit integer times 100 took 31 ms and times an encrypted integer took 165 ms.
Direct `add` and `sub` can also simplify a public scalar. Recorded calls keep the
earlier circuits. Arrays of several public values use the general path.
[Timings](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/performance-history.md#integer-128-operations)

To run different small operations or a chain of them, record them in
`evaluator.batch()`. With 0.8.0, eight different 8-bit operations took 193 ms in
one batch and 480 ms one by one.
[When a batch helps](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/performance.md#different-integer-operations-in-one-batch)

See the [recipes](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/recipes.md)
for totals, decisions, joined jobs, batches, averages, tables, signed numbers, and a
client and server that exchange encrypted integers as bytes.

## Use a client without a GPU

`Context(api="CPU")` creates keys, encrypts and decrypts in main memory. Send the
cloud key and the ciphertexts to the evaluator, and keep the secret key:

```python
import veyl_tfhe

# On the client
client = veyl_tfhe.Context(api="CPU")
secret_key, cloud_key = client.make_key_pair()
cloud_key_bytes = cloud_key.dumps()
input_bytes = client.encrypt(secret_key, [True, False, True, False]).dumps()

# On the evaluator, with an NVIDIA GPU
with veyl_tfhe.Context() as ctx:
    vm = ctx.make_virtual_machine(ctx.load_cloud_key(cloud_key_bytes))
    bits = ctx.load_ciphertext(input_bytes)
    result_bytes = vm.gate_nand(bits, bits).dumps()

# On the client
result = client.load_ciphertext(result_bytes)
print(client.decrypt(secret_key, result))  # [False  True False  True]
```

Keep the decrypted result on the client. Never send it or feedback based on
it to the evaluator. Authenticate the source of files before loading them.
See [file handling and evaluator trust](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/security.md#serialized-data).

To send much less data, add `compact=True` to `make_key_pair`, `encrypt` or
`encrypt_integer`. With `balanced-128`, a compact cloud key takes about 33 MB.
A full key takes about 179 MB on the CPU and 244 MB in the GPU representation
tested here. 256 encrypted bits take 1.2 kB instead of 1 MB. `dumps()` and the
load methods stay the same. Compact files store a public seed and depend on an
[additional assumption](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/security.md#compact-files-and-public-masks).
For smaller final downloads, call `to_decrypt_only()` on finished results and
load them with `load_decrypt_only_integer` or `load_decrypt_only_ciphertext`.

`encrypt_integer` and `decrypt_integer` also work without a GPU. CPU full and
compact files load on either backend. A GPU full cloud key stores transformed
data and needs a GPU to load. With identical random draws, secret keys and
ciphertexts match. Full cloud keys match after loading on the GPU.

The CPU is somewhat slower. Median of five runs on a Core i5-10300H and a GTX
1650 Ti, with `balanced-128`:

| Operation | CPU | GPU |
| --- | ---: | ---: |
| Create a key pair | 0.41 s | 0.33 s |
| Encrypt 256 bits | 2.4 ms | 2.7 ms |
| Encrypt 40,000 bits | 164 ms | 146 ms |
| Decrypt 40,000 bits | 26 ms | 3.5 ms |

Evaluating encrypted gates and integer circuits needs a GPU. For a CPU logic
check, use `ev = integer.PlaintextSignedEvaluator()`. It uses plaintext phases
and tests neither encryption nor noise:

```python
from veyl_tfhe import integer

ev = integer.PlaintextSignedEvaluator()
x = ev.encrypt_integer([1, 2], 8)
print(ev.decrypt_integer(integer.add(ev, x, 1)))  # [2 3]
```

## Parameters and GPU memory

The named profiles use a degree-2048 ring. Their names describe a modeled
attack-cost target. The construction and implementation still need independent
security review. See [parameter estimates and limits](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/security.md).

For larger batches or custom ring degrees, estimate key and workspace memory on
the GPU that will run the circuit. Call `ctx.unload_cloud_key(cloud_key)` to
release one GPU cloud key while keeping the context open for other keys. The
CUDA backend has specialized paths for
degrees 1024 and 2048, and full gate evaluations have also been checked at 4096
and 8192 with research parameters. See
[workload planning](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/development.md#plan-before-large-ring-key-generation).

## Documentation

- [Recipes](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/recipes.md)
- [Examples](https://github.com/Vladymyr/veyl-tfhe/blob/main/examples/README.md)
- [Source map](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/architecture.md)
- [Test and build instructions](https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/development.md)
- [Benchmark guide](https://github.com/Vladymyr/veyl-tfhe/blob/main/benchmarks/README.md)
