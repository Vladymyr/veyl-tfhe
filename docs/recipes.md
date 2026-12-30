# Recipes

Short programs for encrypted integers. Tests run every program on this page and
compare its output with the comments.

## Setup

All recipes except [client and server](#client-and-server) use this setup.
Here one process has both roles:

```python
import veyl_tfhe
from veyl_tfhe import integer

ctx = veyl_tfhe.Context()
secret_key, cloud_key = ctx.make_key_pair(security_profile="integer-128")
evaluator = ctx.make_integer_evaluator(cloud_key)
```

Call `ctx.close()` at the end, or create the context in a `with` statement.

For a CPU logic check, use `ev = integer.PlaintextSignedEvaluator()`. It uses
plaintext phases and tests neither encryption nor noise:

```python
from veyl_tfhe import integer

ev = integer.PlaintextSignedEvaluator()
x = ev.encrypt_integer([1, 2], 8)
print(ev.decrypt_integer(integer.add(ev, x, 1)))  # [2 3]
```

## Total and count

Each row has the readings of one day. `axis` selects the batch axis to reduce.

```python
readings = ctx.encrypt_integer(secret_key, [[31, 45, 12], [60, 52, 7]], bit_width=8)

total = integer.sum_of(evaluator, readings, axis=1)
high = integer.lt(evaluator, 40, readings)
count = integer.count_ones(evaluator, high, axis=1)

print(total.bit_width)  # 10
print(ctx.decrypt_integer(secret_key, total))  # [ 88 119]
print(ctx.decrypt_integer(secret_key, count))  # [1 2]
```

`sum_of` returns enough bits for every possible total, so the total is exact.
Pass `bit_width` to get the total modulo `2**bit_width` with fewer bootstraps.
It is required if the possible totals need more than 64 bits.
`weighted_sum` also multiplies each integer by a public weight. The average is the
total divided by the public number of readings:

```python
average, rest = integer.divide(evaluator, total, 3)

print(ctx.decrypt_integer(secret_key, average))  # [29 39]
print(ctx.decrypt_integer(secret_key, rest))  # [1 2]
```

The division takes more time than the total. If the client may see the total, let it
divide after decryption.

`any_of` and `all_of` combine encrypted conditions. All these functions need at
least one operand and raise `ValueError` for an empty axis.

## Decision

The server cannot read an encrypted condition. `if high:` therefore raises
`TypeError`. Compute both results and let `select` choose:

```python
prices = ctx.encrypt_integer(secret_key, [120, 80, 250], bit_width=8)

is_high = integer.le(evaluator, 100, prices)
reduced = integer.sub(evaluator, prices, 20)
to_pay = integer.select(evaluator, is_high, reduced, prices)

print(ctx.decrypt(secret_key, is_high))  # [ True False  True]
print(ctx.decrypt_integer(secret_key, to_pay))  # [100  80 230]
```

Combine conditions with `bitwise_and`, `bitwise_or` and `bitwise_not`.

## Join small jobs

One call for a larger batch is faster than many small calls. Join integers of
the same width and type, compute once, and take the parts from the result:

```python
first = ctx.encrypt_integer(secret_key, [1, 2], bit_width=8)
second = ctx.encrypt_integer(secret_key, [30], bit_width=8)

joined = integer.add(evaluator, integer.concatenate([first, second]), 5)

print(ctx.decrypt_integer(secret_key, joined[:2]))  # [6 7]
print(ctx.decrypt_integer(secret_key, joined[2:]))  # [35]
```

## Run different operations together

A batch records operations and then runs them in shared steps. Pass it to the
functions in place of the evaluator:

```python
stock = ctx.encrypt_integer(secret_key, [12, 3], bit_width=8)
orders = ctx.encrypt_integer(secret_key, [5, 7], bit_width=8)

batch = evaluator.batch()
enough = integer.le(batch, orders, stock)
left = integer.select(batch, enough, integer.sub(batch, stock, orders), stock)
low = integer.lt(batch, left, 5)
enough, left, low = batch.run(enough, left, low)

print(ctx.decrypt(secret_key, enough))  # [ True False]
print(ctx.decrypt_integer(secret_key, left))  # [7 3]
print(ctx.decrypt(secret_key, low))  # [False  True]
```

Use the arrays that `run` returns. Recorded results cannot be decrypted or saved.
Do not change the inputs before the GPU finishes. Batching helps most when
independent small operations can share work.
[Timings](performance.md#different-integer-operations-in-one-batch)

## Public table

`lookup` computes any function of a small encrypted number. The server can read the
table, but not the index:

```python
rates = [0, 5, 5, 12, 20, 33]
bracket = ctx.encrypt_integer(secret_key, [1, 4, 7], bit_width=3)

print(ctx.decrypt_integer(secret_key, integer.lookup(evaluator, rates, bracket)))  # [ 5 20  0]
```

An index beyond the table gives 0. The cost grows with the table, so keep it short.
`lookup` uses the smallest width for the table and is signed if any entry is
negative. Use `cast` to match another operand.

## Signed numbers

`signed=True` allows negative numbers. The ciphertext and its file keep the type:

```python
celsius = ctx.encrypt_integer(secret_key, [-12, 5, 30], bit_width=8, signed=True)

distance = integer.absolute(evaluator, integer.sub(evaluator, celsius, 20))
heating = integer.lt(evaluator, celsius, 0)
wide = integer.cast(evaluator, celsius, 16)
scaled = integer.mul(evaluator, wide, 100)

print(ctx.decrypt_integer(secret_key, distance))  # [32 15 10]
print(ctx.decrypt(secret_key, heating))  # [ True False False]
print(ctx.decrypt_integer(secret_key, scaled))  # [-1200   500  3000]
```

Results wrap modulo `2**bit_width`. Widen the integers with `cast` first if a
result can be too large. Both operands need the same width and type. `cast` also
converts between signed and unsigned integers. `absolute` returns the same width
unsigned, even for signed input.

## Client and server

The client has no GPU and keeps the secret key. The server gets bytes and
returns bytes:

```python
import veyl_tfhe
from veyl_tfhe import integer


def serve(cloud_key_bytes, readings_bytes):
    with veyl_tfhe.Context() as server:
        evaluator = server.make_integer_evaluator(server.load_cloud_key(cloud_key_bytes))
        readings = server.load_integer(readings_bytes)
        total = integer.sum_of(evaluator, readings)
        alarm = integer.lt(evaluator, 200, total)
        return total.dumps(), alarm.dumps()


client = veyl_tfhe.Context(api="CPU")
secret_key, cloud_key = client.make_key_pair(security_profile="integer-128")
readings = client.encrypt_integer(secret_key, [31, 45, 12, 60, 52, 7], bit_width=8)

total_bytes, alarm_bytes = serve(cloud_key.dumps(), readings.dumps())

print(client.decrypt_integer(secret_key, client.load_integer(total_bytes)))  # 207
print(client.decrypt(secret_key, client.load_integer(alarm_bytes)))  # True
```

The server can read the limit `200` and the number of readings. A comparison is
stored as a `BitArray`, so load it with `load_integer`. It contains single bits,
so use `decrypt`. Read
[file handling and evaluator trust](security.md#serialized-data) before you
exchange files with other parties.

## Send a compact key and fresh inputs

With version 0.8.0 or later at both ends, add `compact=True` to
`client.make_key_pair` and `client.encrypt_integer` in the client and server
recipe. The same option works with `make_cloud_key` and `encrypt`. Use the
default `SecureRNG` and review the [public seed assumption](security.md#compact-files-and-public-masks).

Send the result of `dumps()` as before. The server loads the bytes with the
same methods. For local use, `readings.expand(client)` returns an ordinary
encrypted array. Keep the original bytes for retransmission. Saving the
expanded object writes a full file. For a trusted larger file, use
`server.load_cloud_key(cloud_key_bytes, max_bytes=4 * 1024**3)` to raise the
compact budgets from 2 GiB to 4 GiB. With the default, one file can hold about
8000 32-bit integers on a CPU and twice as many on a GPU.

## Shift and divide by encrypted values

Use this standalone CPU logic check. The unsigned amount can have a different
width. An encrypted divisor has the dividend's width and signedness. Encrypted
zero gives an all-ones quotient and the original dividend as remainder.
Use `eq` and `select` if the application needs a different answer:

```python
from veyl_tfhe import integer

ev = integer.PlaintextSignedEvaluator()
values = ev.encrypt_integer([6, 9], 4)
amounts = ev.encrypt_integer([1, 2], 2)
shifted = integer.shift_right(ev, values, amounts)
print(ev.decrypt_integer(shifted))  # [3 2]

divisors = ev.encrypt_integer([2, 0], 4)
q, r = integer.divide(ev, values, divisors)
print(ev.decrypt_integer(q))  # [ 3 15]
print(ev.decrypt_integer(r))  # [0 9]
```

## Read an encrypted table and download the result

Here one process has both roles. The last batch axis holds the table. An
out-of-range index returns zero. `min_with_index` finds the minimum and its first
index in one pass over axis zero. Use `max_with_index` for the maximum. Only
convert a finished result. Both ends need 0.9.0 for the new download format.
Authenticate the full record before loading it across a trust boundary:

```python
import veyl_tfhe
from veyl_tfhe import integer

with veyl_tfhe.Context() as ctx:
    secret_key, cloud_key = ctx.make_key_pair(security_profile="integer-128")
    rates = ctx.encrypt_integer(secret_key, [7, 3, 5], 3)
    index = ctx.encrypt_integer(secret_key, [2, 1, 3], 2)
    with ctx.make_integer_evaluator(cloud_key) as evaluator:
        fees = integer.lookup(evaluator, rates, index)
        best, position = integer.min_with_index(evaluator, rates)
    print(ctx.decrypt_integer(secret_key, fees))  # [5 3 0]
    print(ctx.decrypt_integer(secret_key, best))  # 3
    print(ctx.decrypt_integer(secret_key, position))  # 1

    data = fees.to_decrypt_only().dumps()
    ctx.unload_cloud_key(cloud_key)
    result = ctx.load_decrypt_only_integer(
        data, max_bytes=1024**2, expected_batch_shape=(3,),
        expected_bit_width=3, expected_signed=False)
    print(ctx.decrypt_integer(secret_key, result))  # [5 3 0]
```
