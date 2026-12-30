"""Correct user programs. A type checker must accept every line. CI does not run them."""
import gzip
from typing import Any, Callable

import numpy as np

import veyl_tfhe
from veyl_tfhe import integer


def boolean_gates(ctx: veyl_tfhe.Context) -> None:
    secret_key, cloud_key = ctx.make_key_pair()
    lhs = ctx.encrypt(secret_key, [[True, False], [True, True]])
    rhs = ctx.encrypt(secret_key, np.array([True, False]))
    vm = ctx.make_virtual_machine(cloud_key)
    result = vm.gate_nand(lhs, rhs, dest=vm.empty_ciphertext((2, 2)))
    vm.gate_many([("and", lhs, rhs), ("xor", lhs, rhs)])
    joined = veyl_tfhe.concatenate([result, vm.gate_constant([[1, 0]])], axis=0)
    bits: np.ndarray[Any, np.dtype[np.bool_]] = ctx.decrypt(secret_key, joined[:1])
    print(bits, joined.shape[0], secret_key == ctx.load_secret_key(secret_key.dumps()))


def keys_and_files(thread: veyl_tfhe.CpuThread) -> None:
    client = veyl_tfhe.Context(api="CPU", rng=veyl_tfhe.DeterministicRNG(1))
    client = veyl_tfhe.Context(thread=thread)
    secret_key = client.make_secret_key(security_profile="integer-128")
    secret_key.save_private("secret.bin")
    cloud_key = client.make_cloud_key(secret_key)
    with open("cloud.key", "wb") as file:
        cloud_key.dump(file)
    with gzip.open("cloud.key.gz", "rb") as packed:
        client.load_cloud_key(packed)
    data = client.encrypt_integer(secret_key, 5, bit_width=8).dumps()
    for source in (data, bytearray(data), memoryview(data)):
        client.load_integer(source, max_bytes=2**20, expected_batch_shape=(),
                            expected_bit_width=8, expected_signed=False)
    parameters = veyl_tfhe.VeylParameters(security_profile=None, lwe_dimension=630)
    low_level = veyl_tfhe.make_key_pair(thread, veyl_tfhe.SecureRNG(), security_profile=None)
    print(parameters, low_level[1].params, veyl_tfhe.__version__)


def devices() -> None:
    for device in veyl_tfhe.find_devices(include_devices=["GTX"], exclude_devices=("Tesla",)):
        with veyl_tfhe.Context(device_id=device) as ctx:
            plan = ctx.plan_cuda_fullstack(parameters=veyl_tfhe.VeylParameters())
            print(plan.can_build_keys, plan.recommended_max_batch_size)
            statistics = ctx.get_memory_pool_statistics()
            print(statistics["reused_buffers"] if statistics else None)


def integers(ctx: veyl_tfhe.Context) -> None:
    secret_key, cloud_key = ctx.make_key_pair(security_profile="integer-128")
    evaluator = ctx.make_integer_evaluator(cloud_key)
    prices = ctx.encrypt_integer(secret_key, [250, 10], bit_width=8)
    more = ctx.encrypt_integer(secret_key, [np.int64(1), np.int64(2)], bit_width=8)
    signed = ctx.encrypt_integer(secret_key, np.array([-1, 2]), bit_width=8, signed=True)
    joined: integer.BitArray = veyl_tfhe.concatenate([prices, more])
    first: integer.BitArray = joined[:1]
    numbers: np.ndarray[Any, Any] = ctx.decrypt_integer(secret_key, first)
    print(evaluator, signed, numbers, prices.bit_width)


def operations(
        evaluator: integer.SignedIntegerEvaluator, x: integer.BitArray,
        y: integer.BitArray) -> None:
    results = [
        integer.add(evaluator, x, y), integer.add(evaluator, x, 5), integer.sub(evaluator, 255, x),
        integer.mul(evaluator, x, np.arange(3)), integer.mul(evaluator, a=2, b=x, full=True),
        integer.add_uint(evaluator, x, [[1, 2], [3, 4]]), integer.minimum(evaluator, x, np.uint8(4)),
        integer.lt(evaluator, 100, x, mode="ripple", output_encoding="boolean"),
        integer.gt(evaluator, x, 100, mode="tree"),
        integer.ge(evaluator, 100, x),
        integer.ne(evaluator, x, y, output_encoding="boolean"),
        integer.eq_uint(evaluator, x, np.array([1, 2])),
        integer.max_uint(evaluator, b=x, a=[1, 2]),
        integer.negative(evaluator, x), integer.absolute(evaluator, x),
        integer.bitwise_and(evaluator, x, 0x0F), integer.bitwise_not(evaluator, x),
        integer.bitwise_gate(evaluator, "xor", 1, x),
        integer.cast(evaluator, x, 16, signed=True), integer.shift_left(evaluator, x, 2),
        integer.shift_left(evaluator, x, y), integer.shift_right(evaluator, x, y, output_encoding="boolean"),
        integer.rotate_left(evaluator, x, y), integer.rotate_right(evaluator, x, y, output_encoding="boolean"),
        integer.constant(evaluator, [-1], 8, signed=True), integer.constant_uint(evaluator, 5, 8),
        integer.constant_bit(evaluator, False), integer.constant_bit(evaluator, [True, False], encoding="boolean")]
    joined = integer.concatenate([x, y])
    total: integer.BitArray = integer.sum_of(evaluator, joined)
    low_val: integer.BitArray = integer.min_of(evaluator, joined)
    high_val: integer.BitArray = integer.max_of(evaluator, [x, y], mode="tree")
    low_idx: integer.BitArray = integer.argmin(evaluator, joined, axis=0)
    high_idx: integer.BitArray = integer.argmax(evaluator, [x, y], output_encoding="boolean")
    low_val, low_idx = integer.min_with_index(evaluator, joined)
    high_val, high_idx = integer.max_with_index(evaluator, [x, y])
    print(low_val, high_val, low_idx, high_idx)
    score = integer.weighted_sum(evaluator, [x, y], [3, -1], offset=7)
    over = integer.lt(evaluator, 100, x)
    over_bool = integer.lt(evaluator, 100, x, output_encoding="boolean").to_lwe(require_boolean=True)
    flags = integer.bitwise_and(evaluator, over, np.array([True, False]))
    flags = integer.bitwise_or(evaluator, flags, [True, False])
    capped = integer.select(evaluator, over, if_true=100, if_false=x)
    chosen = integer.select(evaluator, flags, True, over)
    count = integer.count_ones(evaluator, [over, flags])
    waves: int = evaluator.stats["pbs_calls"] + len(evaluator.stats_snapshot()["waves"])
    print(results, total, score, capped, chosen, count, waves, over_bool, integer.any_of(evaluator, over))
    quotient, remainder = integer.divide(evaluator, x, 10)
    eq_q, eq_r = integer.divide(evaluator, x, y)
    pub_q, pub_r = integer.divide(evaluator, 10, y)
    print(quotient, remainder, eq_q, eq_r, pub_q, pub_r,
          integer.floor_divide(evaluator, x, 3), integer.floor_divide(evaluator, x, y),
          integer.floor_divide(evaluator, 10, y),
          integer.lookup(evaluator, [5, -1], x), integer.lookup(evaluator, np.arange(4), x),
          integer.lookup(evaluator, x, y), integer.lookup(evaluator, x, 1),
          integer.lookup(evaluator, x, [0, 1]))
    batch = evaluator.batch()
    price = integer.add(batch, x, y)
    price, low = batch.run(price, integer.lt(batch, price, 100))
    print(price.bit_width, low)


def on_the_cpu() -> None:
    model = integer.PlaintextSignedEvaluator()
    x = model.encrypt_integer([1, 2], 8, signed=True)
    operation: Callable[..., integer.BitArray] = integer.add
    values: np.ndarray[Any, Any] = model.decrypt_integer(operation(model, integer.add(model, x, 1), x))
    print(values.tolist())


def with_context(
        ctx: veyl_tfhe.Context, cloud_key: veyl_tfhe.VeylCloudKey, x: integer.BitArray) -> None:
    with ctx.make_integer_evaluator(cloud_key) as ev:
        print(ctx.load_integer(integer.add(ev, x, x).dumps()))
    ctx.unload_cloud_key(cloud_key)


def compact_files(ctx: veyl_tfhe.Context) -> None:
    key, cloud = ctx.make_key_pair(security_profile="integer-128", compact=True)
    again: veyl_tfhe.CompactCloudKey = ctx.make_cloud_key(key, compact=True)
    ctx.make_virtual_machine(cloud.expand(ctx))
    bits: veyl_tfhe.CompactCiphertext = ctx.encrypt(key, [True], compact=True)
    values: veyl_tfhe.CompactInteger = ctx.encrypt_integer(key, [-2], 4, signed=True, compact=True)
    ctx.decrypt(key, bits.expand(ctx))
    ctx.decrypt_integer(key, values.expand(ctx, max_bytes=1024**3))
    ctx.load_cloud_key(again.dumps(), max_bytes=1024**3)
    print(bits.shape, values.shape)


def decrypt_only_results(ctx: veyl_tfhe.Context) -> None:
    key, cloud = ctx.make_key_pair(security_profile="integer-128")
    vm = ctx.make_virtual_machine(cloud)
    ev = ctx.make_integer_evaluator(cloud)
    bits = vm.gate_nand(ctx.encrypt(key, [True]), ctx.encrypt(key, [False]))
    small_bits: veyl_tfhe.DecryptOnlyCiphertext = bits.to_decrypt_only()
    loaded_bits = ctx.load_decrypt_only_ciphertext(small_bits.dumps(), max_bytes=1024**3)
    out_bits: np.ndarray[Any, np.dtype[np.bool_]] = ctx.decrypt(key, loaded_bits)
    total = integer.add(ev, ctx.encrypt_integer(key, [3], 8), 5)
    small_int: veyl_tfhe.DecryptOnlyInteger = total.to_decrypt_only()
    loaded_int = ctx.load_decrypt_only_integer(small_int.dumps(), max_bytes=1024**3)
    out_int: np.ndarray[Any, Any] = ctx.decrypt_integer(key, loaded_int)
    flag = integer.lt(ev, total, 10).to_decrypt_only()
    out_flag: np.ndarray[Any, np.dtype[np.bool_]] = ctx.decrypt(key, flag)
    print(small_bits.shape, loaded_int.batch_shape, loaded_int.bit_width, loaded_int.signed,
          out_bits, out_int, out_flag)
