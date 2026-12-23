"""Correct user programs. A type checker must accept every line. CI does not run them."""
import gzip
from typing import Any

import numpy as np

import veyl_tfhe
from veyl_tfhe import integer


def boolean_gates(ctx: veyl_tfhe.Context) -> None:
    secret_key, cloud_key = ctx.make_key_pair()
    lhs = ctx.encrypt(secret_key, [[True, False], [True, True]])
    rhs = ctx.encrypt(secret_key, np.array([True, False]))
    vm = ctx.make_virtual_machine(cloud_key)
    result = vm.gate_nand(lhs, rhs, dest=vm.empty_ciphertext((2, 2)))
    joined = veyl_tfhe.concatenate([result, vm.gate_constant([[1, 0]])], axis=0)
    bits: np.ndarray[Any, np.dtype[np.bool_]] = ctx.decrypt(secret_key, joined[0])
    print(bits, joined.shape[0], secret_key == ctx.load_secret_key(secret_key.dumps()))


def keys_and_files(thread: veyl_tfhe.CpuThread) -> None:
    client = veyl_tfhe.Context(api="CPU", rng=veyl_tfhe.DeterministicRNG(1))
    client = veyl_tfhe.Context(thread=thread)
    secret_key = client.make_secret_key(security_profile="integer-128")
    cloud_key = client.make_cloud_key(secret_key)
    with open("cloud.key", "wb") as file:
        cloud_key.dump(file)
    with gzip.open("cloud.key.gz", "rb") as packed:
        client.load_cloud_key(packed)
    data = client.encrypt_integer(secret_key, 5, bit_width=8).dumps()
    for source in (data, bytearray(data), memoryview(data)):
        client.load_integer(source)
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
    first: integer.BitArray = joined[0]
    numbers: np.ndarray[Any, Any] = ctx.decrypt_integer(secret_key, first)
    print(evaluator, signed, numbers, prices.bit_width)
