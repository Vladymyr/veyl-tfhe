"""Split a NAND gate across two GPUs with one thread per device.

Requires two CUDA GPUs that support the same transform type because both
workers share one cloud key.
"""

from concurrent.futures import ThreadPoolExecutor

import random
import sys
import veyl_tfhe


def worker(device_id, cloud_key_cpu, ciphertext1_cpu, ciphertext2_cpu):
    """
    The thread worker function.
    Runs a NAND gate over two provided ciphertexts and returns the serialized result.
    """
    print(f"Worker started on device {device_id}")

    with veyl_tfhe.Context(device_id=device_id, api="NVIDIA", enable_memory_pool=True) as ctx:
        cloud_key = ctx.load_cloud_key(cloud_key_cpu)
        ciphertext1 = ctx.load_ciphertext(ciphertext1_cpu)
        ciphertext2 = ctx.load_ciphertext(ciphertext2_cpu)

        vm = ctx.make_virtual_machine(cloud_key)
        result = vm.gate_nand(ciphertext1, ciphertext2)
        result_cpu = result.dumps()

    print(f"Worker finished on device {device_id}")

    return result_cpu


if __name__ == "__main__":

    devices = veyl_tfhe.find_devices()

    if len(devices) < 2:
        print("Multi-GPU example")
        print("-----------------")
        print(f"Requires at least 2 GPU devices; found {len(devices)}.")
        print("Skipping multi-GPU example on single-GPU system.")
        sys.exit(0)

    # This part is identical to the `gate_nand` example:
    # create the key pair and encrypt some data.

    size = 32
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]
    reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        secret_key, cloud_key = ctx.make_key_pair()

        ciphertext1 = ctx.encrypt(secret_key, bits1)
        ciphertext2 = ctx.encrypt(secret_key, bits2)

        # Serialize the cloud key to pass it to child threads.

        ck = cloud_key.dumps()

        # Split ciphertexts into two parts each and serialize them.

        ct1_part1 = ciphertext1[: size // 2].dumps()
        ct1_part2 = ciphertext1[size // 2 :].dumps()
        ct2_part1 = ciphertext2[: size // 2].dumps()
        ct2_part2 = ciphertext2[size // 2 :].dumps()

        # Start two threads each applying NAND gate to their respective parts of the ciphertext.

        with ThreadPoolExecutor(max_workers=2) as pool:
            f1 = pool.submit(worker, devices[0], ck, ct1_part1, ct2_part1)
            f2 = pool.submit(worker, devices[1], ck, ct1_part2, ct2_part2)
            result_part1 = f1.result()
            result_part2 = f2.result()

        result_part1 = ctx.load_ciphertext(result_part1)
        result_part2 = ctx.load_ciphertext(result_part2)

        # Decrypt the results, join and test against the reference

        r1 = ctx.decrypt(secret_key, result_part1)
        r2 = ctx.decrypt(secret_key, result_part2)

    assert r1.tolist() + r2.tolist() == reference
