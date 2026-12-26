#!/usr/bin/env python3
"""Demonstrate the high-level API, low-level API, gates, and serialization."""

import time
import random
import veyl_tfhe
from veyl_tfhe.nvidia import NvidiaAPI, NvidiaRuntime
from veyl_tfhe.memory_management import GPUMemoryPool


def print_banner(title):
    """Print a minimal section heading."""
    print(f"\n{title}")
    print("-" * len(title))


def print_device_info():
    """Display information about available GPU devices."""
    print_banner("Device information")

    devices = veyl_tfhe.find_devices()
    print(f"Available devices: {len(devices)}")

    for i, device in enumerate(devices):
        print(f"Device {i}: {device}")

    for device in devices:
        info = NvidiaRuntime.get_device_info(device.device_id)
        print(f"Device: {info.name}, memory: {info.total_global_mem // (1024 * 1024)} MB")


def demo_high_level_api():
    """Demonstrate the high-level Context/VirtualMachine API."""
    print_banner("High-level API")

    # Generate random test data
    size = 16  # Smaller size for faster demo
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]

    print(f"Input 1: {[int(b) for b in bits1]}")
    print(f"Input 2: {[int(b) for b in bits2]}")

    # Initialize context and create keys
    print("\nInitializing context and generating keys...")
    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        ctx.thread.synchronize()
        start_time = time.perf_counter()
        secret_key, cloud_key = ctx.make_key_pair()
        ctx.thread.synchronize()
        key_time_ms = (time.perf_counter() - start_time) * 1000.0
        print(f"Key generation time: {key_time_ms:.2f} ms")

        # Encrypt data
        print("\nEncrypting inputs...")
        ctx.thread.synchronize()
        start_time = time.perf_counter()
        ciphertext1 = ctx.encrypt(secret_key, bits1)
        ciphertext2 = ctx.encrypt(secret_key, bits2)
        ctx.thread.synchronize()
        encrypt_time_ms = (time.perf_counter() - start_time) * 1000.0
        print(f"Encryption time: {encrypt_time_ms:.2f} ms")

        # Create virtual machine for homomorphic operations
        vm = ctx.make_virtual_machine(cloud_key)

        # Test different gates
        gates_to_test = [
            ("NAND", lambda a, b: vm.gate_nand(a, b), lambda x, y: not (x and y)),
            ("AND", lambda a, b: vm.gate_and(a, b), lambda x, y: x and y),
            ("OR", lambda a, b: vm.gate_or(a, b), lambda x, y: x or y),
            ("XOR", lambda a, b: vm.gate_xor(a, b), lambda x, y: x != y),
        ]

        print("\nEvaluating Boolean gates:")
        for gate_name, gate_func, ref_func in gates_to_test:
            print(f"\n{gate_name} gate:")

            # Perform homomorphic operation
            ctx.thread.synchronize()
            start_time = time.perf_counter()
            result = gate_func(ciphertext1, ciphertext2)
            ctx.thread.synchronize()
            gate_time_ms = (time.perf_counter() - start_time) * 1000.0

            # Decrypt result
            result_bits = ctx.decrypt(secret_key, result)

            # Compute reference
            reference = [ref_func(b1, b2) for b1, b2 in zip(bits1, bits2)]

            # Verify correctness
            success = all(result_bits == reference)
            print(f"  Result:    {[int(b) for b in result_bits]}")
            print(f"  Expected:  {[int(b) for b in reference]}")
            print(f"  Correct:   {success}")
            print(f"  Time:      {gate_time_ms:.2f} ms")
            if not success:
                raise RuntimeError(f"{gate_name} gate verification failed")


def demo_low_level_api():
    """Demonstrate the low-level API."""
    print_banner("Low-level API")

    size = 8  # Small size for demo
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]

    print(f"Input 1: {[int(b) for b in bits1]}")
    print(f"Input 2: {[int(b) for b in bits2]}")

    # Create thread and RNG
    thr = NvidiaAPI.Thread.create(interactive=True)
    rng = veyl_tfhe.SecureRNG()

    # Use the optional library buffer pool
    memory_pool = GPUMemoryPool(thr, pool_size_mb=256, alignment=256, enable_prealloc=True)

    # Generate keys
    print("\nGenerating keys with low-level API...")
    thr.synchronize()
    start_time = time.perf_counter()
    secret_key, cloud_key = veyl_tfhe.make_key_pair(thr, rng)
    thr.synchronize()
    key_time_ms = (time.perf_counter() - start_time) * 1000.0
    print(f"Key generation time: {key_time_ms:.2f} ms")

    # Encrypt
    print("\nEncrypting with low-level API...")
    thr.synchronize()
    start_time = time.perf_counter()
    ciphertext1 = veyl_tfhe.encrypt(thr, rng, secret_key, bits1)
    ciphertext2 = veyl_tfhe.encrypt(thr, rng, secret_key, bits2)
    thr.synchronize()
    encrypt_time_ms = (time.perf_counter() - start_time) * 1000.0
    print(f"Encryption time: {encrypt_time_ms:.2f} ms")

    # Perform NAND gate
    print("\nEvaluating NAND gate...")
    result = veyl_tfhe.empty_ciphertext(thr, cloud_key.params, ciphertext1.shape)
    thr.synchronize()
    start_time = time.perf_counter()
    veyl_tfhe.gate_nand(thr, cloud_key, result, ciphertext1, ciphertext2, memory_pool=memory_pool)
    thr.synchronize()
    gate_time_ms = (time.perf_counter() - start_time) * 1000.0

    # Decrypt
    result_bits = veyl_tfhe.decrypt(thr, secret_key, result)
    reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

    success = all(result_bits == reference)
    print(f"Result:   {[int(b) for b in result_bits]}")
    print(f"Expected: {[int(b) for b in reference]}")
    print(f"Correct:  {success}")
    print(f"Time:     {gate_time_ms:.2f} ms")
    if not success:
        raise RuntimeError("Low-level NAND gate verification failed")


def demo_serialization():
    """Demonstrate serialization capabilities."""
    print_banner("Serialization")

    bits = [True, False, True, False]

    print(f"Original data: {[int(b) for b in bits]}")

    # Create and serialize keys
    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        secret_key, cloud_key = ctx.make_key_pair()

        print("\nSerializing keys and ciphertext...")

        # Test string serialization
        secret_key_str = secret_key.dumps()
        cloud_key_str = cloud_key.dumps()

        ciphertext = ctx.encrypt(secret_key, bits)
        ciphertext_str = ciphertext.dumps()

        print(f"Secret key size: {len(secret_key_str)} bytes")
        print(f"Cloud key size:  {len(cloud_key_str)} bytes")
        print(f"Ciphertext size: {len(ciphertext_str)} bytes")

        # Test deserialization
        print("\nDeserializing and verifying...")
        loaded_secret_key = ctx.load_secret_key(secret_key_str)
        loaded_cloud_key = ctx.load_cloud_key(cloud_key_str)
        loaded_ciphertext = ctx.load_ciphertext(ciphertext_str)

        # Verify the loaded ciphertext decrypts correctly
        decrypted_bits = ctx.decrypt(loaded_secret_key, loaded_ciphertext)
        success = all(decrypted_bits == bits)

        print(f"Decrypted: {[int(b) for b in decrypted_bits]}")
        print(f"Correct:   {success}")
        if not success:
            raise RuntimeError("Serialization verification failed")


def main():
    """Main demonstration function."""
    print("veyl-tfhe feature demonstration")
    print("-------------------------------")

    print_device_info()
    demo_high_level_api()
    demo_low_level_api()
    demo_serialization()

    print_banner("Summary")
    print("All examples completed.")
    print("GPU acceleration active.")
    print("All API checks passed.")


if __name__ == "__main__":
    main()
