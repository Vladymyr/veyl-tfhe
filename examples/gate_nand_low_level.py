import random
import veyl_tfhe
from veyl_tfhe.nvidia import NvidiaAPI
from veyl_tfhe.memory_management import GPUMemoryPool

size = 32
bits1 = [random.choice([False, True]) for i in range(size)]
bits2 = [random.choice([False, True]) for i in range(size)]
reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

thr = NvidiaAPI.Thread.create(interactive=True)

# Use the optional library buffer pool
memory_pool = GPUMemoryPool(thr, pool_size_mb=256, alignment=256, enable_prealloc=True)

rng = veyl_tfhe.DeterministicRNG()
secret_key, cloud_key = veyl_tfhe.make_key_pair(thr, rng, security_profile=None)

ciphertext1 = veyl_tfhe.encrypt(thr, rng, secret_key, bits1)
ciphertext2 = veyl_tfhe.encrypt(thr, rng, secret_key, bits2)

result = veyl_tfhe.empty_ciphertext(thr, cloud_key.params, ciphertext1.shape)
veyl_tfhe.gate_nand(thr, cloud_key, result, ciphertext1, ciphertext2, memory_pool=memory_pool)

result_bits = veyl_tfhe.decrypt(thr, secret_key, result)

assert all(result_bits == reference)
