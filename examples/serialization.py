from pathlib import Path
import random
from tempfile import TemporaryDirectory, TemporaryFile

import veyl_tfhe


def client_prepare(folder, key_file):
    size = 32
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]
    reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        secret_key, cloud_key = ctx.make_key_pair()
        ciphertext1 = ctx.encrypt(secret_key, bits1)
        ciphertext2 = ctx.encrypt(secret_key, bits2)

        secret_key.dump(key_file)

        with (folder / "cloud_key").open("wb") as f:
            cloud_key.dump(f)

        with (folder / "ciphertext1").open("wb") as f:
            ciphertext1.dump(f)

        with (folder / "ciphertext2").open("wb") as f:
            ciphertext2.dump(f)

        return reference


def cloud_process(folder):
    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        with (folder / "cloud_key").open("rb") as f:
            cloud_key = ctx.load_cloud_key(f)

        vm = ctx.make_virtual_machine(cloud_key)

        with (folder / "ciphertext1").open("rb") as f:
            ciphertext1 = vm.load_ciphertext(f)

        with (folder / "ciphertext2").open("rb") as f:
            ciphertext2 = vm.load_ciphertext(f)

        result = vm.gate_nand(ciphertext1, ciphertext2)

        with (folder / "result").open("wb") as f:
            result.dump(f)


def client_verify(folder, key_file, reference):
    with veyl_tfhe.Context(api="NVIDIA", enable_memory_pool=True) as ctx:
        key_file.seek(0)
        secret_key = ctx.load_secret_key(key_file)

        with (folder / "result").open("rb") as f:
            result = ctx.load_ciphertext(f)

        result_bits = ctx.decrypt(secret_key, result)
        assert all(result_bits == reference)


if __name__ == "__main__":
    # Use a private directory for this local demo. Keep the secret key on the client.
    with TemporaryDirectory() as directory, TemporaryFile() as key_file:
        folder = Path(directory)
        reference = client_prepare(folder, key_file)
        cloud_process(folder)
        client_verify(folder, key_file, reference)
