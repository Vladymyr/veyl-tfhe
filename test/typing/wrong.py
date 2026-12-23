"""Wrong user code. Each marked line must have an error, and no other line. CI does not run it."""
import veyl_tfhe

ctx = veyl_tfhe.Context()
secret_key, cloud_key = ctx.make_key_pair()
bits = ctx.encrypt(secret_key, [True])
ctx.make_key_pair(security_profile=128)  # type: ignore
ctx.encrypt(secret_key, "yes")  # type: ignore
ctx.encrypt(secret_key, [["yes"]])  # type: ignore
ctx.encrypt_integer(cloud_key, [1], bit_width=8)  # type: ignore
ctx.encrypt_integer(secret_key, [1.5], bit_width=8)  # type: ignore
ctx.encrypt_integer(secret_key, "12", bit_width=8)  # type: ignore
ctx.decrypt_integer(secret_key, bits)  # type: ignore
ctx.make_virtual_machine(secret_key)  # type: ignore
ctx.load_ciphertext("bits.bin")  # type: ignore
bits.dump("bits.bin")  # type: ignore
veyl_tfhe.VeylParameters(transform_type="DFT")  # type: ignore
veyl_tfhe.gate_an  # type: ignore
