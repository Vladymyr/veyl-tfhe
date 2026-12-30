"""Wrong user code. Each marked line must have an error, and no other line. CI does not run it."""
import numpy as np

import veyl_tfhe
from veyl_tfhe import integer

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
ctx.unload_cloud_key(secret_key)  # type: ignore
ctx.load_ciphertext("bits.bin")  # type: ignore
bits.dump("bits.bin")  # type: ignore
veyl_tfhe.VeylParameters(transform_type="DFT")  # type: ignore
veyl_tfhe.gate_an  # type: ignore

ev = ctx.make_integer_evaluator(cloud_key)
x = ctx.encrypt_integer(secret_key, [1, 2], bit_width=8)
flag = integer.lt(ev, x, 2)
integer.add(ev, 1, 2)  # type: ignore
integer.add(ev, x, "5")  # type: ignore
integer.add_uint(ev, x, 1.5)  # type: ignore
integer.mul(ev, x, [1.5])  # type: ignore
integer.mul(ev, x, np.linspace(0, 1, 3))  # type: ignore
integer.sub(ev, x, np.arange(2) > 0)  # type: ignore
integer.add(x, x, ev)  # type: ignore
integer.lt(ev, x, x, mode="fast")  # type: ignore
integer.mul_uint(ev, x, x, mode="tree")  # type: ignore
integer.select(ev, flag, 1, 0)  # type: ignore
integer.bitwise_and(ev, 1, 2)  # type: ignore
integer.bitwise_gate(ev, "and", 1, 2)  # type: ignore
integer.sum_of(ev, [1, 2])  # type: ignore
integer.shift_left(ev, x, 1.5)  # type: ignore
x.dump("x.bin")  # type: ignore
integer.divide(ev, 10, 2)  # type: ignore
integer.floor_divide(ev, 10, 2)  # type: ignore
integer.lookup(ev, [1.5], x)  # type: ignore
integer.lookup(ev, [1, 2], 1)  # type: ignore
integer.lookup(ev, x, 1.5)  # type: ignore
integer.gt(ev, 1, 2)  # type: ignore
integer.ge(ev, x, x, mode="fast")  # type: ignore
integer.ne(ev, x, "5")  # type: ignore
integer.constant_bit(ev, 1)  # type: ignore
integer.min_of(ev, [1, 2])  # type: ignore
integer.max_of(ev, [1, 2])  # type: ignore
integer.argmin(ev, x, mode="fast")  # type: ignore
integer.argmax(ev, x, mode="fast")  # type: ignore
flag.to_lwe(True)  # type: ignore
ev.batch().run([x])  # type: ignore

packed_key = ctx.make_cloud_key(secret_key, compact=True)
ctx.make_virtual_machine(packed_key)  # type: ignore
packed_bits = ctx.encrypt(secret_key, [True], compact=True)
ctx.decrypt(secret_key, packed_bits)  # type: ignore
packed_bits.shape = (2,)  # type: ignore
ctx.encrypt(secret_key, [True], True)  # type: ignore
packed_ints = ctx.encrypt_integer(secret_key, [1], 4, compact=True)
ctx.decrypt_integer(secret_key, packed_ints)  # type: ignore
packed_ints.expand(ctx, max_bytes="512")  # type: ignore

vm = ctx.make_virtual_machine(cloud_key)
small_bits = bits.to_decrypt_only()
small_ints = x.to_decrypt_only()
vm.gate_nand(small_bits, bits)  # type: ignore
vm.gate_not(bits, dest=small_bits)  # type: ignore
ctx.decrypt_integer(secret_key, small_bits)  # type: ignore
integer.add(ev, small_ints, 1)  # type: ignore
ev.batch().run(small_ints)  # type: ignore
small_bits.shape = (2,)  # type: ignore
ctx.load_decrypt_only_ciphertext("out.bin")  # type: ignore
ctx.load_decrypt_only_integer("out.bin")  # type: ignore
ctx.load_integer(b"", expected_signed="yes")  # type: ignore
ctx.load_ciphertext(b"", expected_shape="1")  # type: ignore
ctx.make_virtual_machine(cloud_key).gate_many([("and", bits)])  # type: ignore
integer.min_with_index(ev, x, axis="first")  # type: ignore
