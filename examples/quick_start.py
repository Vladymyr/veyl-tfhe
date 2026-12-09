#!/usr/bin/env python3
"""Evaluate NAND on encrypted boolean arrays with the NVIDIA backend."""

import numpy as np
import veyl_tfhe


with veyl_tfhe.Context(api="NVIDIA", rng=veyl_tfhe.SecureRNG()) as ctx:
    secret_key, cloud_key = ctx.make_key_pair(security_profile="balanced-128")
    vm = ctx.make_virtual_machine(cloud_key)

    lhs = np.array([True, False, True, False])
    rhs = np.array([True, True, False, False])
    encrypted_lhs = ctx.encrypt(secret_key, lhs)
    encrypted_rhs = ctx.encrypt(secret_key, rhs)
    result = vm.gate_nand(encrypted_lhs, encrypted_rhs)

    decrypted = ctx.decrypt(secret_key, result)
    np.testing.assert_array_equal(decrypted, ~(lhs & rhs))
    print(decrypted)
