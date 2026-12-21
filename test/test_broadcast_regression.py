#!/usr/bin/env python3

"""
Regression test for the broadcasting computation bug in veyl-tfhe.

This test specifically targets the broadcasting bug where the kernel
fails to compute the correct values when broadcasting shapes (4,) and (2,4).
"""

import numpy
import pytest
import veyl_tfhe

pytestmark = pytest.mark.gpu


def test_broadcast_nand_computation_bug():
    """
    This test specifically targets the broadcasting bug where the kernel
    fails to compute the correct value for broadcasted operations.

    The bug manifests when broadcasting shapes (4,) and (2,4) in NAND operations.
    Multiple elements are computed incorrectly, suggesting an indexing error
    in the GPU kernel's shift operation.
    """
    ctx = veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=True)
    secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
    vm = ctx.make_virtual_machine(cloud_key)

    # Fixed inputs that trigger the bug - use deterministic values
    bits1 = numpy.array([True, False, True, False], dtype=bool)  # shape (4,)
    bits2 = numpy.array([[True, True, False, False],             # shape (2,4)
                        [False, True, False, True]], dtype=bool)

    # Encrypt the inputs
    ct1 = ctx.encrypt(secret_key, bits1)
    ct2 = ctx.encrypt(secret_key, bits2)

    # Perform the broadcasted NAND operation
    result_ct = vm.gate_nand(ct1, ct2)
    result_bits = ctx.decrypt(secret_key, result_ct)

    # Calculate the expected result using NumPy's broadcasting
    expected_bits = numpy.logical_not(numpy.logical_and(bits1, bits2))

    print("\nBroadcast test:")
    print(f"bits1 shape: {bits1.shape}")
    print(f"bits2 shape: {bits2.shape}")
    print(f"Expected result:\n{expected_bits}")
    print(f"Actual result:\n{result_bits}")

    # Check each element individually to identify the pattern
    if not numpy.array_equal(result_bits, expected_bits):
        print("\nElement-by-element comparison:")
        for i in range(expected_bits.shape[0]):
            for j in range(expected_bits.shape[1]):
                expected_val = expected_bits[i, j]
                actual_val = result_bits[i, j]
                status = "ok" if expected_val == actual_val else "fail"
                print(f"  [{i},{j}]: expected={expected_val}, got={actual_val} {status}")

    # The key assertion that will initially fail, then pass after the fix
    assert numpy.array_equal(result_bits, expected_bits), \
        f"Broadcast computation failed\nExpected:\n{expected_bits}\nGot:\n{result_bits}"


def test_broadcast_other_gates():
    """Test other gates to ensure the fix works across all operations."""
    ctx = veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=True)
    secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
    vm = ctx.make_virtual_machine(cloud_key)

    # Same test data
    bits1 = numpy.array([True, False, True, False], dtype=bool)
    bits2 = numpy.array([[True, True, False, False],
                        [False, True, False, True]], dtype=bool)

    ct1 = ctx.encrypt(secret_key, bits1)
    ct2 = ctx.encrypt(secret_key, bits2)

    # Test other binary gates
    gates_to_test = [
        (vm.gate_and, numpy.logical_and),
        (vm.gate_or, numpy.logical_or),
        (vm.gate_xor, numpy.logical_xor),
    ]

    for gate_func, ref_func in gates_to_test:
        result_ct = gate_func(ct1, ct2)
        result_bits = ctx.decrypt(secret_key, result_ct)
        expected_bits = ref_func(bits1, bits2)

        assert numpy.array_equal(result_bits, expected_bits), \
            f"Gate {gate_func.__name__} failed broadcasting test"


if __name__ == "__main__":
    # Run the regression test directly
    print("Running broadcast regression test...")
    test_broadcast_nand_computation_bug()
    test_broadcast_other_gates()
    print("All tests passed.")


@pytest.mark.parametrize('shape', [(3,), (2, 3), (0,)])
@pytest.mark.parametrize('lanes', [None, '1'])
def test_broadcast_to_dest(context_and_key_pair, monkeypatch, shape, lanes):
    ctx, secret_key, cloud_key = context_and_key_pair
    if lanes:
        monkeypatch.setenv('VEYL_MAX_GATE_LANES', lanes)
    vm = ctx.make_virtual_machine(cloud_key)
    true, false = ctx.encrypt(secret_key, [True]), ctx.encrypt(secret_key, [False])
    for name, args, expected in [
            ('gate_not', (true,), False), ('gate_copy', (true,), True),
            ('gate_and', (true, true), True), ('gate_mux', (true, false, true), False)]:
        dest = vm.empty_ciphertext(shape)
        getattr(vm, name)(*args, dest=dest)
        numpy.testing.assert_array_equal(
            ctx.decrypt(secret_key, dest), numpy.full(shape, expected), err_msg=name)
    with pytest.raises(ValueError, match='destination shape'):
        vm.gate_not(vm.empty_ciphertext((2,)), dest=vm.empty_ciphertext((1,)))
