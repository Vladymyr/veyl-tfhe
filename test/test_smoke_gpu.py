import numpy
import pytest

import veyl_tfhe


@pytest.mark.gpu
def test_gpu_smoke_test():
    with veyl_tfhe.Context(api='NVIDIA') as ctx:
        secret, cloud = ctx.make_key_pair()
        vm = ctx.make_virtual_machine(cloud)
        lhs = numpy.array([False, False, True, True])
        rhs = numpy.array([False, True, False, True])
        result = vm.gate_nand(ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs))
        numpy.testing.assert_array_equal(ctx.decrypt(secret, result), ~(lhs & rhs))
