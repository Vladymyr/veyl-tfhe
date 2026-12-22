"""Broadcasting of gate operands of different shapes, and to a larger destination."""

import numpy
import pytest

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('gate, reference', [
    ('nand', lambda a, b: ~(a & b)),
    ('and', numpy.logical_and),
    ('or', numpy.logical_or),
    ('xor', numpy.logical_xor),
], ids=['nand', 'and', 'or', 'xor'])
def test_broadcast_operands(context_and_key_pair, gate, reference):
    # These shapes and values gave wrong results when the kernel misread broadcast indices.
    bits1 = numpy.array([True, False, True, False])
    bits2 = numpy.array([[True, True, False, False], [False, True, False, True]])
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    result = getattr(vm, f'gate_{gate}')(ctx.encrypt(secret_key, bits1), ctx.encrypt(secret_key, bits2))
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, result), reference(bits1, bits2))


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
