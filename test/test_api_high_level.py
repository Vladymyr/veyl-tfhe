import pickle
import random

import numpy
import pytest

import veyl_tfhe
from utils import saved

pytestmark = pytest.mark.gpu


def check_nand(ctx, secret_key, cloud_key, bits1, bits2):
    vm = ctx.make_virtual_machine(cloud_key)
    result = vm.gate_nand(ctx.encrypt(secret_key, bits1), ctx.encrypt(secret_key, bits2))
    numpy.testing.assert_array_equal(
        ctx.decrypt(secret_key, result), ~numpy.logical_and(bits1, bits2))


def random_bits(size=32):
    return [random.choice([False, True]) for _ in range(size)]


@pytest.mark.parametrize('make_pair', [False, True], ids=["make keys separately", "make_key_pair"])
def test_context(make_pair):
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=True) as ctx:
        if make_pair:
            secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
        else:
            secret_key = ctx.make_secret_key(security_profile=None)
            cloud_key = ctx.make_cloud_key(secret_key)
        check_nand(ctx, secret_key, cloud_key, random_bits(), random_bits())


def test_default_settings():
    with veyl_tfhe.Context(api='NVIDIA') as ctx:
        check_nand(ctx, *ctx.make_key_pair(), *numpy.array([[0, 0, 1, 1], [0, 1, 0, 1]], bool))


@pytest.mark.parametrize('to_file', [True, False], ids=['to_file', 'to_string'])
@pytest.mark.parametrize('kind', ['secret_key', 'cloud_key', 'ciphertext'])
def test_save_and_load(context_and_key_pair, kind, to_file):
    ctx, secret_key, cloud_key = context_and_key_pair
    original = {
        'secret_key': secret_key, 'cloud_key': cloud_key,
        'ciphertext': ctx.encrypt(secret_key, random_bits())}[kind]
    assert getattr(ctx, f'load_{kind}')(saved(original, to_file)) == original


@pytest.mark.parametrize('rng_cls', [veyl_tfhe.DeterministicRNG, veyl_tfhe.SecureRNG])
def test_rngs(rng_cls):
    with veyl_tfhe.Context(rng=rng_cls(), api='NVIDIA', enable_memory_pool=True) as ctx:
        check_nand(ctx, *ctx.make_key_pair(security_profile=None), random_bits(), random_bits())


@pytest.mark.parametrize('shape', [(), (0,), (2, 0)], ids=['scalar', 'empty', 'empty-matrix'])
def test_empty_boolean_arrays(context_and_key_pair, shape):
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    bits = numpy.ones(shape, dtype=numpy.bool_)
    for ciphertext in (ctx.encrypt(secret_key, bits), vm.gate_constant(bits)):
        assert ciphertext.shape == shape
        restored = ctx.decrypt(secret_key, ciphertext)
        assert isinstance(restored, numpy.ndarray)
        assert restored.dtype == numpy.bool_
        assert restored.shape == shape
        numpy.testing.assert_array_equal(restored, bits)


def test_vm_gate_constant(context_and_key_pair):
    import cupy

    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)

    for bits in (True, (False, True), [True, False, False, True]):
        result = vm.gate_constant(bits)
        assert result.shape == numpy.shape(bits)
        numpy.testing.assert_array_equal(ctx.decrypt(secret_key, result), bits)

    dest = vm.empty_ciphertext((3, 2))
    assert vm.gate_constant((True, False), dest=dest) is dest
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, dest), [[True, False]] * 3)
    assert vm.gate_constant(False, dest=dest) is dest
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, dest), numpy.zeros((3, 2), dtype=bool))

    with pytest.raises(ValueError, match="destination shape"):
        vm.gate_constant((True,), dest=dest)

    with pytest.raises(TypeError, match="plaintext"):
        vm.gate_constant(dest)
    with pytest.raises(TypeError, match="plaintext"):
        vm.gate_constant(cupy.array([True, False]))


def test_vm_gate_broadcasting(context_and_key_pair):
    """The VM allocates a result with the broadcast shape of the operands."""
    bits1 = numpy.random.randint(0, 2, size=(4,)).astype(numpy.bool_)
    bits2 = numpy.random.randint(0, 2, size=(2, 4)).astype(numpy.bool_)
    check_nand(*context_and_key_pair, bits1, bits2)


def test_pickle_pooled_ciphertext(context_and_key_pair):
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    ct = vm.gate_not(ctx.encrypt(secret_key, [True, False, False]))
    for sample in (ct, ct[::2]):
        restored = pickle.loads(pickle.dumps(sample))
        assert restored == sample
        assert restored._memory_pool is None


def test_encrypt_requires_host_plaintext(context_and_key_pair):
    import cupy

    ctx, key, _ = context_and_key_pair
    ciphertext = ctx.encrypt(key, True)
    for value in (ciphertext, [ciphertext], cupy.asarray([1])):
        with pytest.raises(TypeError, match='plaintext'):
            ctx.encrypt(key, value)


@pytest.mark.parametrize('shape,axis', [((), -1), ((2,), 1), ((2,), -2)])
def test_invalid_roll_axis(context_and_key_pair, shape, axis):
    ctx, key, _ = context_and_key_pair
    with pytest.raises(ValueError, match='axis'):
        ctx.encrypt(key, numpy.ones(shape)).roll(1, axis=axis)


def test_unknown_gate(context_and_key_pair):
    ctx, _, cloud = context_and_key_pair
    assert not hasattr(ctx.make_virtual_machine(cloud), 'gate_unknown')


def test_virtual_machine_has_every_gate():
    names = {name for name in dir(veyl_tfhe) if name.startswith('gate_')}
    vm_names = {name for name in dir(veyl_tfhe.api_high_level.VirtualMachine) if name.startswith('gate_')}
    assert vm_names - {'gate_many'} == names
    assert all(getattr(veyl_tfhe, name).__name__ == name for name in names)


@pytest.mark.parametrize('lanes', [None, '8'])
def test_gate_many(context_and_key_pair, monkeypatch, lanes):
    ctx, key, cloud = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud)
    if lanes:
        monkeypatch.setenv('VEYL_MAX_GATE_LANES', lanes)
    bits_a, bits_b = numpy.array([True, False, True, False]), numpy.array([True, True, False, False])
    a, b = ctx.encrypt(key, bits_a), ctx.encrypt(key, bits_b)
    references = {
        'nand': ~(bits_a & bits_b), 'or': bits_a | bits_b, 'and': bits_a & bits_b,
        'xor': bits_a ^ bits_b, 'xnor': ~(bits_a ^ bits_b), 'nor': ~(bits_a | bits_b),
        'andny': ~bits_a & bits_b, 'andyn': bits_a & ~bits_b,
        'orny': ~bits_a | bits_b, 'oryn': bits_a | ~bits_b}
    results = vm.gate_many([(name, a, b) for name in references])
    for (name, reference), result in zip(references.items(), results, strict=True):
        numpy.testing.assert_array_equal(ctx.decrypt(key, result), reference, err_msg=name)
        single = getattr(vm, f'gate_{name}')(a, b)
        assert (result.a == single.a).all() and (result.b == single.b).all(), name

    with veyl_tfhe.Context(api='CPU') as client:
        host = client.load_ciphertext(a.dumps())
        with pytest.raises(ValueError, match='Operation 1 has a CPU input'):
            vm.gate_many([('and', a, b), ('xor', host, b)])

    # Each mixed-shape result keeps its original broadcast axes.
    wide, scalar, reverse = vm.gate_many([
        ('and', a[:, None], b), ('xor', a[0], b[0]), ('xnor', a[::-1], b)])
    assert (wide.shape, scalar.shape, reverse.shape) == ((4, 4), (), (4,))
    for result in (wide, scalar, reverse):
        assert result._memory_pool is vm.memory_pool
        assert not hasattr(result, '_owner')
    numpy.testing.assert_array_equal(ctx.decrypt(key, wide), bits_a[:, None] & bits_b)
    numpy.testing.assert_array_equal(ctx.decrypt(key, reverse), ~(bits_a[::-1] ^ bits_b))
    numpy.testing.assert_array_equal(ctx.decrypt(key, scalar), bits_a[0] ^ bits_b[0])


def test_evaluation_errors_name_the_mistake(context_and_key_pair):
    ctx, key, cloud = context_and_key_pair
    vm, bits = ctx.make_virtual_machine(cloud), ctx.encrypt(key, [True, False])
    for value in ([True, False], True, numpy.array([True, False])):
        with pytest.raises(TypeError, match='gate_constant'):
            vm.gate_and(bits, value)
    with pytest.raises(TypeError, match='bitwise_gate'):
        vm.gate_not(veyl_tfhe.integer.BitArray.from_boolean_ciphertext(bits, l1_norm=1))
    for make in (ctx.make_virtual_machine, ctx.make_integer_evaluator):
        with pytest.raises(TypeError, match='Expected a VeylCloudKey, got VeylSecretKey'):
            make(key)
    other = veyl_tfhe.integer.BitArray.from_boolean_ciphertext(
        ctx.encrypt(ctx.make_secret_key(security_profile='balanced-128'), [True, False]), l1_norm=1)
    evaluator = ctx.make_integer_evaluator(cloud, allow_unaudited_params=True)
    for call in (lambda: veyl_tfhe.integer.bitwise_not(evaluator, other),
                 lambda: veyl_tfhe.integer.bitwise_and(evaluator, other, other)):
        with pytest.raises(ValueError, match='different profiles'):
            call()


def test_vm_load_bytes(context_and_key_pair):
    ctx, key, cloud = context_and_key_pair
    ciphertext = ctx.encrypt(key, [True])
    assert ctx.make_virtual_machine(cloud).load_ciphertext(ciphertext.dumps()) == ciphertext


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
    operands = ctx.encrypt(secret_key, bits1), ctx.encrypt(secret_key, bits2)
    copies = [operand.copy() for operand in operands]
    result = getattr(vm, f'gate_{gate}')(*operands)
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, result), reference(bits1, bits2))
    assert list(operands) == copies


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


@pytest.mark.parametrize('name', ['gate_nand', 'gate_mux'])
def test_broadcast_gate_reads_aliased_row_once(context_and_key_pair, name):
    ctx, secret, cloud = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud)
    bits = numpy.array([[True, True, False], [True, False, True]])
    dest = ctx.encrypt(secret, bits)[:, ::-1]
    row = dest[0]
    args = (row, row) if name == 'gate_nand' else (row, dest[1], row)
    expected = ~bits[0] if name == 'gate_nand' else bits[0] & bits[1]
    assert getattr(vm, name)(*args, dest=dest) is dest
    numpy.testing.assert_array_equal(ctx.decrypt(secret, dest), numpy.broadcast_to(expected[::-1], bits.shape))


@pytest.mark.parametrize('profile', ['balanced-128', 'conservative-128', 'integer-128'])
def test_compact_evaluation(profile):
    from veyl_tfhe import integer

    with veyl_tfhe.Context() as ctx:
        key, transport = ctx.make_key_pair(security_profile=profile, compact=True)
        cloud = transport.expand(ctx)
        vm = ctx.make_virtual_machine(cloud)
        bits = numpy.array([True, False, False, True])
        fresh = ctx.encrypt(key, bits, compact=True)
        x = fresh.expand(ctx)
        y = vm.load_ciphertext(fresh.dumps())
        vm.gate_nand(x, y, dest=x)
        numpy.testing.assert_array_equal(ctx.decrypt(key, x), ~bits)
        result = vm.gate_mux(y, x, y)
        numpy.testing.assert_array_equal(ctx.decrypt(key, result), numpy.zeros_like(bits))
        numpy.testing.assert_array_equal(ctx.decrypt(key, fresh.expand(ctx)), bits)
        opts = dict(allow_unaudited_params=profile != 'integer-128')
        ev = ctx.make_integer_evaluator(cloud, **opts)
        values = ctx.encrypt_integer(key, [-2, 1], 4, signed=True, compact=True, **opts)
        a = ctx.load_integer(values.dumps())
        total = integer.add(ev, a, values.expand(ctx))
        numpy.testing.assert_array_equal(ctx.decrypt_integer(key, total), [-4, 2])


def test_decrypt_only_gpu_matches_cpu_and_end_to_end():
    from veyl_tfhe import integer

    with veyl_tfhe.Context(api='CPU') as cpu, veyl_tfhe.Context(enable_memory_pool=True) as gpu:
        key, cloud = cpu.make_key_pair(security_profile='integer-128', compact=True)
        gpu_cloud = cloud.expand(gpu)
        vm, ev = gpu.make_virtual_machine(gpu_cloud), gpu.make_integer_evaluator(gpu_cloud)

        # Bitwise gates (including MUX, non-contiguous slice, scalar, empty) -> CPU decrypt.
        bits_a = numpy.array([[True, False, True, False], [False, True, True, True]])
        bits_b = numpy.array([[True, True, False, False], [True, False, True, False]])
        ga = cpu.encrypt(key, bits_a, compact=True).expand(gpu)
        gb = cpu.encrypt(key, bits_b, compact=True).expand(gpu)
        mux_res = vm.gate_mux(ga, gb, vm.gate_nand(ga, gb))
        expected_mux = numpy.where(bits_a, bits_b, ~(bits_a & bits_b))
        gpu_small = mux_res.to_decrypt_only()
        assert gpu_small.dumps() == cpu.load_ciphertext(mux_res.dumps()).to_decrypt_only().dumps()
        assert len(gpu_small.dumps()) < len(mux_res.dumps()) / 2
        numpy.testing.assert_array_equal(
            cpu.decrypt(key, cpu.load_decrypt_only_ciphertext(gpu_small.dumps())), expected_mux)
        slice_small = mux_res[:, ::2].to_decrypt_only()
        assert slice_small.dumps() == cpu.load_ciphertext(mux_res[:, ::2].dumps()).to_decrypt_only().dumps()
        numpy.testing.assert_array_equal(
            cpu.decrypt(key, cpu.load_decrypt_only_ciphertext(slice_small.dumps())), expected_mux[:, ::2])
        assert cpu.decrypt(key, cpu.load_decrypt_only_ciphertext(mux_res[0, 1].to_decrypt_only().dumps())).shape == ()
        assert cpu.decrypt(key, cpu.load_decrypt_only_ciphertext(vm.empty_ciphertext((2, 0)).to_decrypt_only().dumps())).shape == (2, 0)

        # CUDA chunk boundary (> 65535 rows) matches CPU bit-for-bit.
        tiny_key = gpu.make_secret_key(security_profile=None, lwe_dimension=8, tlwe_polynomial_degree=64)
        big_ct = gpu.encrypt(tiny_key, numpy.arange(65537) % 2 == 0)
        assert big_ct.to_decrypt_only().dumps() == cpu.load_ciphertext(big_ct.dumps()).to_decrypt_only().dumps()

        # Integer ops + Batch -> to_decrypt_only -> CPU decrypt.
        x = cpu.encrypt_integer(key, [-10, 25], 8, signed=True, compact=True).expand(gpu)
        y = cpu.encrypt_integer(key, [7, -12], 8, signed=True, compact=True).expand(gpu)
        batch = ev.batch()
        rec_sum, rec_lt = integer.add(batch, x, y), integer.lt(batch, x, y)
        with pytest.raises(TypeError):
            rec_sum.to_decrypt_only()
        total, is_lt = batch.run(rec_sum, rec_lt)
        small_total, small_lt = total.to_decrypt_only(), is_lt.to_decrypt_only()
        assert small_total.dumps() == cpu.load_integer(total.dumps()).to_decrypt_only().dumps()
        numpy.testing.assert_array_equal(
            cpu.decrypt_integer(key, cpu.load_decrypt_only_integer(small_total.dumps())), [-3, 13])
        numpy.testing.assert_array_equal(
            cpu.decrypt(key, cpu.load_decrypt_only_integer(small_lt.dumps())), [True, False])

        # Refusal in GPU VM, evaluator, and batch.
        for call in (
                lambda: vm.gate_nand(gpu_small, ga), lambda: vm.gate_not(ga, dest=gpu_small),
                lambda: vm.gate_constant(True, dest=gpu_small), lambda: integer.add(ev, small_total, x),
                lambda: integer.select(ev, small_lt, x, y), lambda: ev.unpack_bits(small_total),
                lambda: ev.batch().run(small_total)):
            with pytest.raises(TypeError):
                call()
