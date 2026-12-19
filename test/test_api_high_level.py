import pickle
import random
import io

import numpy
import pytest

import veyl_tfhe

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('make_pair', [False, True], ids=["make keys separately", "make_key_pair"])
def test_context(make_pair):

    size = 32
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]
    reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=True) as ctx:

        if make_pair:
            secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
        else:
            secret_key = ctx.make_secret_key(security_profile=None)
            cloud_key = ctx.make_cloud_key(secret_key)

        ciphertext1 = ctx.encrypt(secret_key, bits1)
        ciphertext2 = ctx.encrypt(secret_key, bits2)

        vm = ctx.make_virtual_machine(cloud_key)
        result = vm.gate_nand(ciphertext1, ciphertext2)
        result_bits = ctx.decrypt(secret_key, result)

        assert all(result_bits == reference)


@pytest.fixture(scope='module', params=[False, True], ids=['to_file', 'to_string'])
def to_file(request):
    return request.param


def test_serialize_secret_key(to_file):

    with veyl_tfhe.Context(api='NVIDIA') as ctx:
        secret_key = ctx.make_secret_key(security_profile=None)

        if to_file:
            file_obj = io.BytesIO()
            secret_key.dump(file_obj)
            file_obj.seek(0)
            secret_key_loaded = ctx.load_secret_key(file_obj)
        else:
            s = secret_key.dumps()
            secret_key_loaded = ctx.load_secret_key(s)

        assert secret_key_loaded == secret_key


def test_serialize_cloud_key(to_file):

    with veyl_tfhe.Context(api='NVIDIA') as ctx:
        secret_key, cloud_key = ctx.make_key_pair(security_profile=None)

        if to_file:
            file_obj = io.BytesIO()
            cloud_key.dump(file_obj)
            file_obj.seek(0)
            cloud_key_loaded = ctx.load_cloud_key(file_obj)
        else:
            s = cloud_key.dumps()
            cloud_key_loaded = ctx.load_cloud_key(s)

        assert cloud_key_loaded == cloud_key


def test_serialize_ciphertext(to_file):

    with veyl_tfhe.Context(api='NVIDIA') as ctx:
        secret_key, cloud_key = ctx.make_key_pair(security_profile=None)

        size = 32
        bits = [random.choice([False, True]) for i in range(size)]
        ciphertext = ctx.encrypt(secret_key, bits)

        if to_file:
            file_obj = io.BytesIO()
            ciphertext.dump(file_obj)
            file_obj.seek(0)
            ciphertext_loaded = ctx.load_ciphertext(file_obj)
        else:
            s = ciphertext.dumps()
            ciphertext_loaded = ctx.load_ciphertext(s)

        assert ciphertext_loaded == ciphertext


@pytest.mark.parametrize('rng_cls', [veyl_tfhe.DeterministicRNG, veyl_tfhe.SecureRNG])
def test_rngs(rng_cls):

    size = 32
    bits1 = [random.choice([False, True]) for i in range(size)]
    bits2 = [random.choice([False, True]) for i in range(size)]
    reference = [not (b1 and b2) for b1, b2 in zip(bits1, bits2)]

    rng = rng_cls()
    with veyl_tfhe.Context(rng=rng, api='NVIDIA', enable_memory_pool=True) as ctx:
        secret_key, cloud_key = ctx.make_key_pair(security_profile=None)

        ciphertext1 = ctx.encrypt(secret_key, bits1)
        ciphertext2 = ctx.encrypt(secret_key, bits2)

        vm = ctx.make_virtual_machine(cloud_key)
        result = vm.gate_nand(ciphertext1, ciphertext2)
        result_bits = ctx.decrypt(secret_key, result)

        assert all(result_bits == reference)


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
    """
    Check that VM gate wrapper chooses the correct shape of the resulting ciphertext to allocate,
    taking into account shapes of all the arguments.
    """

    ctx, secret_key, cloud_key = context_and_key_pair

    bits1 = numpy.random.randint(0, 2, size=(4,)).astype(numpy.bool_)
    bits2 = numpy.random.randint(0, 2, size=(2, 4)).astype(numpy.bool_)
    reference = numpy.logical_not(numpy.logical_and(bits1, bits2))

    ciphertext1 = ctx.encrypt(secret_key, bits1)
    ciphertext2 = ctx.encrypt(secret_key, bits2)


    vm = ctx.make_virtual_machine(cloud_key)
    result = vm.gate_nand(ciphertext1, ciphertext2)
    result_bits = ctx.decrypt(secret_key, result)

    assert (result_bits == reference).all()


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


def test_vm_load_bytes(context_and_key_pair):
    ctx, key, cloud = context_and_key_pair
    ciphertext = ctx.encrypt(key, [True])
    assert ctx.make_virtual_machine(cloud).load_ciphertext(ciphertext.dumps()) == ciphertext
