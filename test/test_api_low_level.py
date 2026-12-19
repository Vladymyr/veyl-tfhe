import io
import pickle
import random

import numpy
import pytest

from veyl_tfhe import *
from veyl_tfhe.api_high_level import VirtualMachine
from veyl_tfhe.api_low_level import bool_to_t32, t32_to_bool


@pytest.mark.parametrize('bits', [
    numpy.array(False), numpy.array(True),
    numpy.empty((0,), dtype=bool), numpy.empty((2, 0), dtype=bool),
    numpy.array([True, True, False, False])[::2],
])
def test_boolean_phase_round_trip(bits):
    phases = bool_to_t32(bits)
    assert isinstance(phases, numpy.ndarray)
    assert phases.shape == bits.shape
    assert phases.dtype == numpy.int32
    numpy.testing.assert_array_equal(phases, numpy.where(bits, 1 << 29, -(1 << 29)))

    restored = t32_to_bool(phases)
    assert isinstance(restored, numpy.ndarray)
    assert restored.shape == bits.shape
    assert restored.dtype == numpy.bool_
    numpy.testing.assert_array_equal(restored, bits)


@pytest.mark.parametrize('phases', [
    numpy.array([-1, 0, 1], dtype=numpy.int32),
    numpy.empty((0,), dtype=numpy.int32), numpy.empty((2, 0), dtype=numpy.int32),
])
def test_boolean_phase_decision(phases):
    bits = t32_to_bool(phases)
    assert isinstance(bits, numpy.ndarray)
    assert bits.shape == phases.shape
    assert bits.dtype == numpy.bool_
    numpy.testing.assert_array_equal(bits, phases > 0)


@pytest.fixture
def host_vm():
    class HostThread:
        array = staticmethod(numpy.empty)
        to_device = staticmethod(numpy.asarray)

    return VirtualMachine(HostThread(), VeylCloudKey(VeylParameters(), None, None))


@pytest.mark.parametrize('bits, shape', [
    (True, ()),
    (((True, False), (False, True)), (2, 2)),
    ([True, False], (2,)),
])
def test_constant_shape_inference(host_vm, bits, shape):
    result = host_vm.gate_constant(bits)
    assert result.shape == shape
    numpy.testing.assert_array_equal(t32_to_bool(result.b), bits)


def test_constant_destination(host_vm):
    dest = host_vm.empty_ciphertext((3, 2))
    assert host_vm.gate_constant((True, False), dest=dest) is dest
    numpy.testing.assert_array_equal(t32_to_bool(dest.b), [[True, False]] * 3)
    assert host_vm.gate_constant(False, dest=dest) is dest
    assert not t32_to_bool(dest.b).any()
    with pytest.raises(ValueError, match="destination shape"):
        host_vm.gate_constant((True,), dest=dest)


def test_constant_rejects_nonplaintext_before_allocation(host_vm, monkeypatch):
    class DeviceArray:
        __cuda_array_interface__ = {}

        def __array__(self, *args, **kwargs):
            pytest.fail("unexpected host conversion")

    ciphertext = host_vm.gate_constant(True)

    def unexpected_allocation(shape):
        pytest.fail(f"unexpected ciphertext allocation for {shape}")

    monkeypatch.setattr(host_vm, "empty_ciphertext", unexpected_allocation)
    wrapped = numpy.array([ciphertext], dtype=object)
    for value in (ciphertext, [ciphertext], wrapped, DeviceArray(), [DeviceArray()]):
        with pytest.raises(TypeError, match="plaintext"):
            host_vm.gate_constant(value)


def test_constant_requires_value(host_vm):
    with pytest.raises(TypeError):
        host_vm.gate_constant()


@pytest.fixture(scope='module', params=[False, True], ids=['to_file', 'to_string'])
def to_file(request):
    return request.param


def test_serialize_secret_key(thread, key_pair, to_file):
    secret_key, cloud_key = key_pair

    if to_file:
        file_obj = io.BytesIO()
        secret_key.dump(file_obj)
        file_obj.seek(0)
        secret_key_loaded = VeylSecretKey.load(file_obj, thread)
    else:
        s = secret_key.dumps()
        secret_key_loaded = VeylSecretKey.loads(s, thread)

    assert secret_key_loaded == secret_key


def test_serialize_cloud_key(thread, key_pair, to_file):
    secret_key, cloud_key = key_pair

    if to_file:
        file_obj = io.BytesIO()
        cloud_key.dump(file_obj)
        file_obj.seek(0)
        cloud_key_loaded = VeylCloudKey.load(file_obj, thread)
    else:
        s = cloud_key.dumps()
        cloud_key_loaded = VeylCloudKey.loads(s, thread)

    assert cloud_key_loaded == cloud_key


def test_serialize_ciphertext(thread, key_pair, to_file):

    secret_key, cloud_key = key_pair
    size = 32
    rng = DeterministicRNG()
    bits = [random.choice([False, True]) for i in range(size)]
    ciphertext = encrypt(thread, rng, secret_key, bits)

    if to_file:
        file_obj = io.BytesIO()
        ciphertext.dump(file_obj)
        file_obj.seek(0)
        ciphertext_loaded = LweSampleArray.load(file_obj, thread)
    else:
        s = ciphertext.dumps()
        ciphertext_loaded = LweSampleArray.loads(s, thread)

    assert ciphertext_loaded == ciphertext


def test_gate_params(host_vm):
    a = host_vm.empty_ciphertext((2,))
    b = empty_ciphertext(host_vm.thread, VeylParameters(security_profile=None), (2,))
    for gate, args in [(host_vm.gate_not, (b,)), (host_vm.gate_and, (a, b)),
                       (host_vm.gate_mux, (a, b, a))]:
        with pytest.raises(ValueError, match='LWE parameters'):
            gate(*args)
    with pytest.raises(ValueError, match='LWE parameters'):
        host_vm.gate_constant(True, dest=b)
    with pytest.raises(ValueError, match='LWE parameters'):
        host_vm.gate_copy(a, dest=b)


def test_reject_non_key_data(host_vm):
    from veyl_tfhe.lwe import LweKey

    ct = host_vm.gate_constant([True])
    data = pickle.dumps(ct.params) + pickle.dumps(ct.a) + pickle.dumps(ct.b)
    with pytest.raises(ValueError, match='VeylParameters'):
        VeylSecretKey.loads(data, host_vm.thread)
    with pytest.raises(ValueError, match='key array'):
        LweKey.load(io.BytesIO(data), host_vm.thread)
    with pytest.raises(ValueError, match='LweParams'):
        LweKey.load(io.BytesIO(pickle.dumps(host_vm.params)), host_vm.thread)
