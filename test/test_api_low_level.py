from importlib import metadata
import inspect
import io
import pickle
import random
from types import ModuleType
import typing

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import *
from veyl_tfhe.api_high_level import VirtualMachine
from veyl_tfhe.api_low_level import bool_to_t32, t32_to_bool
from utils import HostThread, saved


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


@pytest.mark.parametrize('to_file', [True, False], ids=['to_file', 'to_string'])
@pytest.mark.parametrize('cls', [VeylSecretKey, VeylCloudKey, LweSampleArray])
def test_save_and_load(thread, key_pair, cls, to_file):
    secret_key, cloud_key = key_pair
    bits = [random.choice([False, True]) for _ in range(32)]
    original = {
        VeylSecretKey: secret_key, VeylCloudKey: cloud_key,
        LweSampleArray: encrypt(thread, DeterministicRNG(), secret_key, bits)}[cls]
    load = cls.load if to_file else cls.loads
    assert load(saved(original, to_file), thread) == original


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


def test_star_import_gives_the_documented_names():
    names = {}
    exec('from veyl_tfhe import *', names)
    names.pop('__builtins__')
    assert sorted(names) == sorted(veyl_tfhe.__all__)
    assert [name for name, value in names.items() if isinstance(value, ModuleType)] == ['integer']


def test_version_comes_from_the_installed_package(monkeypatch):
    monkeypatch.setattr(metadata, 'version', {'veyl-tfhe': '1.2.0rc1'}.__getitem__)
    assert veyl_tfhe.__version__ == '1.2.0rc1'

    def not_installed(name):
        raise metadata.PackageNotFoundError(name)

    monkeypatch.setattr(metadata, 'version', not_installed)
    assert veyl_tfhe.__version__ == 'unknown'
    with pytest.raises(AttributeError, match='gate_an'):
        veyl_tfhe.gate_an


def test_annotations_are_complete_and_need_no_cuda():
    owners = [getattr(veyl_tfhe, name) for name in veyl_tfhe.__all__] + [VirtualMachine]
    owners += [getattr(veyl_tfhe.integer, name) for name in veyl_tfhe.integer.__all__]
    functions = [owner for owner in owners if inspect.isfunction(owner)]
    for owner in filter(inspect.isclass, owners):
        members = [x.fget if isinstance(x, property) else inspect.unwrap(x) for x in vars(owner).values()]
        functions += [x for x in members if inspect.isfunction(x)
                      and (x.__name__ == '__init__' or not x.__name__.startswith('_'))]

    missing = []
    for function in functions:
        hints = typing.get_type_hints(function)
        names = {*inspect.signature(function).parameters, 'return'} - {'self', 'cls'}
        if function.__name__ == '__init__':
            names.remove('return')
        if names - hints.keys():
            missing.append((function.__qualname__, names - hints.keys()))
    assert not missing
