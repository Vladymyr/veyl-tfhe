import copyreg
import io
import os
import pickle
from types import SimpleNamespace

import numpy
import pytest

from veyl_tfhe import VeylCloudKey, VeylParameters, VeylSecretKey
from veyl_tfhe._serialization import load_array, load_object
from veyl_tfhe.api_low_level import _check_cloud_key
from veyl_tfhe.lwe import LweParams, LweSampleArray

_HOST = SimpleNamespace(to_device=numpy.asarray, nvidia_backend=True)


class _Call:
    """Pickles to a call of ``function`` during loading."""

    def __init__(self, function, *args):
        self.call = function, args

    def __reduce__(self):
        return self.call


def _stream(*objects, protocol=None):
    return io.BytesIO(b''.join(pickle.dumps(item, protocol) for item in objects))


@pytest.mark.parametrize('loader', [VeylSecretKey, VeylCloudKey, LweSampleArray])
@pytest.mark.parametrize('position', [0, 1])
def test_file_cannot_call_functions(loader, position, tmp_path):
    target = tmp_path / 'created'
    params = VeylParameters(security_profile=None)
    header = params.in_out_params if loader is LweSampleArray else params
    objects = [header] * position + [_Call(open, str(target), 'w')]
    with pytest.raises(pickle.UnpicklingError, match='Unexpected type'):
        loader.load(_stream(*objects), _HOST)
    assert not target.exists()


def test_cached_pickle_extension_is_rejected():
    copyreg.add_extension(os.getcwd.__module__, 'getcwd', 240)
    try:
        data = pickle.dumps(os.getcwd)
        assert pickle.loads(data) is os.getcwd  # fills the cache
        with pytest.raises(pickle.UnpicklingError, match='Unexpected type'):
            load_object(io.BytesIO(data))
    finally:
        copyreg.remove_extension(os.getcwd.__module__, 'getcwd', 240)


def test_numpy_noise_values():
    params = VeylParameters(security_profile=None, lwe_noise_stddev=numpy.float32(1e-5))
    key = numpy.zeros(params.in_out_params.size, numpy.int32)
    assert VeylSecretKey.load(_stream(params, params.in_out_params, key), _HOST).params == params


@pytest.mark.parametrize('protocol', range(3, pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize('array', [
    numpy.arange(12, dtype=numpy.int32).reshape(3, 4),
    numpy.asfortranarray(numpy.arange(12, dtype=numpy.uint64).reshape(3, 4)),
    numpy.arange(12, dtype=numpy.float32).reshape(3, 4)[:, ::2],
    numpy.empty((0, 4), numpy.int32),
    numpy.array(7, numpy.int32),
])
def test_array_round_trip(array, protocol):
    loaded = load_array(_stream(array, protocol=protocol), array.dtype)
    numpy.testing.assert_array_equal(loaded, array)
    assert loaded.dtype == array.dtype and loaded.shape == array.shape


def test_array_without_data_is_not_allocated():
    # NumPy would return uninitialized host memory for these calls.
    reconstruct = numpy.empty(1).__reduce__()[0]
    loaded = load_object(_stream(_Call(reconstruct, numpy.ndarray, (1024,), 'i4')))
    assert loaded.size == 0
    with pytest.raises(ValueError, match='Expected a int32 array'):
        load_array(_stream(numpy.ndarray), numpy.int32)
    with pytest.raises(TypeError):
        load_object(_stream(_Call(numpy.ndarray, (1024,), 'i4')))


@pytest.mark.parametrize('value', [
    [1, 2], numpy.zeros(3, numpy.int64), numpy.array([1, None])])
def test_reject_other_arrays(value):
    with pytest.raises(ValueError, match='Expected a int32 array'):
        load_array(_stream(value), numpy.int32)


@pytest.mark.parametrize('change', [
    lambda p: setattr(p, 'ks_decomp_length', 40),
    lambda p: setattr(p, 'tgsw_params', None),
    lambda p: setattr(p.in_out_params, 'size', '500'),
    lambda p: setattr(p.in_out_params, 'min_noise', float('nan')),
    lambda p: setattr(p.tgsw_params.tlwe_params, 'polynomial_degree', 1000),
])
def test_reject_changed_parameters(change):
    params = VeylParameters(security_profile=None)
    change(params)
    with pytest.raises(ValueError):
        VeylSecretKey.load(_stream(params), _HOST)


@pytest.mark.parametrize('params', [
    LweParams(0, 0.1, 0.1), LweParams(True, 0.1, 0.1), LweParams(4, 'x', 0.1), VeylParameters()])
def test_reject_ciphertext_parameters(params):
    arrays = [numpy.zeros((2, 4), numpy.int32), numpy.zeros(2, numpy.int32), numpy.zeros(2, numpy.float32)]
    with pytest.raises(ValueError, match='LweParams'):
        LweSampleArray.load(_stream(params, *arrays), _HOST)


def test_stored_derived_values_are_ignored():
    params = VeylParameters(security_profile=None)
    expected = params.tgsw_params.base_powers.copy()
    params.tgsw_params.base_powers[:] = 0
    key = numpy.zeros(params.in_out_params.size, numpy.int32)
    loaded = VeylSecretKey.load(_stream(params, params.in_out_params, key), _HOST)
    numpy.testing.assert_array_equal(loaded.params.tgsw_params.base_powers, expected)


@pytest.mark.parametrize('part', ['bootstrap', 'keyswitch'])
def test_reject_mismatched_cloud_key(part):
    params = VeylParameters(security_profile=None)
    tgsw, tlwe = params.tgsw_params, params.tgsw_params.tlwe_params
    size = tlwe.mask_size + 1
    shape = [params.in_out_params.size, size, tgsw.decomp_length, size, tlwe.polynomial_degree]
    keyswitch = SimpleNamespace(
        params=params.in_out_params,
        input_size=tlwe.polynomial_degree * tlwe.mask_size,
        decomp_length=params.ks_decomp_length, output_size=params.in_out_params.size)
    bootstrap = SimpleNamespace(
        in_out_params=params.in_out_params,
        tgsw=SimpleNamespace(params=tgsw, storage=SimpleNamespace(shape=shape)))
    _check_cloud_key(params, bootstrap, keyswitch)
    if part == 'bootstrap':
        shape[0] -= 1
    else:
        keyswitch.input_size -= 1
    with pytest.raises(ValueError, match='does not match'):
        _check_cloud_key(params, bootstrap, keyswitch)


@pytest.mark.gpu
def test_swapped_files(context_and_key_pair):
    context, secret_key, cloud_key = context_and_key_pair
    ciphertext = context.encrypt(secret_key, [True])
    for load, data in [
            (context.load_secret_key, cloud_key.dumps()),
            (context.load_cloud_key, secret_key.dumps()),
            (context.load_ciphertext, secret_key.dumps()),
            (context.load_secret_key, ciphertext.dumps())]:
        with pytest.raises(ValueError):
            load(data)
