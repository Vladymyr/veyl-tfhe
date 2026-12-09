import io
import pickle
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

import veyl_tfhe
import veyl_tfhe.api_high_level as api_module
from veyl_tfhe.bootstrap import BootstrapKey
from veyl_tfhe.transform_bench import benchmark_fft_ntt
from veyl_tfhe.performance import choose_transform


@pytest.mark.parametrize('api', [None, 'NVIDIA', 'CUDA'])
def test_api_aliases_select_nvidia(monkeypatch, api):
    thread = SimpleNamespace(nvidia_backend=True, close=Mock())
    selected = SimpleNamespace(Thread=SimpleNamespace(create=Mock(return_value=thread)))
    monkeypatch.setattr(api_module, '_get_nvidia_api_if_available', lambda: selected)
    with veyl_tfhe.Context(api=api, enable_memory_pool=False) as ctx:
        assert ctx.thread is thread
    thread.close.assert_called_once_with()


@pytest.mark.parametrize('api', [None, 'NVIDIA', 'CUDA'])
def test_missing_nvidia_raises(monkeypatch, api):
    monkeypatch.setattr(api_module, '_get_nvidia_api_if_available', lambda: None)
    with pytest.raises(ValueError, match='No NVIDIA CUDA devices found'):
        veyl_tfhe.Context(api=api)


@pytest.mark.parametrize('api', ['OpenCL', 'ocl', 'invalid'])
@pytest.mark.parametrize('source', ['automatic', 'thread', 'device'])
def test_unknown_api_fails_before_device_access(monkeypatch, api, source):
    def fail():
        pytest.fail('Invalid API must fail before device access')

    monkeypatch.setattr(api_module, '_get_nvidia_api_if_available', fail)
    options = {'thread': object()} if source == 'thread' else {}
    if source == 'device':
        options['device_id'] = object()
    with pytest.raises(ValueError) as error:
        veyl_tfhe.Context(api=api, **options)
    assert 'Unknown GPU API' in str(error.value)
    with pytest.raises(ValueError):
        veyl_tfhe.find_devices(api=api)


@pytest.mark.parametrize('options', [{'thread': object()}, {'device_id': object()}])
def test_context_rejects_non_nvidia_execution_objects(options):
    with pytest.raises(ValueError, match='Only NVIDIA'):
        veyl_tfhe.Context(**options)


@pytest.mark.parametrize('key_class', [veyl_tfhe.VeylSecretKey, veyl_tfhe.VeylCloudKey])
def test_fft_key_generation_fails_before_allocation(key_class):
    params = veyl_tfhe.VeylParameters(transform_type='FFT', security_profile=None)
    args = [SimpleNamespace(nvidia_backend=True), params, object()]
    if key_class is veyl_tfhe.VeylCloudKey:
        args.append(object())
    with pytest.raises(ValueError, match="Full FHE key generation requires transform_type='NTT'"):
        key_class.from_rng(*args)


@pytest.mark.parametrize('marked', [False, True])
@pytest.mark.parametrize('cloud', [False, True])
def test_unsupported_key_format_fails_before_allocation(marked, cloud):
    params = veyl_tfhe.VeylParameters(security_profile=None)
    stream = io.BytesIO()
    if cloud:
        pickle.dump(params, stream)
    pickle.dump(params.in_out_params, stream)
    pickle.dump(('veyl-tfhe-bootstrap-key', 2, 'cpu') if marked else params.tgsw_params, stream)
    stream.seek(0)
    loader = veyl_tfhe.VeylCloudKey.load if cloud else BootstrapKey.load
    message = "Unknown bootstrap key backend kind" if marked else "Unsupported bootstrap key format"
    with pytest.raises(ValueError, match=message):
        loader(stream, SimpleNamespace(nvidia_backend=True))


@pytest.mark.parametrize('selector', [choose_transform, benchmark_fft_ntt])
def test_transform_tools_reject_opencl(selector):
    with pytest.raises(ValueError, match='Only the NVIDIA CUDA backend'):
        selector(1024, 'opencl')
