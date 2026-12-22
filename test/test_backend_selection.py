from concurrent.futures import ThreadPoolExecutor
import io
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

import veyl_tfhe
import veyl_tfhe.api_high_level as api_module
import veyl_tfhe.tgsw as tgsw_module
from veyl_tfhe.bootstrap import BootstrapKey
from veyl_tfhe.transform_bench import benchmark_fft_ntt
from veyl_tfhe.performance import choose_transform

_REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize('api', [None, 'NVIDIA', 'CUDA', 'nvidia', 'Cuda'])
def test_api_aliases_select_nvidia(monkeypatch, api):
    thread = SimpleNamespace(nvidia_backend=True, close=Mock())
    selected = SimpleNamespace(Thread=SimpleNamespace(create=Mock(return_value=thread)))
    monkeypatch.setattr(api_module, '_get_nvidia_api', lambda: selected)
    with veyl_tfhe.Context(api=api, enable_memory_pool=False) as ctx:
        assert ctx.thread is thread
    thread.close.assert_called_once_with()


def _nvidia_module(device_count):
    module = ModuleType('veyl_tfhe.nvidia')
    module.NvidiaAPI = object
    module.NvidiaRuntime = SimpleNamespace(device_count=device_count)
    return module


@pytest.mark.parametrize('api', [None, 'NVIDIA', 'CUDA'])
def test_missing_device(monkeypatch, api):
    monkeypatch.setitem(sys.modules, 'veyl_tfhe.nvidia', _nvidia_module(lambda: 0))
    with pytest.raises(ValueError, match='No NVIDIA CUDA devices found'):
        veyl_tfhe.Context(api=api)


def test_driver_failure_cause(monkeypatch):
    count = Mock(side_effect=RuntimeError('no driver'))
    monkeypatch.setitem(sys.modules, 'veyl_tfhe.nvidia', _nvidia_module(count))
    with pytest.raises(ValueError, match='No NVIDIA CUDA devices found: no driver'):
        veyl_tfhe.Context()


def test_missing_cuda_packages(monkeypatch):
    count = Mock(side_effect=ModuleNotFoundError("No module named 'cuda'"))
    monkeypatch.setitem(sys.modules, 'veyl_tfhe.nvidia', _nvidia_module(count))
    with pytest.raises(ValueError, match=r"veyl-tfhe\[nvidia\].*No module named 'cuda'"):
        veyl_tfhe.find_devices()


@pytest.mark.parametrize('api', ['OpenCL', 'ocl', 'invalid'])
@pytest.mark.parametrize('source', ['automatic', 'thread', 'device'])
def test_unknown_api_fails_before_device_access(monkeypatch, api, source):
    def fail():
        pytest.fail('Invalid API must fail before device access')

    monkeypatch.setattr(api_module, '_get_nvidia_api', fail)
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


def test_threads_retain_a_shared_key_once(monkeypatch):
    samples = SimpleNamespace(params='shared', storage=SimpleNamespace(data=SimpleNamespace(ptr=1)))
    cloud_key = SimpleNamespace(bootstrap_key=SimpleNamespace(tgsw=samples))
    key = ('shared', 0)
    monkeypatch.setattr(api_module, '_check_transformed', lambda tgsw: None)
    monkeypatch.setattr(tgsw_module, 'is_nvidia_transformed_sample_array', lambda tgsw: True)
    monkeypatch.setattr(tgsw_module, '_import_cupy', lambda: time.sleep(0.1))  # let both threads enter
    monkeypatch.setitem(tgsw_module._NVIDIA_BACKENDS, key, SimpleNamespace(_closed=False, close=lambda: None))
    ctx = veyl_tfhe.Context(
        thread=SimpleNamespace(nvidia_backend=True, device_id=0), enable_memory_pool=False)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(ctx._retain_nvidia_backend, [cloud_key] * 2))
    assert tgsw_module._NVIDIA_BACKEND_REFS[key] == 1
    ctx.close()
    assert key not in tgsw_module._NVIDIA_BACKEND_REFS
    with pytest.raises(RuntimeError, match='closed'):
        ctx._retain_nvidia_backend(cloud_key)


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


@pytest.mark.parametrize('block_cuda, root_exists', [
    (True, False),
    (True, True),
    (False, True),
])
def test_fresh_import_defers_cuda_path_and_backend_modules(block_cuda, root_exists):
    env = {k: v for k, v in os.environ.items() if k not in ('CUDA_PATH', 'CUDA_HOME')}
    script = f"""
import os, pathlib, sys
if {block_cuda!r}:
    sys.modules.update(dict.fromkeys(('cuda', 'cupy', 'cupyx', 'nvmath')))
orig_exists = pathlib.Path.exists
def fake_exists(self):
    if str(self) in ('/usr/local/cuda', '/usr'):
        return {root_exists!r}
    return orig_exists(self)
pathlib.Path.exists = fake_exists
import veyl_tfhe
assert 'CUDA_PATH' not in os.environ, os.environ.get('CUDA_PATH')
assert 'veyl_tfhe.nvidia.tgsw' not in sys.modules
assert 'veyl_tfhe.nvidia._driver' not in sys.modules
"""
    result = subprocess.run(
        [sys.executable, '-c', script],
        cwd=str(_REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr or result.stdout


def test_closed_context_rejects_work_on_borrowed_thread():
    thread = SimpleNamespace(nvidia_backend=True)
    key = SimpleNamespace(params=None, bootstrap_key=SimpleNamespace(tgsw=None))
    with veyl_tfhe.Context(thread=thread, enable_memory_pool=False) as ctx:
        vm = ctx.make_virtual_machine(key)
        gate = vm.gate_not
    for call in (lambda: ctx.make_virtual_machine(key), lambda: ctx.encrypt(None, True),
                 lambda: ctx.make_integer_evaluator(key), lambda: gate(None),
                 lambda: vm.empty_ciphertext(()), lambda: vm.load_ciphertext(b'')):
        with pytest.raises(RuntimeError, match='closed'):
            call()


@pytest.mark.parametrize('name', ['include_devices', 'exclude_devices',
                                  'include_platforms', 'exclude_platforms'])
@pytest.mark.parametrize('value', ['GPU', b'GPU'])
def test_device_filter_requires_sequence_of_names(name, value):
    with pytest.raises(TypeError, match='filter'):
        veyl_tfhe.find_devices(**{name: value})


@pytest.mark.parametrize('blank', ['', '  '])
def test_blank_cuda_settings_use_defaults(monkeypatch, blank):
    from veyl_tfhe._env import env_mode_with_fallback
    from veyl_tfhe.cuda_env import ensure_cuda_path

    monkeypatch.setenv('CUDA_PATH', blank)
    monkeypatch.setenv('CUDA_HOME', '/cuda')
    monkeypatch.setenv('PRIMARY', blank)
    monkeypatch.setenv('FALLBACK', blank)
    assert ensure_cuda_path() == os.environ['CUDA_PATH'] == '/cuda'
    assert env_mode_with_fallback('PRIMARY', 'FALLBACK') == '1'
