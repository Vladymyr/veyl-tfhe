from types import SimpleNamespace

import pytest

import veyl_tfhe
from veyl_tfhe.nvidia import NvidiaAPI, NvidiaRuntime
import veyl_tfhe.nvidia.thread as thread_module


@pytest.fixture
def two_nvidia_devices(monkeypatch):
    monkeypatch.setattr(NvidiaRuntime, 'device_count', staticmethod(lambda: 2))
    monkeypatch.setattr(NvidiaRuntime, 'get_device_info', staticmethod(
        lambda device_id: SimpleNamespace(name=('First GPU', 'Second GPU')[device_id])))
    monkeypatch.setattr(thread_module, 'NvidiaThread',
                        lambda device_id=0: SimpleNamespace(device_id=device_id))


@pytest.mark.parametrize('filters, expected', [
    ({}, 0),
    ({'include_devices': ['Second']}, 1),
    ({'exclude_devices': ['First']}, 1),
    ({'include_platforms': ['NVIDIA']}, 0),
    ({'exclude_platforms': ['OpenCL']}, 0),
])
def test_nvidia_context_honors_device_filters(two_nvidia_devices, filters, expected):
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False, **filters) as ctx:
        assert ctx.thread.device_id == expected


@pytest.mark.parametrize('filters', [
    {'include_devices': ['Missing']},
    {'exclude_devices': ['GPU']},
    {'include_platforms': ['OpenCL']},
    {'exclude_platforms': ['NVIDIA']},
])
def test_nvidia_context_rejects_unmatched_filters(two_nvidia_devices, filters):
    with pytest.raises(ValueError, match='No devices found'):
        veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False, **filters)


@pytest.mark.parametrize('answer, expected', [('', 0), ('1', 1)])
def test_nvidia_interactive_selection(two_nvidia_devices, monkeypatch, answer, expected):
    monkeypatch.setattr('builtins.input', lambda prompt: answer)
    assert NvidiaAPI.Thread.create(interactive=True).device_id == expected


@pytest.mark.parametrize('answer', ['-1', '2'])
def test_nvidia_interactive_selection_rejects_invalid_index(two_nvidia_devices, monkeypatch, answer):
    monkeypatch.setattr('builtins.input', lambda prompt: answer)
    with pytest.raises(ValueError, match='Device selection'):
        NvidiaAPI.Thread.create(interactive=True)
