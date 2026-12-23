import sys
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


@pytest.fixture
def active_device(monkeypatch):
    from contextlib import contextmanager
    from veyl_tfhe.nvidia import streams

    active = [0]

    @contextmanager
    def device(device_id):
        active.append(device_id)
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setattr(streams.cupy.cuda, 'Device', device)
    return active


def test_primitives_scope_direct_and_helper_launches(monkeypatch, active_device):
    from veyl_tfhe.nvidia import primitives

    prim = primitives.NvidiaKernelPrimitives.__new__(primitives.NvidiaKernelPrimitives)
    prim.device_id = 1
    prim._kernels = SimpleNamespace(combine_mux_lwe=None)
    observed = []

    def lookup(device_id):
        observed.append(active_device[-1])
        return prim

    monkeypatch.setattr(primitives, '_primitives_for_device', lookup)
    monkeypatch.setattr(primitives, '_launch_1d', lambda *args: observed.append(active_device[-1]))
    kwargs = dict(mux_const=0, batch_len=1, input_size=16, stream_ptr=0)
    prim.combine_mux_lwe(None, None, **kwargs)
    primitives.combine_mux_lwe_cuda(None, None, device_id=1, **kwargs)
    assert observed == [1, 1, 1]
    assert active_device == [0]


def test_negacyclic_shift_prepares_on_requested_device(monkeypatch, active_device):
    import numpy
    from veyl_tfhe.nvidia import primitives

    observed = []

    def asarray(source):
        observed.append(active_device[-1])
        return numpy.asarray(source)

    monkeypatch.setattr(primitives.cupy, 'asarray', asarray)
    with pytest.raises(ValueError, match='scalar input'):
        primitives.negacyclic_shift_cuda(None, 0, None, device_id=1)
    assert observed == [1]
    assert active_device == [0]


@pytest.mark.parametrize('error', [0, 1])
def test_runtime_synchronizes_own_device_and_restores_caller(monkeypatch, error):
    from veyl_tfhe.nvidia import runtime

    current = 0
    synced = []

    def switch(device_id):
        nonlocal current
        current = device_id
        return (0,)

    def synchronize():
        synced.append(current)
        return (error,)

    rt = SimpleNamespace(
        cudaGetDeviceCount=lambda: (0, 2), cudaGetDevice=lambda: (0, current),
        cudaSetDevice=switch, cudaDeviceSynchronize=synchronize)
    monkeypatch.setattr(runtime, '_cuda_runtime', lambda: rt)
    target = NvidiaRuntime(1)
    if error:
        with pytest.raises(RuntimeError, match='cudaDeviceSynchronize'):
            target.synchronize()
    else:
        target.synchronize()
    assert synced == [1]
    assert current == 0


@pytest.mark.parametrize('error', [None, RuntimeError('failed')])
def test_blocking_wait_uses_current_stream_and_restores_caller(monkeypatch, active_device, error):
    log = []

    class Event:
        def __init__(self, block=False, disable_timing=False):
            assert block
            log.append(('new', active_device[-1]))

        def synchronize(self):
            log.append(('wait', active_device[-1]))
            if error:
                raise error

    stream = SimpleNamespace(record=lambda event: log.append(('record', active_device[-1])))
    monkeypatch.setattr(thread_module.cupy.cuda, 'Event', Event)
    monkeypatch.setattr(thread_module.cupy.cuda, 'get_current_stream', lambda: stream)
    thread = object.__new__(thread_module.NvidiaThread)
    thread.device_id = 1
    for _ in range(2):
        if error:
            with pytest.raises(RuntimeError, match='failed'):
                thread.wait_current_stream()
        else:
            thread.wait_current_stream()
    assert log == [('new', 1), ('record', 1), ('wait', 1)] * 2
    assert active_device == [0]


def test_runtime_is_imported_on_first_use(monkeypatch):
    from cuda.bindings import runtime as bindings
    from veyl_tfhe.nvidia import runtime

    monkeypatch.delitem(sys.modules, 'cuda.bindings.runtime')
    assert runtime._cuda_runtime() is bindings


def test_bootstrap_key_load_scopes_device(monkeypatch, active_device):
    import io
    import pickle
    from veyl_tfhe.bootstrap import BootstrapKey, _BOOTSTRAP_KEY_FORMAT_MARKER
    from veyl_tfhe.nvidia import NvidiaTransformedTGswSampleArray

    observed = []

    def load(file_obj):
        observed.append(active_device[-1])
        raise EOFError

    monkeypatch.setattr(NvidiaTransformedTGswSampleArray, 'load', load)
    stream = io.BytesIO()
    pickle.dump(None, stream)
    pickle.dump(_BOOTSTRAP_KEY_FORMAT_MARKER + ('nvidia',), stream)
    stream.seek(0)
    with pytest.raises(EOFError):
        BootstrapKey.load(stream, SimpleNamespace(nvidia_backend=True, device_id=1))
    assert observed == [1]
    assert active_device == [0]
