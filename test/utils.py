from contextlib import nullcontext
import io
from threading import Lock, RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy

import veyl_tfhe.transform.ntt_cpu as ntt_cpu


class HostThread:
    """Stands for an NVIDIA thread, with arrays in main memory."""

    array = staticmethod(numpy.empty)
    to_device = staticmethod(numpy.asarray)


class PointerArray(numpy.ndarray):
    """Array in main memory with the ``data.ptr`` and ``device`` attributes of a CuPy array."""

    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)

    @property
    def device(self):
        return nullcontext()


def mock_tgsw_backend(*, group_cap, byte_budget=2**30, **attributes):
    """Return a TGSW backend without device resources, with an empty workspace cache."""
    from veyl_tfhe.nvidia.tgsw import NvidiaTGswNTT

    backend = object.__new__(NvidiaTGswNTT)
    vars(backend).update(
        _closed=False, _close_lock=Lock(), _workspace_lock=RLock(),
        _workspace_cache={}, _blind_rotate_workspace_cache={},
        _workspace_group_order=[], _workspace_group_events={}, _retired_workspaces=[],
        _workspace_group_cap=group_cap, _workspace_byte_budget=byte_budget, **attributes)
    return backend


def mock_cuda_graphs(monkeypatch, driver):
    """Let ``driver`` capture and launch CUDA graphs without a device."""
    for name, result in (('cuStreamBeginCapture', (0,)), ('cuStreamEndCapture', (0, 20)),
                         ('cuGraphInstantiate', (0, 21)), ('cuGraphDestroy', (0,)), ('cuGraphLaunch', (0,))):
        monkeypatch.setattr(driver, name, Mock(return_value=result))


def tp_dtype(tp):
    if isinstance(tp, str) and tp == 'ff_number':
        return numpy.uint64
    else:
        return tp


def tp_limits(tp):
    if isinstance(tp, str) and tp == 'ff_number':
        return 0, ntt_cpu.GaloisNumber.modulus
    elif numpy.issubdtype(tp, numpy.integer):
        ii = numpy.iinfo(tp)
        return ii.min, ii.max + 1
    else:
        return -10, 10


def get_test_array(shape, tp, val_range=None):
    dtype = tp_dtype(tp)
    if val_range is None:
        nmin, nmax = tp_limits(tp)
    else:
        nmin, nmax = val_range

    if numpy.issubdtype(dtype, numpy.integer):
        return numpy.random.randint(nmin, nmax, dtype=dtype, size=shape)
    elif numpy.issubdtype(dtype, numpy.floating):
        return numpy.random.uniform(nmin, nmax, size=shape).astype(dtype)
    elif numpy.issubdtype(dtype, numpy.complexfloating):
        return (
            numpy.random.uniform(nmin, nmax, size=shape)
            + 1j * numpy.random.uniform(nmin, nmax, size=shape)).astype(dtype)
    else:
        raise NotImplementedError(dtype)


def errors_allclose(arr1, arr2):
    # Errors are single-precision floats, and implementations of single-float arithmetic
    # tend to give slightly different answer depending on the device.
    # So the default values of `numpy.allclose` are too strict.
    return numpy.allclose(arr1, arr2, rtol=1e-3)


def saved(obj, to_file):
    """Return what ``obj`` writes to a file, rewound, or its bytestring."""
    if not to_file:
        return obj.dumps()
    file_obj = io.BytesIO()
    obj.dump(file_obj)
    file_obj.seek(0)
    return file_obj
