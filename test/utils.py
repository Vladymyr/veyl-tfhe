from contextlib import nullcontext
import io
from threading import Lock, RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy
import pytest

import veyl_tfhe.transform.ntt_cpu as ntt_cpu


def assert_bit_exact(actual, expected, *, variance_rtol=1e-6, variance_atol=0):
    for field in ('a', 'b', 'current_variances'):
        left, right = (getattr(sample, field).get() for sample in (actual, expected))
        assert left.shape == right.shape, field
        assert left.dtype == right.dtype, field
        if field == 'current_variances':
            # Split-K atomics can accumulate float32 variance in a different order.
            numpy.testing.assert_allclose(left, right, rtol=variance_rtol, atol=variance_atol, err_msg=field)
        else:
            numpy.testing.assert_array_equal(left, right, err_msg=field)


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


def streams_after_current_work():
    """Return two CUDA streams that start after the work submitted so far."""
    import cupy

    ready = cupy.cuda.get_current_stream().record()
    streams = [cupy.cuda.Stream(non_blocking=True) for _ in range(2)]
    for stream in streams:
        stream.wait_event(ready)
    return streams


def random_transformed_key(rng, backend, steps):
    """Return a bootstrap key of ``steps`` rows with random Goldilocks coefficients."""
    import cupy
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    shape = (steps, 2, backend.params.decomp_length, 2, backend.ring.degree)
    coeffs = rng.integers(0, ntt_cpu.GaloisNumber.modulus, size=shape, dtype=numpy.uint64)
    return NvidiaTransformedTGswSampleArray(backend.params, cupy.asarray(coeffs), backend.ring)


def rotation_inputs(rng, batch, steps, degree):
    """Return a random accumulator and rotation powers that start with their extreme values."""
    accum = rng.integers(-2**31, 2**31, size=(batch, 2, degree), dtype=numpy.int32)
    accum[..., :4] = [-2**31, 2**31 - 1, -1, 0]
    powers = rng.integers(0, 2 * degree, size=(batch, steps), dtype=numpy.int32)
    powers[:, :min(steps, 3)] = [0, degree, 2 * degree - 1][:min(steps, 3)]
    return accum, powers


def check_twiddle_tables(tables, degree):
    """Check the range of the Goldilocks tables and the order of the root behind them."""
    modulus = ntt_cpu.GaloisNumber.modulus
    for name in ('forward_twiddles', 'inverse_twiddles'):
        assert tables[name].dtype == numpy.uint64
        assert numpy.all(tables[name] < modulus) and numpy.all(tables[name] > 0)
    psi = int(ntt_cpu.root_of_unity(2 * degree).val)
    assert pow(psi, degree, modulus) == modulus - 1
    assert pow(psi, 2 * degree, modulus) == 1


def compile_offline(source, name, *options):
    """Compile CUDA source without a device. Return the log and, for a compute target, the PTX."""
    nvrtc = pytest.importorskip('cuda.bindings.nvrtc')
    err, prog = nvrtc.nvrtcCreateProgram(source.encode(), name.encode(), 0, [], [])
    assert int(err) == 0
    try:
        (compile_err,) = nvrtc.nvrtcCompileProgram(prog, len(options), [opt.encode() for opt in options])
        _, size = nvrtc.nvrtcGetProgramLogSize(prog)
        log = bytearray(size)
        nvrtc.nvrtcGetProgramLog(prog, log)
        log = log.decode(errors='replace')
        if int(compile_err) != 0:
            pytest.fail(f'NVRTC compile failed ({compile_err}):\n{log}')
        if not any('compute_' in opt for opt in options):
            return log, None
        ptx_err, size = nvrtc.nvrtcGetPTXSize(prog)
        assert int(ptx_err) == 0 and size > 0
        ptx = bytearray(size)
        assert int(nvrtc.nvrtcGetPTX(prog, ptx)[0]) == 0
        return log, bytes(ptx)
    finally:
        nvrtc.nvrtcDestroyProgram(prog)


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
