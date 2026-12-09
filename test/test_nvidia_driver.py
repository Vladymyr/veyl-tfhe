from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veyl_tfhe.nvidia import _driver


@pytest.mark.parametrize('status', [701, _driver.driver.CUresult.CUDA_ERROR_ILLEGAL_ADDRESS])
def test_cuda_driver_error_preserves_status_and_runtime_error_contract(status):
    with pytest.raises(RuntimeError) as caught:
        _driver.check_cuda((status,), 'cuLaunchKernel')
    error = caught.value
    assert isinstance(error, _driver.CudaDriverError)
    assert error.code == int(status)
    assert error.call == 'cuLaunchKernel'
    assert str(error) == f'cuLaunchKernel failed with {status!r}'
    assert _driver.check_cuda((0,), 'success') is None


@pytest.mark.parametrize('failure', [None, 'create', 'compile', 'size', 'ptx', 'module'])
def test_compile_module_releases_program_on_success_and_failure(monkeypatch, failure):
    program = object()
    module = object()
    destroy = Mock(return_value=(0,))
    module_load = Mock(return_value=(int(failure == 'module'), module))
    monkeypatch.setattr(_driver.cupy.cuda, 'Device',
                        lambda device_id: SimpleNamespace(use=lambda: None))
    monkeypatch.setattr(_driver.driver, 'cuInit', lambda flags: (0,))
    monkeypatch.setattr(_driver.driver, 'cuModuleLoadData', module_load)
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcCreateProgram',
                        lambda *args: (int(failure == 'create'), program))
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcCompileProgram',
                        lambda *args: (int(failure == 'compile'),))
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcGetPTXSize',
                        lambda prog: (int(failure == 'size'), 8))
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcGetPTX',
                        lambda *args: (int(failure == 'ptx'),))
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcGetProgramLogSize', lambda prog: (0, 16))

    def read_log(prog, buffer):
        buffer[:] = b'compiler details'
        return (0,)

    monkeypatch.setattr(_driver.nvrtc, 'nvrtcGetProgramLog', read_log)
    monkeypatch.setattr(_driver.nvrtc, 'nvrtcDestroyProgram', destroy)

    if failure is None:
        actual, _ = _driver.compile_module(0, 'compute_75', 'source', 'test.cu')
        assert actual is module
    else:
        with pytest.raises(RuntimeError) as error:
            _driver.compile_module(0, 'compute_75', 'source', 'test.cu')
        calls = {'create': 'nvrtcCreateProgram', 'compile': 'nvrtcCompileProgram',
                 'size': 'nvrtcGetPTXSize', 'ptx': 'nvrtcGetPTX', 'module': 'cuModuleLoadData'}
        assert calls[failure] in str(error.value)
        if failure != 'module':
            assert 'compiler details' in str(error.value)

    if failure == 'create':
        destroy.assert_not_called()
    else:
        destroy.assert_called_once_with(program)
    if failure in ('create', 'compile', 'size', 'ptx'):
        module_load.assert_not_called()


def test_launch_arg_packer_values_and_int32_range():
    import ctypes
    import numpy

    packer = _driver._LaunchArgPacker(capacity=2)
    args = (numpy.int32(-7), numpy.uint64(2**63 + 5), 3, numpy.float32(1.5))
    _, ptrs_addr = packer.pack(args)
    ptrs = (ctypes.c_void_p * len(args)).from_address(ptrs_addr)
    assert ctypes.c_int32.from_address(ptrs[0]).value == -7
    assert ctypes.c_uint64.from_address(ptrs[1]).value == 2**63 + 5
    assert ctypes.c_int32.from_address(ptrs[2]).value == 3
    assert ctypes.c_float.from_address(ptrs[3]).value == 1.5
    for value in (2**31, -2**31 - 1):
        with pytest.raises(OverflowError):
            packer.pack((value,))


@pytest.mark.gpu
def test_backend_builds_before_any_cuda_context():
    # A fresh process has no current CUDA context; compiling and loading kernels
    # must still work without cuModuleLoadData failing with INVALID_CONTEXT.
    import subprocess
    import sys
    code = (
        "from veyl_tfhe.api_low_level import VeylParameters\n"
        "from veyl_tfhe.nvidia import NvidiaTGswNTT\n"
        "NvidiaTGswNTT(VeylParameters(security_profile='balanced-128').tgsw_params).close()\n"
    )
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
