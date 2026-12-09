"""NVIDIA backend. Submodules load on first attribute access, so importing
``veyl_tfhe`` does not require the CUDA extras."""

from importlib import import_module

from ..cuda_env import ensure_cuda_path

ensure_cuda_path()

_EXPORTS = {
    'NvidiaDeviceInfo': 'runtime',
    'NvidiaMemoryInfo': 'runtime',
    'NvidiaRuntime': 'runtime',
    'RingConfig': 'config',
    'recommended_ring_degrees': 'config',
    'CuFFTPlanCache': 'fft',
    'NegacyclicCuFFTMultiplier': 'fft',
    'negacyclic_convolution_reference': 'fft',
    'NegacyclicNTT': 'ntt',
    'CudaFullStackMemoryEstimate': 'planner',
    'CudaFullStackPlan': 'planner',
    'estimate_cuda_fullstack_memory': 'planner',
    'plan_cuda_fullstack': 'planner',
    'supported_fullstack_ring_degrees': 'planner',
    'NvidiaTGswNTT': 'tgsw',
    'NvidiaTransformedTGswSampleArray': 'tgsw',
    'decompose_tlwe_samples': 'tgsw',
    'NvidiaAPI': 'thread',
    'NvidiaDeviceParams': 'thread',
    'NvidiaThread': 'thread',
}

__all__ = sorted([*_EXPORTS, 'ensure_cuda_path'])


def __getattr__(name):
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f'.{module}', __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return __all__
