"""Device properties shared by workspace allocation and batch planning."""

from functools import lru_cache
import os

from .runtime import NvidiaRuntime


_MIB = 1024**2
_OPTIONAL_CUDA_MODULES = frozenset({'cuda', 'cuda.bindings', 'cuda.bindings.runtime'})


def _cuda_env_key():
    return (os.environ.get('CUDA_PATH'), os.environ.get('CUDA_HOME'))


@lru_cache(maxsize=None)
def _cached_device_info(device_id, cuda_env):
    try:
        return NvidiaRuntime.get_device_info(device_id)
    except (ValueError, RuntimeError):
        return None
    except ModuleNotFoundError as exc:
        if exc.name in _OPTIONAL_CUDA_MODULES:
            return None
        raise


def device_info(device_id):
    return _cached_device_info(device_id, _cuda_env_key())


device_info.cache_clear = _cached_device_info.cache_clear
device_info.cache_info = _cached_device_info.cache_info


def workspace_cache_budget_bytes(device_id=None):
    """Retention budget based on static VRAM, shared by both workspace families."""
    return _cache_budget(
        0 if device_id is None else device_id,
        os.getenv('VEYL_WORKSPACE_CACHE_MB'),
        _cuda_env_key(),
    )


@lru_cache(maxsize=None)
def _cache_budget(device_id, override, cuda_env=None):
    if override is not None:
        try:
            mib = int(override)
        except ValueError:
            mib = -1
        if mib >= 0:
            return mib * _MIB
    device = device_info(device_id)
    total = device.total_global_mem if device else 0
    return min(512 * _MIB, max(64 * _MIB, total // 64))


def monolithic_variant(degree, polynomials, levels, attrs):
    if polynomials != 2 or levels != 2 or attrs.get('MaxThreadsPerBlock', 0) < 512:
        return None
    if degree in (2048, 4096) and attrs.get('MaxSharedMemoryPerBlockOptin', 0) >= 64 * 1024:
        return str(degree)
    if attrs.get('MaxSharedMemoryPerBlock', 0) >= 48 * 1024:
        if degree == 1024:
            return '1024'
        if degree == 2048:
            return '2048_48k'
    return None
