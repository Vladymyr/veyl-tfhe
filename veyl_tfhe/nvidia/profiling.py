"""Opt-in CUDA-event profiling for the NVIDIA gate path."""

from contextlib import contextmanager, nullcontext
import os
import time


_enabled = os.getenv('VEYL_NVIDIA_PROFILE', '').lower() in ('1', 'true', 'yes', 'on')
_samples = []
_NULL_CONTEXT = nullcontext()


def set_enabled(enabled: bool):
    global _enabled
    _enabled = bool(enabled)


def enabled() -> bool:
    return _enabled


@contextmanager
def _enabled_stage(name: str, *, launches: int = 0):
    import cupy

    start = cupy.cuda.Event()
    end = cupy.cuda.Event()
    host_start = time.perf_counter()
    start.record()
    try:
        yield
    finally:
        end.record()
        _samples.append((name, start, end, launches, time.perf_counter() - host_start))


def stage(name: str, *, launches: int = 0):
    if not _enabled:
        return _NULL_CONTEXT
    return _enabled_stage(name, launches=launches)


def snapshot(*, reset: bool = False):
    import cupy

    result = []
    for name, start, end, launches, host_seconds in _samples:
        end.synchronize()
        result.append({
            'stage': name,
            'milliseconds': float(cupy.cuda.get_elapsed_time(start, end)),
            'host_milliseconds': host_seconds * 1000.0,
            'launches': launches,
            })
    if reset:
        _samples.clear()
    return result


def clear():
    _samples.clear()
