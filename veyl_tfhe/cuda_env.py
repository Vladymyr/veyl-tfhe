from contextlib import nullcontext
import os
from pathlib import Path


CUDA_API_ID = 'cuda'
_NULL_CONTEXT = nullcontext()
_DEVICE_CONTEXT = None


def ensure_cuda_path() -> str:
    cuda_path = os.environ.get('CUDA_PATH', '').strip() or os.environ.get('CUDA_HOME', '').strip()
    if cuda_path:
        os.environ['CUDA_PATH'] = cuda_path
        return os.environ['CUDA_PATH']

    for candidate in (Path('/usr/local/cuda'), Path('/usr')):
        if candidate.exists():
            os.environ['CUDA_PATH'] = str(candidate)
            return os.environ['CUDA_PATH']

    raise RuntimeError(
        "CUDA_PATH is not set and no common CUDA root was found; "
        "set CUDA_PATH before importing the NVIDIA backend")


def thread_device(thr):
    """Return a scoped CUDA device context for ``thr``, or a no-op context."""
    device_id = getattr(thr, 'device_id', None) if getattr(thr, 'nvidia_backend', False) else None
    if device_id is None:
        return _NULL_CONTEXT
    global _DEVICE_CONTEXT
    if _DEVICE_CONTEXT is None:
        from .nvidia.streams import device_context
        _DEVICE_CONTEXT = device_context
    return _DEVICE_CONTEXT(device_id)
