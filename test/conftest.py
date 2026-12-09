import pytest

from veyl_tfhe import make_key_pair, DeterministicRNG, Context


_CUDA_DEVICE_AVAILABLE = None


def _has_cuda_device():
    global _CUDA_DEVICE_AVAILABLE
    if _CUDA_DEVICE_AVAILABLE is None:
        try:
            import cupy
            _CUDA_DEVICE_AVAILABLE = cupy.cuda.runtime.getDeviceCount() > 0
        except Exception:
            _CUDA_DEVICE_AVAILABLE = False
    return _CUDA_DEVICE_AVAILABLE


def pytest_collection_modifyitems(config, items):
    gpu_items = [item for item in items
                 if item.get_closest_marker('gpu') or 'thread' in item.fixturenames]
    if gpu_items and not _has_cuda_device():
        skip = pytest.mark.skip(reason="No NVIDIA CUDA device available")
        for item in gpu_items:
            item.add_marker(skip)


@pytest.fixture(scope='module')
def thread():
    if not _has_cuda_device():
        pytest.skip("No NVIDIA CUDA device available")
    from veyl_tfhe.nvidia import NvidiaThread
    thread = NvidiaThread()
    yield thread
    thread.close()


@pytest.fixture(scope='module')
def key_pair(thread):
    return make_key_pair(thread, DeterministicRNG(123), security_profile=None)


@pytest.fixture(scope='module')
def context(thread):
    with Context(thread=thread, enable_memory_pool=True) as context:
        yield context


@pytest.fixture(scope='module')
def context_and_key_pair(context):
    secret_key, cloud_key = context.make_key_pair(security_profile=None)
    return context, secret_key, cloud_key
