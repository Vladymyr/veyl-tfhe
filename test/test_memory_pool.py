"""Unit and GPU integration tests for GPUMemoryPool and keygen_scratch."""

import gc
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import veyl_tfhe.lwe as lwe_module
from veyl_tfhe.api_high_level import Context, find_devices
from veyl_tfhe.lwe import LweParams, LweSampleArray
from veyl_tfhe.memory_management import GPUMemoryPool
from veyl_tfhe.numeric_functions import Torus32
from veyl_tfhe.polynomials import TorusPolynomialArray
from veyl_tfhe.tlwe import TLweParams, TLweSampleArray
from utils import PointerArray


def _mock_buffer(ptr=None):
    buf = MagicMock()
    if ptr is not None:
        buf.data.ptr = ptr
    buf.__getitem__ = MagicMock(return_value=buf)
    buf.view = MagicMock(return_value=buf)
    return buf


class _PointerThread:
    def array(self, shape, dtype):
        return np.empty(shape, dtype=dtype).view(PointerArray)


class TestGPUMemoryPool:
    @pytest.fixture
    def mock_thread(self):
        thread = MagicMock()
        thread.array = MagicMock()
        return thread

    @pytest.fixture
    def memory_pool(self, mock_thread):
        return GPUMemoryPool(mock_thread, pool_size_mb=64, alignment=256, enable_prealloc=False)

    def test_initialization_and_alignment(self, mock_thread, memory_pool):
        default_pool = GPUMemoryPool(mock_thread)
        assert default_pool.pool_size_bytes == 256 * 1024 * 1024
        assert default_pool.alignment == 256 and default_pool.enable_prealloc is True

        custom = GPUMemoryPool(mock_thread, pool_size_mb=128, alignment=512, enable_prealloc=False)
        assert custom.pool_size_bytes == 128 * 1024 * 1024 and custom.alignment == 512 and not custom.enable_prealloc
        assert [memory_pool._align_size(x) for x in (100, 256, 300, 1000)] == [256, 256, 512, 1024]

        mib = 1024 * 1024
        for size, expected in (
                (mib - 1, mib), (mib, mib), (mib + 1, mib + mib // 8), (2 * mib, 2 * mib),
                (1024 * mib + 1, 1152 * mib), (1984 * mib, 2048 * mib)):
            assert memory_pool._align_size(size) == expected

    def test_buffer_allocation_reuse_statistics_and_managed_context(self, memory_pool):
        stats = memory_pool.get_statistics()
        for key in ('allocations', 'deallocations', 'reused_buffers', 'new_buffers',
                    'total_allocated_bytes', 'peak_usage_bytes', 'current_usage_bytes'):
            assert stats[key] == 0

        b1, b2, b3, b4 = _mock_buffer(0x1000), _mock_buffer(0x2000), _mock_buffer(0x3000), _mock_buffer(0x4000)
        memory_pool.thr.array.side_effect = [b1, b2, b3, b4]

        buf1 = memory_pool.get_buffer(8192, dtype=Torus32)
        buf2 = memory_pool.get_buffer(8192, dtype=Torus32)
        memory_pool.return_buffer(buf1)
        memory_pool.return_buffer(buf2)
        _reused1 = memory_pool.get_buffer(8192, dtype=Torus32)
        _reused2 = memory_pool.get_buffer(8192, dtype=Torus32)
        stats = memory_pool.get_statistics()
        assert stats['allocations'] == 4 and stats['new_buffers'] == 2 and stats['reused_buffers'] == 2
        assert stats['deallocations'] == 2 and stats['total_allocated_bytes'] > 0

        # Tiny-slab allocation updates statistics too
        _tiny = memory_pool.get_buffer(1024, dtype=Torus32)
        assert memory_pool.get_statistics()['allocations'] == 5

        # Managed buffer returns on exception
        initial_free = memory_pool.get_statistics()['free_buffers_count']
        with pytest.raises(RuntimeError):
            with memory_pool.create_managed_buffer(8192, dtype=Torus32) as mbuf:
                assert mbuf is b4
                raise RuntimeError("boom")
        assert memory_pool.get_statistics()['free_buffers_count'] == initial_free + 1

    def test_large_request_reuses_a_larger_free_buffer_of_its_size_class(self):
        pool = GPUMemoryPool(_PointerThread(), enable_prealloc=False)
        mib = 1024 * 1024
        big = pool.get_buffer(7 * mib)
        pool.return_buffer(big)
        reused = pool.get_buffer(5 * mib)
        assert np.shares_memory(big, reused) and reused.nbytes == 5 * mib
        assert pool.get_statistics()['current_usage_bytes'] == 7 * mib
        pool.return_buffer(reused)
        assert not np.shares_memory(big, pool.get_buffer(3 * mib))
        assert np.shares_memory(big, pool.get_buffer(7 * mib))

    def test_clear_trims_free_and_preserves_live(self, memory_pool):
        memory_pool.thr.array.side_effect = [_mock_buffer(0x1000), _mock_buffer(0x2000)]
        live_buf = memory_pool.get_buffer(8192, dtype=Torus32)
        memory_pool.return_buffer(memory_pool.get_buffer(8192, dtype=Torus32))
        assert len(memory_pool._all_buffers) == 2 and len(memory_pool._free_buffers) == 1

        memory_pool.clear()
        assert len(memory_pool._free_buffers) == 0 and len(memory_pool._allocated_buffers) == 1
        assert len(memory_pool._all_buffers) == 1

        memory_pool.return_buffer(live_buf)
        memory_pool.clear()
        assert not memory_pool._all_buffers and not memory_pool._free_buffers and not memory_pool._allocated_buffers


def test_pooled_view_and_zero_byte_buffer_isolation():
    thr = _PointerThread()
    pool = GPUMemoryPool(thr, enable_prealloc=False)
    params = LweParams(16, 2**-20, 2**-10)
    with patch.object(lwe_module, 'cupy', np):
        owner = LweSampleArray.empty(thr, params, (2048,), memory_pool=pool)
        owner.b[...] = 7
        view = owner[:1]
        del owner
        gc.collect()
        other = LweSampleArray.empty(thr, params, (2048,), memory_pool=pool)
        other.b[...] = 0
        assert not np.shares_memory(view.b, other.b) and int(view.b[0]) == 7

    pool2 = GPUMemoryPool(_PointerThread(), enable_prealloc=False)
    empty = pool2.get_buffer(0)
    live = pool2.get_buffer(64)
    live[...] = 1
    pool2.return_buffer(empty)
    fresh = pool2.get_buffer(64)
    fresh[...] = 9
    assert not np.shares_memory(live, fresh) and (live == 1).all()


def _cuda_context(enable_memory_pool=True):
    try:
        cuda_devices = find_devices(api='CUDA')
    except Exception:
        pytest.skip("CUDA not available for testing")
    if not cuda_devices:
        pytest.skip("No CUDA devices available for memory pool testing")
    kwargs = {'memory_pool_size_mb': 64} if enable_memory_pool else {}
    return Context(device_id=cuda_devices[0], enable_memory_pool=enable_memory_pool, **kwargs)


def test_context_memory_pool_integration():
    with _cuda_context(enable_memory_pool=False) as no_pool_ctx:
        assert no_pool_ctx.memory_pool is None
        assert no_pool_ctx.get_memory_pool_statistics() is None

    with _cuda_context(enable_memory_pool=True) as ctx:
        assert isinstance(ctx.memory_pool, GPUMemoryPool)
        ctx.print_memory_pool_statistics()
        tlwe_params = TLweParams(1024, 1, 1e-9, 1e-6, 'NTT')
        lwe_params = LweParams(630, 1e-9, 1e-6)
        with ctx.memory_pool.allocation_context():
            _t = TLweSampleArray.empty(ctx.thread, tlwe_params, (4,))
            _l = LweSampleArray.empty(ctx.thread, lwe_params, (4,))
            _p = TorusPolynomialArray.empty(ctx.thread, 1024, (4,))
            _reuse = [TLweSampleArray.empty(ctx.thread, tlwe_params, (2,)) for _ in range(3)]
        assert ctx.get_memory_pool_statistics()['allocations'] > 0


@pytest.mark.gpu
def test_keygen_scratch_releases_temporary_blocks_and_falls_back_on_oom(monkeypatch):
    import cupy
    from veyl_tfhe._keygen import keygen_scratch

    pool = cupy.get_default_memory_pool()
    if cupy.cuda.get_allocator() != pool.malloc or pool.get_limit():
        pytest.skip("Requires CuPy's unlimited default allocator")
    keep = cupy.empty(2048, dtype=cupy.int32)
    reserved = pool.total_bytes()
    with keygen_scratch(cupy):
        temp = cupy.empty(8 * 1024**2, dtype=cupy.uint8)
        assert pool.total_bytes() == reserved
        del temp
    assert cupy.cuda.get_allocator() == pool.malloc and pool.total_bytes() == reserved and keep.size == 2048

    class ExhaustedPool:
        def malloc(self, size):
            raise cupy.cuda.memory.OutOfMemoryError(size, 0, 0)

        def free_all_blocks(self):
            pass

    monkeypatch.setattr(cupy.cuda, 'MemoryPool', ExhaustedPool)
    with keygen_scratch(cupy):
        assert int(cupy.zeros(1024, dtype=cupy.int32).sum()) == 0
    assert cupy.cuda.get_allocator() == pool.malloc


@pytest.mark.parametrize('size', [1024, 128 * 1024])
def test_active_stream_trims_only_completed_buffers(size):
    pool = GPUMemoryPool(_PointerThread(), pool_size_mb=1, enable_prealloc=False)
    stream = MagicMock()
    pool._current_stream = lambda: (stream, 0)
    event = stream.record.return_value
    event.done = False
    pool.return_buffer(pool.get_buffer(1024 * 1024))
    pool.return_buffer(pool.get_buffer(512 * 1024))
    assert pool._retained_bytes == 1536 * 1024

    event.done = True
    buf = pool.get_buffer(size)
    assert pool._retained_bytes <= pool.pool_size_bytes
    pool.return_buffer(buf)


@pytest.mark.gpu
def test_active_stream_reclaims_gate_outputs_after_sync():
    with Context(memory_pool_size_mb=1) as ctx:
        key, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        vm = ctx.make_virtual_machine(cloud)
        pool = ctx.memory_pool
        for size in (128, 256, 512, 1024):
            bits = ctx.encrypt(key, np.zeros(size, dtype=bool))
            result = vm.gate_nand(bits, bits)
            del result
            ctx.thread.synchronize()
            # A single output can exceed the cap until the next pool operation.
            buf = pool.get_buffer(1024)
            assert pool._retained_bytes <= pool.pool_size_bytes
            pool.return_buffer(buf)
