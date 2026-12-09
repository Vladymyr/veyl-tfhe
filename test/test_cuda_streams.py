"""Stream ownership of CUDA gate workspaces, pooled buffers, and graph launches."""

from collections import OrderedDict
from contextlib import nullcontext
import gc
from queue import Queue
from threading import Event, Lock, RLock, Thread, get_native_id
from types import SimpleNamespace
from unittest.mock import Mock
import _thread
import subprocess
import sys
import warnings

import cupy
import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import gates, tgsw as tgsw_api
from veyl_tfhe.memory_management import GPUMemoryPool
from veyl_tfhe.nvidia import streams, tgsw
from veyl_tfhe.tgsw import _nvidia_tgsw_backend


class _MockEvent:
    def __init__(self, *, done=False, on_sync=None):
        self.done = done
        self.sync_calls = 0
        self.record_calls = 0
        self._on_sync = on_sync

    def record(self, stream=None):
        self.record_calls += 1

    def synchronize(self):
        self.sync_calls += 1
        if self._on_sync is not None:
            self._on_sync()
        self.done = True


class _MockBuffer(numpy.ndarray):
    @property
    def data(self):
        return SimpleNamespace(ptr=self.ctypes.data)

    @property
    def device(self):
        return nullcontext()


def _mock_cupy(device_fn=None):
    return SimpleNamespace(
        ndarray=_MockBuffer,
        empty=lambda shape, dtype: numpy.empty(shape, dtype).view(_MockBuffer),
        zeros=lambda shape, dtype: numpy.zeros(shape, dtype).view(_MockBuffer),
        arange=lambda n, dtype: numpy.arange(n, dtype=dtype).view(_MockBuffer),
        uint64=numpy.uint64, uint32=numpy.uint32, int32=numpy.int32, int64=numpy.int64,
        cuda=SimpleNamespace(
            Device=device_fn or (lambda _: nullcontext()),
            get_current_stream=lambda: 'stream'))


def _new_mock_backend(group_cap=2, byte_budget=2**30):
    backend = object.__new__(tgsw.NvidiaTGswNTT)
    backend.params = veyl_tfhe.VeylParameters(security_profile=None).tgsw_params
    backend._workspace_lock = RLock()
    backend._close_lock = Lock()
    backend._workspace_cache = {}
    backend._blind_rotate_workspace_cache = {}
    backend._workspace_group_order = []
    backend._workspace_group_events = {}
    backend._retired_workspaces = []
    backend._workspace_group_cap = group_cap
    backend._workspace_byte_budget = byte_budget
    backend._monolithic_blind_rotate_variant = '1024'
    backend._coop_1024_tile_batch = 4
    backend._device_id = 0
    backend._closed = False
    return backend


def test_stream_key_device_and_ptds_native_thread_identity(monkeypatch):
    current_device = 0
    monkeypatch.setattr(cupy.cuda.runtime, 'getDevice', lambda: current_device)

    stream = cupy.cuda.Stream.null
    monkeypatch.setattr(cupy.cuda, 'get_current_stream', lambda: stream)
    null_dev0 = streams.current_stream_key()
    current_device = 1
    null_dev1 = streams.current_stream_key()
    assert null_dev0 != null_dev1 and null_dev0.device_id == 0 and null_dev1.device_id == 1

    stream = cupy.cuda.Stream.ptds
    current_device = 0
    main_first = streams.current_stream_key()
    assert main_first == streams.current_stream_key() and main_first.kind == 'ptds'

    def probe(result):
        finished = _thread._set_sentinel()
        finished.acquire()
        first = streams.current_stream_key()
        assert first == streams.current_stream_key()
        result.put((finished, get_native_id(), first))

    seen_keys = {main_first}
    for _ in range(16):
        result = Queue()
        _thread.start_new_thread(probe, (result,))
        finished, _native_id, key = result.get(timeout=3)
        assert finished.acquire(timeout=3) and key not in seen_keys
        seen_keys.add(key)


def test_borrowed_external_stream_isolated_and_retired_by_event(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        old = cupy.cuda.ExternalStream(100, 0)
        recycled = cupy.cuda.ExternalStream(100, 0)
    assert old == recycled and old is not recycled

    with monkeypatch.context() as mp:
        mp.setattr(cupy.cuda, 'get_current_stream', lambda: old)
        first = streams.current_stream_key()
        mp.setattr(cupy.cuda, 'get_current_stream', lambda: recycled)
        second = streams.current_stream_key()
    assert first != second and streams.is_stream_alive(first) and streams.is_stream_alive(second)

    backend = _new_mock_backend(group_cap=1)
    destroyed = []
    backend._destroy_graph_state = destroyed.append
    monkeypatch.setattr(tgsw, 'cupy', _mock_cupy())
    current_key = first
    monkeypatch.setattr(tgsw, 'current_stream_key', lambda _dev=None: current_key)
    ws_old = backend._workspace(4, slot=0, power_count=3)
    graph_old = object()
    ws_old.blind_rotate_graph_states[(42, 'test')] = graph_old
    ev_old = _MockEvent(done=False)
    backend._workspace_group_events[(False, first, 4, 3)] = ev_old

    del old
    gc.collect()
    assert not streams.is_stream_alive(first)

    current_key = second
    ws_recycled = backend._workspace(4, slot=0, power_count=3)
    assert ws_recycled is not ws_old and destroyed == [] and len(backend._retired_workspaces) == 1

    ev_old.done = True
    backend._reap_retired_workspaces()
    assert destroyed == [graph_old] and backend._retired_workspaces == []


@pytest.mark.parametrize('factory_name,ptds', [('_workspace', False), ('_blind_rotate_workspace', True)])
def test_workspace_event_retirement_deadlock_free_and_byte_accounted(monkeypatch, factory_name, ptds):
    backend = _new_mock_backend(group_cap=1)
    destroyed, device_syncs = [], []
    backend._destroy_graph_state = destroyed.append

    class DeviceCtx:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def synchronize(self):
            device_syncs.append('device')

    monkeypatch.setattr(tgsw, 'cupy', _mock_cupy(lambda _: DeviceCtx()))
    key_a = streams.StreamKey(0, 'ptds' if ptds else 'stream', 1001)
    key_b = streams.StreamKey(0, 'stream', 1002)
    current_key = key_a
    monkeypatch.setattr(tgsw, 'current_stream_key', lambda _dev=None: current_key)

    factory = getattr(backend, factory_name)
    is_br = factory_name == '_blind_rotate_workspace'
    a = [factory(4, slot=i, power_count=3) for i in range(2)]
    graph = object()
    a[0].blind_rotate_graph_states[(42, 'test')] = graph
    assert factory(4, power_count=3) is a[0]

    ev_a = _MockEvent(done=False)
    backend._workspace_group_events[(is_br, key_a, 4, 3)] = ev_a
    bytes_a = backend._cached_workspace_bytes()
    assert bytes_a > 0

    current_key = key_b
    finished, b_workspaces = Event(), []

    @tgsw._with_workspace_lock
    def submit_b(b):
        b_workspaces.extend(getattr(b, factory_name)(4, slot=i, power_count=3) for i in range(2))
        finished.set()

    worker = Thread(target=submit_b, args=(backend,))
    worker.start()
    worker.join(timeout=2.0)
    assert finished.is_set() and not worker.is_alive() and device_syncs == [] and ev_a.sync_calls == 0
    assert len(backend._workspace_group_order) == 1 and len(backend._retired_workspaces) == 1
    assert destroyed == [] and backend._cached_workspace_bytes() > bytes_a
    for left, right in zip(a, b_workspaces):
        assert not numpy.shares_memory(left.accum_view, right.accum_view)
        assert not numpy.shares_memory(left.powers, right.powers)
        assert right.blind_rotate_graph_states == {}

    ev_a.done = True
    assert factory(4, power_count=3) is b_workspaces[0]
    assert destroyed == [graph] and backend._retired_workspaces == []
    assert backend._cached_workspace_bytes() == bytes_a

    ev_b = _MockEvent(done=False)
    backend._workspace_group_events[(is_br, key_b, 4, 3)] = ev_b
    backend.close()
    assert ev_b.sync_calls == 1 and device_syncs == []


def test_explicit_device_selection_scopes_transform_and_gate(monkeypatch):
    from veyl_tfhe.api_high_level import VirtualMachine

    current, calls = 0, []

    class Device:
        def __init__(self, device):
            self.device = device

        def __enter__(self):
            nonlocal current
            self.prior, current = current, self.device
            return self

        def __exit__(self, *exc):
            nonlocal current
            current = self.prior

    class Backend:
        _closed = False

        def __init__(self, params, device_id):
            calls.append(('init', current, device_id))
            self.device_id = device_id

        def transform_samples(self, coeffs, return_device):
            calls.append(('transform', current, self.device_id))
            return 'transformed'

    source = SimpleNamespace(params='mock-tgsw-params', samples=SimpleNamespace(
        a=SimpleNamespace(coeffs=numpy.zeros(1, dtype=numpy.int32))))
    monkeypatch.setattr(cupy.cuda, 'Device', Device)
    monkeypatch.setattr(cupy.cuda.runtime, 'getDevice', lambda: current)
    monkeypatch.setattr(tgsw_api, '_NVIDIA_BACKENDS', OrderedDict())
    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', Backend)
    monkeypatch.setattr(tgsw_api, 'nvidia_tgsw_available', lambda: True)

    for _ in range(2):
        assert tgsw_api.nvidia_transform_tgsw_samples(source, device_id=1) == 'transformed'
        assert current == 0
    assert calls == [('init', 1, 1), ('transform', 1, 1), ('transform', 1, 1)]

    # Dead idle streams are reclaimed by GPUMemoryPool._reap_and_reclaim.
    pool = GPUMemoryPool(
        SimpleNamespace(array=lambda size, dtype: numpy.empty(size, dtype).view(_MockBuffer)),
        enable_prealloc=False, max_cached_streams=8)
    dead_owner = (object(), None)
    monkeypatch.setattr(pool, '_current_stream', lambda: dead_owner)
    pool.return_buffer(pool.get_buffer(8192))
    monkeypatch.setattr(pool, '_is_stream_alive', lambda o: o is not dead_owner)
    live_owner = (object(), None)
    monkeypatch.setattr(pool, '_current_stream', lambda: live_owner)
    pool.return_buffer(pool.get_buffer(8192))
    assert dead_owner not in pool._stream_state and live_owner in pool._stream_state

    gate_devices = []
    monkeypatch.setattr(gates, 'gate_copy', lambda thr, ck, dest, src, memory_pool=None: gate_devices.append(current))
    vm = VirtualMachine(SimpleNamespace(nvidia_backend=True, device_id=1),
                        SimpleNamespace(params='params'), memory_pool=None)
    dest_stub = SimpleNamespace(shape=(2,))
    vm.gate_copy(dest_stub, dest=dest_stub)
    assert gate_devices == [1] and current == 0


def test_goldilocks_layout_fences_only_on_transition(monkeypatch):
    actions = []

    class Stream:
        def wait_event(self, event):
            actions.append(('wait', self, event))

    class Device(nullcontext):
        id = 0

        def synchronize(self):
            pytest.fail('A fourth, unrelated stream is waiting for host submission')

    class KeyStorage(_MockBuffer):
        device = Device()

    a, b, c = Stream(), Stream(), Stream()
    current = a
    monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(
        ndarray=KeyStorage, uint64=numpy.uint64, copyto=numpy.copyto, asarray=numpy.asarray,
        cuda=SimpleNamespace(get_current_stream=lambda: current)))

    def record(stream, event=None):
        event = event or _MockEvent()
        actions.append(('record', stream, event))
        return event

    monkeypatch.setattr(tgsw, 'record_stream_event', record)
    monkeypatch.setattr(tgsw, 'convert_key_layout',
                        lambda storage, fused: actions.append(('convert', current, fused)))
    storage = numpy.ones((2, 8), numpy.uint64).view(KeyStorage)
    key = tgsw.NvidiaTransformedTGswSampleArray(None, storage, None, owned=True)
    ready = actions[-1][-1]
    key.copy_natural_row(numpy.empty(8, numpy.uint64), 0)
    reader = actions[-1][-1]
    actions.clear()
    current = b
    key.set_layout(True)
    converted = actions[-1][-1]
    assert actions == [('wait', b, ready), ('wait', b, reader), ('convert', b, True), ('record', b, converted)]
    actions.clear()
    key.set_layout(True)
    assert actions == []
    current = c
    with key._read_layout():
        actions.append(('launch', c))
    last_read = actions[-1][-1]
    assert actions == [('wait', c, converted), ('launch', c), ('record', c, last_read)]
    actions.clear()
    current = b
    key.set_layout(False)
    assert actions == [('wait', b, last_read), ('convert', b, False), ('record', b, converted)]
    monkeypatch.setattr(tgsw, 'record_stream_event', Mock(side_effect=RuntimeError('record')))
    with pytest.raises(RuntimeError, match='record'):
        key.set_layout(True)
    with pytest.raises(RuntimeError, match='unavailable'):
        key.set_layout(False)


def test_pool_reclaims_idle_streams_and_bounds_storage(monkeypatch):
    alloc = lambda size, dtype: numpy.empty(size, dtype).view(_MockBuffer)
    pool = GPUMemoryPool(SimpleNamespace(array=alloc), enable_prealloc=False, max_cached_streams=8)
    owner = None
    monkeypatch.setattr(pool, '_current_stream', lambda: owner)
    for _ in range(64):
        owner = (object(), None)
        for size in (64, 8192):
            pool.return_buffer(pool.get_buffer(size))
    stats = pool.get_statistics()
    assert stats['current_usage_bytes'] == 0
    assert len(pool._tiny_slabs) <= 8 and len(pool._all_buffers) <= 8
    assert stats['total_allocated_bytes'] <= 8 * (256 * 1024 + 8192)

    events = []

    def fake_record(stream=None, event=None):
        ev = _MockEvent(done=False) if event is None else event
        ev.done = False
        events.append(ev)
        return ev

    class _NoOpDevice(nullcontext):
        def __init__(self, _dev=0):
            super().__init__(self)

        def synchronize(self):
            pass

    monkeypatch.setattr(cupy.cuda, 'Device', _NoOpDevice)
    monkeypatch.setattr(streams, 'record_stream_event', fake_record)
    nv_pool = GPUMemoryPool(
        SimpleNamespace(array=alloc, nvidia_backend=True, device_id=0),
        enable_prealloc=False, max_cached_streams=8)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', DeprecationWarning)
            s1, s2 = cupy.cuda.ExternalStream(201, 0), cupy.cuda.ExternalStream(202, 0)
        current_stream = s1
        monkeypatch.setattr(cupy.cuda, 'get_current_stream', lambda: current_stream)
        for size in (64, 8192):
            nv_pool.return_buffer(nv_pool.get_buffer(size))
        ev_s1 = events[-1]
        assert not ev_s1.done

        del s1
        gc.collect()
        current_stream = s2
        nv_pool.return_buffer(nv_pool.get_buffer(8192))
        assert len(nv_pool._tiny_slabs) == 1

        ev_s1.done = True
        stats = nv_pool.get_statistics()
        assert len(nv_pool._tiny_slabs) == 0 and stats['total_allocated_bytes'] == 8192
    finally:
        nv_pool.clear()


@pytest.mark.gpu
@pytest.mark.parametrize('cooperative', [False, True])
def test_two_vms_interleaved_stream_gates(monkeypatch, cooperative):
    import veyl_tfhe.bootstrap as bootstrap

    monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', str(int(cooperative)))
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
    with veyl_tfhe.Context() as ctx:
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        backend = _nvidia_tgsw_backend(cloud.bootstrap_key.tgsw.params, ctx.thread.device_id)
        if cooperative and 'coop' not in backend._blind_rotate_variant(4):
            pytest.skip('Requires cooperative rotation at batch four')
        vm_a, vm_b = (ctx.make_virtual_machine(cloud) for _ in range(2))
        sa, sb = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))
        x = numpy.array([False, True, False, True])
        y = numpy.array([False, False, True, True])
        a, b = ctx.encrypt(secret, x), ctx.encrypt(secret, y)
        ready = cupy.cuda.get_current_stream().record()
        sa.wait_event(ready)
        sb.wait_event(ready)

        outputs = []
        keyswitch = bootstrap.lwe_keyswitch

        def keyswitch_after_b(*args):
            if cupy.cuda.get_current_stream() == sa and not outputs:
                rotated = sa.record()
                with sb:
                    sb.wait_event(rotated)
                    outputs.append((vm_b.gate_and(a, b), x & y))
                    other_done = sb.record()
                sa.wait_event(other_done)
            return keyswitch(*args)

        monkeypatch.setattr(bootstrap, 'lwe_keyswitch', keyswitch_after_b)
        with sa:
            outputs.append((vm_a.gate_nand(a, b), ~(x & y)))
        for _ in range(3):
            with sb:
                outputs.append((vm_b.gate_xor(a, b), x ^ y))
            with sa:
                outputs.append((vm_a.gate_nor(a, b), ~(x | y)))
        sa.synchronize()
        sb.synchronize()
        if cooperative:
            assert backend._last_blind_rotate_mode == 'cooperative'
        assert len(outputs) == 8
        for result, expected in outputs:
            numpy.testing.assert_array_equal(ctx.decrypt(secret, result), expected)


@pytest.mark.gpu
def test_gpu_pooled_destination_not_overwritten_by_foreign_stream():
    with veyl_tfhe.Context() as ctx:
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        vm_a, vm_b = (ctx.make_virtual_machine(cloud) for _ in range(2))
        sa, sb = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))
        rng = numpy.random.default_rng(7)
        x = rng.integers(0, 2, size=(32,), dtype=bool)
        y = rng.integers(0, 2, size=(32,), dtype=bool)
        a, b = ctx.encrypt(secret, x), ctx.encrypt(secret, y)
        vm_a.gate_nand(a, b)
        cupy.cuda.Device().synchronize()
        ready = cupy.cuda.get_current_stream().record()
        sa.wait_event(ready)
        sb.wait_event(ready)

        with sa:
            old = vm_a.empty_ciphertext((32,))
            old_a_ptr, old_b_ptr = int(old.a.data.ptr), int(old.b.data.ptr)
            view = old[:]
            del old
            handoff = sa.record()

        b_paused, release_b = Event(), Event()
        try:
            with sb:
                sb.wait_event(handoff)
                sb.launch_host_func(lambda _arg: (b_paused.set(), release_b.wait(timeout=10.0)), None)
                assert b_paused.wait(timeout=5.0)
                vm_b.gate_and(a, b, dest=view)

            with sa:
                del view
                gc.collect()
                out_a = vm_a.gate_nand(a, b)
                assert int(out_a.a.data.ptr) != old_a_ptr and int(out_a.b.data.ptr) != old_b_ptr
            sa.synchronize()
        finally:
            release_b.set()

        sb.synchronize()
        numpy.testing.assert_array_equal(ctx.decrypt(secret, out_a), ~(x & y))


@pytest.mark.gpu
def test_gpu_workspace_eviction_does_not_deadlock_on_unrelated_stream_work(monkeypatch):
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_GROUPS', '1')
    with veyl_tfhe.Context() as ctx:
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        vm_a, vm_b = (ctx.make_virtual_machine(cloud) for _ in range(2))
        sa, sb = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))
        x = numpy.array([False, True, False, True])
        y = numpy.array([False, False, True, True])
        a, b = ctx.encrypt(secret, x), ctx.encrypt(secret, y)
        ready = cupy.cuda.get_current_stream().record()
        sa.wait_event(ready)
        sb.wait_event(ready)

        a_blocked, release_a = Event(), Event()
        out_b, errors = [], []

        def run_b():
            try:
                with cupy.cuda.Device(ctx.thread.device_id), sb:
                    out_b.append(vm_b.gate_and(a, b))
            except Exception as exc:
                errors.append(exc)

        try:
            with sa:
                out_a = vm_a.gate_nand(a, b)
                sa.launch_host_func(lambda _arg: (a_blocked.set(), release_a.wait(timeout=10.0)), None)
            assert a_blocked.wait(timeout=5.0)
            worker = Thread(target=run_b)
            worker.start()
            worker.join(timeout=10.0)
            assert not worker.is_alive() and not errors
        finally:
            release_a.set()

        sa.synchronize()
        sb.synchronize()
        numpy.testing.assert_array_equal(ctx.decrypt(secret, out_a), ~(x & y))
        numpy.testing.assert_array_equal(ctx.decrypt(secret, out_b[0]), x & y)


@pytest.mark.gpu
def test_gpu_recycled_external_stream_eviction_and_isolation(monkeypatch):
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_GROUPS', '1')
    with veyl_tfhe.Context() as ctx:
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        vm = ctx.make_virtual_machine(cloud)
        x = numpy.array([False, True, False, True])
        y = numpy.array([False, False, True, True])
        a, b = ctx.encrypt(secret, x), ctx.encrypt(secret, y)
        ctx.thread.synchronize()

        device_id = ctx.thread.device_id
        for _ in range(4):
            raw = cupy.cuda.runtime.streamCreate()
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                ext = cupy.cuda.ExternalStream(raw, device_id)
            try:
                with ext:
                    out = vm.gate_nand(a, b)
                ext.synchronize()
            finally:
                del ext
                cupy.cuda.runtime.streamDestroy(raw)
            gc.collect()
            numpy.testing.assert_array_equal(ctx.decrypt(secret, out), ~(x & y))

        other = cupy.cuda.Stream(non_blocking=True)
        with other:
            final_out = vm.gate_and(a, b)
        other.synchronize()
        numpy.testing.assert_array_equal(ctx.decrypt(secret, final_out), x & y)


@pytest.mark.gpu
def test_internal_graph_replay_restores_goldilocks_layout(monkeypatch):
    monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '0')
    with veyl_tfhe.Context() as ctx:
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        key = cloud.bootstrap_key.tgsw
        backend = _nvidia_tgsw_backend(key.params, ctx.thread.device_id)
        if not backend._chunk_1024_fused_available:
            pytest.skip('Requires the fused 1024 chunk kernel')
        vm = ctx.make_virtual_machine(cloud)
        bits = numpy.array([False, True, False, True])
        a, b = ctx.encrypt(secret, bits), ctx.encrypt(secret, ~bits)
        captured = []
        for fused, source, expected in ((True, a, ~bits), (False, b, bits), (True, b, bits)):
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_CHUNK_1024', str(int(fused)))
            result = vm.gate_nand(source, source)
            numpy.testing.assert_array_equal(ctx.decrypt(secret, result), expected)
            assert key.fused is fused and backend._last_blind_rotate_mode == 'graph'
            workspace = backend._blind_rotate_workspace(
                bits.size, power_count=cloud.bootstrap_key.in_out_params.size)
            captured.append(workspace.blind_rotate_graph_states[
                (key.storage.data.ptr, backend._last_blind_rotate_variant)])
        assert captured[0] is captured[2] and captured[1] is not captured[0]


@pytest.mark.gpu
def test_cloud_key_round_trip_non_current_device(monkeypatch):
    from veyl_tfhe.api_high_level import NvidiaDeviceID

    if cupy.cuda.runtime.getDeviceCount() < 2:
        pytest.skip('Requires two CUDA devices')
    monkeypatch.setenv('VEYL_SEEDED_KEYSWITCH', '0')
    with cupy.cuda.Device(0), veyl_tfhe.Context(device_id=NvidiaDeviceID(0, 'source')) as source:
        secret, cloud = source.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        packed = cloud.dumps()
        with veyl_tfhe.Context(device_id=NvidiaDeviceID(1, 'target')) as target:
            with cupy.cuda.Device(0):
                restored = target.load_cloud_key(packed)
                assert cupy.cuda.runtime.getDevice() == 0
            lwe = restored.keyswitch_key.lwe
            for arr in (restored.bootstrap_key.tgsw.storage, lwe.a, lwe.b, lwe.current_variances):
                assert arr.device.id == 1
            with cupy.cuda.Device(1):
                assert restored == cloud
                sk = target.load_secret_key(secret.dumps())
                bits = numpy.array([True, False])
                a = target.encrypt(sk, bits)
                result = target.make_virtual_machine(restored).gate_nand(a, a)
                numpy.testing.assert_array_equal(target.decrypt(sk, result), ~bits)


@pytest.mark.gpu
def test_gpu_cold_layout_with_unrelated_stream_paused():
    from veyl_tfhe.nvidia.config import RingConfig
    from veyl_tfhe.nvidia.key_layout import convert_key_layout
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    host = numpy.arange(1024, dtype=numpy.uint64)
    coeffs = cupy.asarray(host)
    convert_key_layout(coeffs.copy(), fused=True)
    key = NvidiaTransformedTGswSampleArray(None, coeffs, RingConfig(1024), owned=True)
    cupy.cuda.get_current_stream().synchronize()
    paused, release, expired = Event(), Event(), Event()
    unrelated, reader = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))

    try:
        unrelated.launch_host_func(
            lambda _: (paused.set(), expired.set() if not release.wait(10) else None), None)
        assert paused.wait(5)
        with reader:
            key.set_layout(True)
            key.set_layout(False)
            finished = reader.record()
        finished.synchronize()
        assert not expired.is_set()
    finally:
        release.set()
        unrelated.synchronize()
    numpy.testing.assert_array_equal(coeffs.get(), host)


@pytest.mark.gpu
def test_gpu_two_streams_return_device_false_overlap(monkeypatch):
    with veyl_tfhe.Context() as ctx:
        _secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)
        bk = cloud.bootstrap_key
        device_id = ctx.thread.device_id
        backend = _nvidia_tgsw_backend(bk.tgsw.params, device_id)
        batch, steps, degree = 4, bk.in_out_params.size, bk.accum_params.polynomial_degree
        rng = numpy.random.default_rng(123)
        mu = 1 << 29

        barb_a_dev = cupy.asarray(rng.integers(0, 2 * degree, size=(batch,), dtype=numpy.int32))
        bara_a_dev = cupy.asarray(rng.integers(0, 2 * degree, size=(batch, steps), dtype=numpy.int32))
        barb_b_dev = cupy.asarray(rng.integers(0, 2 * degree, size=(batch,), dtype=numpy.int32))
        bara_b_dev = cupy.asarray(rng.integers(0, 2 * degree, size=(batch, steps), dtype=numpy.int32))

        ref_a = backend.blind_rotate_from_mu(mu, barb_a_dev, bara_a_dev, bk.tgsw, return_device=False)
        ref_b = backend.blind_rotate_from_mu(mu, barb_b_dev, bara_b_dev, bk.tgsw, return_device=False)
        cupy.cuda.Device(device_id).synchronize()

        sa, sb = (cupy.cuda.Stream(non_blocking=True) for _ in range(2))
        for stream in (sa, sb):
            with stream:
                backend.blind_rotate_from_mu(mu, barb_a_dev, bara_a_dev, bk.tgsw, return_device=False)
        cupy.cuda.Device(device_id).synchronize()
        a_paused, release_a, a_in_asnumpy, b_in_asnumpy = (Event() for _ in range(4))
        orig_asnumpy = cupy.asnumpy

        def tracked_asnumpy(arr):
            current = cupy.cuda.get_current_stream()
            if current == sa:
                a_in_asnumpy.set()
                release_a.wait(timeout=15.0)
            elif current == sb:
                b_in_asnumpy.set()
            return orig_asnumpy(arr)

        monkeypatch.setattr(cupy, 'asnumpy', tracked_asnumpy)
        out_a, out_b, errors = [], [], []

        def run(stream, barb, bara, out):
            try:
                with cupy.cuda.Device(device_id), stream:
                    out.append(backend.blind_rotate_from_mu(mu, barb, bara, bk.tgsw, return_device=False))
            except Exception as exc:
                errors.append(exc)

        thread_a = Thread(target=run, args=(sa, barb_a_dev, bara_a_dev, out_a))
        thread_b = Thread(target=run, args=(sb, barb_b_dev, bara_b_dev, out_b))
        try:
            sa.launch_host_func(lambda _arg: (a_paused.set(), release_a.wait(timeout=15.0)), None)
            assert a_paused.wait(timeout=5.0)
            thread_a.start()
            assert a_in_asnumpy.wait(timeout=5.0)
            thread_b.start()
            assert b_in_asnumpy.wait(timeout=5.0)
        finally:
            release_a.set()
            for worker in (thread_a, thread_b):
                if worker.ident is not None:
                    worker.join(timeout=10.0)

        assert not thread_a.is_alive() and not thread_b.is_alive() and not errors
        numpy.testing.assert_array_equal(out_a[0], ref_a)
        numpy.testing.assert_array_equal(out_b[0], ref_b)


@pytest.mark.gpu
def test_gpu_non_default_stream_interpreter_exit_clean():
    script = (
        "import cupy, numpy, veyl_tfhe\n"
        "ctx = veyl_tfhe.Context()\n"
        "secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=1024)\n"
        "vm = ctx.make_virtual_machine(cloud)\n"
        "a = ctx.encrypt(secret, numpy.array([True, False]))\n"
        "b = ctx.encrypt(secret, numpy.array([True, True]))\n"
        "ready = cupy.cuda.get_current_stream().record()\n"
        "s = cupy.cuda.Stream(non_blocking=True)\n"
        "s.wait_event(ready)\n"
        "with s:\n"
        "    out = vm.gate_nand(a, b)\n"
        "s.synchronize()\n"
        "numpy.testing.assert_array_equal(ctx.decrypt(secret, out), numpy.array([False, True]))\n"
    )
    proc = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert 'Error during memory pool cleanup' not in proc.stderr and 'sys.meta_path is None' not in proc.stderr
