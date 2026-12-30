"""CPU-only schedules for stream-lifetime, cleanup, and cyclic-GC regressions."""
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from threading import Barrier, Event, Lock, RLock, Thread, current_thread, local as thread_local
from types import SimpleNamespace
from unittest.mock import patch
import gc
import subprocess
import sys
import warnings
import weakref

import cupy
import numpy
import pytest

from veyl_tfhe import api_high_level, bootstrap, integer, lwe, memory_management, polynomials, tlwe, tgsw as tgsw_api
from veyl_tfhe._deferred_cleanup import DeferredCleanup
from veyl_tfhe.experimental import multibit
from veyl_tfhe.memory_management import GPUMemoryPool, record_pooled_sample_use
from veyl_tfhe.nvidia import key_layout, ntt, primitives, streams, tgsw
from utils import PointerArray as Buffer, mock_tgsw_backend


# ---------------------------------------------------------------------------
# Shared lightweight CUDA / stream / device / pool / backend mocks
# ---------------------------------------------------------------------------

def array(shape, dtype=numpy.int32):
    return numpy.empty(shape, dtype).view(Buffer)


class BrokenEvent:
    @property
    def done(self):
        raise RuntimeError('query')


class Stream:
    def __init__(self, *, check_wait=False):
        self.queue = deque()
        self.events = []
        self.waited = []
        self.ptr = 1234
        self._check_wait = check_wait

    def record(self, event=None):
        if event is None:
            event = SimpleNamespace(done=False, record_calls=0)
        event.done = False
        event.record_calls = getattr(event, 'record_calls', 0) + 1
        self.queue.append(lambda ev=event: setattr(ev, 'done', True))
        self.events.append(event)
        return event

    def wait_event(self, ev):
        self.waited.append(ev)
        if self._check_wait:
            self.queue.append(lambda ev=ev: None if ev.done else (_ for _ in ()).throw(
                AssertionError("Reader executed before event completed")))

    def drain(self):
        while self.queue:
            self.queue.popleft()()

    def synchronize(self):
        raise AssertionError('Unexpected stream synchronization')


def make_fake_device(*, sync_log=None, on_sync=None, current_box=None):
    """Build a FakeDevice class usable for cupy.cuda.Device monkeypatching."""
    class FakeDevice:
        def __init__(self, device_id=None):
            if device_id is None:
                self.id = current_box[0] if current_box is not None else 0
            else:
                self.id = int(device_id)

        def __enter__(self):
            if current_box is not None:
                self._prev = current_box[0]
                current_box[0] = self.id
            return self

        def __exit__(self, *exc):
            if current_box is not None:
                current_box[0] = self._prev
            return False

        def synchronize(self):
            if sync_log is not None:
                sync_log.append(self.id)
            if on_sync is not None:
                on_sync(self.id)

    return FakeDevice


@contextmanager
def mock_device(initial=0):
    box = [initial]
    with patch.object(cupy.cuda, 'Device', make_fake_device(current_box=box)):
        yield SimpleNamespace(get=lambda: box[0])


def make_fake_cupy(*, stream_fn=None, device_cls=None, asnumpy=None, asarray=None, copyto=None):
    return SimpleNamespace(
        ndarray=Buffer,
        int32=numpy.int32, int64=numpy.int64, uint32=numpy.uint32, uint64=numpy.uint64,
        empty=lambda shape, dtype=numpy.int32: array(shape, dtype=dtype),
        arange=lambda n, dtype: numpy.arange(n, dtype=dtype).view(Buffer),
        asarray=asarray or (lambda x, dtype=None, order=None: numpy.asarray(x, dtype=dtype, order=order).view(Buffer)),
        ascontiguousarray=lambda x, dtype=None: numpy.ascontiguousarray(x, dtype=dtype).view(Buffer),
        copyto=copyto or (lambda dst, src: numpy.copyto(dst, src)),
        asnumpy=asnumpy or numpy.asarray,
        cuda=SimpleNamespace(
            Device=device_cls or make_fake_device(),
            get_current_stream=stream_fn or Stream,
        ),
    )


class PoolSchedule:
    params = lwe.LweParams(16, 0.0, 1.0)

    def __init__(self):
        self.a, self.b = Stream(), Stream()
        self.stream = self.a
        self.pool = GPUMemoryPool(SimpleNamespace(array=array), enable_prealloc=False)
        self.pool._current_stream = lambda: (self.stream, None)

    def ciphertext(self):
        return lwe.LweSampleArray.empty(self.pool.thr, self.params, (128,), self.pool)


def new_backend(cap=1, budget=2**30, *, device_id=None, with_tables=False):
    backend = mock_tgsw_backend(group_cap=cap, byte_budget=budget)
    backend._self_ref = weakref.ref(backend)
    if device_id is not None:
        backend._device_id = int(device_id)
    if with_tables:
        backend._table_use_events = {}
        backend.ntt = SimpleNamespace(_tables=array(16, numpy.uint64))
    return backend


def add_group(backend, owner, batch, *, blind=False, slots=(0,), size=64):
    cache = backend._blind_rotate_workspace_cache if blind else backend._workspace_cache
    for slot in slots:
        buf = array(size, numpy.uint8)
        cache[(owner, batch, 8, slot)] = SimpleNamespace(buffer=buf, view=buf[1:])
    backend._touch_workspace_group(cache, (owner, batch, 8))


def make_transformed_key(storage, stream_fn=None):
    key = object.__new__(tgsw.NvidiaTransformedTGswSampleArray)
    key.storage = storage
    key.single_layout = True
    key.fused = False
    key.layout_lock = RLock()
    key._reader_events = {}
    key._layout_event = None
    key._layout_writer = None
    key._layout_valid = True
    if stream_fn is not None:
        key._layout_stream = stream_fn
    return key


def recycled_source(schedule, source, submit):
    source.a.fill(1)
    schedule.stream = schedule.b
    return submit(source)


def check_pending_read(schedule, source_mask, expected):
    schedule.stream = schedule.a
    new = schedule.ciphertext()
    assert not numpy.shares_memory(source_mask, new.a)
    new.a.fill(9)
    schedule.b.drain()
    assert numpy.all(expected == 1)


def _batch_test_key(params):
    return SimpleNamespace(
        in_out_params=params, bk_params=SimpleNamespace(decomp_length=2),
        accum_params=SimpleNamespace(mask_size=1, polynomial_degree=1024))


@pytest.fixture
def backend_registry(monkeypatch):
    tgsw_api._BACKEND_CLEANUP.drain()
    monkeypatch.setattr(tgsw_api, '_NVIDIA_BACKENDS', OrderedDict())
    monkeypatch.setattr(tgsw_api, '_NVIDIA_BACKEND_REFS', {})
    monkeypatch.setattr(tgsw_api, '_NVIDIA_KEY_REFS', {})
    monkeypatch.setattr(ntt, '_DEVICE_TABLE_DEVICES', set())
    monkeypatch.setattr(tgsw, '_SHARED_TABLE_DEVICES', set())
    monkeypatch.setattr(tlwe, '_MULTIPLIER_DEVICES', set())
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device())
    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', lambda *args, **kw: new_backend())
    yield
    tgsw_api._BACKEND_CLEANUP.drain()
    with tgsw_api._BACKEND_CLEANUP._lock:
        tgsw_api._BACKEND_CLEANUP._retained.clear()


class _MarkerSignalQueue:
    def __init__(self, queue):
        self._queue = queue
        self.drain_queued = Event()

    def put(self, item):
        self._queue.put(item)
        if item[0] == 'drain':
            self.drain_queued.set()

    def get(self):
        return self._queue.get()


class _DestroyedHandleError(AssertionError):
    """Raised when a fake CUDA handle is used after its __del__ invalidated it."""


class _PoisonOnDelEvent:
    """Fake cupy.cuda.Event whose __del__ invalidates the handle (PEP 442 cyclic-GC model)."""

    def __init__(self, name, violations, destroyed_log, *, done=False, synced_log=None):
        self.name = name
        self._violations = violations
        self._destroyed_log = destroyed_log
        self._synced_log = synced_log
        self._done = done
        self.destroyed = False

    def _check_alive(self, op):
        if self.destroyed:
            self._violations.append((op, self.name))
            raise _DestroyedHandleError(f"{op} called on finalized event {self.name!r}")

    @property
    def done(self):
        self._check_alive('done')
        return self._done

    def record(self, stream=None):
        self._check_alive('record')
        if getattr(stream, 'destroyed', False):
            self._violations.append(('record_on_destroyed_stream', self.name, stream.name))
            raise _DestroyedHandleError(f"record on finalized stream {stream.name!r}")
        self._done = False
        return self

    def synchronize(self):
        self._check_alive('synchronize')
        self._done = True
        if self._synced_log is not None:
            self._synced_log.append(self.name)

    def __del__(self):
        self.destroyed = True
        self._destroyed_log.append(self.name)


class _PoisonOnDelStream:
    """Fake cupy.cuda.Stream whose __del__ invalidates the stream handle."""

    def __init__(self, name, violations, destroyed_log, *, synced_log=None):
        self.name = name
        self._violations = violations
        self._destroyed_log = destroyed_log
        self._synced_log = synced_log
        self.destroyed = False
        self._counter = 0

    def record(self, event=None):
        if self.destroyed:
            self._violations.append(('stream_record', self.name))
            raise _DestroyedHandleError(f"record called on finalized stream {self.name!r}")
        if event is not None:
            return event.record(self)
        self._counter += 1
        return _PoisonOnDelEvent(
            f"{self.name}_ev{self._counter}", self._violations, self._destroyed_log,
            done=False, synced_log=self._synced_log)

    def __del__(self):
        self.destroyed = True
        self._destroyed_log.append(self.name)


def _attach_poison_events(backend, prefix, violations, destroyed_log, synced_log=None):
    evs = [
        _PoisonOnDelEvent(f'{prefix}_{tag}', violations, destroyed_log, done=False, synced_log=synced_log)
        for tag in ('ws_ev', 'tbl_ev', 'ret_ev')
    ]
    backend._workspace_group_events[('g',)] = evs[0]
    backend._table_use_events = {('t',): evs[1]}
    backend._retired_workspaces.append(((array(32, numpy.uint8),), evs[2]))
    return evs


# ---------------------------------------------------------------------------
# Pooled-buffer foreign-stream, integer, and bootstrap lifetime tests
# ---------------------------------------------------------------------------

def test_delayed_copy_and_gather():
    for is_copy in (True, False):
        schedule = PoolSchedule()

        def queued_copy(data, *args, **kwargs):
            result = array(data.shape, data.dtype)
            schedule.b.queue.append(lambda: numpy.copyto(result, data))
            return result

        def queued_getitem(data, index):
            if isinstance(index, list):
                result = array((len(index), *data.shape[1:]), data.dtype)
                schedule.b.queue.append(lambda: numpy.copyto(result, numpy.ndarray.__getitem__(data, index)))
                return result
            return numpy.ndarray.__getitem__(data, index)

        source = schedule.ciphertext()
        mask = source.a
        with patch.object(Buffer, 'copy', queued_copy), patch.object(Buffer, '__getitem__', queued_getitem):
            result = recycled_source(schedule, source, lambda ct: ct.copy() if is_copy else ct[[0, 1]])
        schedule.stream = schedule.a
        del source
        copied_mask = result.a
        del result
        assert schedule.pool.get_statistics()['allocated_buffers_count'] == 0
        check_pending_read(schedule, mask, copied_mask)


@pytest.mark.parametrize("wave", [False, True])
@pytest.mark.parametrize("experimental", [False, True])
def test_foreign_integer_stacks(wave, experimental, monkeypatch):
    monkeypatch.setattr(lwe._planner(), 'MAX_GATE_LANES', 256)
    schedule = PoolSchedule()
    evaluator = object.__new__(multibit.MultibitEvaluator if experimental else integer.SignedIntegerEvaluator)
    evaluator.params = SimpleNamespace(in_out_params=schedule.params)
    evaluator.thr = schedule.pool.thr
    evaluator.memory_pool = schedule.pool
    evaluator.cloud_key = SimpleNamespace(bootstrap_key=_batch_test_key(schedule.params), keyswitch_key=None)
    evaluator._device_luts = {'sign_s': None}
    evaluator.signed_radius, evaluator.max_gain, evaluator.max_l1 = 0.125, 9, 9
    evaluator.reset_stats()
    stacked = []

    def stack(inputs, axis=0):
        result = numpy.empty_like(numpy.stack(inputs, axis=axis))
        schedule.b.queue.append(lambda: numpy.copyto(result, numpy.stack(inputs, axis=axis)))
        return result

    evaluator._cupy = SimpleNamespace(stack=stack)

    def fake_lut(thr, out, bk, ks, tv, source, **kwargs):
        stacked.append(source.a)
        record_pooled_sample_use(out, source)

    source = schedule.ciphertext()
    mask = source.a
    with patch.object(integer, 'bootstrap_lut', fake_lut):
        if experimental:
            submit = (lambda ct: evaluator.pbs_wave([(ct, 'sign_s'), (ct, 'sign_s')])) if wave else (
                lambda ct: evaluator.pack_blocks([ct, ct]))
        elif wave:
            submit = lambda ct: evaluator.pbs_wave([
                (integer._LinearExpr(ct, l1_norm=1, decision_radius=0.125), 'sign_s')] * 2)
        else:
            submit = lambda ct: evaluator.pack_bits([integer.BitArray(ct, integer.Encoding.SIGNED, l1_norm=1)] * 2)
        result = recycled_source(schedule, source, submit)
    schedule.stream = schedule.a
    del source
    check_pending_read(schedule, mask, stacked[0] if wave else (result.a if experimental else result.to_lwe().a))


def test_integer_device_scope():
    cloud_key = SimpleNamespace(bootstrap_key=None, params=SimpleNamespace(tgsw_params=SimpleNamespace(
        tlwe_params=SimpleNamespace(polynomial_degree=2048))))
    calls = []
    with mock_device(initial=0) as device, patch.object(
            cupy, 'asarray', side_effect=lambda src, dtype, blocking=False: (
                calls.append((device.get(), blocking)), numpy.asarray(src, dtype=dtype))[1]):
        ctx = object.__new__(api_high_level.Context)
        ctx.thread = SimpleNamespace(nvidia_backend=True, device_id=1)
        ctx._owns_thread = False
        ctx._retain_nvidia_backend = lambda _: None
        ctx.memory_pool = None
        ctx.make_integer_evaluator(cloud_key, allow_unaudited_params=True)
        assert calls == [(1, False)] and device.get() == 0

    helper_devices = []
    thr = SimpleNamespace(
        nvidia_backend=True, device_id=1,
        to_device=lambda arr: (helper_devices.append(('to_device', device.get())), arr)[1])
    secret_key = SimpleNamespace(
        params=SimpleNamespace(in_out_params=SimpleNamespace(min_noise=0.0)), lwe_key='mock-key')

    def fake_empty(tag):
        def _fn(*_a, **_k):
            helper_devices.append((tag, device.get()))
            ct = object.__new__(lwe.LweSampleArray)
            ct.shape_info = SimpleNamespace(shape=(2,))
            return ct
        return _fn

    with mock_device(initial=0) as device, (
            patch.object(integer, 'empty_ciphertext', side_effect=fake_empty('empty'))), (
            patch.object(integer, 'lwe_encrypt', side_effect=lambda *a, **k: helper_devices.append(('enc', device.get())))), (
            patch.object(integer, 'lwe_decrypt', side_effect=lambda *a, **k: (
                helper_devices.append(('dec', device.get())), numpy.zeros(2, dtype=numpy.int32))[1])), (
            patch.object(multibit, 'empty_ciphertext', side_effect=fake_empty('mb_empty'))), (
            patch.object(multibit, 'lwe_encrypt', side_effect=lambda *a, **k: helper_devices.append(('mb_enc', device.get())))), (
            patch.object(multibit, 'lwe_decrypt', side_effect=lambda *a, **k: (
                helper_devices.append(('mb_dec', device.get())), numpy.zeros(2, dtype=numpy.int32))[1])):
        ba = integer.encrypt_signed_bits(thr, None, secret_key, [True, False])
        integer.decrypt_signed_bits(thr, secret_key, ba)
        bu = integer.encrypt_signed_uint(thr, None, secret_key, [1, 2], 2)
        integer.decrypt_signed_uint(thr, secret_key, bu)
        integer.decrypt_signed_phases(thr, secret_key, ba)
        mb_ct = multibit.encrypt_blocks(thr, None, secret_key, [0, 1], '2_2')
        multibit.decrypt_phases(thr, secret_key, mb_ct)
        assert device.get() == 0
        assert helper_devices and all(dev == 1 for _op, dev in helper_devices)


def test_integer_lut_cache_publication_and_lock_free_upload():
    a, b = Stream(check_wait=True), Stream(check_wait=True)
    key_a, key_b = streams.StreamKey(0, 'stream', 1), streams.StreamKey(0, 'stream', 2)
    current = (a, key_a)

    evaluator = object.__new__(integer.SignedIntegerEvaluator)
    evaluator._lut_index = {'sign_s': 5, 'parity_s': 1}
    evaluator._lut_idx_cache = {}
    evaluator.thr = None
    evaluator._lut_lock = Lock()
    blocking_flags = []

    def upload(data, dtype, blocking=False):
        blocking_flags.append(blocking)
        result = numpy.full(data.shape, -1, dtype=dtype).view(Buffer)
        a.queue.append(lambda: numpy.copyto(result, data))
        return result

    evaluator._cupy = SimpleNamespace(asarray=upload, int32=numpy.int32, ndarray=Buffer)
    with patch.object(streams, 'current_stream_and_key', lambda _dev=None: current), (
            patch.object(streams, 'record_stream_event', lambda s, event=None: s.record(event))):
        indices = evaluator._get_lut_indices(('sign_s',), 4)
        assert blocking_flags == [False] and len(a.events) == 1 and not a.events[0].done
        assert evaluator._get_lut_indices(('sign_s',), 4) is indices and not a.waited

        current = (b, key_b)
        cached = evaluator._get_lut_indices(('sign_s',), 4)
        assert cached is indices and b.waited == [a.events[0]]
        observed = []
        b.queue.append(lambda: observed.extend(cached))
        a.drain()
        b.drain()
        assert observed == [5] * 4 and numpy.all(indices == 5)

        b.waited.clear()
        assert evaluator._get_lut_indices(('sign_s',), 4) is indices and not b.waited
        assert evaluator._lut_idx_cache[(('sign_s',), 4)].ready_event is None

    # Upload must run outside _lut_lock so concurrent cache hits proceed immediately.
    a_in_upload, release_a, b_finished = Event(), Event(), Event()

    def slow_upload(data, dtype=None, blocking=False):
        assert not blocking and not evaluator._lut_lock.locked()
        a_in_upload.set()
        assert release_a.wait(timeout=2.0)
        return numpy.asarray(data, dtype=dtype)

    evaluator._cupy = SimpleNamespace(asarray=slow_upload, int32=numpy.int32)
    ta = Thread(target=lambda: evaluator._get_lut_indices(('sign_s', 'parity_s'), 4))
    tb = Thread(target=lambda: (
        assert_wait(a_in_upload), evaluator._get_lut_indices(('sign_s',), 4),
        release_a.set(), b_finished.set()))
    ta.start()
    tb.start()
    assert b_finished.wait(timeout=2.0)
    ta.join(timeout=2.0)
    tb.join(timeout=2.0)
    assert not ta.is_alive() and not tb.is_alive()


@pytest.mark.parametrize('entries, limit', [(2, 1 << 20), (256, 32)])
def test_full_integer_lut_cache_keeps_its_arrays(monkeypatch, entries, limit):
    monkeypatch.setattr(integer, '_LUT_IDX_CACHE_ENTRIES', entries)
    monkeypatch.setattr(integer, '_LUT_IDX_CACHE_BYTES', limit)
    a, b = Stream(check_wait=True), Stream(check_wait=True)
    current = (a, streams.StreamKey(0, 'stream', 1))
    evaluator = object.__new__(integer.SignedIntegerEvaluator)
    evaluator._lut_index, evaluator.thr = {'sign_s': 5}, None
    evaluator._lut_lock, evaluator._lut_idx_cache = Lock(), {}
    both_missed = Barrier(1)

    def upload(data, dtype):
        both_missed.wait(timeout=2.0)
        result = numpy.full(data.shape, -1, dtype=dtype).view(Buffer)
        current[0].queue.append(lambda: numpy.copyto(result, data))
        return result

    def fail(data, dtype):
        raise MemoryError

    evaluator._cupy = SimpleNamespace(asarray=fail, int32=numpy.int32, ndarray=Buffer)
    monkeypatch.setattr(streams, 'current_stream_and_key', lambda _dev=None: current)
    monkeypatch.setattr(streams, 'record_stream_event', lambda s, event=None: s.record(event))
    with pytest.raises(MemoryError):
        evaluator._get_lut_indices(('sign_s',), 4)
    assert not evaluator._lut_idx_cache

    # Concurrent misses of one pattern are counted once.
    evaluator._cupy.asarray, both_missed = upload, Barrier(2)
    with ThreadPoolExecutor(2) as pool:
        first, same = pool.map(lambda _: evaluator._get_lut_indices(('sign_s',), 4), range(2))
    assert first is same
    both_missed = Barrier(1)
    second = evaluator._get_lut_indices(('sign_s',) * 2, 2)
    for _ in range(2):
        extra = evaluator._get_lut_indices(('sign_s',) * 3, 2)
        assert len(evaluator._lut_idx_cache) == 2
    assert evaluator._get_lut_indices(('sign_s',) * 3, 2) is not extra

    current = (b, streams.StreamKey(0, 'stream', 2))
    for cached, key in ((first, (('sign_s',), 4)), (second, (('sign_s',) * 2, 2))):
        ready = evaluator._lut_idx_cache[key].ready_event
        assert evaluator._get_lut_indices(*key) is cached and b.waited[-1] is ready
    observed = []
    b.queue.append(lambda: observed.extend((*first, *second)))
    a.drain()
    b.drain()
    assert observed == [5] * 8


def assert_wait(ev, timeout=2.0):
    assert ev.wait(timeout=timeout)


@pytest.mark.parametrize("kind", ["bootstrap", "lut", "fused", "mux"])
def test_partial_bootstrap_read(kind, monkeypatch):
    monkeypatch.setattr(lwe._planner(), 'MAX_GATE_LANES', 256)
    schedule = PoolSchedule()
    source, result = schedule.ciphertext(), schedule.ciphertext()
    source.a.fill(1)
    mask = source.a
    observed = numpy.empty_like(mask)
    schedule.stream = schedule.b

    def phase_launch(bara, barb, m, body, **kwargs):
        schedule.b.queue.append(lambda: numpy.copyto(observed, m))

    def fail_bootstrap(*args, **kwargs):
        raise ValueError('late failure')

    def fused_launch(bara, barb, m, body, *args, **kwargs):
        if kind == 'mux':
            m, body = kwargs['mux_else']
        phase_launch(bara, barb, m, body)
        return True

    key = _batch_test_key(schedule.params)
    with patch.object(primitives, 'modulus_switch_phases_cuda', phase_launch), (
            patch.object(primitives, 'fused_gate_phases_cuda', fused_launch)), (
            patch.object(bootstrap, '_bootstrap_from_phases', fail_bootstrap)), (
            patch.object(bootstrap, '_bootstrap_lut_from_phases', fail_bootstrap)), (
            pytest.raises(ValueError, match='late failure')):
        args = schedule.pool.thr, result, key, None
        if kind == 'bootstrap':
            bootstrap.bootstrap(*args, 1, source, memory_pool=schedule.pool)
        elif kind == 'lut':
            bootstrap.bootstrap_lut(*args, None, source, memory_pool=schedule.pool)
        elif kind == 'mux':
            branches = lwe.LweSampleArray.empty(
                schedule.pool.thr, schedule.params, (2,) + source.shape, schedule.pool)
            bootstrap.bootstrap_fused_gate(
                schedule.pool.thr, branches, key, None, 1, (result, result), 0, (1, 1),
                mux_else=source, no_keyswitch=True, memory_pool=schedule.pool)
        else:
            bootstrap.bootstrap_fused_gate(*args, 1, (source, source), 0, (1, 1), memory_pool=schedule.pool)
    schedule.stream = schedule.a
    del source
    check_pending_read(schedule, mask, observed)


def test_partial_workspace_eviction():
    backend = new_backend()
    backend.params = SimpleNamespace(
        decomp_length=2, tlwe_params=SimpleNamespace(mask_size=1, polynomial_degree=8))
    backend._use_monolithic_blind_rotate = True
    owner = streams.StreamKey(0, 'stream', 101)
    backend._current_stream_key = lambda: owner
    stream = Stream()
    backend._full_key_coeffs = lambda *args: numpy.empty((8,))
    backend._rotate_key = lambda *a, **kw: (_ for _ in ()).throw(ValueError('later launch rejected'))
    backend._monolithic_blind_rotate_variant = None
    backend.params.bs_log2_base = 8
    backend.params.offset = 0
    destroyed, uses = [], []
    backend._destroy_workspace_graphs = destroyed.append

    def init(coeffs, *args, **kwargs):
        stream.queue.append(lambda: uses.append(any(coeffs is w.accum_view for w in destroyed)))

    backend._primitives = SimpleNamespace(modulus_switch_init_accum=init)
    with patch.object(tgsw, 'cupy', make_fake_cupy(stream_fn=lambda: stream)), (
            patch.object(tgsw, 'record_stream_event', lambda s, event=None: s.record(event))):
        with pytest.raises(ValueError, match='later launch rejected'):
            backend.blind_rotate_from_lwe(array((4, 8)), array((4,)), object(), mu=1)
        assert len(stream.events) == 1 and backend._workspace_group_events
        add_group(backend, streams.StreamKey(0, 'stream', 102), 4)
        assert not destroyed and backend._retired_workspaces
        stream.drain()
        assert uses == [False]
        backend._reap_retired_workspaces()
        assert len(destroyed) == 2


@pytest.mark.parametrize('path', ['mu', 'lut', 'gate', 'fused', 'direct', 'strided'])
def test_same_stream_host_overlap(path, monkeypatch):
    backend = new_backend()
    backend.params = SimpleNamespace(
        decomp_length=2, bs_log2_base=8, offset=0,
        tlwe_params=SimpleNamespace(mask_size=1, polynomial_degree=8))
    backend._use_monolithic_blind_rotate = True
    backend._monolithic_blind_rotate_variant = None
    backend._current_stream_key = lambda: streams.StreamKey(0, 'null', 0)
    backend._full_key_coeffs = lambda *args: array((8,))
    stream = Stream()
    entered, attempted = Event(), Event()
    order, results, errors = [], [], []

    class SubmissionLock:
        lock = RLock()

        def __enter__(self):
            if current_thread().name == 'second-submitter':
                assert not self.lock.acquire(blocking=False)
                attempted.set()
            self.lock.acquire()

        def __exit__(self, *exc):
            self.lock.release()

    def init(accum, *args, **kwargs):
        value = int(args[-1][0]) if path == 'lut' else kwargs['mu']
        order.append(('init', value))
        stream.queue.append(lambda: accum.fill(value))

    def consume(a, b):
        value = order[-1][1]
        if value == 11:
            entered.set()
            assert attempted.wait(2)
            assert order == [('init', 11)]
        order.append(('consume', value))
        stream.queue.append(lambda: results.append(int(b[0])))

    def extract(a, b, accum, **kwargs):
        if path == 'direct':
            consume(a, accum[:, 0, 0])
        else:
            assert path not in ('strided', 'fused')
            stream.queue.append(lambda: b.fill(accum[0, 0, 0]))

    def rotate(workspaces, *args, extract_out, **kwargs):
        backend._last_blind_rotate_extracted = path == 'fused'
        if path == 'fused':
            stream.queue.append(lambda: extract_out[1].fill(workspaces[0].accum_view[0, 0, 0]))
        return workspaces[0]

    def submit(value):
        a, b = array((4, 8)), array((4,))
        kwargs = dict(_consume_extracted=consume)
        if path in ('direct', 'strided'):
            target = SimpleNamespace(a=a, b=b if path == 'direct' else array((8,))[::2])
            kwargs = dict(extract_target=target)
        try:
            if path == 'gate':
                assert backend.blind_rotate_fused_gate(
                    a, b, a, b, object(), result_shape=(4,), gate_constant=0,
                    coefficients=(1, 1), mu=value, **kwargs)
            else:
                kwargs.update({'test_vectors': [value] * 8} if path == 'lut' else {'mu': value})
                backend.blind_rotate_from_lwe(a, b, object(), **kwargs)
        except Exception as exc:
            errors.append(exc)

    backend._workspace_lock = SubmissionLock()
    backend._rotate_key = rotate
    backend._primitives = SimpleNamespace(
        modulus_switch_init_accum=init, modulus_switch_init_accum_lut=init,
        fused_gate_phases_init_accum=init, extract_lwe_from_tlwe=extract)
    monkeypatch.setattr(tgsw, 'cupy', make_fake_cupy(stream_fn=lambda: stream))
    monkeypatch.setattr(tgsw, 'record_stream_event', lambda s, event=None: s.record(event))
    monkeypatch.setattr(tlwe, '_extract_lwe_coefficients',
                        lambda target, accum, *args: consume(target.a, accum[:, 0, 0]))
    first = Thread(target=submit, args=(11,))
    second = Thread(target=submit, args=(22,), name='second-submitter')
    first.start()
    assert entered.wait(2), errors
    second.start()
    first.join(timeout=3)
    second.join(timeout=3)
    assert not errors and not first.is_alive() and not second.is_alive()
    assert not results
    stream.drain()
    assert order == [('init', 11), ('consume', 11), ('init', 22), ('consume', 22)]
    assert results == [11, 22]


def test_pool_finalizer_reentry():
    schedule = PoolSchedule()
    source = schedule.ciphertext()
    source.cycle = source
    del source
    real_lock = Lock()
    attempted_reentry = []

    class DetectReentry:
        owner = None

        def acquire(self, blocking=True):
            assert not blocking
            return real_lock.acquire(False)

        def release(self):
            real_lock.release()

        def __enter__(self):
            if self.owner is current_thread():
                attempted_reentry.append(True)
                raise RuntimeError('same-thread pool-lock reentry')
            assert real_lock.acquire(timeout=1)
            self.owner = current_thread()

        def __exit__(self, *exc):
            self.owner = None
            real_lock.release()

    schedule.pool._lock = DetectReentry()
    schedule.pool.thr.array = lambda shape, dtype: (gc.collect(), array(shape, dtype))[1]
    schedule.pool.get_buffer(16384)
    assert not attempted_reentry and schedule.pool.get_statistics()['allocated_buffers_count'] == 1


def test_partial_allocation_cleanup():
    calls = []

    def fail_second(shape, dtype):
        calls.append(shape)
        if len(calls) == 2:
            raise MemoryError('mock allocation failure')
        return array(shape, dtype)

    allocator = SimpleNamespace(array=fail_second)
    pool = GPUMemoryPool(allocator, enable_prealloc=False)
    with pytest.raises(MemoryError):
        lwe.LweSampleArray.empty(allocator, PoolSchedule.params, (128,), pool)
    stats = pool.get_statistics()
    assert stats['allocated_buffers_count'] == stats['current_usage_bytes'] == 0


def test_empty_sample_and_single_stream_event_count():
    schedule = PoolSchedule()
    empty = lwe.LweSampleArray.empty(schedule.pool.thr, schedule.params, (0,), schedule.pool)
    live = schedule.pool.get_buffer(64)
    live.fill(1)
    del empty
    fresh = schedule.pool.get_buffer(64)
    assert not numpy.shares_memory(live, fresh)
    fresh.fill(9)
    assert numpy.all(live == 1)

    schedule2 = PoolSchedule()
    source = schedule2.ciphertext()
    record_pooled_sample_use(source)
    assert not schedule2.a.events
    del source
    assert len(schedule2.a.events) == 1


def test_owner_fence_on_foreign_return():
    schedule = PoolSchedule()
    schedule.pool._max_cached_streams = 1
    source = schedule.ciphertext()
    schedule.a.queue.append(lambda: None)
    record_pooled_sample_use(source)
    assert not schedule.a.events
    schedule.stream = schedule.b
    del source
    assert schedule.pool.get_statistics()['pending_free_count'] == 3
    schedule.b.drain()
    other = schedule.pool.get_buffer(8192)
    assert (schedule.a, None) in schedule.pool._stream_state
    assert schedule.a.queue and schedule.a.events and other.size > 0
    schedule.a.drain()
    schedule.pool.get_statistics()
    assert (schedule.a, None) not in schedule.pool._stream_state


def test_prune_completed_events_and_empty_slabs():
    schedule = PoolSchedule()
    source = schedule.ciphertext()
    for stream in [Stream() for _ in range(32)]:
        schedule.stream = stream
        record_pooled_sample_use(source)
        stream.drain()
    assert len(schedule.pool._allocated_buffers[source.a.data.ptr].foreign_events) == 1
    schedule.stream = schedule.a
    del source

    allocator = SimpleNamespace(array=array, nvidia_backend=True, device_id=0)
    pool = GPUMemoryPool(allocator, enable_prealloc=False, max_cached_streams=8)
    with patch.object(cupy.cuda, 'Device', make_fake_device()), (
            patch.object(streams, 'record_stream_event', return_value=SimpleNamespace(done=True))):
        for handle in range(200, 264):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', DeprecationWarning)
                stream = cupy.cuda.ExternalStream(handle, 0)
            with patch.object(cupy.cuda, 'get_current_stream', return_value=stream):
                sample = lwe.LweSampleArray.empty(allocator, schedule.params, (0,), pool)
                del sample
            del stream
        with patch.object(cupy.cuda, 'get_current_stream', return_value=cupy.cuda.Stream.null):
            gc.collect()
            stats = pool.get_statistics()
    assert stats['allocated_buffers_count'] == 0 and not pool._tiny_slabs and not pool._stream_state


def test_failed_return_event_quarantines_bucket():
    schedule = PoolSchedule()
    old = schedule.pool.get_buffer(8192)
    schedule.stream = schedule.b
    with patch.object(schedule.b, 'record', side_effect=RuntimeError('event recording failed')), (
            pytest.raises(RuntimeError, match='event recording failed')):
        schedule.pool.return_buffer(old)
    stats = schedule.pool.get_statistics()
    assert stats['total_buffers_count'] == stats['quarantined_count'] == 1
    assert not any(stats[x] for x in ('allocated_buffers_count', 'free_buffers_count', 'pending_free_count'))
    schedule.stream = schedule.a
    assert not numpy.shares_memory(old, schedule.pool.get_buffer(8192))


def test_second_phase_allocation_failure():
    schedule = PoolSchedule()
    source = schedule.ciphertext()
    initial = schedule.pool.get_statistics()['allocated_buffers_count']
    real_get, calls = schedule.pool.get_buffer, []

    def fail_second(size, dtype):
        calls.append(size)
        if len(calls) == 2:
            raise MemoryError
        return real_get(size, dtype)

    with patch.object(schedule.pool, 'get_buffer', fail_second), pytest.raises(MemoryError):
        bootstrap.bootstrap(
            schedule.pool.thr, source, _batch_test_key(schedule.params), None, 1, source, memory_pool=schedule.pool)
    assert len(calls) == 2 and schedule.pool.get_statistics()['allocated_buffers_count'] == initial


@pytest.mark.parametrize('operation', ['shift', 'tlwe_encrypt', 'tgsw_transform'])
def test_foreign_polynomial_and_tlwe_operands(operation):
    schedule = PoolSchedule()
    thr = schedule.pool.thr
    thr.device_id = 0
    params = SimpleNamespace(polynomial_degree=8, mask_size=1)
    src = tlwe.TLweSampleArray.empty(thr, params, (128,), schedule.pool)
    mask = src.a.coeffs
    mask.fill(3)
    schedule.stream = schedule.b
    observed = []
    read = lambda raw: schedule.b.queue.append(lambda: observed.append(int(raw.flat[0])))

    if operation == 'shift':
        dest = polynomials.TorusPolynomialArray.empty(thr, 8, (128, 2))
        with patch.object(polynomials, '_negacyclic_shift_device', lambda out, inp, powers, **kw: read(inp)):
            polynomials.shift_tp_inverted_power(thr, dest, [], src.a)
    elif operation == 'tlwe_encrypt':
        def write(raw, index, value):
            schedule.b.queue.append(lambda: numpy.ndarray.__setitem__(raw, index, value))
        key = SimpleNamespace(params=params, key=SimpleNamespace(coeffs=numpy.ones((1, 8))))
        with patch.object(tlwe, 'cupy', numpy), (
                patch.object(tlwe, 'rand_uniform_torus32', lambda thr, rng, shape: numpy.ones(shape))), (
                patch.object(tlwe, 'rand_gaussian_torus32', lambda thr, rng, mu, sigma, shape: numpy.zeros(shape))), (
                patch.object(Buffer, '__setitem__', write)), (
                patch.object(tlwe, '_nvidia_polynomial_multiplier', side_effect=ValueError('multiply'))), (
                pytest.raises(ValueError, match='multiply')):
            tlwe.tlwe_encrypt_zero(thr, None, src, 0, key)
    else:
        key = SimpleNamespace(samples=src, params='mock')
        with patch.object(tgsw_api, 'nvidia_tgsw_available', return_value=True), (
                patch.object(tgsw_api, '_borrow_nvidia_tgsw_backend',
                             return_value=nullcontext(SimpleNamespace(
                                 transform_samples=lambda raw, return_device: read(raw))))), (
                patch.object(cupy, 'ndarray', Buffer)), (
                patch.object(cupy, 'asarray', lambda x, dtype: x)):
            tgsw_api.nvidia_transform_tgsw_samples(key)
        del key

    schedule.stream = schedule.a
    del src
    gc.collect()
    assert schedule.pool.get_statistics()['allocated_buffers_count'] == 0
    new = tlwe.TLweSampleArray.empty(thr, params, (128,), schedule.pool)
    assert not numpy.shares_memory(mask, new.a.coeffs)
    new.a.coeffs.fill(9)
    schedule.b.drain()
    assert (numpy.all(mask[:, 0, :] == 1) if operation == 'tlwe_encrypt' else observed == [3])
    assert numpy.all(new.a.coeffs == 9)


def test_failed_foreign_use_query_and_clear_lifetimes(monkeypatch):
    schedule = PoolSchedule()
    src = schedule.ciphertext()
    schedule.stream = schedule.b
    with patch.object(schedule.b, 'record', side_effect=RuntimeError('record')), (
            pytest.raises(RuntimeError, match='record')):
        record_pooled_sample_use(src)
    schedule.stream = schedule.a
    del src
    gc.collect()
    assert schedule.pool.get_statistics()['quarantined_count'] == 3

    src = schedule.ciphertext()
    schedule.stream = schedule.b
    with patch.object(schedule.b, 'record', return_value=BrokenEvent()):
        record_pooled_sample_use(src)
    schedule.stream = schedule.a
    del src
    gc.collect()
    assert schedule.pool.get_statistics()['quarantined_count'] == 6

    # clear() waits for live foreign reads before freeing returned buffers.
    s2 = PoolSchedule()
    src2 = s2.ciphertext()
    s2.stream = s2.b
    record_pooled_sample_use(src2)
    ev = s2.b.events[-1]
    assert not ev.done
    ev.synchronize = s2.b.drain
    s2.pool.clear()
    assert ev.done and s2.pool.get_statistics()['allocated_buffers_count'] == 3
    s2.stream = s2.a
    s2.pool.return_buffers(src2._pooled_buffers)
    s2.pool.clear()
    assert s2.pool.get_statistics()['total_allocated_bytes'] == 0

    # CUDA event query distinguishes done / pending / failed.
    class NativeEvent:
        ptr, done = 123, False
    monkeypatch.setattr(cupy.cuda, 'Event', NativeEvent)
    for code, expected in [(0, 'done'), (600, 'pending'), (700, 'failed')]:
        monkeypatch.setattr(cupy.cuda.runtime, 'eventQuery', lambda ptr: code)
        assert streams.event_status(NativeEvent()) == expected


def test_failed_workspace_event_removes_group_from_active_cache():
    backend = new_backend()
    owner = streams.StreamKey(0, 'stream', 42)
    backend._current_stream_key = lambda: owner
    with patch.object(tgsw, 'cupy', make_fake_cupy()), (
            patch.object(tgsw, 'record_stream_event', side_effect=RuntimeError('record'))), (
            pytest.raises(RuntimeError, match='record')):
        with backend._workspace_submission(False, 4, 8):
            add_group(backend, owner, 4, slots=(0, 1))
    assert not backend._workspace_cache and not backend._workspace_group_order
    assert len(backend._quarantined_workspaces[0]) == 2


def test_clear_keeps_live_quarantine_if_device_drain_fails(monkeypatch):
    fail_drain = [True]
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(
        on_sync=lambda _d: (_ for _ in ()).throw(RuntimeError('drain')) if fail_drain[0] else None))
    schedule = PoolSchedule()
    schedule.pool = GPUMemoryPool(
        SimpleNamespace(nvidia_backend=True, device_id=0, array=array), enable_prealloc=False)
    schedule.pool._current_stream = lambda: (schedule.stream, None)
    schedule.a.record = lambda: SimpleNamespace(done=True)
    src = schedule.ciphertext()
    schedule.stream = schedule.b
    with patch.object(schedule.b, 'record', side_effect=RuntimeError('record')), (
            pytest.raises(RuntimeError, match='record')):
        record_pooled_sample_use(src)
    with pytest.raises(RuntimeError, match='drain'):
        schedule.pool.clear()
    assert schedule.pool.get_statistics()['allocated_buffers_count'] == 3
    assert schedule.pool._allocated_buffers[src.a.data.ptr].quarantined is True
    fail_drain[0] = False
    schedule.pool.clear()
    assert schedule.pool._allocated_buffers[src.a.data.ptr].quarantined is False
    schedule.stream = schedule.a
    schedule.pool.return_buffers(src._pooled_buffers)
    schedule.pool.clear()
    assert not schedule.pool._allocated_buffers and not schedule.pool._all_buffers


def test_portable_fence_untracked_owner_write_and_shared_event_isolation():
    a, b = Stream(), Stream()
    current = a
    a_write_done = False
    device_syncs = []
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', DeprecationWarning)
        ext_a = cupy.cuda.ExternalStream(0xCAFE, 0)
        ext_b = cupy.cuda.ExternalStream(0xBEEF, 0)

    allocator = SimpleNamespace(array=array, nvidia_backend=True, device_id=0)
    pool = GPUMemoryPool(allocator, enable_prealloc=False, max_cached_streams=1)
    with patch.object(cupy.cuda, 'Device', make_fake_device(sync_log=device_syncs)), (
            patch.object(cupy.cuda, 'get_current_stream', lambda: ext_a if current is a else ext_b)), (
            patch.object(pool, '_cuda_record_event', lambda s=None, event=None: (a if s is ext_a else b).record(event))):
        buf = pool.get_buffer(8192)
        owner_a = streams.stream_key_for(ext_a, 0)
        assert pool._stream_state[owner_a].portable_fence and pool._stream_state[owner_a].owner_dirty

        def write_on_a():
            nonlocal a_write_done
            a_write_done = True

        a.queue.append(write_on_a)
        current = b
        pool.return_buffer(buf)
        b.drain()
        _other = pool.get_buffer(8192)
        assert owner_a in pool._stream_state and not a_write_done
        assert pool.get_statistics()['quarantined_count'] == 1
        pool.clear()
        assert device_syncs == [0]

        device_syncs.clear()
        current = a
        tracked = pool.get_buffer(8192)
        pool.record_buffers_use([tracked])
        assert not pool._stream_state[owner_a].owner_dirty
        current = b
        pool.return_buffer(tracked)
        assert pool.get_statistics()['quarantined_count'] == 0
        a.drain()
        b.drain()
        b_buf = pool.get_buffer(8192)
        assert owner_a not in pool._stream_state
        pool.return_buffer(b_buf)
        b.drain()
        pool.clear()
        assert device_syncs == [0]

    # Shared portable event must not be mutated by a same-stream return.
    a2, b2 = Stream(), Stream()
    cur2 = b2
    pool2 = GPUMemoryPool(allocator, enable_prealloc=False, max_cached_streams=8)
    with patch.object(cupy.cuda, 'Device', make_fake_device()), (
            patch.object(pool2, '_cuda_current_stream_and_key',
                         lambda _d=None: (ext_a, streams.stream_key_for(ext_a, 0)) if cur2 is a2 else (
                             b2, streams.StreamKey(0, 'stream', 9999)))), (
            patch.object(pool2, '_cuda_record_event', lambda s=None, event=None: (a2 if s is ext_a else b2).record(event))):
        buf_b = pool2.get_buffer(8192)
        cur2 = a2
        buf_a = pool2.get_buffer(8192)
        pool2.record_buffers_use([buf_a, buf_b])
        owner_a = streams.stream_key_for(ext_a, 0)
        foreign_ev = pool2._allocated_buffers[buf_b.data.ptr].foreign_events[owner_a]
        cur2 = b2
        pool2.return_buffer(buf_b)
        assert pool2.get_statistics()['pending_free_count'] == 1
        a2.drain()
        assert foreign_ev.done is True
        cur2 = a2
        a2.queue.append(lambda: None)
        pool2.return_buffer(buf_a)
        assert foreign_ev.done is True and foreign_ev.record_calls == 1
        assert pool2._stream_state[owner_a].last_event is not foreign_ev
        assert pool2.get_statistics()['pending_free_count'] == 0
        a2.drain()
        b2.drain()
        pool2.clear()


@pytest.mark.parametrize('size,finish_other', [(256, 'track'), (8192, 'track'), (8192, 'return')])
def test_portable_return_requires_this_allocations_owner_fence(size, finish_other):
    a, b = Stream(), Stream()
    owner = streams.StreamKey(0, 'ptds', 1)
    current = (a, owner)
    pool = GPUMemoryPool(SimpleNamespace(nvidia_backend=True, device_id=0, array=array),
                         enable_prealloc=False, max_cached_streams=1)
    with patch.object(pool, '_cuda_device_context', lambda _dev: nullcontext()), (
            patch.object(pool, '_cuda_current_stream_and_key', lambda _dev: current)), (
            patch.object(pool, '_cuda_record_event', lambda s, event=None: s.record(event))), (
            patch.object(cupy.cuda, 'Device', lambda _dev: SimpleNamespace(synchronize=a.drain))):
        x, y = pool.get_buffer(size), pool.get_buffer(size)
        if finish_other == 'track':
            pool.record_buffers_use((y,))
        else:
            pool.return_buffer(y)
        a.drain()
        writes = []
        a.queue.append(lambda: writes.append(True))
        current = (b, streams.StreamKey(0, 'stream', 2))
        pool.return_buffers((x, y))
        b.drain()
        other = pool.get_buffer(size)
        assert pool.get_statistics()['quarantined_count'] == 1
        assert owner in pool._stream_state and not writes
        pool.return_buffer(other)
        b.drain()
        pool.clear()
        assert writes == [True]


def test_failed_get_buffer_does_not_pin_stream_or_leak_owner_stream():
    a, b = Stream(), Stream()
    current, fail_next = a, False

    def flaky_array(shape, dtype=numpy.int32):
        if fail_next:
            raise MemoryError('simulated OOM')
        return array(shape, dtype)

    pool = GPUMemoryPool(SimpleNamespace(array=flaky_array), enable_prealloc=False, max_cached_streams=1)
    pool._current_stream = lambda: (current, None)

    pool.return_buffer(pool.get_buffer(8192))
    a.drain()
    owner_a = (a, None)
    allocs_before = pool.get_statistics()['allocations']

    fail_next = True
    for sz in (65536, 64):
        with pytest.raises(MemoryError):
            pool.get_buffer(sz)
    fail_next = False

    state_a = pool._stream_state[owner_a]
    assert state_a.live_count == 0 and not state_a.owner_dirty and state_a.owner_stream is None
    assert pool.get_statistics()['allocations'] == allocs_before

    current = b
    _buf_b = pool.get_buffer(8192)
    assert owner_a not in pool._stream_state and pool.get_statistics()['free_buffers_count'] == 0


# ---------------------------------------------------------------------------
# Lock-ordering, async D2H, backend cache, and cleanup worker tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('method', ['blind_rotate', 'external_product'])
def test_asnumpy_runs_outside_workspace_lock(method):
    backend = new_backend(cap=8)
    backend._use_monolithic_blind_rotate = True
    backend._monolithic_blind_rotate_variant = None
    backend.params = SimpleNamespace(
        decomp_length=2, bs_log2_base=8, offset=0,
        tlwe_params=SimpleNamespace(mask_size=1, polynomial_degree=8))
    backend._full_key_coeffs = lambda *args: numpy.empty((4,))
    backend._rotate_key = lambda workspaces, *args: workspaces[0]

    stream_a, stream_b = Stream(), Stream()
    tls = thread_local()
    backend._current_stream_key = lambda: tls.owner
    a_in_asnumpy, release_asnumpy, b_done = Event(), Event(), Event()
    errors = []

    def slow_asnumpy(arr):
        a_in_asnumpy.set()
        assert release_asnumpy.wait(timeout=2.0)
        return numpy.asarray(arr)

    def fake_workspace(batch_len, slot=0, power_count=0):
        ws = SimpleNamespace(
            accum_view=array((batch_len, 2, 8)), powers=array((batch_len, power_count)),
            key_step=array((1,)), key_row_view=array((2, 2, 2, 8), numpy.uint64),
            inverse_result_view=array((batch_len, 2, 8)), graph_state=None)
        backend._workspace_cache[(tls.owner, batch_len, power_count, slot)] = ws
        backend._touch_workspace_group(backend._workspace_cache, (tls.owner, batch_len, power_count))
        return ws

    backend._workspace = fake_workspace
    backend._ensure_graph = lambda ws: None
    backend._launch_external_product_sequence = lambda ws, stream_ptr=0: None
    xp = make_fake_cupy(
        stream_fn=lambda: SimpleNamespace(ptr=0, record=tls.stream.record),
        asnumpy=slow_asnumpy)

    def run_a():
        try:
            tls.stream, tls.owner = stream_a, streams.StreamKey(0, 'stream', 1)
            if method == 'blind_rotate':
                backend.blind_rotate(array((2, 2, 8)), object(), array((2, 4)), return_device=False)
            else:
                backend.external_product(array((2, 2, 8)), array((1, 2, 2, 2, 8)), 0, return_device=False)
        except Exception as exc:
            errors.append(exc)

    def run_b():
        try:
            tls.stream, tls.owner = stream_b, streams.StreamKey(0, 'stream', 2)
            assert a_in_asnumpy.wait(timeout=2.0)
            backend.blind_rotate(array((2, 2, 8)), object(), array((2, 4)), return_device=True)
            b_done.set()
        except Exception as exc:
            errors.append(exc)

    with patch.object(tgsw, 'cupy', xp), patch.object(tgsw, '_get_array_module', lambda _x: xp), (
            patch.object(tgsw, '_wrap_torus32', lambda x: x.copy())), (
            patch.object(tgsw, 'record_stream_event', lambda s, event=None: s.record(event))):
        ta, tb = Thread(target=run_a), Thread(target=run_b)
        ta.start()
        tb.start()
        assert b_done.wait(timeout=2.0), f'{method} held _workspace_lock across cupy.asnumpy'
        release_asnumpy.set()
        ta.join(timeout=2.0)
        tb.join(timeout=2.0)
    assert not errors and not ta.is_alive() and not tb.is_alive()


def test_host_coeffs_streams_pinned_chunks_outside_layout_lock():
    degree = 1024
    modulus = (1 << 64) - (1 << 32) + 1
    inv_degree = pow(degree, -1, modulus)
    low, log_degree = key_layout._LOW_BITS[degree], degree.bit_length() - 1
    rev = lambda i, bits: int(format(i, f'0{bits}b')[::-1], 2)
    perm = [rev(i & ((1 << low) - 1), low) | (rev(i >> low, log_degree - low) << low) for i in range(degree)]

    rng = numpy.random.default_rng(7)
    natural = rng.integers(0, modulus, size=(3, 1, 1, 1, degree), dtype=numpy.uint64)
    flat = natural.reshape(-1, degree)
    fused_polys = numpy.array(
        [[(int(flat[r, perm[i]]) * inv_degree) % modulus for i in range(degree)] for r in range(flat.shape[0])],
        dtype=numpy.uint64).reshape(natural.shape)

    class FakeDeviceStorage(Buffer):
        def copy(self, order='C'):
            raise AssertionError('_host_coeffs must not copy full storage on device')

        def get(self, stream=None, order='C', out=None, blocking=True):
            assert blocking is False and out is not None and key.layout_lock._is_owned()
            snapshot = numpy.array(self, copy=True)
            stream.queue.append(lambda: numpy.copyto(out, snapshot))
            return out

    stream = Stream()
    owner = streams.StreamKey(0, 'stream', 11)
    key = make_transformed_key(natural.copy().view(FakeDeviceStorage), lambda: (stream, owner))
    pinned_allocs, sync_count = [], [0]

    def record_ev(s, event=None):
        ev = s.record(event)

        def sync():
            assert not key.layout_lock._is_owned()
            s.drain()
            sync_count[0] += 1
            if sync_count[0] == 1:
                key.storage[:] = fused_polys
                key.fused = True

        ev.synchronize = sync
        return ev

    with patch.object(tgsw, '_HOST_COPY_CHUNK_BYTES', 2 * degree * 8), (
            patch.object(tgsw, '_alloc_pinned_host',
                         lambda shape, dtype: (pinned_allocs.append(numpy.empty(shape, dtype=dtype)), pinned_allocs[-1])[1])), (
            patch.object(tgsw, 'record_stream_event', record_ev)):
        host = key._host_coeffs()

    assert len(pinned_allocs) == 1 and pinned_allocs[0].nbytes == 2 * degree * 8 < natural.nbytes
    assert sync_count[0] == 2 and owner in key._reader_events
    numpy.testing.assert_array_equal(host, natural)


@pytest.mark.parametrize('schedule', [
    'submit_interrupt_sync_ok',
    'submit_interrupt_sync_fail',
    'submit_interrupt_recovery_interrupt',
    'record_err_sync_ok',
    'failed_fence_sync_fail',
    'failed_fence_recovery_interrupt',
])
def test_host_coeffs_retains_both_endpoints_on_submit_interrupt_and_failed_fence(schedule):
    degree = 1024
    submitted_dma, synced, pinned_refs = [], [], []

    class FakePinned(numpy.ndarray):
        pass

    class FakeDeviceStorage(Buffer):
        def get(self, stream=None, order='C', out=None, blocking=True):
            submitted_dma.append((self.ctypes.data, out.ctypes.data))
            if schedule.startswith('submit_interrupt_'):
                raise KeyboardInterrupt('interrupted after DMA submit')
            return out

    stream = Stream()
    owner = streams.StreamKey(0, 'stream', 19)
    storage = numpy.arange(degree, dtype=numpy.uint64).reshape(1, 1, 1, 1, degree).view(FakeDeviceStorage)
    key = make_transformed_key(storage, lambda: (stream, owner))
    src_ref = weakref.ref(key.storage)
    del storage

    def alloc_pinned(shape, dtype):
        buf = numpy.empty(shape, dtype=dtype).view(FakePinned)
        pinned_refs.append(weakref.ref(buf))
        return buf

    def stream_sync():
        synced.append(True)
        if schedule.endswith('_sync_fail'):
            raise RuntimeError('stream sync failed')
        if schedule.endswith('_recovery_interrupt'):
            raise KeyboardInterrupt('recovery interrupted')

    stream.synchronize = stream_sync

    def record_ev(s, event=None):
        if schedule.startswith('record_err_'):
            raise RuntimeError('event err')
        ev = s.record(event)
        if schedule.startswith('failed_fence_'):
            ev.synchronize = lambda: (_ for _ in ()).throw(RuntimeError('event sync failed'))
        return ev

    saved_quarantine = list(tgsw._QUARANTINED_PINNED_BUFFERS)
    try:
        tgsw._QUARANTINED_PINNED_BUFFERS.clear()
        expected_exc = KeyboardInterrupt if 'interrupt' in schedule else RuntimeError
        with patch.object(tgsw, '_alloc_pinned_host', alloc_pinned), (
                patch.object(tgsw, 'record_stream_event', record_ev)):
            with pytest.raises(expected_exc):
                key._host_coeffs()
        assert len(submitted_dma) == 1 and synced == [True] and len(pinned_refs) == 1
        del key
        gc.collect()
        if schedule.endswith('_sync_ok'):
            assert not tgsw._QUARANTINED_PINNED_BUFFERS
            if schedule == 'submit_interrupt_sync_ok':
                assert pinned_refs[0]() is None and src_ref() is None
        else:
            assert len(tgsw._QUARANTINED_PINNED_BUFFERS) == 1
            assert tgsw._QUARANTINED_PINNED_BUFFERS[0] == (pinned_refs[0](), src_ref())
    finally:
        tgsw._QUARANTINED_PINNED_BUFFERS[:] = saved_quarantine


def test_context_finalizer_defers_backend_release_without_lock_inversion():
    backend = new_backend()
    backend._diagnostic_device_attrs = {}
    close_calls = []

    def tracked_close():
        assert not tgsw_api._NVIDIA_BACKEND_LOCK._is_owned()
        with backend._workspace_lock:
            backend._closed = True
        close_calls.append(True)

    backend.close = tracked_close
    backend.drop_key_graphs = lambda _ptr: None
    backend.diagnostics = lambda: {
        'workspace_cache_groups': 0, 'workspace_cache_bytes': 0,
        'graph_count': 0, 'graph_capture_failures': 0,
    }

    key, token = ('fake_params_lock_inversion', 0), (('fake_params_lock_inversion', 0), 54321)
    with tgsw_api._NVIDIA_BACKEND_LOCK:
        tgsw_api._NVIDIA_BACKENDS[key] = backend
        tgsw_api._NVIDIA_BACKEND_REFS[key] = 2
        tgsw_api._NVIDIA_KEY_REFS[token] = 2

    ctx_cyclic = object.__new__(api_high_level.Context)
    ctx_cyclic.memory_pool = ctx_cyclic.thread = None
    ctx_cyclic._owns_thread = False
    ctx_cyclic._nvidia_backend_tokens = {token}
    ctx_cyclic._cycle = ctx_cyclic
    del ctx_cyclic

    t1_holds_ws, t2_holds_global = Event(), Event()
    real_global, inversions = RLock(), []

    class WatchGlobalLock:
        def __enter__(self):
            if not real_global.acquire(blocking=False):
                if backend._workspace_lock._is_owned():
                    inversions.append(current_thread().name)
                    raise RuntimeError('AB-BA lock inversion')
                real_global.acquire()
            return self

        def __exit__(self, *exc):
            real_global.release()

    def thread_t1():
        with backend._workspace_lock:
            t1_holds_ws.set()
            assert t2_holds_global.wait(timeout=2.0)
            gc.collect()

    def thread_t2():
        assert t1_holds_ws.wait(timeout=2.0)
        with tgsw_api._NVIDIA_BACKEND_LOCK:
            t2_holds_global.set()
            with backend._workspace_lock:
                pass

    try:
        with patch.object(tgsw_api, '_NVIDIA_BACKEND_LOCK', WatchGlobalLock()):
            t1 = Thread(target=thread_t1, name='submitter-T1')
            t2 = Thread(target=thread_t2, name='closer-T2')
            t1.start()
            t2.start()
            t1.join(timeout=2.0)
            t2.join(timeout=2.0)
            assert not t1.is_alive() and not t2.is_alive()
        assert not inversions
        tgsw_api._BACKEND_CLEANUP.drain()
        assert tgsw_api.nvidia_cache_diagnostics()['active_backend_references'] == 1
        tgsw_api.release_nvidia_tgsw_backend(token)
        assert close_calls == [True] and key not in tgsw_api._NVIDIA_BACKENDS
    finally:
        with tgsw_api._NVIDIA_BACKEND_LOCK:
            tgsw_api._NVIDIA_BACKENDS.pop(key, None)
            tgsw_api._NVIDIA_BACKEND_REFS.pop(key, None)
            tgsw_api._NVIDIA_KEY_REFS.pop(token, None)
        tgsw_api._DEFERRED_BACKEND_RELEASES.clear()


def test_backend_close_synchronizes_outside_workspace_lock():
    backend = new_backend()
    backend._diagnostic_device_attrs = {}
    backend._workspace_lock = Lock()
    ev = SimpleNamespace(done=False)
    sync_saw_locked = []
    ev.synchronize = lambda: (sync_saw_locked.append(backend._workspace_lock.locked()), setattr(ev, 'done', True))
    owner = streams.StreamKey(0, 'stream', 77)
    with patch.object(tgsw, 'cupy', SimpleNamespace(ndarray=Buffer)):
        add_group(backend, owner, 4, slots=(0,))
        backend._workspace_group_events[(False, owner, 4, 8)] = ev
        backend.close()
    assert sync_saw_locked == [False] and backend._closed and not backend._workspace_cache


def test_finalize_buffers_error_still_defers_and_clear_drains_concurrent_defer():
    a, b = Stream(), Stream()
    allocator = SimpleNamespace(array=array)
    pool = GPUMemoryPool(allocator, enable_prealloc=False)
    pool._current_stream = lambda: (a, None)

    buf = pool.get_buffer(8192)
    with pool._lock, patch.object(pool, '_current_stream_and_key', side_effect=RuntimeError('cuda error')):
        pool.finalize_buffers((buf,))
    assert len(pool._deferred_returns) == 1
    stats = pool.get_statistics()
    assert stats['allocated_buffers_count'] == 0 and stats['quarantined_count'] == 1

    pool2 = GPUMemoryPool(allocator, enable_prealloc=False)
    current = a
    pool2._current_stream = lambda: (current, None)
    buf1, buf2 = pool2.get_buffer(8192), pool2.get_buffer(8192)
    current = b
    pool2.record_buffers_use([buf1])
    ev1, deferred_events = b.events[-1], []
    orig_record = b.record

    def record_with_sync(event=None):
        ev = orig_record(event)
        ev.synchronize = lambda ev=ev: setattr(ev, 'done', True)
        deferred_events.append(ev)
        return ev

    b.record = record_with_sync
    ev1.synchronize = lambda: (pool2.finalize_buffers((buf2,)), setattr(ev1, 'done', True))
    pool2.clear()
    assert not pool2._deferred_returns and deferred_events and all(ev.done for ev in deferred_events)


def test_secondary_fence_errors_do_not_mask_primary_exceptions():
    schedule = PoolSchedule()
    src = schedule.ciphertext()
    schedule.stream = schedule.b
    with patch.object(Buffer, '__getitem__', lambda self, idx: (_ for _ in ()).throw(IndexError('primary index error'))), (
            patch.object(schedule.b, 'record', side_effect=RuntimeError('fence failure'))), (
            pytest.raises(IndexError, match='primary index error')):
        _ = src[0]
    assert schedule.pool._allocated_buffers[src.a.data.ptr].quarantined is True
    schedule.stream = schedule.a
    schedule.pool.return_buffers(src._pooled_buffers)
    assert schedule.pool.get_statistics()['quarantined_count'] == 3

    backend = new_backend()
    owner = streams.StreamKey(0, 'stream', 88)
    backend._current_stream_key = lambda: owner
    with patch.object(tgsw, 'cupy', make_fake_cupy()), (
            patch.object(tgsw, 'record_stream_event', side_effect=RuntimeError('fence failure'))), (
            pytest.raises(ValueError, match='primary submission error')):
        with backend._workspace_submission(False, 4, 8):
            add_group(backend, owner, 4, slots=(0, 1))
            raise ValueError('primary submission error')
    assert not backend._workspace_cache and len(backend._quarantined_workspaces) == 1

    key = make_transformed_key(SimpleNamespace(device=nullcontext()), lambda: (Stream(), owner))
    with patch.object(tgsw, 'record_stream_event', side_effect=RuntimeError('fence failure')), (
            pytest.raises(ValueError, match='primary read error')):
        with key._read_layout():
            raise ValueError('primary read error')
    assert key._layout_valid is False


def test_diagnostics_includes_quarantined_workspace_graphs():
    backend = new_backend()
    backend.__dict__.update(
        _device_id=None, ring=SimpleNamespace(degree=1024),
        params=SimpleNamespace(decomp_length=2, bs_log2_base=8),
        _use_specialized_accumulate=True, _monolithic_blind_rotate_variant='1024',
        _grouped_2048_available=False, _grouped_2048_failures=0,
        _coop_2048_tile_batch=0, _coop_2048_sample_capacity=0, _coop_2048_failures=0,
        _last_blind_rotate_variant=None, _last_blind_rotate_mode=None, _last_blind_rotate_fallback=False,
        _use_monolithic_blind_rotate=True, _monolithic_chunk_size=0,
        _coop_1024_tile_batch=0, _coop_1024_fused_tile_batch=0, _chunk_1024_fused_available=False,
        _fused_large_ntt_available=False, _fused_large_ntt_failures=0, _diagnostic_device_attrs={},
        _quarantined_workspaces=[(SimpleNamespace(
            graph_state=object(), graph_failed=True,
            blind_rotate_graph_states={(123, '1024'): object()},
            blind_rotate_graph_failed={(456, '1024')}),)],
    )
    with patch.object(tgsw, 'cupy', SimpleNamespace(ndarray=Buffer)):
        diag = backend.diagnostics()
    assert diag['graph_count'] == 2 and diag['graph_capture_failures'] == 2


def test_pool_del_silent_during_interpreter_shutdown(caplog):
    allocator = SimpleNamespace(array=array, nvidia_backend=True, device_id=0)
    pool = GPUMemoryPool(allocator, enable_prealloc=False)
    stream = Stream()
    with patch.object(cupy.cuda, 'Device', make_fake_device()), (
            patch.object(pool, '_cuda_current_stream_and_key',
                         lambda _dev=None: (stream, streams.StreamKey(0, 'stream', 1)))), (
            patch.object(pool, '_cuda_record_event', lambda s, event=None: s.record(event))):
        pool.return_buffer(pool.get_buffer(8192))
        saved_meta_path = sys.meta_path
        try:
            sys.meta_path = None
            pool.clear()
        finally:
            sys.meta_path = saved_meta_path
        assert not pool._allocated_buffers and not pool._all_buffers

        _buf2 = pool.get_buffer(8192)
        pool._is_finalizing = lambda: True
        with caplog.at_level('WARNING', logger='veyl_tfhe.memory_management'):
            pool.__del__()
        assert not caplog.records

    script = (
        "from types import SimpleNamespace\nfrom contextlib import nullcontext\nimport numpy\n"
        "from veyl_tfhe.memory_management import GPUMemoryPool\nfrom veyl_tfhe.nvidia import streams\n"
        "class Buf(numpy.ndarray):\n"
        "    @property\n    def data(self): return SimpleNamespace(ptr=self.ctypes.data)\n"
        "alloc = SimpleNamespace(array=lambda n, dtype=numpy.int32: numpy.empty(n, dtype).view(Buf), nvidia_backend=True, device_id=0)\n"
        "pool = GPUMemoryPool(alloc, enable_prealloc=False)\n"
        "pool._cuda_device_context = lambda _d: nullcontext()\n"
        "pool._cuda_current_stream_and_key = lambda _d=None: (SimpleNamespace(record=lambda e=None: SimpleNamespace(done=True)), streams.StreamKey(0, 'stream', 1))\n"
        "pool._cuda_record_event = lambda s, event=None: SimpleNamespace(done=True)\n"
        "buf = pool.get_buffer(8192)\n"
    )
    proc = subprocess.run([sys.executable, '-B', '-c', script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    assert 'Error during memory pool cleanup' not in proc.stderr and 'sys.meta_path is None' not in proc.stderr


@pytest.mark.parametrize('compiler', ['ntt', 'tgsw'])
def test_concurrent_kernel_builds_share_module(monkeypatch, compiler):
    module, build = (ntt, ntt._compile_kernels) if compiler == 'ntt' else (tgsw, tgsw._compile_tgsw_kernels)
    started, release, contended, loads = Event(), Event(), Event(), []

    class TrackedLock:
        def __init__(self):
            self._lock = Lock()

        def __enter__(self):
            if not self._lock.acquire(blocking=False):
                contended.set()
                self._lock.acquire()
            return self

        def __exit__(self, *exc):
            self._lock.release()

    def compile_module(device, arch, *_args):
        loads.append((device, arch))
        if arch == 'cold':
            started.set()
            assert release.wait(5)
        return object(), str

    monkeypatch.setattr(module, '_compile_module', compile_module)
    monkeypatch.setitem(build._locks, (0, 'cold'), TrackedLock())
    build.cache_clear()
    try:
        warm = build(0, 'warm')
        with ThreadPoolExecutor(3) as executor:
            first = executor.submit(build, 0, 'cold')
            assert started.wait(5)
            second = executor.submit(build, 0, 'cold')
            try:
                assert contended.wait(5)
                assert executor.submit(build, 0, 'warm').result(5) is warm
            finally:
                release.set()
            assert first.result(5) is second.result(5)
        assert loads == [(0, 'warm'), (0, 'cold')] and build.cache_info().currsize == 2
    finally:
        build.cache_clear()


@pytest.mark.parametrize('wrapped', [False, True])
def test_external_product_uploads_pageable_inputs_before_workspace_lock(wrapped):
    backend = new_backend()
    backend.params = SimpleNamespace(
        tlwe_params=SimpleNamespace(mask_size=0, polynomial_degree=4), decomp_length=1)
    accum = numpy.arange(4).reshape(1, 4)
    coeffs = numpy.arange(8, dtype=numpy.uint64).reshape(2, 1, 1, 1, 4)
    key = tgsw.NvidiaTransformedTGswSampleArray(None, coeffs, None) if wrapped else coeffs
    ws = SimpleNamespace(
        accum_view=array((1, 1, 4)), key_row_view=array((1, 1, 1, 4), numpy.uint64),
        key_step=array(1), inverse_result_view=array((1, 1, 4)))
    backend._current_stream_key = lambda: None
    backend._workspace = lambda _: ws
    backend._ensure_graph = lambda _: None
    backend._launch_external_product_sequence = lambda *a, **kw: None
    uploads = []

    def upload(src, **kwargs):
        assert not backend._workspace_lock._is_owned()
        uploads.append(src.shape)
        return numpy.asarray(src, **kwargs).view(Buffer)

    def copy(dst, src):
        assert backend._workspace_lock._is_owned() and isinstance(src, Buffer)
        numpy.copyto(dst, src)

    xp = make_fake_cupy(stream_fn=lambda: SimpleNamespace(ptr=0), asarray=upload, copyto=copy)
    with patch.object(tgsw, 'cupy', xp), patch.object(tgsw, '_wrap_torus32', lambda x: x):
        backend.external_product(accum, key, 1, return_device=True)
    assert uploads == [accum.shape, coeffs.shape[1:]]
    numpy.testing.assert_array_equal(ws.accum_view[0], accum)
    numpy.testing.assert_array_equal(ws.key_row_view, coeffs[1])


def test_ninth_retained_backend_and_warm_lookup_during_deferred_close(backend_registry):
    tokens = [tgsw_api.retain_nvidia_tgsw_backend(i, 0, i) for i in range(9)]
    assert len(tgsw_api._NVIDIA_BACKENDS) == 9
    raw = tgsw_api._nvidia_tgsw_backend(9, 0)
    tgsw_api._nvidia_tgsw_backend(10, 0)
    assert (9, 0) not in tgsw_api._NVIDIA_BACKENDS
    raw._require_open()
    with tgsw_api._borrow_nvidia_tgsw_backend(0, 0) as active:
        waiting = Event()

        def release():
            jobs = tgsw_api._take_backend_cleanup({tokens[0]})
            waiting.set()
            tgsw_api._run_cleanup_jobs(jobs)

        closer = Thread(target=release)
        closer.start()
        assert waiting.wait(5)
        active._require_open()
    closer.join(5)
    assert not closer.is_alive() and active._closed
    for token in tokens[1:]:
        tgsw_api.release_nvidia_tgsw_backend(token)

    # Warm lookup proceeds while an evicted backend's deferred close waits on an event.
    old_key = tgsw_api.retain_nvidia_tgsw_backend('old', 0, 42)
    old = tgsw_api._nvidia_tgsw_backend('old', 0)
    warm = tgsw_api._nvidia_tgsw_backend('warm', 0)
    waiting, release = Event(), Event()
    ev = SimpleNamespace(done=False)
    ev.synchronize = lambda: (waiting.set(), assert_wait(release, 5), setattr(ev, 'done', True))
    old._workspace_group_events['old'] = ev
    tgsw_api.finalize_nvidia_tgsw_backend(old_key)
    try:
        assert waiting.wait(5)
        with tgsw_api._borrow_nvidia_tgsw_backend('warm', 0) as current:
            assert current is warm and not ev.done
    finally:
        release.set()
    tgsw_api._BACKEND_CLEANUP.drain()
    assert ev.done and old._close_complete


@pytest.mark.parametrize('same_key', [False, True])
def test_context_close_failure_retains_job_and_preserves_other_owner(backend_registry, same_key):
    a = tgsw_api.retain_nvidia_tgsw_backend('shared', 0, 101)
    b = tgsw_api.retain_nvidia_tgsw_backend('shared', 0, 101 if same_key else 102)
    extra = tgsw_api.retain_nvidia_tgsw_backend('shared', 0, 103)
    backend = tgsw_api._nvidia_tgsw_backend('shared', 0)
    failed, dropped = [], []

    def drop(ptr):
        if not failed:
            failed.append(ptr)
            raise RuntimeError('drop')
        dropped.append(ptr)

    backend.drop_key_graphs = drop
    backend.diagnostics = lambda: {
        'workspace_cache_groups': 0, 'workspace_cache_bytes': 0,
        'graph_count': 0, 'graph_capture_failures': 0,
    }
    ctx = object.__new__(api_high_level.Context)
    ctx._close_lock = Lock()
    ctx._nvidia_backend_tokens = {a, extra}
    with pytest.raises(RuntimeError, match='drop'):
        ctx.close()
    assert not ctx._nvidia_backend_tokens and len(tgsw_api._BACKEND_CLEANUP.retained_jobs()) == 1
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert not tgsw_api._BACKEND_CLEANUP.retained_jobs()
    assert set(dropped) == ({103} if same_key else {101, 103})
    tgsw_api.release_nvidia_tgsw_backend(a)
    assert tgsw_api._NVIDIA_BACKEND_REFS[b[0]] == tgsw_api._NVIDIA_KEY_REFS[b] == 1
    assert tgsw_api._nvidia_tgsw_backend('shared', 0) is backend and not backend._closed
    tgsw_api.release_nvidia_tgsw_backend(b)
    assert backend._close_complete


def test_backend_close_retry_keeps_tables_and_rejects_submission(monkeypatch):
    backend = new_backend()
    tables = backend.ntt = object()
    backend._quarantined_workspaces = [(object(),)]
    device = SimpleNamespace(synchronize=lambda: (_ for _ in ()).throw(RuntimeError('sync')))
    monkeypatch.setattr(cupy.cuda, 'Device', lambda: device)
    with pytest.raises(RuntimeError, match='sync'):
        backend.close()
    assert backend._closed and backend.ntt is tables
    for call in (lambda: backend.transform_samples(None),
                 lambda: backend.external_product(None, None, 0),
                 lambda: backend.blind_rotate(None, None, None)):
        with pytest.raises(RuntimeError, match='closed'):
            call()
    device.synchronize = lambda: None
    backend.close()
    assert backend.ntt is None and not backend._quarantined_workspaces


def test_invalid_buffer_size_or_view_does_not_leak_slab_or_bucket():
    alloc_calls = []
    pool = GPUMemoryPool(
        SimpleNamespace(array=lambda shape, dtype=numpy.int32: (
            alloc_calls.append((shape, numpy.dtype(dtype))), array(shape, dtype=dtype))[1]),
        enable_prealloc=False, max_cached_streams=1)
    owner = None
    pool._current_stream = lambda: (None, owner)
    for token, size in ((0, 1), (1, 1), (2, 8193)):
        owner = streams.StreamKey(0, 'stream', token)
        with pytest.raises(ValueError, match='multiple of dtype itemsize'):
            pool.get_buffer(size, dtype=numpy.int32)
    with pytest.raises(ValueError, match='positive itemsize'):
        pool.get_buffer(8, dtype=numpy.dtype('V0'))
    assert not alloc_calls and not pool._tiny_slabs and not pool._all_buffers and not pool._stream_state

    owner = streams.StreamKey(0, 'stream', 3)
    with pytest.raises(TypeError):
        pool.get_buffer(8, dtype=object)
    assert not pool._tiny_slabs and not pool._all_buffers and not pool._stream_state
    pool.clear()


def test_clear_waits_for_queued_gpu_work_and_touched_devices_only(monkeypatch, backend_registry):
    events, queued_done, active_pool = [], [False], [None]

    def on_sync(dev_id):
        events.append(('sync', dev_id, active_pool[0]._lock.locked() if active_pool[0] is not None else False))
        if dev_id == 0:
            queued_done[0] = True

    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(on_sync=on_sync))
    monkeypatch.setattr(cupy.cuda, 'get_current_stream', lambda: cupy.cuda.Stream.null)

    pool = GPUMemoryPool(SimpleNamespace(array=array, nvidia_backend=True, device_id=0), enable_prealloc=False)
    active_pool[0] = pool
    pool._cuda_record_event = lambda s, event=None: SimpleNamespace(done=True)
    buf = pool.get_buffer(8192)
    base_ref = weakref.ref(next(iter(pool._all_buffers.values()))[1])
    pool.return_buffer(buf)
    del buf
    assert not queued_done[0]
    pool.clear()
    assert queued_done[0] and events == [('sync', 0, False)]
    gc.collect()
    assert base_ref() is None

    active_pool[0] = None
    events.clear()
    backend_dev1 = tgsw_api._nvidia_tgsw_backend('unowned_dev1', 1)
    backend_dev1._device_id = 1
    orig_close = backend_dev1.close
    backend_dev1.close = lambda: (events.append(('close', 1)), orig_close())
    ntt._DEVICE_TABLE_DEVICES.add(2)
    tgsw._SHARED_TABLE_DEVICES.add(3)
    tlwe._MULTIPLIER_DEVICES.add(4)

    cleared = []
    for name, fn in (('ntt_tables', ntt._device_tables),
                     ('shared_tables', tgsw._shared_ntt_2048_crt28_device_tables),
                     ('multiplier', tlwe._nvidia_polynomial_multiplier)):
        orig_clear = fn.cache_clear
        monkeypatch.setattr(fn, 'cache_clear', lambda n=name, c=orig_clear: (cleared.append((n, list(events))), c()))

    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert [item[1] for item in events if item[0] == 'sync'] == [1, 2, 3, 4]
    assert events.index(('close', 1)) > max(i for i, item in enumerate(events) if item[0] == 'sync')
    assert len(cleared) == 3 and all([item[1] for item in seen if item[0] == 'sync'] == [1, 2, 3, 4] for _, seen in cleared)
    assert not ntt._DEVICE_TABLE_DEVICES and not tgsw._SHARED_TABLE_DEVICES and not tlwe._MULTIPLIER_DEVICES

    events.clear()
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert events == []


def test_live_ciphertext_foreign_use_after_clear_no_reuse_while_pending():
    a, b = Stream(), Stream()
    current = a
    pool = GPUMemoryPool(SimpleNamespace(array=array), enable_prealloc=False)
    pool._current_stream = lambda: (current, None)

    live_bucket, free_bucket = pool.get_buffer(8192), pool.get_buffer(8192)
    free_ref = weakref.ref(pool._all_buffers[free_bucket.data.ptr][1])
    pool.return_buffer(free_bucket)
    del free_bucket

    live_tiny, free_neighbor = pool.get_buffer(256), pool.get_buffer(256)
    free_neighbor_ptr, live_tiny_ptr, live_bucket_ptr = (
        free_neighbor.data.ptr, live_tiny.data.ptr, live_bucket.data.ptr)
    pool.return_buffer(free_neighbor)
    del free_neighbor
    a.drain()

    pool.clear()
    gc.collect()
    assert free_ref() is None and live_bucket_ptr in pool._allocated_buffers
    assert live_tiny_ptr in pool._tiny_slab_allocated and len(pool._tiny_slabs) == 1

    current = b
    pool.record_buffers_use((live_bucket, live_tiny))
    b_event = b.events[-1]
    assert not b_event.done

    current = a
    pool.return_buffers((live_bucket, live_tiny))
    assert pool.get_statistics()['pending_free_count'] == 2

    next_bucket, next_tiny = pool.get_buffer(8192), pool.get_buffer(256)
    assert next_bucket.data.ptr != live_bucket_ptr and next_tiny.data.ptr == free_neighbor_ptr

    b.drain()
    assert b_event.done
    reused_bucket, reused_tiny = pool.get_buffer(8192), pool.get_buffer(256)
    assert reused_bucket.data.ptr == live_bucket_ptr and reused_tiny.data.ptr == live_tiny_ptr
    pool.return_buffers((next_bucket, next_tiny, reused_bucket, reused_tiny))
    a.drain()
    pool.clear()
    assert not pool._has_retained_state()


def test_injected_barrier_record_and_query_failures_then_successful_clear(monkeypatch, backend_registry):
    barrier_fail = [True]
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(
        on_sync=lambda _d: (_ for _ in ()).throw(RuntimeError('injected barrier failure')) if barrier_fail[0] else None))

    a, b = Stream(), Stream()
    current = a
    pool = GPUMemoryPool(SimpleNamespace(array=array, nvidia_backend=True, device_id=0), enable_prealloc=False)
    pool._cuda_current_stream_and_key = lambda _dev=None: (
        current, streams.StreamKey(0, 'stream', 1 if current is a else 2))
    pool._cuda_record_event = lambda s, event=None: s.record(event)

    b_rec, b_qry, b_fin = (pool.get_buffer(8192) for _ in range(3))
    refs = [weakref.ref(pool._all_buffers[x.data.ptr][1]) for x in (b_rec, b_qry, b_fin)]

    current = b
    with patch.object(pool, '_cuda_record_event', side_effect=RuntimeError('record boom')), (
            pytest.raises(RuntimeError, match='record boom')):
        pool.record_buffers_use((b_rec,))
    with patch.object(pool, '_cuda_record_event', return_value=BrokenEvent()):
        pool.record_buffers_use((b_qry,))
    current = a
    pool.return_buffers((b_rec, b_qry))
    with patch.object(pool, '_current_stream_and_key', side_effect=RuntimeError('stream boom')):
        pool.finalize_buffers((b_fin,))
    del b_rec, b_qry, b_fin
    assert pool.get_statistics()['quarantined_count'] == 3

    with pytest.raises(RuntimeError, match='injected barrier failure'):
        pool.clear()
    gc.collect()
    assert all(r() is not None for r in refs)
    barrier_fail[0] = False
    pool.clear()
    gc.collect()
    assert all(r() is None for r in refs) and not pool._has_retained_state()

    barrier_fail[0] = True
    backend = tgsw_api._nvidia_tgsw_backend('flaky_cache', 0)
    backend._device_id = 0
    backend_ref = weakref.ref(backend)
    del backend
    ntt._DEVICE_TABLE_DEVICES.add(0)
    table_clears = []
    orig_clear = ntt._device_tables.cache_clear
    monkeypatch.setattr(ntt._device_tables, 'cache_clear', lambda: (table_clears.append(True), orig_clear()))

    with pytest.raises(RuntimeError, match='injected barrier failure'):
        tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    gc.collect()
    assert backend_ref() is not None and ('flaky_cache', 0) in tgsw_api._NVIDIA_BACKENDS and not table_clears

    barrier_fail[0] = False
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    gc.collect()
    assert backend_ref() is None and not tgsw_api._NVIDIA_BACKENDS and table_clears == [True]
    assert not ntt._DEVICE_TABLE_DEVICES


def test_pool_fixed_device_selection_and_caller_device_restoration(monkeypatch, backend_registry):
    cur_box, alloc_devices, synced_devices, fail_sync = [2], [], [], [False]

    def on_sync(dev_id):
        synced_devices.append((dev_id, cur_box[0]))
        if fail_sync[0]:
            raise RuntimeError('sync error')

    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(current_box=cur_box, on_sync=on_sync))
    monkeypatch.setattr(cupy.cuda.runtime, 'getDevice', lambda: cur_box[0])
    monkeypatch.setattr(cupy.cuda, 'get_current_stream', lambda: cupy.cuda.Stream.null)
    monkeypatch.setattr(streams, 'record_stream_event', lambda s=None, event=None: SimpleNamespace(done=True))

    pool = GPUMemoryPool(
        SimpleNamespace(array=lambda n, dtype=numpy.int32: (alloc_devices.append(cur_box[0]), array(n, dtype=dtype))[1],
                        nvidia_backend=True), enable_prealloc=False)
    assert pool._device_id == 2
    cur_box[0] = 0
    buf = pool.get_buffer(8192)
    assert cur_box[0] == 0 and alloc_devices == [2]
    pool.return_buffer(buf)
    assert cur_box[0] == 0

    fail_sync[0] = True
    with pytest.raises(RuntimeError, match='sync error'):
        pool.clear()
    assert cur_box[0] == 0 and synced_devices == [(2, 2)]

    fail_sync[0] = False
    synced_devices.clear()
    pool.clear()
    assert cur_box[0] == 0 and synced_devices == [(2, 2)] and not pool._has_retained_state()

    synced_devices.clear()
    tgsw_api._nvidia_tgsw_backend('restore_dev', 1)._device_id = 1
    cur_box[0] = 0
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert cur_box[0] == 0 and synced_devices == [(1, 1)]


def test_deferred_cleanup_fifo_ordering_single_owner_and_clear_barrier(monkeypatch, backend_registry, caplog):
    cleanup = DeferredCleanup()
    cleanup.start()
    order = []
    first_entered, release_first = Event(), Event()
    payload = array(64)
    payload_ref = weakref.ref(payload)
    fail_once = [True]

    class FailingJob:
        def __init__(self, buf):
            self.buf, self._device_id = buf, 0

        def __call__(self):
            order.append('failing_job')
            if fail_once[0]:
                raise RuntimeError('cleanup failure')
            self.buf = None

    cleanup.submit(lambda: (order.append('first_start'), first_entered.set(), release_first.wait(5), order.append('first_end')))
    cleanup.submit(FailingJob(payload))
    del payload
    assert first_entered.wait(5)

    drain_before_third_done, third_entered, release_third = Event(), Event(), Event()
    marker_queue = _MarkerSignalQueue(cleanup._queue)
    cleanup._queue = marker_queue
    t_drain = Thread(target=lambda: (cleanup.drain(), drain_before_third_done.set()))
    t_drain.start()
    assert marker_queue.drain_queued.wait(5) and not drain_before_third_done.is_set()
    cleanup.submit(lambda: (third_entered.set(), release_third.wait(5), order.append('third_job')))

    with caplog.at_level('WARNING', logger='veyl_tfhe._deferred_cleanup'):
        release_first.set()
        try:
            assert drain_before_third_done.wait(5) and third_entered.wait(5)
            assert order == ['first_start', 'first_end', 'failing_job']
        finally:
            release_third.set()
        t_drain.join(5)
        cleanup.drain()

    assert order == ['first_start', 'first_end', 'failing_job', 'third_job']
    assert len(caplog.records) == 1 and len(cleanup.retained_jobs()) == 1
    gc.collect()
    assert payload_ref() is not None

    cleanup.drain()
    assert order.count('failing_job') == 1 and len(caplog.records) == 1

    monkeypatch.setattr(tgsw_api, '_POOL_CLEANUP', cleanup)
    monkeypatch.setattr(memory_management, '_POOL_CLEANUP', cleanup)
    fail_once[0] = False
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    gc.collect()
    assert not cleanup.retained_jobs() and payload_ref() is None and order.count('failing_job') == 2

    # clear_nvidia_caches() waits via FIFO barrier for an in-flight worker close.
    token = tgsw_api.retain_nvidia_tgsw_backend('fifo_close', 0, 77)
    backend = tgsw_api._nvidia_tgsw_backend('fifo_close', 0)
    close_entered, allow_close = Event(), Event()
    real_close = backend.close
    backend.close = lambda: (close_entered.set(), assert_wait(allow_close, 5), real_close())
    tgsw_api.finalize_nvidia_tgsw_backend(token)
    assert close_entered.wait(5) and not tgsw_api._DEFERRED_BACKEND_RELEASES
    assert tgsw_api.nvidia_cache_diagnostics()['backend_count'] == 0
    assert not getattr(backend, '_close_complete', False)

    clear_done, clear_result = Event(), {}
    backend_queue = _MarkerSignalQueue(tgsw_api._BACKEND_CLEANUP._queue)
    monkeypatch.setattr(tgsw_api._BACKEND_CLEANUP, '_queue', backend_queue)
    t_clear = Thread(target=lambda: (
        clear_result.setdefault('diag', tgsw_api.clear_nvidia_caches(free_cupy_pool=False)), clear_done.set()))
    t_clear.start()
    try:
        assert backend_queue.drain_queued.wait(5) and not clear_done.wait(0.05)
        assert not getattr(backend, '_close_complete', False)
    finally:
        allow_close.set()
    assert clear_done.wait(5)
    t_clear.join(5)
    assert backend._close_complete and clear_result['diag']['backend_count'] == 0


@pytest.mark.parametrize('mode,retire_via', [
    ('crt28', 'last_owner'), ('crt28', 'lru_eviction'), ('goldilocks', 'last_owner'),
])
def test_key_transform_fences_cover_automatic_backend_retirement(monkeypatch, backend_registry, mode, retire_via):
    stream = Stream()
    owner = streams.StreamKey(0, 'stream', 55)
    sync_log = []
    dev_cls = make_fake_device(on_sync=lambda _d: sync_log.append(('device_sync', mode, retire_via)))

    class DevBuf(Buffer):
        @property
        def device(self):
            return dev_cls(0)

    dev_arr = lambda shape, dtype=numpy.uint64: numpy.empty(shape, dtype).view(DevBuf)

    def make_backend(params, device_id=0):
        b = new_backend(device_id=device_id)
        b.params = SimpleNamespace(
            tlwe_params=SimpleNamespace(mask_size=1, polynomial_degree=2048), decomp_length=2, bs_log2_base=8)
        b.ring = SimpleNamespace(degree=2048)
        b._monolithic_blind_rotate_variant = '2048'
        b._grouped_2048_crt28_available = (mode == 'crt28')
        b._external_product_kernel = SimpleNamespace(transform_tgsw_2048_crt28='crt28_fn')
        b._shared_ntt_2048_crt28_tables = SimpleNamespace(forward_twiddles=dev_arr(16))
        b.ntt = SimpleNamespace(
            forward=lambda coeffs, return_device=False, out=None: dev_arr(coeffs.shape), _tables=dev_arr(16))
        b._current_stream_key = lambda: owner
        return b

    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', make_backend)

    def make_event(s, event=None):
        ev = s.record(event)
        ev.synchronize = lambda: (sync_log.append(('event_sync', mode, retire_via)), s.drain())
        return ev

    fake_cupy = make_fake_cupy(
        stream_fn=lambda: stream, device_cls=dev_cls,
        asarray=lambda x, dtype=None, order=None: numpy.asarray(x, dtype=dtype).view(DevBuf))
    fake_cupy.ndarray = DevBuf
    fake_cupy.empty = lambda shape, dtype=numpy.uint64: dev_arr(shape, dtype=dtype)
    fake_cupy.ascontiguousarray = lambda x, dtype=None: numpy.ascontiguousarray(x, dtype=dtype).view(DevBuf)
    monkeypatch.setattr(tgsw, 'cupy', fake_cupy)
    monkeypatch.setattr(tgsw, 'record_stream_event', make_event)
    monkeypatch.setattr(tgsw, '_launch_blockwise', lambda *a, **kw: None)
    monkeypatch.setattr(tgsw, 'requested_ntt2048_field',
                        lambda _d: tgsw.NTT2048_FIELD_CRT28 if mode == 'crt28' else tgsw.NTT2048_FIELD_GOLDILOCKS)
    monkeypatch.setattr(tgsw, 'validate_crt28_ntt2048_bounds', lambda _p: None)
    monkeypatch.setattr(tgsw, 'stream_key_for', lambda _s, _d=None: owner)

    samples = numpy.zeros((1, 2, 2, 2, 2048), dtype=numpy.int32)
    token = tgsw_api.retain_nvidia_tgsw_backend('transform_key', 0, 9001) if retire_via == 'last_owner' else None
    backend = tgsw_api._nvidia_tgsw_backend('transform_key', 0)
    table_ref = weakref.ref(
        backend._shared_ntt_2048_crt28_tables.forward_twiddles if mode == 'crt28' else backend.ntt._tables)

    assert backend.transform_samples(samples, return_device=True) is not None
    ev = backend._table_use_events[owner]
    assert not ev.done

    if retire_via == 'last_owner':
        del backend
        tgsw_api.release_nvidia_tgsw_backend(token)
    else:
        for idx in range(9):
            tgsw_api._nvidia_tgsw_backend(f'evict_{idx}', 0)
        assert ('transform_key', 0) not in tgsw_api._NVIDIA_BACKENDS
        del backend
        gc.collect()
        tgsw_api._BACKEND_CLEANUP.drain()

    assert ev.done and sync_log == [('event_sync', mode, retire_via)]
    gc.collect()
    assert table_ref() is None

    sync_log.clear()
    b_err = make_backend(None, 0)
    monkeypatch.setattr(tgsw, 'record_stream_event',
                        lambda _s, event=None: (_ for _ in ()).throw(RuntimeError('record err')))
    with pytest.raises(RuntimeError, match='record err'):
        b_err.transform_samples(samples, return_device=True)
    assert b_err._table_use_quarantined is True
    b_err.close()
    assert sync_log == [('device_sync', mode, retire_via)]
    assert b_err._shared_ntt_2048_crt28_tables is None and b_err.ntt is None


def test_global_clear_uses_one_ownership_decision_for_tables(monkeypatch, backend_registry):
    synced, table_clears = [], []
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(sync_log=synced))
    orig_clear = ntt._device_tables.cache_clear
    monkeypatch.setattr(ntt._device_tables, 'cache_clear', lambda: (table_clears.append(True), orig_clear()))

    ntt._DEVICE_TABLE_DEVICES.add(1)
    token = tgsw_api.retain_nvidia_tgsw_backend('owned', 0, 5)
    real_collect = tgsw_api._BACKEND_CLEANUP.collect_retained

    def release_mid_clear():
        monkeypatch.setattr(tgsw_api._BACKEND_CLEANUP, 'collect_retained', real_collect)
        tgsw_api.release_nvidia_tgsw_backend(token)
        return real_collect()

    monkeypatch.setattr(tgsw_api._BACKEND_CLEANUP, 'collect_retained', release_mid_clear)
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert 1 not in synced and not table_clears and 1 in ntt._DEVICE_TABLE_DEVICES

    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    assert 1 in synced and table_clears == [True] and not ntt._DEVICE_TABLE_DEVICES


# ---------------------------------------------------------------------------
# Cyclic-GC handle-lifetime and runtime close regressions
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('sample_kind', ['lwe', 'tlwe', 'poly'])
def test_pool_cyclic_gc_finalize_buffers_and_teardown_never_use_destroyed_handles(monkeypatch, sample_kind):
    violations, destroyed_log, device_syncs = [], [], []
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(sync_log=device_syncs))

    owner_stream = _PoisonOnDelStream('owner_stream', violations, destroyed_log)
    foreign_stream = _PoisonOnDelStream('foreign_stream', violations, destroyed_log)
    live_stream = _PoisonOnDelStream('live_stream', violations, destroyed_log)
    owner_key, foreign_key, live_key = (
        streams.StreamKey(0, 'stream', 101), streams.StreamKey(0, 'stream', 202), streams.StreamKey(0, 'stream', 303))
    current = (owner_stream, owner_key)

    allocator = SimpleNamespace(
        array=lambda shape, dtype=numpy.int32: array(shape, dtype=dtype),
        to_device=lambda arr: array(arr.shape, dtype=arr.dtype), nvidia_backend=True, device_id=0)
    pool = GPUMemoryPool(allocator, enable_prealloc=False)
    pool._cuda_current_stream_and_key = lambda _dev=None: current
    pool._cuda_record_event = lambda s, event=None: s.record(event)

    prior_buf = pool.get_buffer(8192)
    current = (foreign_stream, foreign_key)
    pool.record_buffers_use((prior_buf,))
    current = (owner_stream, owner_key)
    pool.return_buffer(prior_buf)
    del prior_buf

    deferred_buf = pool.get_buffer(8192)
    if sample_kind == 'lwe':
        sample = lwe.LweSampleArray.empty(allocator, lwe.LweParams(16, 0.0, 1.0), (128,), memory_pool=pool)
    elif sample_kind == 'tlwe':
        sample = tlwe.TLweSampleArray.empty(allocator, tlwe.TLweParams(16, 1, 0.0, 1.0, 'NTT'), (4,), memory_pool=pool)
    else:
        sample = polynomials.TorusPolynomialArray.empty(allocator, 16, (4,), memory_pool=pool)

    current = (foreign_stream, foreign_key)
    record_pooled_sample_use(sample)
    with pool._lock:
        pool.finalize_buffers((deferred_buf,))
    del deferred_buf
    current = (live_stream, live_key)

    def _collect_refs():
        tracked = [owner_stream, foreign_stream, pool._stream_state[owner_key].last_event]
        tracked.extend(ev for entry in pool._pending_free for ev in entry.events)
        tracked.extend(ev for _, (ev, _) in pool._deferred_returns if ev is not None)
        for rec in (*pool._allocated_buffers.values(), *pool._tiny_slab_allocated.values()):
            tracked.extend((rec.foreign_events or {}).values())
            if rec.owner_event is not None:
                tracked.append(rec.owner_event)
        return [weakref.ref(h) for h in tracked]

    handle_refs = _collect_refs()
    del _collect_refs

    target_pool_id = id(pool)
    pool_ref, sample_ref = weakref.ref(pool), weakref.ref(sample)
    finalize_calls, return_calls_during_gc, fresh_pool_refs = [], [], []
    orig_fin, orig_ret, orig_td = (
        GPUMemoryPool.finalize_buffers, GPUMemoryPool._return_buffers_locked, GPUMemoryPool._teardown)

    monkeypatch.setattr(GPUMemoryPool, 'finalize_buffers', lambda self, bufs: (
        finalize_calls.append((self._torn_down, self._self_ref() is None, len(bufs))) if id(self) == target_pool_id else None,
        orig_fin(self, bufs))[1])
    monkeypatch.setattr(GPUMemoryPool, '_return_buffers_locked', lambda self, bufs, comp=None, *, stream_and_key=None: (
        return_calls_during_gc.append(len(bufs)) if id(self) == target_pool_id else None,
        orig_ret(self, bufs, comp, stream_and_key=stream_and_key))[1])
    monkeypatch.setattr(GPUMemoryPool, '_teardown', lambda self: (
        fresh_pool_refs.append(weakref.ref(self)) if id(self) == target_pool_id else None,
        orig_td(self))[1])

    worker_started, release_worker = Event(), Event()
    memory_management._POOL_CLEANUP.submit(lambda: (worker_started.set(), release_worker.wait()))
    assert worker_started.wait(timeout=5.0)

    cycle = [pool, sample, owner_stream, foreign_stream]
    cycle.append(cycle)
    pool._test_cycle = cycle
    del pool, sample, owner_stream, foreign_stream, cycle

    try:
        gc.collect()
        assert finalize_calls and all((not td) and wc and c > 0 for td, wc, c in finalize_calls)
        assert not return_calls_during_gc and not device_syncs
    finally:
        release_worker.set()

    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert not violations and device_syncs == [0]
    assert pool_ref() is None and sample_ref() is None
    assert len(fresh_pool_refs) == 1 and fresh_pool_refs[0]() is None
    assert all(r() is None for r in handle_refs) and 'owner_stream' in destroyed_log


def test_pool_cyclic_clear_skips_destroyed_events(monkeypatch):
    violations, destroyed_log, device_syncs, clear_ran = [], [], [], []
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(sync_log=device_syncs))
    live_stream = _PoisonOnDelStream('live_stream', violations, destroyed_log)
    live_key = streams.StreamKey(0, 'stream', 303)
    allocator = SimpleNamespace(array=array, nvidia_backend=True, device_id=0)

    pool2 = GPUMemoryPool(allocator, enable_prealloc=False)
    pool2._cuda_current_stream_and_key = lambda _dev=None: (live_stream, live_key)
    pool2._cuda_record_event = lambda s, event=None: s.record(event)
    buf2 = pool2.get_buffer(8192)
    pool2._allocated_buffers[int(buf2.data.ptr)].owner_event = _PoisonOnDelEvent('clear_owner_ev', violations, destroyed_log)
    pool2._stream_state[live_key].last_event = _PoisonOnDelEvent('clear_last_ev', violations, destroyed_log)
    pool2._deferred_returns.append(((buf2,), (_PoisonOnDelEvent('clear_def_ev', violations, destroyed_log), False)))

    class CyclicClearWrapper:
        def __init__(self, target_pool, live_buf):
            self.pool, self.buf = target_pool, live_buf

        def __del__(self):
            clear_ran.append(self.pool._self_ref() is None)
            self.pool.clear()

    wrapper = CyclicClearWrapper(pool2, buf2)
    wrapper._cycle = [wrapper]
    pool2_ref, wrapper_ref = weakref.ref(pool2), weakref.ref(wrapper)
    del pool2, buf2, wrapper

    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert clear_ran == [True] and not violations and device_syncs == [0]
    assert pool2_ref() is None and wrapper_ref() is None


@pytest.mark.parametrize('cyclic', [True, False])
def test_evicted_backend_cyclic_gc_never_uses_destroyed_events(monkeypatch, backend_registry, cyclic):
    violations, destroyed_log, synced_events, device_syncs = [], [], [], []
    dev_cls = make_fake_device(sync_log=device_syncs)
    monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(ndarray=Buffer, cuda=SimpleNamespace(Device=dev_cls)))
    monkeypatch.setattr(cupy.cuda, 'Device', dev_cls)
    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', lambda params, device_id=0: new_backend(device_id=device_id, with_tables=True))

    backend = tgsw_api._nvidia_tgsw_backend('cyclic_evict', 0)
    for idx in range(9):
        tgsw_api._nvidia_tgsw_backend(f'fill_{idx}', 0)
    assert ('cyclic_evict', 0) not in tgsw_api._NVIDIA_BACKENDS

    evs = _attach_poison_events(backend, 'evict', violations, destroyed_log, synced_events)
    target_id = id(backend)
    backend_ref, table_ref = weakref.ref(backend), weakref.ref(backend.ntt._tables)
    ev_refs = [weakref.ref(e) for e in evs]
    fresh_refs, observed_weakref_cleared = [], []
    orig_close = tgsw.NvidiaTGswNTT.close

    def spy_close(self):
        if id(self) == target_id:
            observed_weakref_cleared.append(self._weakref_cleared())
            fresh_refs.append((weakref.ref(self), weakref.ref(self.ntt._tables)))
        return orig_close(self)

    monkeypatch.setattr(tgsw.NvidiaTGswNTT, 'close', spy_close)
    if cyclic:
        backend._test_cycle = [backend]
    del backend, evs
    if cyclic:
        gc.collect()
    tgsw_api._BACKEND_CLEANUP.drain()
    gc.collect()

    assert not violations and observed_weakref_cleared == [cyclic]
    assert backend_ref() is None and table_ref() is None
    assert len(fresh_refs) == 1 and all(r() is None for r in fresh_refs[0])
    assert all(r() is None for r in ev_refs)
    expected_names = {'evict_ws_ev', 'evict_tbl_ev', 'evict_ret_ev'}
    assert set(destroyed_log) == expected_names
    if cyclic:
        assert not synced_events and device_syncs == [0]
    else:
        assert set(synced_events) == expected_names and not device_syncs


def test_direct_backend_cyclic_owner_public_close_never_queries_destroyed_events(monkeypatch):
    violations, destroyed_log, synced_events, device_syncs = [], [], [], []
    dev_cls = make_fake_device(sync_log=device_syncs)
    monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(ndarray=Buffer, cuda=SimpleNamespace(Device=dev_cls)))
    monkeypatch.setattr(cupy.cuda, 'Device', dev_cls)

    # Create events before wrapper so CPython cyclic GC finalizes them first.
    backend = new_backend(device_id=0, with_tables=True)
    evs = _attach_poison_events(backend, 'direct', violations, destroyed_log, synced_events)
    close_ran, destroyed_at_close = [], []

    class UserWrapper:
        def __init__(self, b):
            self.backend = b

        def __del__(self):
            destroyed_at_close.extend(destroyed_log)
            close_ran.append(self.backend._weakref_cleared())
            self.backend.close()

    wrapper = UserWrapper(backend)
    wrapper._cycle = [wrapper]
    refs = [weakref.ref(wrapper), weakref.ref(backend), weakref.ref(backend.ntt._tables), *(weakref.ref(e) for e in evs)]
    del wrapper, backend, evs
    gc.collect()
    gc.collect()

    assert close_ran == [True] and not violations and not synced_events and device_syncs == [0]
    assert set(destroyed_at_close) == {'direct_ws_ev', 'direct_tbl_ev', 'direct_ret_ev'}
    assert all(r() is None for r in refs)


def test_cyclic_backref_owners_do_not_pin_pool_or_evicted_backend(monkeypatch, backend_registry):
    device_syncs = []
    monkeypatch.setattr(cupy.cuda, 'Device', make_fake_device(sync_log=device_syncs))

    # 1. Stream.from_external(owner) -> owner -> pool.
    class StreamOwner:
        def __init__(self, ptr):
            self._ptr, self.pool = ptr, None

        def __cuda_stream__(self):
            return (0, self._ptr)

    stream_owner = StreamOwner(0x123400)
    ext_stream = cupy.cuda.Stream.from_external(stream_owner)
    assert not isinstance(ext_stream, cupy.cuda.ExternalStream)
    stream_key = streams.StreamKey(0, 'stream', 0x123400)

    pool1 = GPUMemoryPool(SimpleNamespace(array=array, nvidia_backend=True, device_id=0), enable_prealloc=False)
    stream_owner.pool = pool1
    pool1._cuda_current_stream_and_key = lambda _dev=None: (ext_stream, stream_key)
    pool1._cuda_record_event = lambda _s, event=None: SimpleNamespace(done=False)
    buf1 = pool1.get_buffer(8192)
    assert pool1._stream_state[stream_key].owner_stream is ext_stream
    refs1 = [weakref.ref(pool1), weakref.ref(stream_owner)]
    del pool1, stream_owner, ext_stream, buf1
    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert all(r() is None for r in refs1) and device_syncs == [0]

    # 2. UnownedMemory(owner=alloc_owner) -> alloc_owner -> pool.
    device_syncs.clear()

    class AllocOwner:
        target = None

    pool_alloc_owner, next_ptr = AllocOwner(), [0x400000]

    def unowned_array(shape, dtype=numpy.int32):
        size = int(numpy.prod(shape)) * numpy.dtype(dtype).itemsize
        ptr = next_ptr[0]
        next_ptr[0] += max(256, size)
        mem = cupy.cuda.UnownedMemory(ptr, size, owner=pool_alloc_owner, device_id=0)
        return cupy.ndarray(shape, dtype=dtype, memptr=cupy.cuda.MemoryPointer(mem, 0))

    pool2 = GPUMemoryPool(SimpleNamespace(array=unowned_array, nvidia_backend=True, device_id=0), enable_prealloc=False)
    pool_alloc_owner.target = pool2
    live_stream = SimpleNamespace(record=lambda e=None: SimpleNamespace(done=False))
    pool2._cuda_current_stream_and_key = lambda _dev=None: (live_stream, streams.StreamKey(0, 'stream', 0x555))
    pool2._cuda_record_event = lambda s, event=None: s.record(event)
    pool2.return_buffer(pool2.get_buffer(8192))
    refs2 = [weakref.ref(pool2), weakref.ref(pool_alloc_owner)]
    del pool2, pool_alloc_owner, unowned_array
    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert all(r() is None for r in refs2) and device_syncs == [0]

    # 3. UnownedMemory in evicted backend's _retired_workspaces -> owner -> backend.
    device_syncs.clear()
    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', lambda p, device_id=0: new_backend(device_id=device_id, with_tables=True))
    backend = tgsw_api._nvidia_tgsw_backend('backref_evict', 0)
    for idx in range(9):
        tgsw_api._nvidia_tgsw_backend(f'backref_fill_{idx}', 0)
    backend_alloc_owner = AllocOwner()
    backend_alloc_owner.target = backend
    ret_arr = cupy.ndarray((16,), dtype=cupy.int32, memptr=cupy.cuda.MemoryPointer(
        cupy.cuda.UnownedMemory(0x800000, 64, owner=backend_alloc_owner, device_id=0), 0))
    violations, destroyed_log = [], []
    backend._retired_workspaces.append(((ret_arr,), _PoisonOnDelEvent('backref_ret_ev', violations, destroyed_log)))

    target_id, fresh_refs = id(backend), []
    orig_close = tgsw.NvidiaTGswNTT.close
    monkeypatch.setattr(tgsw.NvidiaTGswNTT, 'close', lambda self: (
        fresh_refs.append(weakref.ref(self)) if id(self) == target_id else None, orig_close(self))[1])
    refs3 = [weakref.ref(backend), weakref.ref(backend_alloc_owner)]
    del backend, backend_alloc_owner, ret_arr
    gc.collect()
    tgsw_api._BACKEND_CLEANUP.drain()
    gc.collect()
    assert not violations and device_syncs == [0]
    assert all(r() is None for r in refs3) and len(fresh_refs) == 1 and fresh_refs[0]() is None


def test_context_cyclic_gc_releases_backend_events_safely(backend_registry):
    # Context + thread in a reference cycle releases backend events safely.
    violations, destroyed_log, synced_events, closed = [], [], [], []
    token = tgsw_api.retain_nvidia_tgsw_backend('ctx_cycle', 0, 777)
    backend = tgsw_api._nvidia_tgsw_backend('ctx_cycle', 0)
    ev = _PoisonOnDelEvent('ctx_ws_ev', violations, destroyed_log, done=False, synced_log=synced_events)
    backend._workspace_group_events['k'] = ev
    backend_ref, ev_ref = weakref.ref(backend), weakref.ref(ev)
    del backend, ev

    thread = SimpleNamespace(close=lambda: closed.append(True))
    ctx = object.__new__(api_high_level.Context)
    ctx.__dict__.update(
        _owns_thread=True, thread=thread, memory_pool=None,
        _nvidia_backend_tokens={token}, _is_finalizing=sys.is_finalizing,
        _finalize_nvidia_tgsw_backend=tgsw_api.finalize_nvidia_tgsw_backend)
    thread._cycle, ctx._cycle = ctx, thread
    del ctx, thread
    gc.collect()
    tgsw_api._BACKEND_CLEANUP.drain()
    gc.collect()
    assert not violations and synced_events == ['ctx_ws_ev'] and closed == [True]
    assert backend_ref() is None and ev_ref() is None and destroyed_log == ['ctx_ws_ev']


def test_pool_restored_current_stream_monkeypatch_keeps_fencing():
    real_stream = SimpleNamespace(name='real_stream')
    real_key = streams.StreamKey(0, 'stream', 0xABC)
    recorded = []
    pool = GPUMemoryPool(SimpleNamespace(array=array, nvidia_backend=True, device_id=0), enable_prealloc=False)
    pool._cuda_current_stream_and_key = lambda _dev=None: (real_stream, real_key)
    pool._cuda_record_event = lambda s, event=None: (recorded.append(s), SimpleNamespace(done=True))[1]

    assert '_current_stream' not in pool.__dict__
    assert pool._current_stream_and_key() == (real_stream, real_key)
    fake_stream = SimpleNamespace(name='fake_stream')
    mp = pytest.MonkeyPatch()
    mp.setattr(pool, '_current_stream', lambda: (fake_stream, None))
    assert pool._current_stream_and_key() == (fake_stream, (fake_stream, None))
    mp.undo()

    assert '_current_stream' in pool.__dict__
    assert pool._current_stream_and_key() == (real_stream, real_key)
    assert '_current_stream' not in pool.__dict__ and pool._stream_has_events(real_stream) is True
    pool._record_event(real_stream)
    assert recorded == [real_stream]


@pytest.mark.parametrize('partial_failure', [False, True])
def test_evaluator_lut_retires_behind_consumer_stream_events(monkeypatch, partial_failure):
    stream_a, stream_b = Stream(check_wait=True), Stream(check_wait=True)
    key_a, key_b = streams.StreamKey(0, 'stream', 701), streams.StreamKey(0, 'stream', 702)
    current = (stream_a, key_a)
    device_syncs, synced_streams = [], []
    release_b, waiting_b = Event(), Event()
    dev_cls = make_fake_device(sync_log=device_syncs)

    def record_event(stream, event=None):
        ev = stream.record(event)
        if stream is stream_b:
            def sync():
                waiting_b.set()
                assert release_b.wait(timeout=5.0)
                synced_streams.append('b')
                stream.drain()
            ev.synchronize = sync
        else:
            ev.synchronize = lambda s=stream: (synced_streams.append('a'), s.drain())
        return ev

    monkeypatch.setattr(streams, 'current_stream_and_key', lambda _dev=None: current)
    monkeypatch.setattr(streams, 'record_stream_event', record_event)
    fake_cupy = make_fake_cupy(stream_fn=lambda: current[0], device_cls=dev_cls)

    ev = object.__new__(integer.SignedIntegerEvaluator)
    ev._cupy = fake_cupy
    ev.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    ev.cloud_key = SimpleNamespace(bootstrap_key=object(), keyswitch_key=object())
    ev.params = ev.memory_pool = None
    ev._lut_names = ('a', 'b')
    ev._lut_index = {'a': 0, 'b': 1}
    ev._upload_luts(numpy.arange(16, dtype=numpy.int32).reshape(2, 8))
    ev._get_lut_indices(('a', 'b'), 3)
    ev._wave_width = lambda lanes: 2
    ev.reset_stats()

    stream_a.drain()
    current = (stream_b, key_b)
    pending_refs, calls = [], [0]

    def fake_bootstrap_lut(*args, lut_indices=None, **kwargs):
        calls[0] += 1
        pending_refs.extend([weakref.ref(args[4]), weakref.ref(lut_indices)])
        if partial_failure and calls[0] == 2:
            raise RuntimeError('mid-wave failure')

    monkeypatch.setattr(integer, 'bootstrap_lut', fake_bootstrap_lut)
    monkeypatch.setattr(integer, 'lwe_stack', lambda *a, **kw: numpy.ones((2, 3)))
    monkeypatch.setattr(integer, 'empty_ciphertext', lambda *a, **kw: numpy.ones((2, 3)))

    items = [(numpy.ones(3), name) for name in ('a', 'b', 'a', 'b')]
    if partial_failure:
        with pytest.raises(RuntimeError, match='mid-wave failure'):
            ev._bootstrap_wave(items, [(1, 1)] * 4)
    else:
        ev._bootstrap_wave(items[:2], [(1, 1)] * 2)

    table_ref = weakref.ref(ev._device_lut_table)
    idx_ref = weakref.ref(ev._lut_idx_cache[(('a', 'b'), 3)].array)
    del ev
    gc.collect()
    try:
        assert waiting_b.wait(timeout=5.0)
        assert table_ref() is not None and idx_ref() is not None
        assert all(ref() is not None for ref in pending_refs)
    finally:
        release_b.set()

    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert table_ref() is None and idx_ref() is None
    assert synced_streams == ['b'] and not device_syncs


@pytest.fixture
def closable_evaluator(monkeypatch):
    """An evaluator with mock arrays, on a stream that finishes only when it is drained."""
    stream, device_syncs = Stream(), []
    dev_cls = make_fake_device(sync_log=device_syncs)
    monkeypatch.setattr(cupy.cuda, 'Device', dev_cls)
    monkeypatch.setattr(streams, 'current_stream_and_key',
                        lambda _dev=None: (stream, streams.StreamKey(0, 'stream', 901)))

    def record_event(target, event=None):
        event = target.record(event)
        event.synchronize = lambda: (assert_wait(stream.release), target.drain())
        return event

    stream.release = Event()
    monkeypatch.setattr(streams, 'record_stream_event', record_event)
    monkeypatch.setattr(integer, 'bootstrap_lut', lambda *a, **kw: None)
    monkeypatch.setattr(integer, 'empty_ciphertext', lambda *a, **kw: numpy.ones((1, 3)))
    ev = object.__new__(integer.SignedIntegerEvaluator)
    ev._cupy = make_fake_cupy(device_cls=dev_cls)
    ev.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    ev.cloud_key = SimpleNamespace(bootstrap_key=object(), keyswitch_key=object())
    ev.params = ev.memory_pool = None
    ev.signed_radius, ev.max_gain = 0.125, 9
    ev._lut_names, ev._lut_index = ('sign_s',), {'sign_s': 0}
    ev._wave_width = lambda lanes: 2
    ev.reset_stats()
    ev._upload_luts(numpy.arange(8, dtype=numpy.int32).reshape(1, 8))
    yield ev, stream, device_syncs
    stream.release.set()
    memory_management._POOL_CLEANUP.drain()


def test_evaluator_close_retires_luts_once_after_submitted_work(closable_evaluator, monkeypatch):
    ev, stream, device_syncs = closable_evaluator
    jobs, submit = [], memory_management._POOL_CLEANUP.submit
    monkeypatch.setattr(memory_management._POOL_CLEANUP, 'submit', lambda job: (jobs.append(job), submit(job)))
    key, arrays = ev.cloud_key, dict(vars(ev.cloud_key))
    with ev as entered:
        assert entered is ev
        ev._bootstrap_wave([(numpy.ones(3), 'sign_s')], [(1, 1)])
        table = weakref.ref(ev._device_lut_table)
    ev.close()
    assert len(jobs) == 1 and table() is not None

    stream.release.set()
    memory_management._POOL_CLEANUP.drain()
    ev.close()
    gc.collect()
    assert len(jobs) == 1 and table() is None and not device_syncs
    assert ev.cloud_key is key and vars(key) == arrays and ev.stats_snapshot()['pbs_calls'] == 1


def test_evaluator_close_waits_for_a_wave_of_another_thread(closable_evaluator, monkeypatch):
    ev, stream, _ = closable_evaluator
    stream.release.set()
    in_wave, finish_wave, tables = Event(), Event(), []

    def slow_bootstrap(thr, out, bk, ks, tv, src, **kwargs):
        in_wave.set()
        assert_wait(finish_wave)
        tables.append(ev._device_lut_table is not None and ev._device_luts['sign_s'] is tv)

    monkeypatch.setattr(integer, 'bootstrap_lut', slow_bootstrap)
    wave = [(numpy.ones(3), 'sign_s')], [(1, 1)]
    with ThreadPoolExecutor(1) as pool:
        submitted = pool.submit(ev._bootstrap_wave, *wave)
        try:
            assert_wait(in_wave)
            ev.close()
            memory_management._POOL_CLEANUP.drain()
            assert not ev._lut_retired
            with pytest.raises(RuntimeError, match='Evaluator is closed'):
                ev._bootstrap_wave(*wave)
        finally:
            finish_wave.set()
        assert len(submitted.result(timeout=2.0)) == 1
    memory_management._POOL_CLEANUP.drain()
    assert tables == [True] and ev._lut_retired and ev._device_lut_table is None


def _evaluator_calls(ev, x, expr):
    return (
        lambda: ev.unpack_bits(x), lambda: ev.pack_bits([x]),
        lambda: ev.copy_bit(x), lambda: ev.negate_bit(x), lambda: ev.trivial_constant(True, (2,)),
        lambda: ev.linear_comb([(1, x)]), lambda: ev.pbs_wave([(expr, 'sign_s')]), lambda: ev.pbs_wave([]))


def test_closed_gpu_evaluator_rejects_operations_and_recorded_calls(closable_evaluator, monkeypatch):
    ev, _, _ = closable_evaluator
    monkeypatch.setattr(integer, '_check_context_open', lambda *a: None)
    monkeypatch.setattr(integer, '_check_cloud_key_loaded', lambda *a: None)
    batch = ev.batch()
    recorded = batch.trivial_constant(True, (2,), bit_width=2)
    expr = batch.linear_comb([(1, recorded)])
    ev.close()
    for call in (*_evaluator_calls(ev, recorded, expr), *_evaluator_calls(batch, recorded, expr),
                 ev.batch, ev.__enter__, batch.run, lambda: batch.run(recorded)):
        with pytest.raises(RuntimeError, match='Evaluator is closed'):
            call()


def test_closed_plaintext_evaluator_rejects_operations_and_recorded_calls():
    with integer.PlaintextSignedEvaluator() as ev:
        x = ev.encrypt_uint([1, 2], 2)
        batch = ev.batch()
        recorded = integer.add(batch, x, x)
        result, = batch.run(recorded)
        assert ev.decrypt_uint(result).tolist() == [2, 0]
        expr = ev.linear_comb([(1, x)])
    ev.close()
    for call in (*_evaluator_calls(ev, x, expr), ev.batch, ev.__enter__, lambda: integer.add(ev, x, x),
                 lambda: integer.add(batch, x, x), lambda: batch.run(recorded), lambda: ev.encrypt_uint([1], 2),
                 lambda: ev.encrypt_bits([True]), lambda: ev.decrypt_bits(x),
                 lambda: ev.decrypt_uint(x), lambda: ev.decrypt_integer(x)):
        with pytest.raises(RuntimeError, match='Evaluator is closed'):
            call()
    with pytest.raises(ZeroDivisionError):
        with integer.PlaintextSignedEvaluator() as failed:
            raise ZeroDivisionError
    assert failed._closed and ev.stats_snapshot()['pbs_calls'] > 0


def test_evaluator_lut_cyclic_gc_and_failure_use_device_barrier(monkeypatch, caplog):
    violations, destroyed_log, synced_events, device_syncs = [], [], [], []
    dev_cls = make_fake_device(sync_log=device_syncs)
    fake_cupy = make_fake_cupy(device_cls=dev_cls)
    monkeypatch.setattr(cupy.cuda, 'Device', dev_cls)

    ev = object.__new__(integer.SignedIntegerEvaluator)
    ev._cupy = fake_cupy
    ev.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    ev.cloud_key = SimpleNamespace(bootstrap_key=object(), keyswitch_key=object())
    ev.params = ev.memory_pool = None
    ev._lut_names = ('a',)
    ev._lut_index = {'a': 0}
    ev._wave_width = lambda lanes: 2
    ev.reset_stats()
    ev_names = iter(('lut_ready', 'lut_use'))
    cur_stream = [SimpleNamespace(wait_event=lambda _e: None), streams.StreamKey(0, 'stream', 801)]
    monkeypatch.setattr(streams, 'current_stream_and_key', lambda _d=None: tuple(cur_stream))
    monkeypatch.setattr(streams, 'record_stream_event', lambda _s, event=None: _PoisonOnDelEvent(
        next(ev_names), violations, destroyed_log, done=False, synced_log=synced_events))
    monkeypatch.setattr(integer, 'bootstrap_lut', lambda *a, **kw: None)
    monkeypatch.setattr(integer, 'empty_ciphertext', lambda *a, **kw: numpy.ones((1, 3)))
    ev._upload_luts(numpy.arange(8, dtype=numpy.int32).reshape(1, 8))
    cur_stream[1] = streams.StreamKey(0, 'stream', 802)
    ev._bootstrap_wave([(numpy.ones(3), 'a')], [(1, 1)])

    refs = [weakref.ref(ev), weakref.ref(ev._device_lut_table)]
    ev._cycle = [ev]
    del ev
    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert not violations and not synced_events and device_syncs == [0]
    assert set(destroyed_log) == {'lut_ready', 'lut_use'}
    assert all(r() is None for r in refs)

    # Recording failure quarantines and falls back to device sync without masking submission errors.
    device_syncs.clear()
    ev2 = object.__new__(integer.SignedIntegerEvaluator)
    ev2._cupy = fake_cupy
    ev2.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    ev2.cloud_key = SimpleNamespace(bootstrap_key=object(), keyswitch_key=object())
    ev2.params = ev2.memory_pool = None
    ev2._lut_names = ('a',)
    ev2._lut_index = {'a': 0}
    monkeypatch.setattr(streams, 'record_stream_event', lambda _s, event=None: SimpleNamespace(done=True))
    ev2._upload_luts(numpy.arange(8, dtype=numpy.int32).reshape(1, 8))
    ev2._wave_width = lambda lanes: 2
    ev2.reset_stats()
    monkeypatch.setattr(streams, 'record_stream_event',
                        lambda _s, event=None: (_ for _ in ()).throw(RuntimeError('event err')))
    monkeypatch.setattr(integer, 'bootstrap_lut',
                        lambda *a, **kw: (_ for _ in ()).throw(ValueError('submit err')))
    monkeypatch.setattr(integer, 'empty_ciphertext', lambda *a, **kw: numpy.ones((1, 3)))
    with pytest.raises(ValueError, match='submit err'):
        ev2._bootstrap_wave([(numpy.ones(3), 'a')], [(1, 1)])
    quarantined = ev2._lut_use_quarantined
    table_ref2 = weakref.ref(ev2._device_lut_table)
    del ev2
    assert quarantined is True
    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    assert device_syncs == [0] and table_ref2() is None

    # Failed device sync during retirement retains arrays until clear_nvidia_caches retries.
    fail_sync = [True]

    def flakey_sync(_dev_id):
        if fail_sync[0]:
            raise RuntimeError('sticky sync err')
        device_syncs.append(_dev_id)

    device_syncs.clear()
    flakey_dev = make_fake_device(on_sync=flakey_sync)
    flakey_cupy = make_fake_cupy(device_cls=flakey_dev)
    monkeypatch.setattr(cupy.cuda, 'Device', flakey_dev)
    monkeypatch.setattr(streams, 'record_stream_event', lambda _s, event=None: SimpleNamespace(done=False))
    ev3 = object.__new__(integer.SignedIntegerEvaluator)
    ev3._cupy = flakey_cupy
    ev3.thr = SimpleNamespace(nvidia_backend=True, device_id=0)
    ev3._lut_names = ('a',)
    ev3._lut_index = {'a': 0}
    ev3._upload_luts(numpy.arange(8, dtype=numpy.int32).reshape(1, 8))
    ev3._lut_use_quarantined = True
    table_ref3 = weakref.ref(ev3._device_lut_table)
    del ev3
    gc.collect()
    memory_management._POOL_CLEANUP.drain()
    gc.collect()
    alive_before = table_ref3() is not None
    assert alive_before and memory_management._POOL_CLEANUP.retained_jobs()
    fail_sync[0] = False
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    caplog.clear()
    gc.collect()
    assert table_ref3() is None and not memory_management._POOL_CLEANUP.retained_jobs()


def test_unload_cloud_key_contracts_and_failures(monkeypatch, backend_registry):
    import io
    import pickle
    from veyl_tfhe import _compact, api_low_level, gates

    dropped, closed, syncs = [], [], []
    flags = {'sync': False, 'drop': False, 'close': False}

    def make_backend(_params, device_id=0):
        backend = new_backend(device_id=device_id)
        orig_close = backend.close

        def drop(ptr):
            if flags['drop']:
                raise MemoryError('drop boom')
            dropped.append(ptr)

        def close():
            if flags['close']:
                raise RuntimeError('close boom')
            closed.append(backend)
            orig_close()

        backend.drop_key_graphs = drop
        backend.close = close
        backend.diagnostics = lambda: {
            'workspace_cache_groups': 0, 'workspace_cache_bytes': 0,
            'graph_count': 0, 'graph_capture_failures': 0}
        return backend

    monkeypatch.setattr(tgsw_api, 'NvidiaTGswNTT', make_backend)
    params = api_low_level.VeylParameters(
        security_profile=None, tlwe_polynomial_degree=16, lwe_dimension=8,
        bootstrap_decomp_length=2, bootstrap_log2_base=8, keyswitch_decomp_length=2)

    class StorageStub:
        def __init__(self, ptr, dev_id=0):
            self.data = SimpleNamespace(ptr=ptr)
            self.device = SimpleNamespace(id=dev_id)

    def make_key(ptr, dev_id=0):
        tg = object.__new__(tgsw.NvidiaTransformedTGswSampleArray)
        tg.params = params.tgsw_params
        tg.storage = StorageStub(ptr, dev_id)
        ks = lwe.LweKeyswitchKey(lwe.LweSampleArray(
            params.in_out_params, array((16, 2, 8)), array((16, 2)), array((16, 2), numpy.float32)))
        return api_high_level.VeylCloudKey(params, bootstrap.BootstrapKey(params.in_out_params, tg), ks)

    def make_ctx(dev_id=0):
        ctx = object.__new__(api_high_level.Context)

        def sync():
            syncs.append(ctx._close_lock.locked())
            if flags['sync']:
                raise RuntimeError('sync boom')

        ctx.__dict__.update(
            thread=SimpleNamespace(
                nvidia_backend=True, device_id=dev_id, synchronize=sync,
                close=lambda: None, array=array, to_device=lambda x: array(numpy.shape(x))),
            _owns_thread=False, _close_lock=Lock(), _nvidia_backend_tokens=set(), _closed=False,
            _is_finalizing=sys.is_finalizing, _finalize_nvidia_tgsw_backend=tgsw_api.finalize_nvidia_tgsw_backend,
            memory_pool=SimpleNamespace(clear=lambda: (_ for _ in ()).throw(AssertionError('pool trimmed'))))
        return ctx

    ctx0, ctx_other, ctx_dev1 = make_ctx(0), make_ctx(0), make_ctx(1)
    ck1, ck2 = make_key(0x1000, 0), make_key(0x2000, 0)
    ctx0._retain_nvidia_backend(ck1)
    ctx0._retain_nvidia_backend(ck2)

    # Validation: wrong type, CPU context, wrong owner, mismatched device, shared/aliased key.
    with pytest.raises(TypeError, match='VeylCloudKey'):
        ctx0.unload_cloud_key(object())
    with api_high_level.Context(api='CPU') as cpu_ctx, pytest.raises(ValueError, match='NVIDIA GPU'):
        cpu_ctx.unload_cloud_key(ck1)
    with pytest.raises(ValueError, match='not owned'):
        ctx_other.unload_cloud_key(ck1)
    with pytest.raises(ValueError, match='CUDA device 0.*context device 1'):
        ctx_dev1.make_virtual_machine(ck1)
    assert not ctx_dev1._nvidia_backend_tokens
    assert tgsw_api._NVIDIA_KEY_REFS[((params.tgsw_params, 0), 0x1000)] == 1

    ctx_other._retain_nvidia_backend(make_key(0x1000, 0))
    with pytest.raises(RuntimeError, match='another context'):
        ctx0.unload_cloud_key(ck1)
    ctx_other.memory_pool = None
    ctx_other.close()

    # Sync failure runs outside locks and preserves the key and backend token.
    flags['sync'] = True
    with pytest.raises(RuntimeError, match='sync boom'):
        ctx0.unload_cloud_key(ck1)
    assert syncs == [False] and ck1.bootstrap_key is not None and len(ctx0._nvidia_backend_tokens) == 2
    flags['sync'] = False

    # Failed drop_key_graphs on a shared backend retains old storage until explicit clear.
    vm1 = ctx0.make_virtual_machine(ck1)
    ev1 = object.__new__(integer.SignedIntegerEvaluator)
    ev1.__dict__.update(
        _context=ctx0, thr=ctx0.thread, cloud_key=ck1, params=params,
        signed_radius=0.125, max_gain=9, memory_pool=None)
    batch1 = ev1.batch()
    rec = batch1.trivial_constant([True], (1,))
    storage_ref = weakref.ref(ck1.bootstrap_key.tgsw.storage)

    flags['drop'] = True
    with pytest.raises(MemoryError, match='drop boom'):
        ctx0.unload_cloud_key(ck1)
    gc.collect()
    alive_after_fail = storage_ref() is not None
    assert alive_after_fail and not dropped and tgsw_api._BACKEND_CLEANUP.retained_jobs()

    flags['drop'] = False
    tgsw_api.clear_nvidia_caches(free_cupy_pool=False)
    gc.collect()
    assert dropped == [0x1000] and not closed
    assert not tgsw_api._BACKEND_CLEANUP.retained_jobs() and storage_ref() is None

    # Repeated unload on owning context is a no-op; foreign context errors.
    ctx0.unload_cloud_key(ck1)
    assert len(syncs) == 2
    with pytest.raises(ValueError, match='not owned'):
        make_ctx(0).unload_cloud_key(ck1)

    # Unloaded key is rejected across properties, dump, VM, evaluator, batch, multibit, and gates.
    ct = lwe.LweSampleArray.empty(ctx0.thread, params.in_out_params, (1, 2))
    ba = integer.BitArray(ct, integer.Encoding.SIGNED, l1_norm=1, bit_width=2)
    for call in (
        lambda: ck1.bootstrap_key,
        lambda: ck1.keyswitch_key,
        lambda: ck1.dump(io.BytesIO()),
        lambda: ctx0.make_virtual_machine(ck1),
        lambda: vm1.gate_nand(ct, ct),
        lambda: ev1.batch(),
        lambda: ev1.unpack_bits(ba),
        lambda: batch1.run(rec),
        lambda: gates.gate_nand(ctx0.thread, ck1, ct, ct, ct),
        lambda: gates.gate_not(ctx0.thread, ck1, ct, ct),
        lambda: gates.gate_copy(ctx0.thread, ck1, ct, ct),
        lambda: gates.gate_constant(ctx0.thread, ck1, ct, True),
        lambda: multibit.MultibitEvaluator(ctx0.thread, ck1, '2_2'),
    ):
        with pytest.raises(RuntimeError, match='Cloud key has been unloaded'):
            call()

    # Failed last-owner backend close retains job and leaves key unloaded.
    flags['close'] = True
    with pytest.raises(RuntimeError, match='close boom'):
        ctx0.unload_cloud_key(ck2)
    assert tgsw_api._BACKEND_CLEANUP.retained_jobs()
    with pytest.raises(RuntimeError, match='Cloud key has been unloaded'):
        _ = ck2.bootstrap_key
    ctx0.unload_cloud_key(ck2)
    ctx0.memory_pool = None
    ctx0.close()
    ctx_dev1.memory_pool = None
    ctx_dev1.close()
    with pytest.raises(RuntimeError, match='Context is closed'):
        ctx0.unload_cloud_key(ck2)

    # Legacy 0.8.0 pickle state ('bootstrap_key') and current state preserve DeferredSwitch lazily.
    deferred = _compact.DeferredSwitch((8, 0.0, 1.0), (16, 2), b'\x00' * 160)
    legacy = object.__new__(api_high_level.VeylCloudKey)
    legacy.__dict__.update(params=params, bootstrap_key='legacy_bk', _keyswitch_key=deferred)
    restored_old = pickle.loads(pickle.dumps(legacy))
    assert restored_old.bootstrap_key == 'legacy_bk'
    assert isinstance(restored_old._keyswitch_key, _compact.DeferredSwitch)
    current = api_high_level.VeylCloudKey(params, 'current_bk', deferred)
    restored_cur = pickle.loads(pickle.dumps(current))
    assert restored_cur.bootstrap_key == 'current_bk'
    assert isinstance(restored_cur._keyswitch_key, _compact.DeferredSwitch)
