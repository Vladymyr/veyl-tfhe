"""GPU memory pool for veyl-tfhe.

Manages library buffer reuse in addition to CuPy pooling.
"""

import logging
import sys
import threading
import weakref
from collections import OrderedDict, defaultdict, deque
from contextlib import contextmanager, nullcontext

import numpy

from ._deferred_cleanup import DeferredCleanup
from ._env import env_int

_POOL_CLEANUP = DeferredCleanup()

logger = logging.getLogger(__name__)


def _is_zero_size(array) -> bool:
    """Return True when ``array`` has zero elements/bytes."""
    nbytes = getattr(array, 'nbytes', None)
    if isinstance(nbytes, (int, numpy.integer)):
        return int(nbytes) == 0
    size = getattr(array, 'size', None)
    if isinstance(size, (int, numpy.integer)):
        return int(size) == 0
    return False


def _fallback_event_status(event) -> str:
    if event is None:
        return 'done'
    try:
        return 'done' if bool(event.done) else 'pending'
    except Exception:
        return 'failed'


def _device_pointer(array):
    """
    Return a stable identity for the device memory backing ``array``.

    Tracking allocations by device pointer (instead of Python ``id()``) makes
    buffer returns work for any view of the original buffer: callers routinely
    ``reshape()`` what ``get_buffer()`` hands out, which creates a new Python
    object but keeps the same device pointer.
    """
    # CuPy: array.data.ptr
    data = getattr(array, 'data', None)
    ptr = getattr(data, 'ptr', None)
    if ptr is not None:
        try:
            return int(ptr)
        except (TypeError, ValueError):
            pass

    # Mock/CPU arrays in tests: fall back to object identity.
    return id(array)


class _AllocatedBuffer:
    __slots__ = ('key', 'base_buffer', 'foreign_events', 'owner_event', 'quarantined')

    def __init__(self, key, base_buffer):
        self.key = key
        self.base_buffer = base_buffer
        self.foreign_events = None
        self.owner_event = None
        self.quarantined = False


class _AllocatedTiny:
    __slots__ = ('owner', 'offset', 'size', 'foreign_events', 'owner_event', 'quarantined')

    def __init__(self, owner, offset, size):
        self.owner = owner
        self.offset = offset
        self.size = size
        self.foreign_events = None
        self.owner_event = None
        self.quarantined = False


class _PendingFree:
    __slots__ = ('is_tiny', 'owner', 'key_or_offset', 'payload', 'size', 'events')

    def __init__(self, is_tiny, owner, key_or_offset, payload, size, events):
        self.is_tiny = is_tiny
        self.owner = owner
        self.key_or_offset = key_or_offset
        self.payload = payload
        self.size = size
        self.events = events


class _QuarantinedEntry:
    __slots__ = ('is_tiny', 'owner', 'key_or_offset', 'payload', 'size')

    def __init__(self, is_tiny, owner, key_or_offset, payload, size):
        self.is_tiny = is_tiny
        self.owner = owner
        self.key_or_offset = key_or_offset
        self.payload = payload
        self.size = size


class _StreamPoolState:
    __slots__ = (
        'live_count', 'pending_count', 'quarantined_count',
        'free_keys', 'last_event', 'last_event_shared',
        'owner_dirty', 'owner_stream', 'portable_fence',
    )

    def __init__(self):
        self.live_count = 0
        self.pending_count = 0
        self.quarantined_count = 0
        self.free_keys = set()
        self.last_event = None
        self.last_event_shared = False
        self.owner_dirty = False
        self.owner_stream = None
        self.portable_fence = False


def _collect_pooled_buffers(sample, by_pool):
    """Find pooled backing buffers for a ciphertext, polynomial, TGSW sample, or view."""
    if sample is None:
        return
    owner = sample
    while True:
        parent = getattr(owner, '_owner', None)
        if parent is None:
            break
        owner = parent

    pool = getattr(owner, '_memory_pool', None)
    if pool is not None:
        buffers = getattr(owner, '_pooled_buffers', None)
        if buffers:
            by_pool.setdefault(pool, []).extend(buffers)
        else:
            buf = getattr(owner, '_pooled_buffer', None)
            if buf is not None:
                by_pool.setdefault(pool, []).append(buf)

    # TLweSampleArray owns its variance buffer directly and holds its
    # polynomial coefficients in a pooled TorusPolynomialArray ``a``.
    poly = getattr(owner, 'a', None)
    if poly is not None and (
            getattr(poly, '_memory_pool', None) is not None
            or getattr(poly, '_owner', None) is not None):
        _collect_pooled_buffers(poly, by_pool)

    # TGswSampleArray wraps a TLweSampleArray in ``samples``.
    samples = getattr(owner, 'samples', None)
    if samples is not None and samples is not owner and (
            getattr(samples, '_memory_pool', None) is not None
            or getattr(samples, '_owner', None) is not None
            or getattr(samples, 'a', None) is not None):
        _collect_pooled_buffers(samples, by_pool)


def record_pooled_sample_use(*samples):
    """Record current-stream use on any pooled buffers backing ``samples``.

    Adds no CUDA event or synchronization on the single-stream fast path:
    events are recorded only when a pooled buffer is read or written on a
    stream other than its allocating stream.
    """
    by_pool = {}
    for sample in samples:
        _collect_pooled_buffers(sample, by_pool)
    error = None
    for pool, buffers in by_pool.items():
        try:
            pool.record_buffers_use(buffers)
        except Exception as exc:
            error = exc
    if error is not None:
        raise error



class track_pooled_use:
    """Context manager that fences pooled operands even after partial submission failures."""

    __slots__ = ('_samples',)

    def __init__(self, *samples):
        self._samples = samples

    def __enter__(self):
        return None

    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            record_pooled_sample_use(*self._samples)
        else:
            try:
                record_pooled_sample_use(*self._samples)
            except Exception:
                logger.warning(
                    "Failed to record pooled buffer use after submission error; "
                    "affected buffers quarantined",
                    exc_info=True)
        return False


class GPUMemoryPool:
    """
    A memory pool for managing GPU memory to reduce allocation overhead.

    Buffers are bucketed by device/stream, dtype, and size class. A lookup
    checks at most eight classes. Allocations are tracked by device pointer so
    that reshaped or sliced views of a pooled buffer can still be returned.

    Allocations of at most 4KB are served from one slab per stream to avoid
    creating thousands of tiny device allocations. Idle per-stream slabs and
    buckets are reclaimed once their completion events finish so retained
    storage stays bounded across short-lived streams.

    When the allocator raises ``MemoryError``, the pool drops its free storage
    whose stream work is complete and tries once more. It does not wait for the
    GPU, and it keeps live, pending and quarantined storage. If that is not enough,
    the caller gets the exception of the allocator.

    Concurrency: host threads can call ``get_buffer``, ``record_buffers_use``,
    ``return_buffers`` and ``get_statistics`` at the same time. The pool orders
    the reuse of storage between CUDA streams, but not the caller's reads and
    writes of a live buffer. Return a buffer once, after its last use was
    submitted, from the stream of that use. Call ``clear`` only while no other
    thread submits work with this pool. ``allocation_context`` changes module
    attributes for all threads, so use it from one thread at a time.
    """

    _TINY_LIMIT = 4096
    _COARSE_LIMIT = 1024 * 1024

    def __init__(
            self, thr, pool_size_mb=256, alignment=256, enable_prealloc=True,
            *, max_cached_streams=None):
        """
        :param thr: the NVIDIA thread (or a test allocator) used to allocate arrays.
        :param pool_size_mb: maximum retained pool size in megabytes.
        :param alignment: minimum size alignment in bytes.
        :param enable_prealloc: pre-allocate buffers for common bootstrap sizes.
        :param max_cached_streams: maximum idle stream buckets/slabs retained.
        """
        self.thr = thr
        self.pool_size_bytes = pool_size_mb * 1024 * 1024
        self.alignment = alignment
        self.enable_prealloc = enable_prealloc
        if max_cached_streams is None:
            max_cached_streams = env_int('VEYL_POOL_MAX_STREAMS', 8, minimum=1, clamp=True)
        self._max_cached_streams = max(1, int(max_cached_streams))

        self._lock = threading.Lock()
        self._deferred_returns = deque()
        self._torn_down = False
        self._self_ref = weakref.ref(self)
        self._is_finalizing = sys.is_finalizing
        self._nvidia = getattr(thr, 'nvidia_backend', False) is True
        if self._nvidia:
            import cupy
            from .nvidia.streams import (
                current_stream_and_key,
                device_context,
                event_status,
                is_stream_alive,
                record_stream_event,
            )
            raw_device_id = getattr(thr, 'device_id', None)
            if raw_device_id is None:
                raw_device_id = cupy.cuda.runtime.getDevice()
            self._device_id = int(raw_device_id)
            self._cupy = cupy
            self._cuda_current_stream_and_key = current_stream_and_key
            self._cuda_device_context = device_context
            self._event_status = event_status
            self._is_stream_alive = is_stream_alive
            self._cuda_record_event = record_stream_event
        else:
            self._device_id = None
            self._cupy = None
            self._cuda_current_stream_and_key = None
            self._cuda_device_context = None
            self._event_status = _fallback_event_status
            self._is_stream_alive = lambda _owner: True
            self._cuda_record_event = None

        self._tiny_slab_size = 256 * 1024
        self._reset_storage()
        _POOL_CLEANUP.start()

        self._stats = {
            'allocations': 0,
            'deallocations': 0,
            'reused_buffers': 0,
            'new_buffers': 0,
            'total_allocated_bytes': 0,
            'peak_usage_bytes': 0,
            'current_usage_bytes': 0,
        }

        if self.enable_prealloc:
            self._preallocate_common_sizes()

        logger.info(
            "GPU memory pool initialized: %d MB pool, %d-byte alignment, prealloc=%s",
            pool_size_mb, alignment, enable_prealloc)

    def _reset_storage(self):
        # (dtype, bucket_size_bytes, stream key) -> list of free base buffers
        self._free_buffers = defaultdict(list)

        # All retained base buffers: base pointer -> (bucket key, base buffer)
        self._all_buffers = {}

        # device pointer -> _AllocatedBuffer
        self._allocated_buffers = {}

        # Tiny-allocation slab per stream
        self._tiny_slabs = {}
        self._tiny_slab_allocated = {}     # device pointer -> _AllocatedTiny

        # Returned buffers waiting for foreign-stream events before reuse
        self._pending_free = []

        # Buffers whose fence event failed to record or query; retained until clear()
        self._quarantined = []

        # LRU per-stream accounting: stream key -> _StreamPoolState
        self._stream_state = OrderedDict()
        self._retained_bytes = 0

    def _device_scope(self):
        if self._device_id is None or self._cuda_device_context is None:
            return nullcontext()
        return self._cuda_device_context(self._device_id)

    def _default_current_stream(self):
        if not self._nvidia:
            return None
        return self._cuda_current_stream_and_key(self._device_id)[1]

    def _current_stream(self):
        return self._default_current_stream()

    def _clear_restored_default_stream(self) -> bool:
        override = self.__dict__.get('_current_stream')
        if (getattr(override, '__func__', None) in (
                GPUMemoryPool._current_stream,
                GPUMemoryPool._default_current_stream)
                and getattr(override, '__self__', None) is self):
            # Restoring a monkeypatch assigns the default bound method onto the
            # instance; drop it so fencing stays active without a self-cycle.
            self.__dict__.pop('_current_stream', None)
            return True
        return False

    def _current_stream_and_key(self):
        if ('_current_stream' not in self.__dict__
                or self._clear_restored_default_stream()):
            if not self._nvidia:
                return None, None
            return self._cuda_current_stream_and_key(self._device_id)
        owner = self._current_stream()
        if isinstance(owner, tuple) and len(owner) == 2:
            return owner[0], owner
        return None, owner

    def _stream_has_events(self, stream) -> bool:
        if stream is None:
            return False
        if (self._nvidia
                and ('_current_stream' not in self.__dict__
                     or self._clear_restored_default_stream())):
            return True
        return callable(getattr(stream, 'record', None))

    def _record_event(self, stream, event=None):
        if (self._nvidia
                and ('_current_stream' not in self.__dict__
                     or self._clear_restored_default_stream())):
            return self._cuda_record_event(stream, event=event)
        record = getattr(stream, 'record', None)
        if callable(record):
            return record()
        return None

    def _touch_stream(self, owner, stream=None) -> _StreamPoolState:
        state = self._stream_state.get(owner)
        if state is None:
            state = _StreamPoolState()
            self._stream_state[owner] = state
        elif len(self._stream_state) > 1:
            self._stream_state.move_to_end(owner)
        if stream is not None and state.owner_stream is None:
            if self._nvidia and self._cupy is not None:
                state.portable_fence = (
                    getattr(owner, 'kind', None) == 'ptds'
                    or isinstance(stream, self._cupy.cuda.ExternalStream))
            if not state.portable_fence:
                # Keep an owning wrapper alive until the last foreign return
                # can put a fence on its stream. Never retain a borrowed handle.
                state.owner_stream = stream
        return state

    def _align_size(self, size_bytes):
        """
        Align to the pool's alignment, then round up so that requests of similar
        size share a bucket: to a power of two up to 1 MiB, and above that to an
        eighth of the power of two below, which wastes at most 12.5% of a large buffer.
        """
        if size_bytes == 0:
            return 0

        aligned = ((size_bytes + self.alignment - 1) // self.alignment) * self.alignment
        if aligned <= 0:
            return self.alignment

        if aligned > self._COARSE_LIMIT:
            step = 1 << (int(aligned).bit_length() - 4)
            return (aligned + step - 1) // step * step
        return 1 << (int(aligned) - 1).bit_length()

    def _preallocate_common_sizes(self):
        """Pre-allocate buffers matching observed bootstrap allocation patterns."""
        bootstrap_sizes = [
            (8192, 25),
            (16384, 25),
            (32768, 25),
            (65536, 3),
            (131072, 2),
        ]

        preallocated_count = 0
        preallocated_bytes = 0

        with self._device_scope():
            stream, owner = self._current_stream_and_key()
            state = self._touch_stream(owner, stream)
            for size, count in bootstrap_sizes:
                try:
                    for _ in range(count):
                        buffer = self.thr.array(size // 4, dtype=numpy.int32)
                        key = (numpy.dtype(numpy.int32), size, owner)
                        self._all_buffers[_device_pointer(buffer)] = (key, buffer)
                        self._free_buffers[key].append(buffer)
                        state.free_keys.add(key)
                        preallocated_count += 1
                        preallocated_bytes += size
                except Exception as e:
                    logger.warning("Failed to pre-allocate %d buffers of %d bytes: %s", count, size, e)
                    break
            if state.live_count == 0 and not state.owner_dirty:
                state.owner_stream = None

        self._retained_bytes += preallocated_bytes
        self._stats['total_allocated_bytes'] += preallocated_bytes
        logger.info(
            "Pre-allocated %d buffers, total %d KB",
            preallocated_count, preallocated_bytes // 1024)

    def get_buffer(self, size_bytes, dtype=numpy.int32):
        """
        Acquire a buffer of at least ``size_bytes``.

        For raw writes on a borrowed or per-thread default CUDA stream, call
        ``record_buffers_use((buffer,))`` there after the final write before a
        foreign-stream return. A same-stream return records its own completion.

        :param size_bytes: required size in bytes.
        :param dtype: element type of the returned array view.
        :return: a GPU array of exactly ``size_bytes // itemsize`` elements.
        """
        size_bytes = int(size_bytes)
        if size_bytes < 0:
            raise ValueError(f"size_bytes must be non-negative, got {size_bytes}")
        dt = numpy.dtype(dtype)
        if dt.itemsize <= 0:
            raise ValueError(f"dtype must have positive itemsize, got {dt!r}")
        if size_bytes % dt.itemsize != 0:
            raise ValueError(
                f"size_bytes ({size_bytes}) must be a multiple of dtype itemsize ({dt.itemsize})")
        if size_bytes == 0:
            with self._device_scope():
                return self.thr.array(0, dtype=dt)
        with self._device_scope():
            with self._lock:
                if self._deferred_returns:
                    self._drain_deferred_returns_locked()
                aligned_size = self._align_size(size_bytes)

                if self._pending_free:
                    self._reap_pending()

                stream, owner = self._current_stream_and_key()

                if aligned_size <= self._TINY_LIMIT:
                    view = self._get_tiny_buffer(size_bytes, dt, aligned_size, owner, stream)
                    if view is not None:
                        self._stats['allocations'] += 1
                        return view

                key = (dt, aligned_size, owner)
                free_list = self._free_buffers.get(key)
                if not free_list and aligned_size > self._COARSE_LIMIT:
                    # A free buffer below the next power of two beats a new allocation.
                    step = 1 << (aligned_size.bit_length() - 4)
                    top = 1 << (aligned_size - 1).bit_length()
                    for size in range(aligned_size + step, top + 1, step):
                        free_list = self._free_buffers.get((dt, size, owner))
                        if free_list:
                            aligned_size = size
                            key = (dt, size, owner)
                            break

                if free_list:
                    buffer = free_list.pop()
                    if not free_list:
                        del self._free_buffers[key]
                        existing_state = self._stream_state.get(owner)
                        if existing_state is not None:
                            existing_state.free_keys.discard(key)
                    allocated_new = False
                else:
                    buffer = self._allocate_base_buffer(key, aligned_size, dt)
                    allocated_new = True

                elements_needed = size_bytes // dt.itemsize
                view = buffer[:elements_needed]

                state = self._touch_stream(owner, stream)
                state.live_count += 1
                self._stats['allocations'] += 1
                if allocated_new:
                    self._stats['new_buffers'] += 1
                else:
                    self._stats['reused_buffers'] += 1
                self._stats['current_usage_bytes'] += aligned_size
                if self._stats['current_usage_bytes'] > self._stats['peak_usage_bytes']:
                    self._stats['peak_usage_bytes'] = self._stats['current_usage_bytes']

                # The caller may reshape this view; the device pointer survives that.
                self._allocated_buffers[_device_pointer(view)] = _AllocatedBuffer(key, buffer)

                if (self._retained_bytes > self.pool_size_bytes
                        or (allocated_new and len(self._stream_state) > 1)):
                    self._reap_and_reclaim(current_owner=owner)
                if self._stream_has_events(stream):
                    state.owner_dirty = True
                return view

    def _allocate_base_buffer(self, key, aligned_size, dtype):
        elements = aligned_size // numpy.dtype(dtype).itemsize
        buffer = self._allocate_array_locked(elements, dtype, key[2])

        self._all_buffers[_device_pointer(buffer)] = (key, buffer)
        self._retained_bytes += aligned_size
        self._stats['total_allocated_bytes'] += aligned_size
        return buffer

    def _allocate_array_locked(self, elements, dtype, current_owner):
        try:
            return self.thr.array(elements, dtype=dtype)
        except MemoryError as exc:
            if not self._release_completed_storage_locked(current_owner):
                logger.error("Failed to allocate %d %s elements: %s", elements, dtype, exc)
                raise
        return self.thr.array(elements, dtype=dtype)

    def _release_completed_storage_locked(self, current_owner) -> bool:
        """Drop free storage without waiting. Return True if the pool became smaller."""
        before = self._retained_bytes
        # The failed allocation can run the garbage collector, which defers returns.
        if self._deferred_returns:
            self._drain_deferred_returns_locked()
        self._reap_pending()
        for owner, state in tuple(self._stream_state.items()):
            idle = self._is_stream_idle_and_ready(state)
            if idle and owner != current_owner:
                self._reclaim_stream(owner)
                continue
            # The last event follows the return of every free buffer. Later work of
            # the stream uses only live buffers, so owner_dirty does not matter here.
            if self._event_status(state.last_event) == 'done':
                self._drop_free_storage(owner, state, drop_slab=idle)
        return self._retained_bytes < before

    def _get_tiny_buffer(self, size_bytes, dtype, aligned_size, owner, stream):
        """Serve a small allocation from the per-stream slab (falls back to a bucket)."""
        slab_entry = self._tiny_slabs.get(owner)
        slab_just_created = slab_entry is None
        if slab_just_created:
            # A byte-typed slab lets views of any dtype be carved out of it.
            slab = self._allocate_array_locked(self._tiny_slab_size, numpy.uint8, owner)
            free = [(0, self._tiny_slab_size)]
        else:
            slab, free = slab_entry

        for i, (offset, length) in enumerate(free):
            if length >= aligned_size:
                view = slab[offset:offset + size_bytes].view(dtype)

                if slab_just_created:
                    self._tiny_slabs[owner] = (slab, free)
                    self._retained_bytes += self._tiny_slab_size
                    self._stats['total_allocated_bytes'] += self._tiny_slab_size

                new_length = length - aligned_size
                if new_length > 0:
                    free[i] = (offset + aligned_size, new_length)
                else:
                    del free[i]

                ptr = _device_pointer(view)
                self._tiny_slab_allocated[ptr] = _AllocatedTiny(owner, offset, aligned_size)
                state = self._touch_stream(owner, stream)
                state.live_count += 1

                if slab_just_created:
                    self._stats['new_buffers'] += 1
                else:
                    self._stats['reused_buffers'] += 1
                self._stats['current_usage_bytes'] += aligned_size
                if self._stats['current_usage_bytes'] > self._stats['peak_usage_bytes']:
                    self._stats['peak_usage_bytes'] = self._stats['current_usage_bytes']
                if (self._retained_bytes > self.pool_size_bytes
                        or (slab_just_created and len(self._stream_state) > 1)):
                    self._reap_and_reclaim(current_owner=owner)
                if self._stream_has_events(stream):
                    state.owner_dirty = True
                return view

        return None  # Slab exhausted. Use the regular bucket.

    def record_buffers_use(self, buffers):
        """Record completion of the given buffers on the current stream.

        After raw writes on a borrowed or per-thread default owner stream, call
        this on the owner after the final write before returning a buffer elsewhere.
        """
        if not buffers:
            return
        with self._device_scope():
            with self._lock:
                if self._deferred_returns:
                    self._drain_deferred_returns_locked()
                stream, current = self._current_stream_and_key()
                if current is None and not self._nvidia:
                    return
                needs_event = []
                for buffer in buffers:
                    if _is_zero_size(buffer):
                        continue
                    ptr = _device_pointer(buffer)
                    record = self._tiny_slab_allocated.get(ptr)
                    if record is not None:
                        owner = record.owner
                    else:
                        record = self._allocated_buffers.get(ptr)
                        if record is None:
                            continue
                        owner = record.key[2]

                    if record.foreign_events:
                        stale = []
                        for skey, ev in record.foreign_events.items():
                            if skey == current:
                                continue
                            status = self._event_status(ev)
                            if status == 'done':
                                stale.append(skey)
                            elif status == 'failed':
                                record.quarantined = True
                                stale.append(skey)
                        for skey in stale:
                            del record.foreign_events[skey]
                        if not record.foreign_events:
                            record.foreign_events = None

                    if owner == current:
                        state = self._stream_state[owner]
                        if not state.portable_fence:
                            continue
                    needs_event.append((record, owner))

                if not needs_event:
                    return

                try:
                    recorded_event = self._record_event(stream)
                except Exception:
                    for record, _owner in needs_event:
                        record.quarantined = True
                    raise

                if recorded_event is None:
                    return

                for record, owner in needs_event:
                    if owner != current:
                        if record.foreign_events is None:
                            record.foreign_events = {current: recorded_event}
                        else:
                            record.foreign_events[current] = recorded_event
                    else:
                        record.owner_event = recorded_event
                        state = self._stream_state[owner]
                        state.last_event = recorded_event
                        state.last_event_shared = True
                        state.owner_dirty = False

    def _release_tiny_slot(self, owner, offset, size):
        slab_entry = self._tiny_slabs.get(owner)
        if slab_entry is None:
            return
        free = slab_entry[1]
        free.append((offset, size))
        free.sort(key=lambda slot: slot[0])

        # Merge adjacent free slots to fight fragmentation.
        merged = []
        for slot_offset, slot_length in free:
            if merged and merged[-1][0] + merged[-1][1] == slot_offset:
                merged[-1] = (merged[-1][0], merged[-1][1] + slot_length)
            else:
                merged.append((slot_offset, slot_length))
        free[:] = merged

    def _release_bucket_buffer(self, key, base_buffer):
        self._free_buffers[key].append(base_buffer)
        state = self._stream_state.get(key[2])
        if state is not None:
            state.free_keys.add(key)

    def _quarantine_entry_locked(self, is_tiny, owner, key_or_offset, payload, size):
        state = self._stream_state.get(owner)
        if state is not None:
            state.quarantined_count += 1
        self._quarantined.append(_QuarantinedEntry(
            is_tiny, owner, key_or_offset, payload, size))

    def _reap_pending(self):
        if not self._pending_free:
            return
        remaining = []
        for entry in self._pending_free:
            any_failed = False
            all_done = True
            for ev in entry.events:
                status = self._event_status(ev)
                if status == 'failed':
                    any_failed = True
                    break
                if status != 'done':
                    all_done = False
            if any_failed:
                state = self._stream_state.get(entry.owner)
                if state is not None:
                    state.pending_count = max(0, state.pending_count - 1)
                self._quarantine_entry_locked(
                    entry.is_tiny, entry.owner, entry.key_or_offset, entry.payload, entry.size)
            elif all_done:
                state = self._stream_state.get(entry.owner)
                if state is not None:
                    state.pending_count = max(0, state.pending_count - 1)
                if entry.is_tiny:
                    self._release_tiny_slot(entry.owner, entry.key_or_offset, entry.size)
                else:
                    self._release_bucket_buffer(entry.key_or_offset, entry.payload)
            else:
                remaining.append(entry)
        self._pending_free[:] = remaining

    def _is_stream_idle_and_ready(self, state: _StreamPoolState) -> bool:
        if (state.live_count > 0
                or state.pending_count > 0
                or state.quarantined_count > 0
                or state.owner_dirty):
            return False
        return self._event_status(state.last_event) == 'done'

    def _reclaim_stream(self, owner) -> bool:
        state = self._stream_state.pop(owner, None)
        if state is None:
            return False
        return self._drop_free_storage(owner, state, drop_slab=True)

    def _drop_free_storage(self, owner, state, *, drop_slab) -> bool:
        reclaimed_bytes = 0
        if drop_slab and self._tiny_slabs.pop(owner, None) is not None:
            reclaimed_bytes += self._tiny_slab_size
        for key in tuple(state.free_keys):
            buffers = self._free_buffers.pop(key, None)
            if buffers:
                for base_buffer in buffers:
                    self._all_buffers.pop(_device_pointer(base_buffer), None)
                    reclaimed_bytes += key[1]
        state.free_keys.clear()
        self._retained_bytes = max(0, self._retained_bytes - reclaimed_bytes)
        self._stats['total_allocated_bytes'] = max(
            0, self._stats['total_allocated_bytes'] - reclaimed_bytes)
        return reclaimed_bytes > 0

    def _reap_and_reclaim(self, current_owner=None):
        if self._pending_free:
            self._reap_pending()

        for owner in tuple(self._stream_state):
            if owner == current_owner:
                continue
            state = self._stream_state.get(owner)
            if (state is not None
                    and not self._is_stream_alive(owner)
                    and self._is_stream_idle_and_ready(state)):
                self._reclaim_stream(owner)

        if (len(self._stream_state) > self._max_cached_streams
                or self._retained_bytes > self.pool_size_bytes):
            for owner in tuple(self._stream_state):
                if (len(self._stream_state) <= self._max_cached_streams
                        and self._retained_bytes <= self.pool_size_bytes):
                    break
                if owner == current_owner:
                    continue
                state = self._stream_state.get(owner)
                if state is not None and self._is_stream_idle_and_ready(state):
                    self._reclaim_stream(owner)

        if self._retained_bytes > self.pool_size_bytes and current_owner in self._stream_state:
            state = self._stream_state[current_owner]
            if (state.pending_count == 0
                    and state.quarantined_count == 0
                    and not state.owner_dirty
                    and self._event_status(state.last_event) == 'done'):
                for key in tuple(state.free_keys):
                    free_list = self._free_buffers.get(key)
                    while free_list and self._retained_bytes > self.pool_size_bytes:
                        base_buffer = free_list.pop()
                        self._all_buffers.pop(_device_pointer(base_buffer), None)
                        self._retained_bytes = max(0, self._retained_bytes - key[1])
                        self._stats['total_allocated_bytes'] = max(
                            0, self._stats['total_allocated_bytes'] - key[1])
                    if not free_list:
                        self._free_buffers.pop(key, None)
                        state.free_keys.discard(key)
                if (self._retained_bytes > self.pool_size_bytes
                        and state.live_count == 0
                        and current_owner in self._tiny_slabs):
                    self._tiny_slabs.pop(current_owner, None)
                    self._retained_bytes = max(0, self._retained_bytes - self._tiny_slab_size)
                    self._stats['total_allocated_bytes'] = max(
                        0, self._stats['total_allocated_bytes'] - self._tiny_slab_size)

    def _drain_deferred_returns_locked(self):
        if self._torn_down:
            self._deferred_returns.clear()
            return
        if self._self_ref() is None:
            return
        while self._deferred_returns:
            batch, completion = self._deferred_returns.popleft()
            try:
                self._return_buffers_locked(batch, completion)
            except Exception as exc:
                logger.warning("Failed to process deferred buffer return: %s", exc)

    def _return_buffers_locked(self, buffers, completion=None, *, stream_and_key=None):
        if completion is not None:
            stream, current = None, object()
            comp_event, comp_failed = completion
        else:
            comp_event, comp_failed = None, False
            if stream_and_key is not None:
                stream, current = stream_and_key
            else:
                stream, current = self._current_stream_and_key()
        matched = []
        seen_ptrs = set()
        for buffer in buffers:
            if _is_zero_size(buffer):
                continue
            ptr = _device_pointer(buffer)
            if ptr in seen_ptrs:
                continue
            tiny = self._tiny_slab_allocated.get(ptr)
            if tiny is not None:
                seen_ptrs.add(ptr)
                matched.append((True, ptr, tiny, tiny.owner))
                continue
            record = self._allocated_buffers.get(ptr)
            if record is not None:
                seen_ptrs.add(ptr)
                matched.append((False, ptr, record, record.key[2]))
                continue
            logger.debug("Buffer %#x not tracked by pool; ignoring return", ptr)

        if not matched:
            return

        # Record all required completion events before mutating allocation maps
        # so an event failure never orphans a popped buffer.
        event_error = None
        foreign_return_event = None
        foreign_event_failed = False
        same_stream_event_failed = False

        needs_foreign_event = any(
            owner is not None and current != owner for _is_tiny, _ptr, _rec, owner in matched)
        if needs_foreign_event:
            try:
                if completion is None:
                    foreign_return_event = self._record_event(stream)
                else:
                    foreign_return_event, foreign_event_failed = comp_event, comp_failed
            except Exception as exc:
                foreign_event_failed = True
                event_error = exc

        # Ensure every foreign owner stream with unfenced work gets an owner-stream
        # event before reclamation can drop its slab or buckets.
        dirty_foreign_owners = set()
        failed_owners = set()
        for _is_tiny, _ptr, _rec, owner in matched:
            if owner is not None and current != owner:
                state = self._stream_state.get(owner)
                if state is not None:
                    if not state.portable_fence and state.owner_stream is not None:
                        state.owner_dirty = True
                        dirty_foreign_owners.add(owner)
        for owner in dirty_foreign_owners:
            state = self._stream_state.get(owner)
            owner_stream = state.owner_stream
            if owner_stream is not None:
                try:
                    ev = self._record_event(
                        owner_stream,
                        event=None if state.last_event_shared else state.last_event)
                except Exception as exc:
                    failed_owners.add(owner)
                    if event_error is None:
                        event_error = exc
                else:
                    if ev is not None:
                        state.last_event = ev
                        state.last_event_shared = False
                        state.owner_dirty = False

        has_same_stream = any(
            owner == current and owner in self._stream_state
            for _is_tiny, _ptr, _rec, owner in matched)
        if has_same_stream and current in self._stream_state:
            state = self._stream_state[current]
            try:
                ev = self._record_event(
                    stream,
                    event=None if state.last_event_shared else state.last_event)
            except Exception as exc:
                same_stream_event_failed = True
                if event_error is None:
                    event_error = exc
            else:
                if ev is not None:
                    state.last_event = ev
                    state.last_event_shared = False
                    state.owner_dirty = False
                elif not self._stream_has_events(stream):
                    state.owner_dirty = False

        foreign_return_status = (
            'failed' if foreign_event_failed
            else self._event_status(foreign_return_event))

        for is_tiny, ptr, rec, owner in matched:
            if is_tiny:
                self._tiny_slab_allocated.pop(ptr, None)
                size = rec.size
                key_or_offset = rec.offset
                payload = None
            else:
                self._allocated_buffers.pop(ptr, None)
                size = rec.key[1]
                key_or_offset = rec.key
                payload = rec.base_buffer

            state = self._stream_state.get(owner)
            if state is not None:
                state.live_count -= 1
                if state.live_count == 0 and not state.owner_dirty:
                    state.owner_stream = None
            self._stats['deallocations'] += 1
            self._stats['current_usage_bytes'] -= size

            quarantined = (
                rec.quarantined
                or owner in failed_owners
                or comp_failed
                or (owner != current and state is not None
                    and state.portable_fence and rec.owner_event is None))
            pending_events = []
            if rec.foreign_events:
                for ev in rec.foreign_events.values():
                    status = self._event_status(ev)
                    if status == 'failed':
                        quarantined = True
                    elif status == 'pending':
                        pending_events.append(ev)

            if owner is not None and current != owner:
                if rec.owner_event is not None:
                    owner_status = self._event_status(rec.owner_event)
                    if owner_status == 'failed':
                        quarantined = True
                    elif owner_status == 'pending':
                        pending_events.append(rec.owner_event)
                if foreign_return_status == 'failed':
                    quarantined = True
                elif foreign_return_status == 'pending' and foreign_return_event is not None:
                    pending_events.append(foreign_return_event)
            elif owner == current and same_stream_event_failed:
                quarantined = True

            if quarantined:
                self._quarantine_entry_locked(is_tiny, owner, key_or_offset, payload, size)
            elif pending_events:
                if state is not None:
                    state.pending_count += 1
                self._pending_free.append(_PendingFree(
                    is_tiny, owner, key_or_offset, payload, size, tuple(pending_events)))
            else:
                if is_tiny:
                    self._release_tiny_slot(owner, key_or_offset, size)
                else:
                    self._release_bucket_buffer(key_or_offset, payload)

        if (len(self._stream_state) > 1
                or self._retained_bytes > self.pool_size_bytes
                or self._pending_free):
            self._reap_and_reclaim(current_owner=current)

        if event_error is not None:
            raise event_error

    def return_buffers(self, buffers):
        """
        Return multiple buffers (or views) to the pool in one lock/event pass.
        """
        if not buffers:
            return
        with self._device_scope():
            with self._lock:
                if self._deferred_returns:
                    self._drain_deferred_returns_locked()
                self._return_buffers_locked(buffers)

    def finalize_buffers(self, buffers):
        # A cyclic finalizer can run inside any allocation or CUDA call. Never
        # wait for the pool lock here, including when another thread holds it.
        # When cyclic GC has cleared _self_ref, stored Event/Stream handles may
        # already be destroyed; skip returns and let teardown release everything.
        if (not buffers or self._torn_down or self._self_ref() is None
                or self._is_finalizing()):
            return
        if self._lock.acquire(blocking=False):
            entered = False
            try:
                if self._torn_down or self._self_ref() is None:
                    return
                try:
                    with self._device_scope():
                        stream_and_key = self._current_stream_and_key()
                        entered = True
                        self._return_buffers_locked(buffers, stream_and_key=stream_and_key)
                except Exception as exc:
                    if not entered:
                        self._deferred_returns.append((buffers, (None, True)))
                    else:
                        logger.warning("Failed to finalize pooled buffers: %s", exc)
            finally:
                self._lock.release()
        else:
            try:
                with self._device_scope():
                    stream, _key = self._current_stream_and_key()
                    completion = (self._record_event(stream), False)
            except Exception:
                completion = (None, True)
            if self._torn_down or self._self_ref() is None:
                return
            self._deferred_returns.append((buffers, completion))
            if self._lock.acquire(blocking=False):
                try:
                    if self._torn_down:
                        self._deferred_returns.clear()
                    elif self._self_ref() is not None:
                        with self._device_scope():
                            self._drain_deferred_returns_locked()
                except Exception:
                    pass
                finally:
                    self._lock.release()

    def return_buffer(self, buffer):
        """
        Return a buffer (or any view of it) to the pool for reuse.

        Unknown buffers are ignored, so callers may pass arrays that were
        allocated outside the pool.
        """
        self.return_buffers((buffer,))

    def get_statistics(self):
        """Return a dictionary with pool statistics."""
        with self._device_scope():
            with self._lock:
                if self._deferred_returns:
                    self._drain_deferred_returns_locked()
                self._reap_and_reclaim()
                free_buffers_count = sum(len(buffers) for buffers in self._free_buffers.values())
                free_buffers_bytes = sum(
                    key[1] * len(buffers) for key, buffers in self._free_buffers.items())

                stats = self._stats.copy()
                live = len(self._allocated_buffers) + len(self._tiny_slab_allocated)
                stats.update({
                    'free_buffers_count': free_buffers_count,
                    'free_buffers_bytes': free_buffers_bytes,
                    'allocated_buffers_count': live,
                    'pending_free_count': len(self._pending_free),
                    'quarantined_count': len(self._quarantined),
                    'total_buffers_count': len(self._all_buffers),
                    'pool_efficiency': (
                        self._stats['reused_buffers'] / max(1, self._stats['allocations'])) * 100,
                    'memory_utilization': (
                        stats['current_usage_bytes'] / max(1, stats['total_allocated_bytes'])) * 100,
                })
                return stats

    def print_statistics(self):
        """Print detailed memory pool statistics."""
        stats = self.get_statistics()

        title = "GPU memory pool statistics"
        print(f"\n{title}")
        print("-" * len(title))
        print(f"Allocations: {stats['allocations']:,}")
        print(f"Deallocations: {stats['deallocations']:,}")
        print(f"Reused buffers: {stats['reused_buffers']:,} "
              f"({stats['pool_efficiency']:.1f}% efficiency)")
        print(f"New buffers: {stats['new_buffers']:,}")
        print(f"Total allocated: {stats['total_allocated_bytes'] // 1024:,} KB")
        print(f"Peak usage: {stats['peak_usage_bytes'] // 1024:,} KB")
        print(f"Current usage: {stats['current_usage_bytes'] // 1024:,} KB")
        print(f"Free buffers: {stats['free_buffers_count']:,} "
              f"({stats['free_buffers_bytes'] // 1024:,} KB)")
        print(f"Memory utilization: {stats['memory_utilization']:.1f}%\n")

    def _has_retained_state(self) -> bool:
        return bool(
            self._deferred_returns
            or self._free_buffers
            or self._allocated_buffers
            or self._all_buffers
            or self._tiny_slabs
            or self._tiny_slab_allocated
            or self._pending_free
            or self._quarantined
            or self._stream_state)

    def _collect_mock_events_locked(self):
        events = []
        for entry in self._pending_free:
            events.extend(entry.events)
        for records in (self._allocated_buffers, self._tiny_slab_allocated):
            for record in records.values():
                if record.foreign_events:
                    events.extend(record.foreign_events.values())
                if record.owner_event is not None:
                    events.append(record.owner_event)
        for state in self._stream_state.values():
            event = state.last_event
            if (state.owner_dirty or state.live_count) and state.owner_stream is not None:
                try:
                    event = self._record_event(
                        state.owner_stream,
                        event=None if state.last_event_shared else event)
                except Exception:
                    pass
                else:
                    if event is not None:
                        state.last_event = event
                        state.last_event_shared = False
            if event is not None:
                events.append(event)
        return events

    def _synchronize_for_clear(self, synced_events=None):
        if self._nvidia:
            with self._device_scope():
                self._cupy.cuda.Device(self._device_id).synchronize()
            return
        if self._self_ref() is not None:
            with self._lock:
                if self._deferred_returns:
                    self._drain_deferred_returns_locked()
                events = self._collect_mock_events_locked()
            for event in events:
                if synced_events is not None and id(event) in synced_events:
                    continue
                if self._event_status(event) == 'pending':
                    sync = getattr(event, 'synchronize', None)
                    if callable(sync):
                        if synced_events is not None:
                            synced_events.add(id(event))
                        sync()
        thr_sync = getattr(self.thr, 'synchronize', None)
        if callable(thr_sync):
            thr_sync()

    def _trim_after_sync_locked(self):
        live_tiny_owners = {rec.owner for rec in self._tiny_slab_allocated.values()}
        live_owners = live_tiny_owners | {
            rec.key[2] for rec in self._allocated_buffers.values()}

        reclaimed_bytes = 0
        for key, buffers in list(self._free_buffers.items()):
            for base_buffer in buffers:
                self._all_buffers.pop(_device_pointer(base_buffer), None)
                reclaimed_bytes += key[1]
        self._free_buffers.clear()

        for entry in self._pending_free:
            if entry.is_tiny:
                if entry.owner in live_tiny_owners:
                    self._release_tiny_slot(entry.owner, entry.key_or_offset, entry.size)
            else:
                self._all_buffers.pop(_device_pointer(entry.payload), None)
                reclaimed_bytes += entry.size
        self._pending_free.clear()

        for entry in self._quarantined:
            if entry.is_tiny:
                if entry.owner in live_tiny_owners:
                    self._release_tiny_slot(entry.owner, entry.key_or_offset, entry.size)
            else:
                self._all_buffers.pop(_device_pointer(entry.payload), None)
                reclaimed_bytes += entry.size
        self._quarantined.clear()

        for owner in tuple(self._tiny_slabs):
            if owner not in live_tiny_owners:
                del self._tiny_slabs[owner]
                reclaimed_bytes += self._tiny_slab_size

        for records in (self._allocated_buffers, self._tiny_slab_allocated):
            for record in records.values():
                record.foreign_events = None
                record.quarantined = False
                if (record.owner_event is not None
                        and self._event_status(record.owner_event) != 'done'):
                    record.owner_event = None

        for owner in tuple(self._stream_state):
            if owner not in live_owners:
                del self._stream_state[owner]
            else:
                state = self._stream_state[owner]
                state.pending_count = 0
                state.quarantined_count = 0
                state.free_keys.clear()
                state.last_event = None
                state.last_event_shared = False
                state.owner_dirty = False

        self._retained_bytes = max(0, self._retained_bytes - reclaimed_bytes)
        self._stats['total_allocated_bytes'] = max(
            0, self._stats['total_allocated_bytes'] - reclaimed_bytes)

    def clear(self):
        """Synchronize the pool's device and trim free or returned storage.

        Host-quiescent maintenance operation: finish all host submissions
        before calling. Live allocation records and their backing storage
        remain tracked so later foreign-stream uses and returns stay fenced.
        """
        if self._self_ref() is None:
            self._teardown()
            return
        with self._lock:
            if not self._has_retained_state():
                return
        synced_events = set()
        while True:
            self._synchronize_for_clear(synced_events)
            with self._device_scope():
                with self._lock:
                    if self._self_ref() is None:
                        break
                    if self._deferred_returns:
                        self._drain_deferred_returns_locked()
                    if (not self._nvidia
                            and any(
                                id(ev) not in synced_events
                                and self._event_status(ev) == 'pending'
                                and callable(getattr(ev, 'synchronize', None))
                                for entry in self._pending_free
                                for ev in entry.events)):
                        continue
                    self._trim_after_sync_locked()
                    return
        self._teardown()

    def _teardown(self):
        """Full teardown when the pool is garbage collected or cleared during GC.

        Deliberately uses a device barrier instead of querying stored events or
        streams: when a pool is collected in a reference cycle (``_self_ref()``
        is ``None``), ``cupy.cuda.Event.__del__`` and ``Stream.__del__`` may
        have already destroyed their CUDA handles before this runs.
        """
        with self._lock:
            if not self._has_retained_state():
                self._torn_down = True
                return
        self._synchronize_for_clear()
        with self._lock:
            self._torn_down = True
            self._deferred_returns.clear()
            self._reset_storage()
            self._stats['current_usage_bytes'] = 0
            self._stats['total_allocated_bytes'] = 0

    def create_managed_buffer(self, size_bytes, dtype=numpy.int32):
        """
        Create a buffer wrapped in a context manager that returns it to the
        pool on exit. This is the recommended way to use temporary buffers:

            with pool.create_managed_buffer(size_bytes) as buffer:
                ...
        """
        return BufferContextManager(self, size_bytes, dtype)

    def __del__(self):
        if (hasattr(self, '_stream_state') and not getattr(self, '_torn_down', False)
                and not self._is_finalizing() and self._has_retained_state()):
            _POOL_CLEANUP.submit(self._teardown)

    @contextmanager
    def allocation_context(self):
        """
        Context manager that temporarily routes the library's ``.empty()``
        constructors and bootstrap entry points through this pool, so that
        existing code picks up pooling without signature changes.
        """
        from . import tlwe, lwe, polynomials, bootstrap

        pool = self

        def patch_empty(owner, name):
            original = getattr(owner, name)

            def patched(cls, thr, *args, memory_pool=None, **kwds):
                return original(thr, *args, memory_pool=pool, **kwds)

            setattr(owner, name, classmethod(patched))
            return lambda: setattr(owner, name, original)

        def patch_function(module, name):
            original = getattr(module, name)

            def patched(*args, **kwds):
                kwds['memory_pool'] = pool
                return original(*args, **kwds)

            setattr(module, name, patched)
            return lambda: setattr(module, name, original)

        restorers = []
        try:
            for owner in (
                    tlwe.TLweSampleArray,
                    lwe.LweSampleArray,
                    polynomials.TorusPolynomialArray):
                restorers.append(patch_empty(owner, 'empty'))
            for name in ('bootstrap', 'blind_rotate', 'blind_rotate_and_extract'):
                restorers.append(patch_function(bootstrap, name))

            yield self
        finally:
            for restore in restorers:
                restore()


class BufferContextManager:
    """
    Context manager for automatic GPU buffer lifecycle management.

    Ensures buffers are returned to the pool as soon as they are no longer
    needed instead of waiting for garbage collection.
    """

    def __init__(self, memory_pool, size_bytes, dtype=numpy.int32):
        self.memory_pool = memory_pool
        self.size_bytes = size_bytes
        self.dtype = dtype
        self.buffer = None

    def __enter__(self):
        self.buffer = self.memory_pool.get_buffer(self.size_bytes, self.dtype)
        return self.buffer

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.buffer is not None:
            try:
                self.memory_pool.return_buffer(self.buffer)
            except Exception as e:
                logger.warning("Failed to return buffer in context manager: %s", e)
            finally:
                self.buffer = None
        return False
