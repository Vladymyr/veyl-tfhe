"""Identify the CUDA stream that owns reusable device storage."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import itertools
import threading
import weakref

from ..cuda_env import ensure_cuda_path

ensure_cuda_path()

import cupy


_LOCK = threading.RLock()
_NEXT_TOKEN = itertools.count(1)
_STREAM_TOKENS: dict[int, tuple[weakref.ReferenceType, int]] = {}
_LIVE_TOKENS: dict[int, weakref.ReferenceType] = {}
_PTDS_LOCAL = threading.local()
_NO_DEVICE_STATUSES = (35, 100)  # cudaErrorInsufficientDriver, cudaErrorNoDevice
_CUDA_SUCCESS = 0
_CUDA_ERROR_NOT_READY = 600


class _ThreadToken:
    """Weakly tracked per-thread sentinel for PTDS stream identity."""


@dataclass(frozen=True)
class StreamKey:
    device_id: int | None
    kind: str
    token: int


def _cleanup_stream_token(stream_id: int, expected_token: int):
    with _LOCK:
        entry = _STREAM_TOKENS.get(stream_id)
        if entry is not None and entry[1] == expected_token:
            del _STREAM_TOKENS[stream_id]
        _LIVE_TOKENS.pop(expected_token, None)


def _cleanup_live_token(expected_token: int):
    with _LOCK:
        _LIVE_TOKENS.pop(expected_token, None)


def _resolve_device_id(stream, device_id: int | None) -> int | None:
    if device_id is not None:
        return int(device_id)
    stream_device = getattr(stream, 'device_id', None)
    if isinstance(stream_device, int) and stream_device >= 0:
        return stream_device
    try:
        return int(cupy.cuda.runtime.getDevice())
    except cupy.cuda.runtime.CUDARuntimeError as exc:
        if exc.status in _NO_DEVICE_STATUSES:
            return None
        raise


_NULL_CONTEXT = nullcontext()
_REAL_CUPY_DEVICE = cupy.cuda.Device


class _FastDeviceScope:
    """Scoped CUDA device switch that avoids cudaSetDevice when already active."""

    __slots__ = ('_device_id', '_prev_id')

    def __init__(self, device_id: int):
        self._device_id = device_id
        self._prev_id = -1

    def __enter__(self):
        prev = cupy.cuda.runtime.getDevice()
        if prev != self._device_id:
            cupy.cuda.runtime.setDevice(self._device_id)
            self._prev_id = prev
        else:
            self._prev_id = -1
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._prev_id >= 0:
            cupy.cuda.runtime.setDevice(self._prev_id)
        return False


def device_context(device_id: int | None):
    """Return a fast CUDA device context manager when ``device_id`` is set."""
    if device_id is None:
        return _NULL_CONTEXT
    if cupy.cuda.Device is not _REAL_CUPY_DEVICE:
        return cupy.cuda.Device(int(device_id))
    return _FastDeviceScope(int(device_id))


def stream_key_for(stream, device_id: int | None = None) -> StreamKey:
    """Return a lifetime-scoped, device-qualified key without retaining ``stream``."""
    resolved_device = _resolve_device_id(stream, device_id)
    ptr = getattr(stream, 'ptr', None)
    if ptr == cupy.cuda.runtime.streamPerThread:
        token = getattr(_PTDS_LOCAL, 'token', None)
        if token is None:
            holder = _ThreadToken()
            token = next(_NEXT_TOKEN)
            ref = weakref.ref(holder, lambda _ref, tok=token: _cleanup_live_token(tok))
            with _LOCK:
                _LIVE_TOKENS[token] = ref
            _PTDS_LOCAL.holder = holder
            _PTDS_LOCAL.token = token
        return StreamKey(resolved_device, 'ptds', token)

    if stream is cupy.cuda.Stream.null or (
            ptr == 0 and not isinstance(stream, cupy.cuda.ExternalStream)):
        return StreamKey(resolved_device, 'null', 0)

    stream_id = id(stream)
    entry = _STREAM_TOKENS.get(stream_id)
    if entry is not None and entry[0]() is stream:
        return StreamKey(resolved_device, 'stream', entry[1])

    with _LOCK:
        entry = _STREAM_TOKENS.get(stream_id)
        if entry is not None and entry[0]() is stream:
            return StreamKey(resolved_device, 'stream', entry[1])
        token = next(_NEXT_TOKEN)
        try:
            ref = weakref.ref(
                stream,
                lambda _ref, sid=stream_id, tok=token: _cleanup_stream_token(sid, tok))
        except TypeError:
            return StreamKey(resolved_device, 'stream', token)
        _STREAM_TOKENS[stream_id] = (ref, token)
        _LIVE_TOKENS[token] = ref
        return StreamKey(resolved_device, 'stream', token)


def current_stream_and_key(device_id: int | None = None):
    stream = cupy.cuda.get_current_stream()
    return stream, stream_key_for(stream, device_id=device_id)


def current_stream_key(device_id: int | None = None) -> StreamKey:
    return current_stream_and_key(device_id=device_id)[1]


def is_stream_alive(key) -> bool:
    """Return whether ``key`` refers to a stream or PTDS thread that is still alive."""
    if not isinstance(key, StreamKey):
        return True
    if key.kind == 'null':
        return True
    ref = _LIVE_TOKENS.get(key.token)
    return ref is not None and ref() is not None


def record_stream_event(stream=None, event=None):
    """Record a timing-disabled CUDA event on ``stream``, reusing ``event`` if given."""
    if event is None:
        event = cupy.cuda.Event(disable_timing=True)
    if stream is None:
        event.record()
    else:
        event.record(stream)
    return event


def event_status(event) -> str:
    """Return ``'done'``, ``'pending'``, or ``'failed'`` for a CUDA or mock event.

    CuPy's ``Event.done`` maps every non-zero ``cudaEventQuery`` status to
    ``False``, which conflates ``cudaErrorNotReady`` with sticky CUDA errors.
    """
    if event is None:
        return 'done'
    if isinstance(event, cupy.cuda.Event):
        ptr = getattr(event, 'ptr', 0)
        if not ptr:
            return 'done'
        try:
            status = int(cupy.cuda.runtime.eventQuery(ptr))
        except cupy.cuda.runtime.CUDARuntimeError as exc:
            if exc.status == _CUDA_ERROR_NOT_READY:
                return 'pending'
            return 'failed'
        except Exception:
            return 'failed'
        if status == _CUDA_SUCCESS:
            return 'done'
        if status == _CUDA_ERROR_NOT_READY:
            return 'pending'
        return 'failed'
    try:
        return 'done' if bool(event.done) else 'pending'
    except Exception:
        return 'failed'


def record_use_event(events, owner, stream, *, record=None, max_entries: int = 8) -> bool:
    """Record a completion event for ``owner`` on ``stream`` and prune finished peers.

    Returns ``True`` when any pruned peer event failed so the caller can quarantine.
    """
    record_fn = record_stream_event if record is None else record
    events[owner] = record_fn(stream, event=events.get(owner))
    saw_failed = False
    if len(events) > max_entries:
        for key, event in tuple(events.items()):
            if key == owner:
                continue
            status = event_status(event)
            if status == 'done':
                del events[key]
            elif status == 'failed':
                del events[key]
                saw_failed = True
    return saw_failed


def wait_events_or_flag_barrier(events) -> bool:
    """Synchronize pending events; return ``True`` if any failed and a barrier is needed."""
    needs_barrier = False
    for event in events:
        status = event_status(event)
        if status == 'pending':
            try:
                event.synchronize()
            except Exception:
                needs_barrier = True
        elif status == 'failed':
            needs_barrier = True
    return needs_barrier
