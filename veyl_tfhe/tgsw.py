"""
Torus Gentry, Sahai & Waters bootstrapping functions.
"""

from collections import OrderedDict, deque
from contextlib import nullcontext
from functools import partial
from importlib.util import find_spec
import sys
from threading import Event, RLock

import numpy

from ._deferred_cleanup import DeferredCleanup
from ._serialization import dump_object, load_array, load_object
from .cuda_env import ensure_cuda_path
from .memory_management import _POOL_CLEANUP, track_pooled_use
from .numeric_functions import ErrorFloat, Torus32
from .polynomials import TorusPolynomialArray
from .tlwe import (
    TLweParams,
    TLweKey,
    TLweSampleArray,
    tlwe_encrypt_zero,
    )
from .utils import array_module, arrays_equal, host_array

NvidiaRuntime = None
NvidiaTGswNTT = None
NvidiaTransformedTGswSampleArray = None


def _import_cupy():
    cached = sys.modules.get('cupy')
    if cached is not None:
        return cached
    if 'cupy' not in sys.modules and find_spec('cupy') is not None:
        ensure_cuda_path()
    import cupy
    return cupy


def _resolve_nvidia_runtime():
    global NvidiaRuntime
    if NvidiaRuntime is None:
        from .nvidia import NvidiaRuntime as runtime_cls
        NvidiaRuntime = runtime_cls
    return NvidiaRuntime


def _resolve_nvidia_tgsw_ntt():
    global NvidiaTGswNTT
    if NvidiaTGswNTT is None:
        from .nvidia import NvidiaTGswNTT as ntt_cls
        NvidiaTGswNTT = ntt_cls
    return NvidiaTGswNTT


def _resolve_nvidia_transformed_sample_array():
    global NvidiaTransformedTGswSampleArray
    if NvidiaTransformedTGswSampleArray is None:
        from .nvidia import NvidiaTransformedTGswSampleArray as sample_cls
        NvidiaTransformedTGswSampleArray = sample_cls
    return NvidiaTransformedTGswSampleArray


class TGswParams:

    def __init__(self, tlwe_params: TLweParams, decomp_length: int, bs_log2_base: int):

        # 1/(base^(i+1)) as a Torus32
        decomp_range = numpy.arange(1, decomp_length + 1)
        self.base_powers = (2**(32 - decomp_range * bs_log2_base)).astype(Torus32)

        self.decomp_length = decomp_length
        self.bs_log2_base = bs_log2_base
        self.tlwe_params = tlwe_params # Params of each row
        self._set_offset()

    def _set_offset(self):
        # Round discarded bits before balanced decomposition. Truncation adds bias.
        discarded_bits = 32 - self.decomp_length * self.bs_log2_base
        rounding = 1 << (discarded_bits - 1) if discarded_bits > 0 else 0
        self.offset = (
            self.base_powers.astype(numpy.int64).sum() * (2**self.bs_log2_base // 2)
            + rounding).astype(Torus32)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._set_offset()

    def __eq__(self, other: 'TGswParams'):
        return (
            self.__class__ == other.__class__
            and self.decomp_length == other.decomp_length
            and self.bs_log2_base == other.bs_log2_base
            and self.tlwe_params == other.tlwe_params)

    def __hash__(self):
        return hash((self.__class__, self.decomp_length, self.bs_log2_base, self.tlwe_params))


class TGswKey:

    def __init__(self, params: TGswParams, tlwe_key: TLweKey):
        self.params = params
        self.tlwe_key = tlwe_key

    @classmethod
    def from_rng(cls, thr, params: TGswParams, rng):
        return cls(params, TLweKey.from_rng(thr, params.tlwe_params, rng))


class TGswSampleArray:

    def __init__(self, params: TGswParams, samples: TLweSampleArray):
        self.mask_size = params.tlwe_params.mask_size
        self.decomp_length = params.decomp_length
        self.samples = samples
        self.params = params
        self.shape = samples.shape[:-2]

    @classmethod
    def empty(cls, thr, params: TGswParams, shape):
        mask_size = params.tlwe_params.mask_size
        decomp_length = params.decomp_length
        samples = TLweSampleArray.empty(
            thr, params.tlwe_params, shape + (mask_size + 1, decomp_length))
        return cls(params, samples)

    @property
    def storage(self):
        return self.samples.a.coeffs

    def dump(self, file_obj):
        dump_object(self.params, file_obj)
        dump_object(host_array(self.storage), file_obj)

    @classmethod
    def load(cls, file_obj):
        """Read the coefficients into main memory."""
        params = load_object(file_obj)
        if not isinstance(params, TGswParams) or not isinstance(
                getattr(params, 'tlwe_params', None), TLweParams):
            raise ValueError("Invalid TGswParams for a bootstrap key")
        coeffs = load_array(file_obj, Torus32, ndim=5)
        variances = numpy.full(coeffs.shape[:-2], params.tlwe_params.min_noise**2, ErrorFloat)
        return cls(params, TLweSampleArray(
            params.tlwe_params, TorusPolynomialArray(coeffs), variances))

    def __eq__(self, other: 'TGswSampleArray'):
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and arrays_equal(self.storage, other.storage))


def _host_array(array, dtype=None):
    host = array.get() if hasattr(array, 'get') else array
    return numpy.asarray(host, dtype=dtype)


def nvidia_tgsw_available():
    try:
        runtime_cls = _resolve_nvidia_runtime()
        if runtime_cls.device_count() <= 0:
            return False
        _resolve_nvidia_tgsw_ntt()
        _resolve_nvidia_transformed_sample_array()
        return True
    except Exception:
        return False


def is_nvidia_transformed_sample_array(sample):
    sample_cls = NvidiaTransformedTGswSampleArray
    if sample_cls is None:
        nvidia_tgsw = sys.modules.get('veyl_tfhe.nvidia.tgsw')
        sample_cls = getattr(nvidia_tgsw, 'NvidiaTransformedTGswSampleArray', None)
    return sample_cls is not None and isinstance(sample, sample_cls)


def nvidia_transform_tgsw_samples(source: TGswSampleArray, *, device_id=None, return_device=True):
    if not nvidia_tgsw_available():
        raise RuntimeError("The NVIDIA TGSW backend is not available")

    cupy = _import_cupy()

    scope = cupy.cuda.Device(int(device_id)) if device_id is not None else nullcontext()
    with scope, track_pooled_use(source):
        coeffs = source.samples.a.coeffs
        if isinstance(coeffs, cupy.ndarray):
            coeffs = cupy.asarray(coeffs, dtype=Torus32)
        else:
            coeffs = _host_array(coeffs, dtype=Torus32)
        with _borrow_nvidia_tgsw_backend(source.params, device_id) as backend:
            return backend.transform_samples(coeffs, return_device=return_device)


_NVIDIA_BACKEND_LOCK = RLock()
_NVIDIA_BACKENDS = OrderedDict()
_NVIDIA_BACKEND_REFS = {}
_NVIDIA_KEY_REFS = {}
_BACKEND_CLEANUP = DeferredCleanup()
_DEFERRED_BACKEND_RELEASES = deque()


class _BackendSubmission:
    """A shared reference held by each active host submission."""

    def __init__(self, backend):
        self.backend = backend
        self.active = 0
        self.idle = None

    def __enter__(self):
        return self.backend

    def __exit__(self, *_exc):
        with _NVIDIA_BACKEND_LOCK:
            self.active -= 1
            if self.idle is not None and not self.active:
                self.idle.set()


def _close_after_borrows_locked(backend):
    submission = getattr(backend, '_submission', None)
    backend._submission = None
    if submission is None or not submission.active:
        return backend.close
    submission.idle = Event()

    def close():
        submission.idle.wait()
        backend.close()

    close._device_id = getattr(backend, '_device_id', None)
    return close


def _job_device_id(job):
    device_id = getattr(job, '_device_id', None)
    if device_id is not None:
        return int(device_id)
    owner = getattr(job, '__self__', None)
    if owner is not None:
        device_id = getattr(owner, '_device_id', None)
        if device_id is not None:
            return int(device_id)
    func = getattr(job, 'func', None)
    if func is not None:
        return _job_device_id(func)
    return None


def _release_tokens_locked(tokens):
    drops = []
    closes = {}
    for token in tokens:
        backend_key, key_ptr = token
        key_refs = _NVIDIA_KEY_REFS.get(token, 0)
        if not key_refs or getattr(token, 'released', False):
            continue
        if isinstance(token, _BackendToken):
            token.released = True
        backend = _NVIDIA_BACKENDS[backend_key]
        if key_refs == 1:
            del _NVIDIA_KEY_REFS[token]
            drops.append((backend, key_ptr))
        else:
            _NVIDIA_KEY_REFS[token] = key_refs - 1
        _NVIDIA_BACKEND_REFS[backend_key] -= 1
        if not _NVIDIA_BACKEND_REFS[backend_key]:
            del _NVIDIA_BACKEND_REFS[backend_key]
            del _NVIDIA_BACKENDS[backend_key]
            closes[id(backend)] = _close_after_borrows_locked(backend)
    jobs = [partial(backend.drop_key_graphs, ptr) for backend, ptr in drops
            if id(backend) not in closes]
    jobs.extend(closes.values())
    return jobs


def _consume_deferred_tokens():
    with _NVIDIA_BACKEND_LOCK:
        pending = []
        while _DEFERRED_BACKEND_RELEASES:
            pending.append(_DEFERRED_BACKEND_RELEASES.popleft())
        return _release_tokens_locked(pending)


def _run_cleanup_jobs(jobs):
    error = None
    for job in jobs:
        try:
            job()
        except Exception as exc:
            _BACKEND_CLEANUP.retain(job, exc=exc)
            if error is None:
                error = exc
    if error is not None:
        raise error


def _release_finalized_tokens():
    for job in _consume_deferred_tokens():
        try:
            job()
        except Exception as exc:
            _BACKEND_CLEANUP.retain(job, exc=exc)


def _acquire_backend_locked(key, backend, retain, borrow):
    _NVIDIA_BACKENDS.move_to_end(key)
    if retain is not None:
        _NVIDIA_BACKEND_REFS[key] = _NVIDIA_BACKEND_REFS.get(key, 0) + 1
        _NVIDIA_KEY_REFS[retain] = _NVIDIA_KEY_REFS.get(retain, 0) + 1
    if borrow:
        if getattr(backend, '_submission', None) is None:
            backend._submission = _BackendSubmission(backend)
        backend._submission.active += 1
        return backend._submission
    return backend


def _nvidia_tgsw_backend(params: TGswParams, device_id=None, *, retain=None, borrow=False):
    cupy = _import_cupy()
    if device_id is None:
        device_id = cupy.cuda.runtime.getDevice()
    device_id = int(device_id)
    key = (params, device_id)
    with _NVIDIA_BACKEND_LOCK:
        backend = _NVIDIA_BACKENDS.get(key)
        if backend is not None and not backend._closed:
            return _acquire_backend_locked(key, backend, retain, borrow)

    backend_cls = _resolve_nvidia_tgsw_ntt()
    _BACKEND_CLEANUP.start()
    with cupy.cuda.Device(device_id):
        created = backend_cls(params, device_id=device_id)
    with _NVIDIA_BACKEND_LOCK:
        backend = _NVIDIA_BACKENDS.get(key)
        if backend is not None and not backend._closed:
            _BACKEND_CLEANUP.submit(created.close)
        else:
            backend = _NVIDIA_BACKENDS[key] = created
            while len(_NVIDIA_BACKENDS) > 8:
                victim = next((k for k in _NVIDIA_BACKENDS
                               if k != key and k not in _NVIDIA_BACKEND_REFS), None)
                if victim is None:
                    break
                # A raw lookup may still hold this instance before submission.
                # Its final reference hands close to the cleanup worker.
                evicted = _NVIDIA_BACKENDS.pop(victim)
                evicted._retire_on_del = _BACKEND_CLEANUP.submit
                evicted._submission = None
        return _acquire_backend_locked(key, backend, retain, borrow)


def _borrow_nvidia_tgsw_backend(params, device_id=None):
    return _nvidia_tgsw_backend(params, device_id, borrow=True)


class _BackendToken(tuple):
    """One context ownership count, including when several owners share a key."""
    released = False


def retain_nvidia_tgsw_backend(params: TGswParams, device_id: int, key_ptr: int):
    token = _BackendToken(((params, int(device_id)), int(key_ptr)))
    _nvidia_tgsw_backend(params, device_id, retain=token)
    return token


def finalize_nvidia_tgsw_backend(token):
    """Queue backend/key release from a GC finalizer without acquiring locks."""
    _DEFERRED_BACKEND_RELEASES.append(token)
    _BACKEND_CLEANUP.submit(_release_finalized_tokens)


def _take_backend_cleanup(tokens):
    with _NVIDIA_BACKEND_LOCK:
        jobs = _release_tokens_locked(tokens)
        tokens.clear()
        return jobs


def release_nvidia_tgsw_backend(token):
    _run_cleanup_jobs(_take_backend_cleanup({token}))


def nvidia_cache_diagnostics() -> dict[str, int]:
    """Return a point-in-time snapshot of the active NVIDIA backend registry."""
    with _NVIDIA_BACKEND_LOCK:
        backends = tuple(_NVIDIA_BACKENDS.values())
        active_backend_refs = sum(_NVIDIA_BACKEND_REFS.values())
        active_key_refs = sum(_NVIDIA_KEY_REFS.values())
    diagnostics = [backend.diagnostics() for backend in backends]
    return {
        'backend_count': len(backends),
        'active_backend_references': active_backend_refs,
        'active_key_references': active_key_refs,
        'workspace_cache_groups': sum(
            item['workspace_cache_groups'] for item in diagnostics),
        'workspace_cache_bytes': sum(
            item['workspace_cache_bytes'] for item in diagnostics),
        'graph_count': sum(item['graph_count'] for item in diagnostics),
        'graph_capture_failures': sum(
            item['graph_capture_failures'] for item in diagnostics),
        }


def clear_nvidia_caches(*, free_cupy_pool: bool = True) -> None:
    """Synchronize affected devices, close unowned backends, and optionally free CuPy blocks.

    Host-quiescent maintenance operation: finish all host submissions and
    explicit context/backend closes before calling.
    """
    if _DEFERRED_BACKEND_RELEASES:
        _BACKEND_CLEANUP.submit(_release_finalized_tokens)
    _BACKEND_CLEANUP.drain()
    _POOL_CLEANUP.drain()

    from .tlwe import _MULTIPLIER_DEVICES, _nvidia_polynomial_multiplier

    nvidia_ntt = sys.modules.get('veyl_tfhe.nvidia.ntt')
    nvidia_tgsw = sys.modules.get('veyl_tfhe.nvidia.tgsw')
    _DEVICE_TABLE_DEVICES = (
        nvidia_ntt._DEVICE_TABLE_DEVICES if nvidia_ntt is not None else set())
    _SHARED_TABLE_DEVICES = (
        nvidia_tgsw._SHARED_TABLE_DEVICES if nvidia_tgsw is not None else set())

    with _NVIDIA_BACKEND_LOCK:
        unowned_devices = set()
        for key, backend in _NVIDIA_BACKENDS.items():
            if _NVIDIA_BACKEND_REFS.get(key, 0) == 0:
                dev_id = key[1] if key[1] is not None else getattr(backend, '_device_id', None)
                if dev_id is not None:
                    unowned_devices.add(int(dev_id))
        active = bool(_NVIDIA_BACKEND_REFS)

    # One ownership decision gates both the table barriers and the table drops;
    # a backend released by GC after this point leaves the tables for a later clear.
    clear_tables = not active
    devices_to_sync = set(unowned_devices)
    for job in (*_BACKEND_CLEANUP.retained_jobs(), *_POOL_CLEANUP.retained_jobs()):
        dev_id = _job_device_id(job)
        if dev_id is not None:
            devices_to_sync.add(dev_id)
    if clear_tables:
        devices_to_sync.update(_DEVICE_TABLE_DEVICES)
        devices_to_sync.update(_SHARED_TABLE_DEVICES)
        devices_to_sync.update(_MULTIPLIER_DEVICES)

    if devices_to_sync:
        cupy = _import_cupy()
        for device_id in sorted(devices_to_sync):
            dev = cupy.cuda.Device(device_id)
            with dev:
                dev.synchronize()

    error = None
    for cleanup in (_BACKEND_CLEANUP, _POOL_CLEANUP):
        try:
            cleanup.collect_retained()
        except Exception as exc:
            if error is None:
                error = exc

    closes = []
    with _NVIDIA_BACKEND_LOCK:
        for key in tuple(_NVIDIA_BACKENDS):
            if _NVIDIA_BACKEND_REFS.get(key, 0) == 0:
                closes.append(_close_after_borrows_locked(_NVIDIA_BACKENDS.pop(key)))
        active = bool(_NVIDIA_BACKEND_REFS)

    try:
        _run_cleanup_jobs(closes)
    except Exception as exc:
        if error is None:
            error = exc

    if error is not None:
        raise error

    if clear_tables and not active:
        if nvidia_tgsw is not None:
            nvidia_tgsw._shared_ntt_1024_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_1024_fused_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_2048_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_2048_fused_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_2048_crt28_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_4096_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_4096_fused_device_tables.cache_clear()
            nvidia_tgsw._shared_ntt_8192_fused_device_tables.cache_clear()
            nvidia_tgsw._SHARED_TABLE_DEVICES.clear()
        if nvidia_ntt is not None:
            nvidia_ntt._device_tables.cache_clear()
            nvidia_ntt._DEVICE_TABLE_DEVICES.clear()
        _nvidia_polynomial_multiplier.cache_clear()
        _MULTIPLIER_DEVICES.clear()
        nvidia_workspace = sys.modules.get('veyl_tfhe.nvidia._workspace')
        if nvidia_workspace is not None:
            nvidia_workspace.device_info.cache_clear()
            nvidia_workspace._cache_budget.cache_clear()

    if free_cupy_pool:
        cupy = sys.modules.get('cupy')
        if cupy is not None:
            try:
                cupy.get_default_memory_pool().free_all_blocks()
                cupy.get_default_pinned_memory_pool().free_all_blocks()
            except Exception:
                pass
    return nvidia_cache_diagnostics()


# result += message * H
def tgsw_add_message(thr, result: TGswSampleArray, messages):
    xp = array_module(result.storage)

    with track_pooled_use(result):
        mask_size = result.params.tlwe_params.mask_size
        polynomial_degree = result.params.tlwe_params.polynomial_degree
        decomp_length = result.params.decomp_length
        result_a = result.samples.a.coeffs.reshape(
            -1, mask_size + 1, decomp_length, mask_size + 1, polynomial_degree)
        messages_view = xp.asarray(messages, dtype=Torus32).reshape(-1)
        increments = (
            messages_view[:, None].astype(xp.int64)
            * xp.asarray(result.params.base_powers, dtype=xp.int64)[None, :])

        for mask_idx in range(mask_size + 1):
            updated = result_a[:, mask_idx, :, mask_idx, 0].astype(xp.int64) + increments
            result_a[:, mask_idx, :, mask_idx, 0] = updated.astype(xp.uint32).view(xp.int32)


# Result = tGsw(0)
def tgsw_encrypt_zero(
        thr, rng, result: TGswSampleArray, noise: float, key: TGswKey):
    tlwe_encrypt_zero(thr, rng, result.samples, noise, key.tlwe_key)


# encrypts a constant message
def tgsw_encrypt_int(
        thr, rng, result: TGswSampleArray, messages, noise: float, key: TGswKey):

    # TYPING: messages::Array{Int32, 1}
    tgsw_encrypt_zero(thr, rng, result, noise, key)
    tgsw_add_message(thr, result, messages)


# external product: accum = gsw (*) accum
def tgsw_transformed_external_mul(
        thr, result: TLweSampleArray, bootstrap_key, bk_row_idx: int):
    assert len(bootstrap_key.shape) == 1

    if is_nvidia_transformed_sample_array(bootstrap_key):
        device_id = getattr(thr, 'device_id', None) if thr is not None else None
        if device_id is not None and getattr(thr, 'nvidia_backend', False):
            cupy = _import_cupy()
            scope = cupy.cuda.Device(int(device_id))
        else:
            scope = nullcontext()
        with scope, track_pooled_use(result):
            accum = result.a.coeffs if getattr(thr, 'nvidia_backend', False) else _host_array(
                result.a.coeffs, dtype=Torus32)
            with _borrow_nvidia_tgsw_backend(bootstrap_key.params, device_id) as backend:
                transformed = backend.external_product(
                    accum, bootstrap_key, bk_row_idx,
                    return_device=getattr(thr, 'nvidia_backend', False))
            result.a.coeffs[:] = transformed
        return

    raise ValueError("Unsupported bootstrap key format; regenerate the cloud key with api='NVIDIA'")
