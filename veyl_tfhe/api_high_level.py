import sys
from dataclasses import dataclass
from threading import Lock
from types import EllipsisType
from typing import Any, Iterable, Literal, Sequence, overload
import weakref

import numpy
from numpy.typing import NDArray

from .cuda_env import thread_device as _thread_device
from .cpu_client import CpuThread
from ._serialization import DEFAULT_MAX_BYTES, check_expected, expected_axes, open_source
from ._typing import Bits, Integers, Shape, Source, Thread
from .integer import BitArray, SignedIntegerEvaluator, _check_expected_type, _expected_integer
from .lwe import (
    DecryptOnlyCiphertext, DecryptOnlyInteger, LweSampleArray,
    _Ciphertext, _DecryptOnly, _Transport, _check_transport, _transport_error)
from .api_low_level import (
    VeylParameters, VeylSecretKey, VeylCloudKey, _check_cloud_key_loaded,
    _check_context_open, _require_key, encrypt, decrypt, empty_ciphertext)
from . import _compact, gates, integer, lwe
from .nvidia.planner import CudaFullStackPlan
from .random_numbers import DeterministicRNG, SecureRNG
from .memory_management import GPUMemoryPool
from .gates import get_shape, result_shape
from .bootstrap import _check_transformed
from .tgsw import (
    _run_cleanup_jobs, _take_backend_cleanup, finalize_nvidia_tgsw_backend,
)


@overload
def concatenate(
    lwe_sample_arrays: Sequence[LweSampleArray], axis: int = 0,
    out: LweSampleArray | None = None) -> LweSampleArray: ...
@overload
def concatenate(lwe_sample_arrays: Sequence[BitArray], axis: int = 0) -> BitArray: ...
def concatenate(
        lwe_sample_arrays: Sequence[LweSampleArray] | Sequence[BitArray], axis: int = 0,
        out: LweSampleArray | None = None) -> LweSampleArray | BitArray:
    """
    Concatenates several ciphertext arrays along ``axis``. For encrypted integers
    (:py:class:`~veyl_tfhe.integer.BitArray`), ``axis`` is a batch axis and ``out`` is not supported.
    """
    _check_transport((*lwe_sample_arrays, out))
    if any(isinstance(x, BitArray) for x in (*lwe_sample_arrays, out)):
        if out is not None:
            raise ValueError("concatenate does not support out for encrypted integers")
        return integer.concatenate(lwe_sample_arrays, axis)
    return lwe.concatenate(lwe_sample_arrays, axis, out)


class NvidiaDeviceID:
    """
    Device identifier for the CUDA backend.

    Stores the device index and public fields used by examples and benchmarks.
    Can be passed between processes and used with ``Context(device_id=...)``.
    """

    api_name = 'NVIDIA'
    platform_name = 'NVIDIA CUDA'

    def __init__(self, device_id: int, device_name: str):
        self.api_id = 'nvidia'
        self.platform_id = 0
        self.device_id = device_id
        self.device_name = device_name

    def get_api_and_device(self) -> tuple[Any, Any]:
        from .nvidia import NvidiaAPI

        class _Device:
            def __init__(self, device_id):
                self.device_id = device_id

        return NvidiaAPI(), _Device(self.device_id)

    def __str__(self):
        return "DeviceID({api}, {platform}, {device})".format(
            api=self.api_name, platform=self.platform_name, device=self.device_name)


_CPU_HINT = "Without a GPU, use Context(api='CPU') to create keys, encrypt and decrypt."


def _get_nvidia_api():
    try:
        from .nvidia import NvidiaAPI, NvidiaRuntime
        device_count = NvidiaRuntime.device_count()
    except ImportError as error:
        raise ValueError(
            "The CUDA packages are missing or could not be loaded. Install them with "
            f"python -m pip install 'veyl-tfhe[nvidia]'. {_CPU_HINT} Cause: {error}") from error
    except Exception as error:
        raise ValueError(f"No NVIDIA CUDA devices found: {error}. {_CPU_HINT}") from error
    if device_count <= 0:
        raise ValueError(f"No NVIDIA CUDA devices found. {_CPU_HINT}")
    return NvidiaAPI()


def _api_name(api):
    return api.upper() if isinstance(api, str) else api


def _validate_api_name(api):
    if _api_name(api) not in (None, 'CUDA', 'NVIDIA'):
        raise ValueError(
            f"Unknown GPU API {api!r}; expected None, 'NVIDIA', or 'CUDA' ('CPU' only for Context)")


def _get_api_object(api):
    _validate_api_name(api)
    return _get_nvidia_api()


def find_devices(
        api: str | None = None,
        include_devices: Sequence[str] | None = None,
        exclude_devices: Sequence[str] | None = None,
        include_platforms: Sequence[str] | None = None,
        exclude_platforms: Sequence[str] | None = None) -> list[NvidiaDeviceID]:
    """
    Returns a list of computation device identifiers for the given API and selection criteria.
    The platform name used by filters is ``"NVIDIA CUDA"``.

    One string in place of a list raises :py:class:`TypeError`.

    :param api: one of ``None``, ``"NVIDIA"``, or ``"CUDA"``. All select NVIDIA.
    :param include_devices: a list of strings; only devices with one of the strings
        present in the name will be included.
    :param exclude_devices: a list of strings; devices with one of the strings
        present in the name will be excluded.
    :param include_platforms: a list of strings; only platforms with one of the strings
        present in the name will be included.
    :param exclude_platforms: a list of strings; platforms with one of the strings
        present in the name will be excluded.
    :returns: a list of :py:class:`~veyl_tfhe.api_high_level.NvidiaDeviceID` objects.
    """

    for masks in (include_devices, exclude_devices, include_platforms, exclude_platforms):
        if isinstance(masks, (str, bytes)):
            raise TypeError("Device and platform filters require a sequence of strings")
    _get_api_object(api)

    from .nvidia import NvidiaRuntime

    device_ids = []
    for nvidia_device_id in range(NvidiaRuntime.device_count()):
        info = NvidiaRuntime.get_device_info(nvidia_device_id)
        device_name = info.name
        if include_devices and not any(mask in device_name for mask in include_devices):
            continue
        if exclude_devices and any(mask in device_name for mask in exclude_devices):
            continue
        if include_platforms and not any(mask in 'NVIDIA CUDA' for mask in include_platforms):
            continue
        if exclude_platforms and any(mask in 'NVIDIA CUDA' for mask in exclude_platforms):
            continue
        device_ids.append(NvidiaDeviceID(nvidia_device_id, device_name))
    if len(device_ids) == 0:
        raise ValueError("No devices found satisfying the given search criteria")
    return device_ids


@dataclass(frozen=True, slots=True)
class CompactCloudKey(_Transport):
    """An immutable cloud key for transport."""

    def expand(self, context: 'Context', *, max_bytes: int = DEFAULT_MAX_BYTES) -> VeylCloudKey:
        """Load the key into the given context."""
        return context.load_cloud_key(self._data, max_bytes=max_bytes)


@dataclass(frozen=True, slots=True)
class CompactCiphertext(_Transport, _Ciphertext):
    """Fresh encrypted bits for transport. Shape matches the plaintext."""

    shape: Shape

    def expand(self, context: 'Context', *, max_bytes: int = DEFAULT_MAX_BYTES) -> LweSampleArray:
        """Return ordinary writable encrypted bits."""
        return context.load_ciphertext(self._data, max_bytes=max_bytes)


@dataclass(frozen=True, slots=True)
class CompactInteger(_Transport, _Ciphertext):
    """Fresh encrypted integers for transport. The last axis of ``shape`` holds the bits."""

    shape: Shape
    signed: bool

    def expand(self, context: 'Context', *, max_bytes: int = DEFAULT_MAX_BYTES) -> BitArray:
        """Return an ordinary encrypted integer array."""
        return context.load_integer(self._data, max_bytes=max_bytes)


class Context:
    """
    Manage keys, ciphertexts, and evaluation on one NVIDIA GPU, or, with ``api='CPU'``,
    keys and ciphertexts in main memory. Circuits can only be evaluated on a GPU.
    Use a context manager to release GPU resources when the computation ends.
    A supplied thread takes precedence over a device identifier. By default,
    the context selects the first device matching the filters.

    :param rng: a random number generator which will be used wherever randomness is required.
        Can be an instance of one of the :ref:`random-number-generators`
        (:py:class:`SecureRNG` by default).
    :param thread: an ``NvidiaThread`` or :py:class:`CpuThread` object to use internally
        for the context.
    :param device_id: a GPGPU device (and API) to use for the context.
    :param interactive: if ``True``, an interactive dialogue will be shown
        allowing one to choose the GPGPU device to use.
        If ``False``, the first device satisfying the filters (see below) will be chosen.
    :param api: ``'NVIDIA'``, ``'CUDA'`` or ``None`` for an NVIDIA GPU, or ``'CPU'`` to create
        keys, encrypt and decrypt without a GPU. The device arguments and the memory pool
        do not apply to ``'CPU'``.
    :param include_devices:
    :param exclude_devices:
    :param include_platforms:
    :param exclude_platforms: see :py:func:`~veyl_tfhe.find_devices`.
    :param memory_pool_size_mb: advisory size of the GPU memory pool in megabytes
        (default 256MB).
    :param enable_memory_pool: whether to manage library buffers with an optional
        pool in addition to CuPy pooling.
    """

    def __init__(
            self, rng: SecureRNG | DeterministicRNG | None = None,
            thread: Thread | None = None,
            device_id: NvidiaDeviceID | None = None,
            api: str | None = None, interactive: bool = False,
            include_devices: Sequence[str] | None = None,
            exclude_devices: Sequence[str] | None = None,
            include_platforms: Sequence[str] | None = None,
            exclude_platforms: Sequence[str] | None = None,
            memory_pool_size_mb: int = 256,
            enable_memory_pool: bool = True):

        on_cpu = _api_name(api) == 'CPU'
        if on_cpu:
            if device_id is not None or (thread is not None and not isinstance(thread, CpuThread)):
                raise ValueError("api='CPU' does not use a GPU; omit device_id and thread")
        else:
            _validate_api_name(api)
        owns_thread = thread is None
        if rng is None:
            rng = SecureRNG()

        if thread is not None:
            if not isinstance(thread, CpuThread) and not getattr(thread, 'nvidia_backend', False):
                raise ValueError("Only NVIDIA threads and CpuThread are supported")
        elif on_cpu:
            thread = CpuThread()
        elif device_id is not None:
            if not isinstance(device_id, NvidiaDeviceID):
                raise ValueError(
                    "Only NVIDIA device identifiers from veyl_tfhe.find_devices() are supported, "
                    f"got {type(device_id).__name__}")
            api_obj, device = device_id.get_api_and_device()
            thread = api_obj.Thread(device)
        else:
            api_obj = _get_api_object(api)
            thread = api_obj.Thread.create(
                interactive=interactive,
                device_filters=dict(
                    include_devices=include_devices,
                    exclude_devices=exclude_devices,
                    include_platforms=include_platforms,
                    exclude_platforms=exclude_platforms))

        self.rng = rng
        self.thread: Thread = thread
        self._owns_thread = owns_thread
        self._close_lock = Lock()
        self._nvidia_backend_tokens = set()
        self._is_finalizing = sys.is_finalizing
        self._finalize_nvidia_tgsw_backend = finalize_nvidia_tgsw_backend

        self.memory_pool: GPUMemoryPool | None = GPUMemoryPool(
            thread, pool_size_mb=memory_pool_size_mb,
            alignment=256, enable_prealloc=False
        ) if enable_memory_pool and not isinstance(thread, CpuThread) else None

    _closed = False

    def _check_open(self):
        if self._closed:
            raise RuntimeError("Context is closed")

    def _check_evaluation(self):
        self._check_open()
        if isinstance(self.thread, CpuThread):
            raise ValueError(
                "Circuits can only be evaluated on an NVIDIA GPU; api='CPU' creates keys, "
                "encrypts and decrypts")

    def _cloud_key_token(self, cloud_key, *, require_nvidia=False):
        from .tgsw import is_nvidia_transformed_sample_array
        tgsw = getattr(cloud_key.bootstrap_key, 'tgsw', None)
        _check_transformed(tgsw)
        if not is_nvidia_transformed_sample_array(tgsw):
            if require_nvidia:
                raise ValueError("Cloud key does not have NVIDIA GPU storage")
            return None
        storage = tgsw.storage
        storage_device = getattr(getattr(storage, 'device', None), 'id', None)
        thread_device = int(self.thread.device_id)
        if storage_device is not None and int(storage_device) != thread_device:
            raise ValueError(
                f"Cloud key is on CUDA device {int(storage_device)}, "
                f"not context device {thread_device}")
        return ((tgsw.params, thread_device), int(storage.data.ptr))

    def unload_cloud_key(self, cloud_key: VeylCloudKey) -> None:
        """
        Free the GPU memory of one cloud key while keeping this context open for other keys.

        The key must be held exclusively by this context, and the caller must ensure that no
        other thread uses the key during this call. Waits for queued GPU work on this
        context's device, drops cached CUDA graphs and backend ownership for the key, and
        marks it unloaded. Calling this again on the same context for an already-unloaded key
        is a no-op. Independent ciphertexts remain usable; shallow key copies or references
        to raw key components saved earlier retain their storage and are the caller's
        responsibility.

        Does not trim CuPy's memory pool or ``memory_pool``; CuPy reuses freed blocks in this
        process, and ``cupy.get_default_memory_pool().free_all_blocks()`` returns free blocks
        to the device for other processes.
        """
        self._check_open()
        if not isinstance(cloud_key, VeylCloudKey):
            raise TypeError(f"Expected a VeylCloudKey, got {type(cloud_key).__name__}")
        if not getattr(self.thread, 'nvidia_backend', False):
            raise ValueError("unload_cloud_key() requires an NVIDIA GPU context")
        if cloud_key._unloaded:
            if cloud_key._unloaded_by is not None and cloud_key._unloaded_by() is self:
                return
            raise ValueError("Cloud key is not owned by this context")

        from . import tgsw as tgsw_api

        bk = cloud_key._bootstrap_key
        token_key = self._cloud_key_token(cloud_key, require_nvidia=True)
        for attempt in range(2):
            with self._close_lock, tgsw_api._NVIDIA_BACKEND_LOCK:
                self._check_open()
                token = next((t for t in self._nvidia_backend_tokens if t == token_key), None)
                key_refs = 0 if token is None else tgsw_api._NVIDIA_KEY_REFS.get(token, 0)
                if key_refs == 0:
                    raise ValueError("Cloud key is not owned by this context")
                if key_refs == 1:
                    break
                if attempt or not tgsw_api._DEFERRED_BACKEND_RELEASES:
                    raise RuntimeError("Cloud key is still held by another context")
            tgsw_api._BACKEND_CLEANUP.drain()

        with _thread_device(self.thread):
            self.thread.synchronize()

        with self._close_lock:
            self._nvidia_backend_tokens.discard(token)
            jobs = _take_backend_cleanup({token})
        if jobs:
            keep = [bk]
            def run_cleanup(job=jobs[0], keep=keep):
                job()
                keep.clear()
            run_cleanup._device_id = int(self.thread.device_id)
            jobs = [run_cleanup]
        bk = None
        try:
            _run_cleanup_jobs(jobs)
        finally:
            cloud_key._unloaded = True
            cloud_key._unloaded_by = weakref.ref(self)
            cloud_key._bootstrap_key = cloud_key._keyswitch_key = None

    def close(self) -> None:
        """
        Release the memory pool and retained NVIDIA backends. Safe to call more than once.

        Garbage collection defers CUDA cleanup to a worker. For deterministic cleanup, prefer
        calling ``close()`` explicitly or using the context manager form::

            with Context(...) as ctx:
                ...
        """
        with self._close_lock:
            self._close()
            self._closed = True

    def _close(self):
        memory_pool = getattr(self, 'memory_pool', None)
        if memory_pool is not None:
            memory_pool.clear()
            self.memory_pool = None

        thread = getattr(self, 'thread', None)
        tokens = getattr(self, '_nvidia_backend_tokens', None)
        if tokens:
            _run_cleanup_jobs(_take_backend_cleanup(tokens))
        if thread is not None and getattr(self, '_owns_thread', False):
            close = getattr(thread, 'close', None)
            if close is not None:
                close()
            self.thread = None

    def __enter__(self) -> 'Context':
        self._check_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def __del__(self):
        try:
            is_finalizing = getattr(self, '_is_finalizing', None)
            if is_finalizing is not None and is_finalizing():
                return
            if sys is not None and sys.is_finalizing():
                return
            # Avoid acquiring pool, global backend, or workspace locks in a GC
            # finalizer; defer backend token release to the lock-free queue.
            self.memory_pool = None
            tokens = getattr(self, '_nvidia_backend_tokens', None)
            if tokens:
                finalize = getattr(
                    self, '_finalize_nvidia_tgsw_backend', finalize_nvidia_tgsw_backend)
                if finalize is not None:
                    for token in tuple(tokens):
                        finalize(token)
                tokens.clear()
            thread = getattr(self, 'thread', None)
            if thread is not None and getattr(self, '_owns_thread', False):
                close = getattr(thread, 'close', None)
                if close is not None:
                    close()
                self.thread = None
        except Exception:
            # Never raise from a destructor (e.g. during interpreter shutdown).
            pass

    def make_secret_key(
            self, *, security_profile: str | None = 'balanced-128', **params: Any) -> VeylSecretKey:
        """
        Creates a secret key, with ``security_profile`` and ``params`` used to
        initialize a :py:class:`VeylParameters` object. Encrypted integers need
        ``security_profile='integer-128'``.

        The low-level analogue: :py:meth:`VeylSecretKey.from_rng`.

        :returns: a :py:class:`VeylSecretKey` object.
        """
        self._check_open()
        veyl_params = VeylParameters(security_profile=security_profile, **params)
        with _thread_device(self.thread):
            return VeylSecretKey.from_rng(self.thread, veyl_params, self.rng)

    @overload
    def make_cloud_key(
            self, secret_key: VeylSecretKey, *,
            compact: Literal[False] = False) -> VeylCloudKey: ...
    @overload
    def make_cloud_key(
            self, secret_key: VeylSecretKey, *,
            compact: Literal[True]) -> CompactCloudKey: ...
    @overload
    def make_cloud_key(
            self, secret_key: VeylSecretKey, *,
            compact: bool) -> VeylCloudKey | CompactCloudKey: ...
    def make_cloud_key(
            self, secret_key: VeylSecretKey, *,
            compact: bool = False) -> VeylCloudKey | CompactCloudKey:
        """
        Creates a cloud key matching the given secret key. A key created with ``api='CPU'``
        must be saved and then loaded by the evaluator with :py:meth:`load_cloud_key`.

        The low-level analogue: :py:meth:`VeylCloudKey.from_rng`.

        :returns: a :py:class:`VeylCloudKey` or, with ``compact=True``, a :py:class:`CompactCloudKey`.
        """
        self._check_open()
        with _thread_device(self.thread):
            if compact:
                _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
                return CompactCloudKey(_compact.cloud_bytes(self.rng, secret_key))
            cloud_key = VeylCloudKey.from_rng(
                self.thread, secret_key.params, self.rng, secret_key)
        self._retain_nvidia_backend(cloud_key)
        return cloud_key

    @overload
    def make_key_pair(
            self, *, security_profile: str | None = 'balanced-128',
            compact: Literal[False] = False, **params: Any) -> tuple[VeylSecretKey, VeylCloudKey]: ...
    @overload
    def make_key_pair(
            self, *, security_profile: str | None = 'balanced-128',
            compact: Literal[True], **params: Any) -> tuple[VeylSecretKey, CompactCloudKey]: ...
    @overload
    def make_key_pair(
            self, *, security_profile: str | None = 'balanced-128',
            compact: bool, **params: Any) -> tuple[VeylSecretKey, VeylCloudKey | CompactCloudKey]: ...
    def make_key_pair(
            self, *, security_profile: str | None = 'balanced-128',
            compact: bool = False, **params: Any) -> tuple[VeylSecretKey, VeylCloudKey | CompactCloudKey]:
        """
        Creates a pair of a secret key and a matching cloud key. The parameters are
        those of :py:meth:`make_secret_key`.

        The low-level analogue: :py:func:`make_key_pair`.

        :returns: the secret key and a :py:class:`VeylCloudKey`. With ``compact=True``
            the second item is a :py:class:`CompactCloudKey`.
        """
        self._check_open()
        if compact:
            _compact.require_secure(self.rng)
            pid = _compact.getpid()
        secret_key = self.make_secret_key(security_profile=security_profile, **params)
        cloud_key = self.make_cloud_key(secret_key, compact=compact)
        if compact:
            _compact.check_process(pid)
        return secret_key, cloud_key

    @overload
    def encrypt(
            self, secret_key: VeylSecretKey, message: Bits, *,
            compact: Literal[False] = False) -> LweSampleArray: ...
    @overload
    def encrypt(
            self, secret_key: VeylSecretKey, message: Bits, *,
            compact: Literal[True]) -> CompactCiphertext: ...
    @overload
    def encrypt(
            self, secret_key: VeylSecretKey, message: Bits, *,
            compact: bool) -> LweSampleArray | CompactCiphertext: ...
    def encrypt(
            self, secret_key: VeylSecretKey, message: Bits, *,
            compact: bool = False) -> LweSampleArray | CompactCiphertext:
        """
        Encrypts a message (a list or a ``numpy`` array treated as an array of booleans).

        The low-level analogue: :py:func:`encrypt`.

        :returns: an :py:class:`LweSampleArray` or, with ``compact=True``, a
            :py:class:`CompactCiphertext` with the shape of the input.
        """
        self._check_open()
        with _thread_device(self.thread):
            if compact:
                _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
                encoded = integer.encode_bits_t32(message, 'boolean')
                return CompactCiphertext(_compact.input_bytes(self.rng, secret_key, encoded), encoded.shape)
            return encrypt(self.thread, self.rng, secret_key, message)

    def decrypt(
            self, secret_key: VeylSecretKey,
            ciphertext: LweSampleArray | BitArray | DecryptOnlyCiphertext | DecryptOnlyInteger
    ) -> NDArray[numpy.bool_]:
        """
        Decrypts a message: an :py:class:`LweSampleArray`, a :py:class:`DecryptOnlyCiphertext`,
        or the :py:class:`~veyl_tfhe.integer.BitArray` / :py:class:`DecryptOnlyInteger` of a
        comparison. For integers use :py:meth:`decrypt_integer`.

        The low-level analogue: :py:func:`decrypt`.

        :returns: a ``numpy.ndarray`` object of the type ``numpy.bool``
            and the same `shape` as ``ciphertext``.
        """
        self._check_open()
        if isinstance(ciphertext, DecryptOnlyInteger) and ciphertext.bit_width is not None:
            raise ValueError("The ciphertext contains integers; use decrypt_integer")
        if isinstance(ciphertext, _DecryptOnly):
            _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
            return _compact.decrypt_only_bits(
                ciphertext._data, ciphertext._payload_offset, ciphertext._params,
                ciphertext.shape, secret_key.lwe_key)
        if isinstance(ciphertext, BitArray):
            if ciphertext.bit_width is not None:
                raise ValueError("The ciphertext contains integers; use decrypt_integer")
            ciphertext = ciphertext.to_lwe()
        with _thread_device(self.thread):
            return decrypt(self.thread, secret_key, ciphertext)

    @overload
    def encrypt_integer(
            self, secret_key: VeylSecretKey, values: Integers, bit_width: int, *,
            signed: bool = False, allow_unaudited_params: bool = False,
            compact: Literal[False] = False) -> BitArray: ...
    @overload
    def encrypt_integer(
            self, secret_key: VeylSecretKey, values: Integers, bit_width: int, *,
            signed: bool = False, allow_unaudited_params: bool = False,
            compact: Literal[True]) -> CompactInteger: ...
    @overload
    def encrypt_integer(
            self, secret_key: VeylSecretKey, values: Integers, bit_width: int, *,
            signed: bool = False, allow_unaudited_params: bool = False,
            compact: bool) -> BitArray | CompactInteger: ...
    def encrypt_integer(
            self, secret_key: VeylSecretKey, values: Integers, bit_width: int, *,
            signed: bool = False, allow_unaudited_params: bool = False,
            compact: bool = False) -> BitArray | CompactInteger:
        """
        Encrypts integers from ``0`` to ``2**bit_width - 1``, or from ``-2**(bit_width - 1)``
        to ``2**(bit_width - 1) - 1`` with ``signed=True``.
        The secret key must use ``security_profile='integer-128'`` unless
        ``allow_unaudited_params`` is set.

        The low-level analogue: :py:func:`~veyl_tfhe.integer.encrypt_integer`.

        :returns: a :py:class:`~veyl_tfhe.integer.BitArray` or, with ``compact=True``,
            a :py:class:`CompactInteger` with a final axis of length ``bit_width``.
        """
        self._check_open()
        _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
        if not allow_unaudited_params:
            integer._check_integer_params(secret_key.params)
        if compact:
            bits = integer._split_integers(values, bit_width, signed)
            with _thread_device(self.thread):
                data = _compact.input_bytes(self.rng, secret_key, integer.encode_bits_t32(bits), signed=signed)
            return CompactInteger(data, bits.shape, bool(signed))
        return integer.encrypt_integer(
            self.thread, self.rng, secret_key, values, bit_width, signed=signed)

    def decrypt_integer(
            self, secret_key: VeylSecretKey,
            ciphertext: BitArray | DecryptOnlyInteger) -> NDArray[numpy.integer[Any]] | Any:
        """
        Decrypts integers. The ciphertext records whether they are signed.

        The low-level analogue: :py:func:`~veyl_tfhe.integer.decrypt_integer`.

        :returns: a NumPy integer for a scalar input, or an array with the batch shape of ``ciphertext``,
            of the type ``numpy.int64`` for signed integers.
        """
        self._check_open()
        _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
        if isinstance(ciphertext, DecryptOnlyCiphertext):
            raise ValueError(
                f"Expected encrypted integers, got {ciphertext!r}; use decrypt for encrypted bits")
        if getattr(ciphertext, 'bit_width', None) is None:
            raise ValueError(
                f"Expected encrypted integers, got {ciphertext!r}; use decrypt for encrypted bits")
        return integer.decrypt_integer(self.thread, secret_key, ciphertext)

    def make_virtual_machine(self, cloud_key: VeylCloudKey) -> 'VirtualMachine':
        """
        Creates an FHE "virtual machine" which can execute logical gates using the given cloud key.
        Requires an NVIDIA GPU.

        :returns: a :py:class:`~veyl_tfhe.api_high_level.VirtualMachine` object.
        """
        self._check_evaluation()
        _require_key(cloud_key, 'bootstrap_key', 'VeylCloudKey')
        self._retain_nvidia_backend(cloud_key)
        vm = VirtualMachine(self.thread, cloud_key, memory_pool=self.memory_pool)
        vm._context = self
        return vm

    def make_integer_evaluator(
            self, cloud_key: VeylCloudKey, *, max_gain: int = 9,
            allow_unaudited_params: bool = False) -> SignedIntegerEvaluator:
        """
        Creates a signed-bit integer evaluator bound to this context and cloud key.
        Requires an NVIDIA GPU.
        The cloud key must use ``security_profile='integer-128'`` unless
        ``allow_unaudited_params`` is set.

        :param max_gain: Limit on noise growth before a bootstrap. Raising
            the default of 9 invalidates the documented error bounds.
        :returns: a :py:class:`~veyl_tfhe.integer.SignedIntegerEvaluator` object.
        """
        self._check_evaluation()
        _require_key(cloud_key, 'bootstrap_key', 'VeylCloudKey')
        evaluator = SignedIntegerEvaluator(
            self.thread, cloud_key, max_gain=max_gain, memory_pool=self.memory_pool,
            allow_unaudited_params=allow_unaudited_params)
        self._retain_nvidia_backend(cloud_key)
        evaluator._context = self
        return evaluator

    def _retain_nvidia_backend(self, cloud_key):
        if not getattr(self.thread, 'nvidia_backend', False):
            return
        from .tgsw import retain_nvidia_tgsw_backend
        token = self._cloud_key_token(cloud_key)
        if token is None:
            return
        (params, device_id), key_ptr = token
        with self._close_lock:
            self._check_open()
            if token not in self._nvidia_backend_tokens:
                self._nvidia_backend_tokens.add(retain_nvidia_tgsw_backend(
                    params, device_id, key_ptr))

    def load_ciphertext(
            self, file_or_bytestring: Source, *, max_bytes: int | None = None,
            expected_shape: Shape | None = None) -> LweSampleArray:
        """
        Load a ciphertext (a :py:class:`LweSampleArray` object) serialized with
        :py:meth:`LweSampleArray.dump` or :py:meth:`LweSampleArray.dumps`
        into the context memory space.

        The low-level analogues: :py:meth:`LweSampleArray.load` and :py:meth:`LweSampleArray.loads`.

        :param max_bytes: with a value, the limit for the bytes read from the file or the size of
            the given bytes. For a file made with ``compact=True`` it also limits the expanded
            arrays. By default compact files have a limit of 2 GiB, and full files have no limit.
        :param expected_shape: with a value, reject a ciphertext of another shape before its
            arrays are expanded or copied to the GPU.
        :returns: an :py:class:`LweSampleArray` object
        """
        self._check_open()
        with _thread_device(self.thread):
            return LweSampleArray.load(
                open_source(file_or_bytestring, max_bytes), self.thread, max_bytes=max_bytes,
                expected_shape=expected_shape)

    def load_integer(
            self, file_or_bytestring: Source, *, max_bytes: int | None = None,
            expected_batch_shape: Shape | None = None,
            expected_bit_width: int | None | EllipsisType = ...,
            expected_signed: bool | None = None) -> BitArray:
        """
        Load encrypted integers or bits (a :py:class:`~veyl_tfhe.integer.BitArray` object)
        serialized with :py:meth:`BitArray.dump <veyl_tfhe.integer.BitArray.dump>` or
        :py:meth:`BitArray.dumps <veyl_tfhe.integer.BitArray.dumps>`
        into the context memory space.

        :param max_bytes: with a value, the limit for the bytes read from the file or the size of
            the given bytes. For a file made with ``compact=True`` it also limits the expanded
            arrays. By default compact files have a limit of 2 GiB, and full files have no limit.
        :param expected_batch_shape: with a value, reject another shape of the integer array.
            The shape does not include the bit axis.
        :param expected_bit_width: with a value, reject another bit width. ``None`` accepts
            only comparison flags. The default ``...`` accepts every width.
        :param expected_signed: with a value, reject the other signedness. Flags are unsigned.
        :returns: a :py:class:`~veyl_tfhe.integer.BitArray` object
        """
        self._check_open()
        return BitArray.load(
            open_source(file_or_bytestring, max_bytes), self.thread, max_bytes=max_bytes,
            expected_batch_shape=expected_batch_shape, expected_bit_width=expected_bit_width,
            expected_signed=expected_signed)

    def load_decrypt_only_ciphertext(
            self, file_or_bytestring: Source, *, max_bytes: int = DEFAULT_MAX_BYTES,
            expected_shape: Shape | None = None) -> DecryptOnlyCiphertext:
        """Load a :py:class:`DecryptOnlyCiphertext` (works with ``api='CPU'`` without CuPy).

        Bytes-like inputs must hold one complete record; file objects read one record.

        :param max_bytes: limit for the data and for the memory that loading needs.
        :param expected_shape: with a value, reject a ciphertext of another shape.
        """
        self._check_open()
        expected_shape = expected_axes(expected_shape)
        result = DecryptOnlyCiphertext._from_source(file_or_bytestring, max_bytes)
        if expected_shape is not None:
            check_expected("shape", expected_shape, result.shape)
        return result

    def load_decrypt_only_integer(
            self, file_or_bytestring: Source, *, max_bytes: int = DEFAULT_MAX_BYTES,
            expected_batch_shape: Shape | None = None,
            expected_bit_width: int | None | EllipsisType = ...,
            expected_signed: bool | None = None) -> DecryptOnlyInteger:
        """Load a :py:class:`DecryptOnlyInteger` (works with ``api='CPU'`` without CuPy).

        Bytes-like inputs must hold one complete record; file objects read one record.

        :param max_bytes: limit for the data and for the memory that loading needs.
        :param expected_batch_shape: with a value, reject another shape of the integer array.
            The shape does not include the bit axis.
        :param expected_bit_width: with a value, reject another bit width. ``None`` accepts
            only comparison flags. The default ``...`` accepts every width.
        :param expected_signed: with a value, reject the other signedness. Flags are unsigned.
        """
        self._check_open()
        expected = _expected_integer(expected_batch_shape, expected_bit_width, expected_signed)
        result = DecryptOnlyInteger._from_source(file_or_bytestring, max_bytes)
        _check_expected_type(expected, result.bit_width, result.signed)
        if expected[0] is not None:
            check_expected("batch shape", expected[0], result.batch_shape)
        return result

    def load_secret_key(self, file_or_bytestring: Source, *, max_bytes: int | None = None) -> VeylSecretKey:
        """
        Load a secret key (a :py:class:`VeylSecretKey` object) serialized with
        :py:meth:`VeylSecretKey.dump` or :py:meth:`VeylSecretKey.dumps`
        into the context memory space.

        The low-level analogues: :py:meth:`VeylSecretKey.load` and :py:meth:`VeylSecretKey.loads`.

        :param max_bytes: with a value, the limit for the bytes read from the file or the size of
            the given bytes. By default there is no limit.
        :returns: a :py:class:`VeylSecretKey` object
        """
        self._check_open()
        with _thread_device(self.thread):
            return VeylSecretKey.load(
                open_source(file_or_bytestring, max_bytes), self.thread, max_bytes=max_bytes)

    def load_cloud_key(self, file_or_bytestring: Source, *, max_bytes: int | None = None) -> VeylCloudKey:
        """
        Load a cloud key (a :py:class:`VeylCloudKey` object) serialized with
        :py:meth:`VeylCloudKey.dump` or :py:meth:`VeylCloudKey.dumps`
        into the context memory space. A full cloud key created on a GPU cannot be loaded
        with ``api='CPU'``.

        The low-level analogues: :py:meth:`VeylCloudKey.load` and :py:meth:`VeylCloudKey.loads`.

        :param max_bytes: with a value, the limit for the bytes read from the file or the size of
            the given bytes. For a file made with ``compact=True`` it also limits the expanded
            arrays. For a full CPU key loaded on a GPU it also limits the device arrays.
            By default compact files have a limit of 2 GiB, and full files have no limit.
        :returns: a :py:class:`VeylCloudKey` object
        """
        self._check_open()
        with _thread_device(self.thread):
            cloud_key = VeylCloudKey.load(
                open_source(file_or_bytestring, max_bytes), self.thread, max_bytes=max_bytes)
        self._retain_nvidia_backend(cloud_key)
        return cloud_key

    def wait_current_stream(self) -> None:
        """
        Wait for the work submitted to the current CUDA stream, and let the host thread sleep.
        Other waits, such as the one in :py:meth:`decrypt`, keep a CPU core busy but return sooner.
        Call this method before them. Work on other streams can still run when it returns.
        """
        self._check_open()
        self.thread.wait_current_stream()

    def get_memory_pool_statistics(self) -> dict[str, Any] | None:
        """
        Return GPU memory pool statistics.

        :returns: Dictionary with memory pool performance statistics,
                 or None if memory pooling is disabled.
        """
        self._check_open()
        if self.memory_pool is not None:
            return self.memory_pool.get_statistics()
        return None

    def print_memory_pool_statistics(self) -> None:
        """
        Print GPU memory pool statistics to stdout, or report that pooling is disabled.
        """
        self._check_open()
        if self.memory_pool is not None:
            self.memory_pool.print_statistics()
        else:
            print("GPU memory pool is disabled.")

    def plan_cuda_fullstack(
            self,
            tlwe_polynomial_degree: int | None = None,
            *,
            batch_size: int = 1,
            memory_fraction: float = 0.8,
            reserved_memory_mb: int = 256,
            parameters: VeylParameters | None = None) -> CudaFullStackPlan:
        """
        Estimate whether a full CUDA key set and gate workspace for the given ring
        degree can fit on the current NVIDIA device, and recommend a safe batch size.
        Omitted parameters use :py:class:`VeylParameters` defaults. Supply an
        explicit ``parameters`` object for research/custom parameters.
        """
        self._check_open()
        if not getattr(self.thread, 'nvidia_backend', False):
            raise RuntimeError("plan_cuda_fullstack() requires the NVIDIA CUDA backend")

        from .nvidia import plan_cuda_fullstack

        return plan_cuda_fullstack(
            tlwe_polynomial_degree,
            batch_size=batch_size,
            device_id=self.thread.device_id,
            memory_fraction=memory_fraction,
            reserved_bytes=reserved_memory_mb * 1024 * 1024,
            parameters=parameters)

    def supported_cuda_fullstack_ring_degrees(
            self,
            *,
            candidate_degrees: Iterable[int] | None = None,
            memory_fraction: float = 0.8,
            reserved_memory_mb: int = 256) -> tuple[CudaFullStackPlan, ...]:
        """
        Estimate research parameter memory fit for candidate CUDA ring degrees.
        These plans do not describe the default security profile.
        """
        self._check_open()
        if not getattr(self.thread, 'nvidia_backend', False):
            raise RuntimeError(
                "supported_cuda_fullstack_ring_degrees() requires the NVIDIA CUDA backend")

        from .nvidia import supported_fullstack_ring_degrees

        return supported_fullstack_ring_degrees(
            device_id=self.thread.device_id,
            candidate_degrees=tuple(candidate_degrees) if candidate_degrees is not None else None,
            memory_fraction=memory_fraction,
            reserved_bytes=reserved_memory_mb * 1024 * 1024)


def _check_gate_inputs(args):
    for arg in args:
        if isinstance(arg, _Transport):
            raise _transport_error(arg)
        if (hasattr(arg, 'to_lwe') or isinstance(arg, numpy.ndarray)
                or not hasattr(arg, 'shape')):
            hint = "encrypt it first or use gate_constant for public values"
            if hasattr(arg, 'to_lwe'):
                hint = "use veyl_tfhe.integer.bitwise_gate for encrypted integers"
            raise TypeError(
                f"Gate inputs must be ciphertexts (LweSampleArray), got {type(arg).__name__}; {hint}")


class VirtualMachine:
    """
    A fully encrypted virtual machine capable of executing gates on ciphertexts
    (:py:class:`~veyl_tfhe.LweSampleArray` objects) using an encapsulated cloud key.

    The ``gate_*`` methods call the :ref:`logical-gates` elementwise and follow NumPy
    broadcasting rules. They return a new ciphertext, or write to ``dest`` and return it.
    """

    def __init__(
            self, thread: Thread, cloud_key: VeylCloudKey,
            memory_pool: GPUMemoryPool | None = None):
        "__init__()"

        _check_cloud_key_loaded(cloud_key)
        self.thread = thread
        self.params = cloud_key.params
        self.cloud_key = cloud_key
        self.memory_pool = memory_pool

    _context = None

    def _check_open(self):
        _check_context_open(self._context, self.thread)
        _check_cloud_key_loaded(self.cloud_key)

    def empty_ciphertext(self, shape: tuple[int, ...]) -> LweSampleArray:
        """
        Returns an uninitialized ciphertext (an :py:class:`~veyl_tfhe.LweSampleArray` object).

        The low-level analogue: :py:func:`empty_ciphertext`.
        """
        self._check_open()
        with _thread_device(self.thread):
            return empty_ciphertext(self.thread, self.params, shape, memory_pool=self.memory_pool)

    def load_ciphertext(
            self, file: Source, *, max_bytes: int | None = None,
            expected_shape: Shape | None = None) -> LweSampleArray:
        """
        Load a ciphertext (a :py:class:`~veyl_tfhe.LweSampleArray` object) serialized with
        :py:meth:`LweSampleArray.dump <veyl_tfhe.LweSampleArray.dump>` into the context memory space.
        ``file`` can also be the bytes from ``LweSampleArray.dumps``.

        The low-level analogue: :py:meth:`LweSampleArray.load <veyl_tfhe.LweSampleArray.load>`.

        :param max_bytes: with a value, the limit for the bytes read from the file or the size of
            the given bytes. For a file made with ``compact=True`` it also limits the expanded
            arrays. By default compact files have a limit of 2 GiB, and full files have no limit.
        :param expected_shape: with a value, reject a ciphertext of another shape before its
            arrays are expanded or copied to the GPU.
        :returns: an :py:class:`~veyl_tfhe.LweSampleArray` object
        """
        self._check_open()
        with _thread_device(self.thread):
            return LweSampleArray.load(
                open_source(file, max_bytes), self.thread, max_bytes=max_bytes,
                expected_shape=expected_shape)

    def _gate(self, name, *args, dest: LweSampleArray | None = None) -> LweSampleArray:
        self._check_open()
        if name != 'gate_constant':
            _check_gate_inputs(args)
        if dest is not None:
            _check_gate_inputs((dest,))
        with _thread_device(self.thread):
            if name == 'gate_constant':
                phases = gates._constant_phases(*args)
                args = (phases,)
            if dest is None:
                from .nvidia.profiling import stage as profile_stage
                with profile_stage('output_allocation'):
                    shape = result_shape(*(get_shape(arg) for arg in args))
                    dest = self.empty_ciphertext(shape)
            if name == 'gate_constant':
                gates._fill_constant(self.thread, self.cloud_key, dest, phases)
                return dest
            gate_func = getattr(gates, name)
            gate_func(self.thread, self.cloud_key, dest, *args, memory_pool=self.memory_pool)
            return dest

    def gate_and(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``a and b``."""
        return self._gate('gate_and', a, b, dest=dest)

    def gate_or(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``a or b``."""
        return self._gate('gate_or', a, b, dest=dest)

    def gate_xor(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``a xor b``."""
        return self._gate('gate_xor', a, b, dest=dest)

    def gate_nand(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``not (a and b)``."""
        return self._gate('gate_nand', a, b, dest=dest)

    def gate_nor(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``not (a or b)``."""
        return self._gate('gate_nor', a, b, dest=dest)

    def gate_xnor(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``not (a xor b)``."""
        return self._gate('gate_xnor', a, b, dest=dest)

    def gate_andny(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``(not a) and b``."""
        return self._gate('gate_andny', a, b, dest=dest)

    def gate_andyn(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``a and (not b)``."""
        return self._gate('gate_andyn', a, b, dest=dest)

    def gate_orny(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``(not a) or b``."""
        return self._gate('gate_orny', a, b, dest=dest)

    def gate_oryn(self, a: LweSampleArray, b: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``a or (not b)``."""
        return self._gate('gate_oryn', a, b, dest=dest)

    def gate_many(
            self, operations: Iterable[tuple[str, LweSampleArray, LweSampleArray]]
    ) -> list[LweSampleArray]:
        """
        Evaluate independent two-input gates and return new ciphertexts in the same order::

            total, carry = vm.gate_many([('xor', a, b), ('and', a, b)])

        The names are those of the two-input ``gate_*`` methods without the prefix. Gates with
        different broadcast shapes can share a bootstrap batch up to the device lane limit.
        All operations are checked before the first one runs.
        """
        self._check_open()
        checked = []
        for i, operation in enumerate(operations):
            if not isinstance(operation, (tuple, list)) or len(operation) != 3:
                raise TypeError(f"Operation {i} must be a (name, a, b) tuple")
            name, a, b = operation
            if not isinstance(name, str) or name not in gates._TWO_INPUT_GATES:
                raise ValueError(
                    f"Operation {i} has an unknown gate {name!r}; "
                    f"expected one of {', '.join(gates._TWO_INPUT_GATES)}")
            _check_gate_inputs((a, b))
            for operand in (a, b):
                if not isinstance(operand, LweSampleArray):
                    raise TypeError(f"Operation {i} requires LweSampleArray inputs")
                if getattr(self.thread, 'nvidia_backend', False):
                    for array in (operand.a, operand.b, operand.current_variances):
                        if isinstance(array, numpy.ndarray):
                            raise ValueError(f"Operation {i} has a CPU input. Use vm.load_ciphertext first")
                        if array.device.id != self.thread.device_id:
                            raise ValueError(f"Operation {i} has an input on a different GPU")
            lwe._check_lwe_params(self.params.in_out_params, a, b)
            checked.append(((name, a, b), result_shape(a.shape, b.shape)))
        with _thread_device(self.thread):
            return gates._gate_many(
                self.thread, self.cloud_key, checked, memory_pool=self.memory_pool)

    def gate_not(self, a: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``not a``. Needs no bootstrap."""
        return self._gate('gate_not', a, dest=dest)

    def gate_copy(self, a: LweSampleArray, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return a copy of ``a``. Needs no bootstrap."""
        return self._gate('gate_copy', a, dest=dest)

    def gate_constant(self, vals: Bits, *, dest: LweSampleArray | None = None) -> LweSampleArray:
        """Wrap public booleans as a ciphertext that anyone can read. Needs no bootstrap."""
        return self._gate('gate_constant', vals, dest=dest)

    def gate_mux(
            self, a: LweSampleArray, b: LweSampleArray, c: LweSampleArray, *,
            dest: LweSampleArray | None = None) -> LweSampleArray:
        """Return the encrypted result of ``b if a else c``."""
        return self._gate('gate_mux', a, b, c, dest=dest)
