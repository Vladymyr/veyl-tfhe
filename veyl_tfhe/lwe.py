"""
LWE (Learning With Errors) functions.
"""

import io
import logging
import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NoReturn, Sequence

import numpy

logger = logging.getLogger(__name__)

from ._keygen import (
    KEYSWITCH_CHUNK_BYTES, keygen_chunk_size, keygen_scratch, keyswitch_chunk_row_bytes,
    seeded_keyswitch_enabled,
)
from ._serialization import (
    DEFAULT_MAX_BYTES, HEADER_BYTES, Writer, check_expected, dump_object, expected_axes, limit_reads,
    load_array, load_object, open_bytes)
from .cuda_env import thread_device
from ._typing import ReadableFile, Shape, Source, Thread, WritableFile
from .lwe_cpu import _validate_keyswitch_decomp
from .memory_management import GPUMemoryPool, record_pooled_sample_use, track_pooled_use
from .utils import array_module, arrays_equal, check_same_memory, host_array, run_in_threads
from .numeric_functions import (
    Torus32,
    ErrorFloat,
    )
from .random_numbers import (
    SecureRNG,
    owned_sample,
    rand_uniform_bool,
    rand_uniform_torus32,
    rand_gaussian_torus32,
    )

try:
    import cupy
except Exception:  # pragma: no cover - optional dependency
    cupy = None


def _wrap_torus32(values):
    xp = array_module(values)
    wrapped = xp.asarray(values, dtype=xp.int64).astype(xp.uint32, copy=False)
    return wrapped.view(xp.int32)


def _root_base(array):
    base = array
    while True:
        parent = getattr(base, 'base', None)
        if parent is None:
            return base
        base = parent


def _shares_root_base(view, source) -> bool:
    return _root_base(view) is _root_base(source)


_PLANNER = None


def _planner():
    global _PLANNER
    if _PLANNER is None:
        from .nvidia import planner
        _PLANNER = planner
    return _PLANNER


def _array_data_ptr(array) -> int:
    data = getattr(array, 'data', None)
    if data is not None and hasattr(data, 'ptr'):
        return int(data.ptr)
    return int(array.__array_interface__['data'][0])


def _same_element_layout(dst, src) -> bool:
    return (
        dst.shape == src.shape
        and dst.strides == src.strides
        and all(stride != 0 for stride in dst.strides)
        and _array_data_ptr(dst) == _array_data_ptr(src))


def _needs_snapshot(result, src, allow_inplace):
    xp = numpy if isinstance(result.b, numpy.ndarray) else cupy
    outputs = (result.a, result.b, result.current_variances)
    fields = (src.a, src.b, src.current_variances)
    for i, dst in enumerate(outputs):
        for j, field in enumerate(fields):
            if xp.may_share_memory(dst, field):
                if allow_inplace and i == j and _same_element_layout(dst, field):
                    continue
                return True
    return False


def _contiguous_lanes(sample):
    return (sample.a.flags.c_contiguous and sample.b.flags.c_contiguous
            and sample.current_variances.flags.c_contiguous)


def _flat_lanes(sample):
    """View contiguous batch axes in lane order and retain the pooled owner."""
    lanes = sample.b.size
    view = LweSampleArray(sample.params, sample.a.reshape(lanes, sample.params.size),
                          sample.b.reshape(lanes), sample.current_variances.reshape(lanes))
    view._owner = sample
    return view


def _batch_views(batch, shapes):
    """View disjoint contiguous lanes of a new batch with their original shapes."""
    start = 0
    for shape in shapes:
        stop = start + math.prod(shape)
        view = LweSampleArray(
            batch.params, batch.a[start:stop].reshape(shape + (batch.params.size,)),
            batch.b[start:stop].reshape(shape), batch.current_variances[start:stop].reshape(shape))
        view._owner = batch
        yield view
        start = stop


def _lwe_batch_chunks(result, sources, limit, *, allow_inplace: bool = True, preserve_shape=False):
    """Slice batch axes only. Keep broadcast operands small and destinations writable."""
    sources = tuple(src.copy() if _needs_snapshot(result, src, allow_inplace) else src
                    for src in sources)
    # Cross row boundaries without gathering inputs or scattering outputs.
    # Callers that slice other arrays with the yielded index need the original axes.
    if (not preserve_shape and len(result.shape) > 1 and result.b.size > limit
            and _contiguous_lanes(result)
            and all((src.shape == result.shape or (src.b.size == 1 and len(src.shape) <= len(result.shape)))
                    and _contiguous_lanes(src)
                    for src in sources)):
        result = _flat_lanes(result)
        sources = tuple(_flat_lanes(src) for src in sources)
    for index in _planner().batch_slices(result.shape, limit):
        inputs = []
        for src in sources:
            aligned = index[len(index) - len(src.shape):]
            source_index = tuple(slice(None) if n == 1 else part
                                 for n, part in zip(src.shape, aligned))
            inputs.append(src[source_index] if source_index else src)
        yield index, (result[index] if index else result), inputs


def _lwe_linear_pair(result, left, right, phase, coefficients):
    """Initialize a fresh device result with two terms of weight +/-1 or +/-2."""
    from .nvidia.primitives import pack_linear_gate
    with track_pooled_use(result, left, right):
        pack_linear_gate(result, left, right, phase, coefficients)


def _lwe_linear_direct(thr, result: 'LweSampleArray', source: 'LweSampleArray', p: int, add_result: bool):
    # In-place int32 arithmetic wraps modulo 2**32.
    device_id = getattr(thr, 'device_id', None)
    if device_id is None:
        device_id = getattr(getattr(result.b, 'device', None), 'id', None)
    limit = _planner().linear_lane_limit(result.a.shape[-1], device_id)
    if result.b.size > limit:
        for _, dest, (src,) in _lwe_batch_chunks(result, (source,), limit):
            _lwe_linear_direct(thr, dest, src, p, add_result)
        return
    p32 = numpy.int32(p)
    with track_pooled_use(result, source):
        if add_result:
            if p == 1:
                result.a += source.a
                result.b += source.b
            elif p == -1:
                result.a -= source.a
                result.b -= source.b
            else:
                result.a += source.a * p32
                result.b += source.b * p32
            if p == 1 or p == -1:
                # p**2 == 1: skip the scaling kernel and its temporary.
                result.current_variances += source.current_variances
            else:
                result.current_variances += source.current_variances * float(p)**2
        else:
            cupy.multiply(source.a, p32, out=result.a)
            cupy.multiply(source.b, p32, out=result.b)
            cupy.multiply(source.current_variances, float(p)**2, out=result.current_variances)


class LweParams:

    def __init__(self, size: int, min_noise: float, max_noise: float):
        self.size = size
        self.min_noise = min_noise # the smallest noise that makes it secure
        self.max_noise = max_noise # the biggest noise that allows decryption

    def __eq__(self, other: 'LweParams'):
        return (
            self.__class__ == other.__class__
            and self.size == other.size
            and self.min_noise == other.min_noise
            and self.max_noise == other.max_noise)

    def __hash__(self):
        return hash((self.__class__, self.size, self.min_noise, self.max_noise))


def _check_loaded_params(params, owner):
    if not isinstance(params, LweParams):
        hint = ""
        if isinstance(params, tuple) and params[:1] == ('veyl-tfhe-bit-array',):
            hint = "; the file contains encrypted integers, use Context.load_integer"
        elif isinstance(params, tuple) and params[:1] == ('veyl-tfhe-decrypt-only-lwe',):
            hint = "; the file contains a decrypt-only ciphertext, use Context.load_decrypt_only_ciphertext"
        elif isinstance(params, tuple) and params[:1] == ('veyl-tfhe-decrypt-only-integer',):
            hint = "; the file contains decrypt-only integers, use Context.load_decrypt_only_integer"
        elif type(params).__name__ == 'VeylParameters':
            hint = "; the file contains a key, use Context.load_secret_key or load_cloud_key"
        raise ValueError(f"Expected LweParams for {owner}, got {type(params).__name__}{hint}")
    size, *noises = (getattr(params, name, None) for name in ('size', 'min_noise', 'max_noise'))
    if type(size) is not int or size < 1 or not all(
            isinstance(noise, (float, numpy.floating)) for noise in noises):
        raise ValueError(f"Invalid LweParams for {owner}")
    return params


class LweKey:

    def __init__(self, params: LweParams, key):
        self.params = params
        self.key = key

    @classmethod
    def from_rng(cls, thr, params: LweParams, rng):
        return cls(params, rand_uniform_bool(thr, rng, (params.size,)))

    # extractions ring Lwe * Lwe
    @classmethod
    def from_tlwe_key(cls, params: LweParams, tlwe_key: 'TLweKey'):
        poly_degree = tlwe_key.params.polynomial_degree
        mask_size = tlwe_key.params.mask_size
        assert params.size == poly_degree * mask_size

        key = tlwe_key.key.coeffs.ravel()

        return cls(params, key)

    def dump(self, file_obj):
        dump_object(self.params, file_obj)
        dump_object(host_array(self.key), file_obj)

    @classmethod
    def load(cls, file_obj, thr):
        params = _check_loaded_params(load_object(file_obj), "an LWE key")
        key = load_array(file_obj, numpy.int32)
        if key.shape != (params.size,):
            raise ValueError(f"Invalid LWE key array: expected {params.size} values, got shape {key.shape}")
        if numpy.any((key != 0) & (key != 1)):
            raise ValueError("Invalid LWE key array: expected binary values")
        return cls(params, thr.to_device(key))

    def __eq__(self, other: 'LweKey'):
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and arrays_equal(self.key, other.key))


@dataclass(frozen=True)
class _ArrayMetadata:
    dtype: numpy.dtype
    shape: tuple
    strides: tuple
    offset: int
    nbytes: int

    @classmethod
    def from_array(cls, array):
        return cls(
            numpy.dtype(array.dtype), tuple(array.shape), tuple(array.strides),
            getattr(array, 'offset', 0), array.nbytes)


class LweSampleArrayShapeInfo:

    def __init__(self, a, b, current_variances):

        if (not (len(a.shape) - 1 == len(b.shape) == len(current_variances.shape))
                or not (a.shape[:-1] == b.shape == current_variances.shape)):

            raise ValueError("Inconsistent shapes: {a}, {b}, {cv}".format(
                a=a.shape, b=b.shape, cv=current_variances.shape))

        self.a = _ArrayMetadata.from_array(a)
        self.b = _ArrayMetadata.from_array(b)
        self.current_variances = _ArrayMetadata.from_array(current_variances)
        self.shape = b.shape

    def __eq__(self, other: 'LweSampleArrayShapeInfo'):
        return (
            self.__class__ == other.__class__
            and self.a == other.a
            and self.b == other.b
            and self.current_variances == other.current_variances)

    def __hash__(self):
        return hash((self.__class__, self.a, self.b, self.current_variances))


def _check_lwe_params(params, *samples):
    for sample in samples:
        if isinstance(sample, _Transport):
            raise _transport_error(sample)
        found = getattr(sample, 'params', None)
        if found is None:
            raise TypeError(f"Expected a ciphertext (LweSampleArray), got {type(sample).__name__}")
        if found is not params and found != params:
            raise ValueError(
                "Mismatched LWE parameters: the keys and ciphertexts use different profiles")


def _array_index(index):
    # Without an ellipsis, NumPy returns a scalar copy when no axes remain.
    axes = index if isinstance(index, tuple) else (index,)
    return axes if any(part is Ellipsis for part in axes) else axes + (Ellipsis,)


def _mask_index(index):
    axes = index if isinstance(index, tuple) else (index,)
    return axes + (slice(None),)


def _noise_count(*samples):
    """Return the highest count that the multibit evaluator attached to samples or their owners.

    Samples without a count have 1, as in the evaluator. Return ``None`` if no sample has one.
    """
    counts = []
    for sample in samples:
        attached = []
        while sample is not None:
            attached.append(getattr(sample, '_multibit_l1', None))
            sample = getattr(sample, '_owner', None)
        counts.append(max((count for count in attached if count is not None), default=None))
    if all(count is None for count in counts):
        return None
    return max(1 if count is None else count for count in counts)


def _keep_noise_count(result, *sources):
    """Give a new ``result`` the count of its ``sources``."""
    count = _noise_count(*sources)
    if count is not None:
        result._multibit_l1 = count
    return result


def _raise_noise_count(dest, *sources):
    """Update the count of ``dest`` and its owners after a write that can be partial."""
    count = _noise_count(dest, *sources)
    while count is not None and dest is not None:
        dest._multibit_l1 = max(count, getattr(dest, '_multibit_l1', 0))
        dest = getattr(dest, '_owner', None)


class _Ciphertext:
    """Prevent implicit truth tests and NumPy's fallback to an object scalar."""

    __slots__ = ()

    def __bool__(self) -> NoReturn:
        raise TypeError(
            "Encrypted data has no truth value. Use integer.select or an encrypted gate. "
            "For a None check, use 'is not None'.")

    def __array__(self, dtype=None, copy=None):
        if dtype != numpy.dtype(object) or copy is False:
            raise TypeError("Cannot convert encrypted data to an array. Decrypt it first.")
        boxed = numpy.empty((), dtype=object)
        boxed[()] = self
        return boxed

    def __array_ufunc__(self, ufunc, method, *args, **kwargs):
        if method == '__call__' and ufunc in (numpy.equal, numpy.not_equal) and not kwargs:
            if all(isinstance(x, _Ciphertext) or numpy.isscalar(x) or x is None
                   or (isinstance(x, numpy.ndarray) and x.ndim == 0 and x.dtype.kind != 'O')
                   for x in args):
                left, right = args
                same = type(left) is type(right) and left == right
                return numpy.bool_(same if ufunc is numpy.equal else not same)
        raise TypeError("Use encrypted operations or == for structural equality.")

    def __array_function__(self, func, types, args, kwargs):
        if func is numpy.shape:
            return self.shape
        if func is numpy.array_equal:
            return self._array_equal(*args, **kwargs)
        raise TypeError("Use encrypted operations or decrypt the data before calling NumPy.")

    @staticmethod
    def _array_equal(a1, a2, equal_nan=False):
        if type(a1) is type(a2) and equal_nan is False:
            return a1 == a2
        raise TypeError("Use == for structural equality of encrypted data.")


def _transport_error(value: object) -> TypeError:
    if isinstance(value, _DecryptOnly):
        return TypeError(
            f"{type(value).__name__} is decrypt-only; "
            "it can only be saved or decrypted, never used in gates or integer operations")
    return TypeError(f"{type(value).__name__} is only for transport, call expand(context) first")


def _check_transport(value: object) -> None:
    def check(item: object) -> None:
        if isinstance(item, _Transport):
            raise _transport_error(item)
        if isinstance(item, numpy.ndarray) and item.dtype.kind == 'O':
            for entry in item.flat:
                check(entry)
        elif isinstance(item, (tuple, list)):
            for entry in item:
                check(entry)

    check(value)


@dataclass(frozen=True, slots=True)
class _Transport:
    _data: bytes = field(repr=False)

    def dump(self, file_obj: WritableFile) -> None:
        """Write the complete snapshot to a binary stream."""
        Writer(file_obj).write(self._data)

    def dumps(self) -> bytes:
        """Return the original immutable bytes."""
        return self._data

    if not TYPE_CHECKING:  # Type checkers accept every name of a class that has __getattr__.
        def __getattr__(self, name):
            if name.startswith('_'):  # optional protocols of Python and its tools
                raise AttributeError(name)
            raise _transport_error(self)


@dataclass(frozen=True, slots=True)
class _DecryptOnly(_Transport, _Ciphertext):
    _params: LweParams = field(repr=False)
    _payload_offset: int = field(repr=False)


@dataclass(frozen=True, slots=True)
class DecryptOnlyCiphertext(_DecryptOnly):
    """Finished encrypted bits rounded for smaller downloads; decrypt with :py:meth:`Context.decrypt`.

    As on :py:class:`CompactCiphertext`, ``==``, ``copy`` and ``pickle`` compare or copy
    the stored snapshot structurally.

    .. py:attribute:: shape

        Shape of the encrypted bit array.
    """

    shape: Shape

    @classmethod
    def _from_source(cls, source: Source, max_bytes: int) -> 'DecryptOnlyCiphertext':
        from ._compact import load_decrypt_only_source
        data, offset, params, shape, _, _ = load_decrypt_only_source(
            source, max_bytes, expect_integer=False)
        return cls(data, params, offset, shape)

    @classmethod
    def load(cls, file_obj: ReadableFile, *, max_bytes: int = DEFAULT_MAX_BYTES) -> 'DecryptOnlyCiphertext':
        """Read one decrypt-only ciphertext record from a binary file object."""
        return cls._from_source(file_obj, max_bytes)

    @classmethod
    def loads(cls, data: bytes | bytearray | memoryview, *, max_bytes: int = DEFAULT_MAX_BYTES) -> 'DecryptOnlyCiphertext':
        """Deserialize one decrypt-only ciphertext from bytes. Rejects trailing bytes."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like data, got {type(data).__name__}")
        return cls._from_source(data, max_bytes)


@dataclass(frozen=True, slots=True)
class DecryptOnlyInteger(_DecryptOnly):
    """Finished encrypted integers or comparison bits rounded for smaller downloads.

    Decrypt with :py:meth:`Context.decrypt_integer` (or :py:meth:`Context.decrypt` when
    ``bit_width is None``). As on :py:class:`CompactInteger`, ``==``, ``copy`` and
    ``pickle`` compare or copy the stored snapshot structurally.

    .. py:attribute:: shape

        Full array shape; the final axis holds the bits when ``bit_width`` is set.

    .. py:attribute:: bit_width

        Integer bit width in ``1..64``, or ``None`` for comparison bits.

    .. py:attribute:: signed

        ``True`` for two's-complement signed integers.
    """

    shape: Shape
    bit_width: int | None
    signed: bool

    @property
    def batch_shape(self) -> Shape:
        """Shape of the integer array without the trailing bit axis."""
        return self.shape[:-1] if self.bit_width is not None else self.shape

    @classmethod
    def _from_source(cls, source: Source, max_bytes: int) -> 'DecryptOnlyInteger':
        from ._compact import load_decrypt_only_source
        data, offset, params, shape, bit_width, signed = load_decrypt_only_source(
            source, max_bytes, expect_integer=True)
        return cls(data, params, offset, shape, bit_width, signed)

    @classmethod
    def load(cls, file_obj: ReadableFile, *, max_bytes: int = DEFAULT_MAX_BYTES) -> 'DecryptOnlyInteger':
        """Read one decrypt-only integer record from a binary file object."""
        return cls._from_source(file_obj, max_bytes)

    @classmethod
    def loads(cls, data: bytes | bytearray | memoryview, *, max_bytes: int = DEFAULT_MAX_BYTES) -> 'DecryptOnlyInteger':
        """Deserialize one decrypt-only integer record from bytes. Rejects trailing bytes."""
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(f"Expected bytes-like data, got {type(data).__name__}")
        return cls._from_source(data, max_bytes)


class LweSampleArray(_Ciphertext):
    """
    A ciphertext object.

    .. py:attribute:: shape

        The shape of the encrypted plaintext message.
    """

    def __init__(self, params: LweParams, a: Any, b: Any, current_variances: Any):
        """__init__()""" # hide the signature from Sphinx
        self.params = params
        self.a = a
        self.b = b
        self.current_variances = current_variances
        if not a.shape or a.shape[-1] != params.size:
            raise ValueError("Invalid LWE mask size")
        self.shape_info = LweSampleArrayShapeInfo(a, b, current_variances)

        # Track memory pool usage for cleanup
        self._memory_pool = None
        self._pooled_buffers = None

    def __del__(self):
        """Return buffers to memory pool when object is garbage collected."""
        if hasattr(self, '_memory_pool') and self._memory_pool is not None and \
           hasattr(self, '_pooled_buffers') and self._pooled_buffers is not None:
            try:
                self._memory_pool.finalize_buffers(self._pooled_buffers)
            except Exception:
                # Ignore errors during cleanup to avoid issues during shutdown
                pass

    def __repr__(self):
        device = 'CPU' if isinstance(self.a, numpy.ndarray) else f'GPU {self.a.device.id}'
        return f"LweSampleArray(shape={self.shape}, lwe_dimension={self.params.size}, device={device!r})"

    @classmethod
    def empty(
            cls, thr: Thread, params: LweParams, shape: tuple[int, ...],
            memory_pool: GPUMemoryPool | None = None) -> 'LweSampleArray':
        if memory_pool is not None:
            batch_len = int(numpy.prod(shape, dtype=numpy.int64))
            acquired = []
            try:
                # Array 'a' - shape + (params.size,)
                a_size_bytes = batch_len * params.size * numpy.dtype(Torus32).itemsize
                a_buf = memory_pool.get_buffer(a_size_bytes, dtype=Torus32)
                acquired.append(a_buf)
                a = a_buf.reshape(shape + (params.size,))

                # Array 'b' - shape
                b_size_bytes = batch_len * numpy.dtype(Torus32).itemsize
                b_buf = memory_pool.get_buffer(b_size_bytes, dtype=Torus32)
                acquired.append(b_buf)
                b = b_buf.reshape(shape)

                # Array 'current_variances' - shape
                cv_size_bytes = batch_len * numpy.dtype(ErrorFloat).itemsize
                cv_buf = memory_pool.get_buffer(cv_size_bytes, dtype=ErrorFloat)
                acquired.append(cv_buf)
                current_variances = cv_buf.reshape(shape)

                # Create instance and transfer pool ownership only once complete.
                instance = cls(params, a, b, current_variances)
                instance._memory_pool = memory_pool
                instance._pooled_buffers = acquired
                return instance
            except BaseException:
                if acquired:
                    memory_pool.return_buffers(acquired)
                raise
        else:
            a = thr.array(shape + (params.size,), Torus32)
            b = thr.array(shape, Torus32)
            current_variances = thr.array(shape, ErrorFloat)
            return cls(params, a, b, current_variances)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.shape_info.shape

    def __getitem__(self, index: Any) -> 'LweSampleArray':
        """
        Returns a view over the ciphertext (still a :py:class:`LweSampleArray` object).
        The indexing works in the same way as if it was a regular ``numpy`` array
        with the shape ``shape``.
        """
        needs_record = True
        failed = False
        try:
            a_view = self.a[_mask_index(index)]
            if isinstance(self.b, numpy.ndarray):
                index = _array_index(index)
            b_view = self.b[index]
            cv_view = self.current_variances[index]
            a_shared = _shares_root_base(a_view, self.a)
            b_shared = _shares_root_base(b_view, self.b)
            cv_shared = _shares_root_base(cv_view, self.current_variances)
            needs_record = not (a_shared and b_shared and cv_shared)
            view = LweSampleArray(self.params, a_view, b_view, cv_view)
            if a_shared or b_shared or cv_shared:
                # A pooled owner returns its buffers on deletion; keep it alive while views exist.
                view._owner = self
            else:
                _keep_noise_count(view, self)
            return view
        except BaseException:
            failed = True
            raise
        finally:
            if needs_record:
                if failed:
                    try:
                        record_pooled_sample_use(self)
                    except Exception:
                        logger.warning(
                            "Failed to record pooled buffer use after indexing error; "
                            "affected buffers quarantined",
                            exc_info=True)
                else:
                    record_pooled_sample_use(self)

    def __setitem__(self, index: Any, value: 'LweSampleArray') -> None:
        if not isinstance(value, LweSampleArray):
            raise ValueError("Only assignment of ciphertexts is supported")
        _check_lwe_params(self.params, value)
        if _needs_snapshot(self, value, allow_inplace=False):
            value = value.copy()
        with track_pooled_use(self, value):
            self.a[_mask_index(index)] = value.a
            self.b[index] = value.b
            self.current_variances[index] = value.current_variances
        _raise_noise_count(self, value)

    def copy(self) -> 'LweSampleArray':
        """
        Returns a copy of the ciphertext.
        """
        with track_pooled_use(self):
            return _keep_noise_count(LweSampleArray(
                self.params, self.a.copy(), self.b.copy(), self.current_variances.copy()), self)

    def roll(self, shift: int, axis: int = -1) -> None:
        """
        Cyclically shifts encrypted bits of the ciphertext **inplace**
        by ``shift`` positions to the right along ``axis``.
        ``shift`` can be negative (in which case the elements are shifted to the left).
        Elements that are shifted beyond the last position are re-introduced at the first
        (and vice versa).

        Works equivalently to ``numpy.roll`` (except ``axis=None`` is not supported).
        """
        if axis is None or not -len(self.shape) <= axis < len(self.shape):
            raise ValueError(f"Invalid roll axis {axis} for shape {self.shape}")
        if shift == 0:
            return

        axis = axis % len(self.shape)

        with track_pooled_use(self):
            for array in (self.a, self.b, self.current_variances):
                array[...] = array_module(array).roll(array, shift, axis=axis)

    def dump(self, file_obj: WritableFile) -> None:
        """
        Serialize into the given ``file_obj``, a writeable file-like object.
        """
        dump_object(self.params, file_obj)
        for array in (self.a, self.b, self.current_variances):
            dump_object(host_array(array), file_obj)

    def dumps(self) -> bytes:
        """
        Serialize into a bytestring.
        """
        file_obj = io.BytesIO()
        self.dump(file_obj)
        return file_obj.getvalue()

    def to_decrypt_only(self) -> DecryptOnlyCiphertext:
        """
        Round and pack this finished ciphertext into a smaller decrypt-only snapshot.

        Masks are rounded to 13 bits (round-half-to-even) with mean compensation on the
        body. GPU arrays are rounded on the GPU. The returned object can only be saved
        or decrypted; it cannot be used in gates or integer operations.

        The documented 13-bit failure bounds cover fresh bits, standard Boolean gate
        outputs (including ``gate_mux``), and copies or negations of them on the named
        profiles. Unrefreshed linear combinations or custom parameters have no general
        bound; refresh to the target encoding first if the output margin is uncertain.
        """
        from ._compact import decrypt_only_bytes

        data, offset = decrypt_only_bytes(self)
        return DecryptOnlyCiphertext(data, self.params, offset, self.shape)

    @classmethod
    def load(
            cls, file_obj: ReadableFile, thr: Thread, *, max_bytes: int | None = None,
            expected_shape: Shape | None = None) -> 'LweSampleArray':
        """
        Deserialize from the given ``file_obj``, a readable file-like object,
        using the thread ``thr`` to store arrays.

        :param max_bytes: with a value, the limit for the bytes read from the file, and for a
            compact file also for the expanded arrays. By default compact files have a limit
            of 2 GiB, and full files have no limit.
        :param expected_shape: with a value, reject a ciphertext of another shape before
            its arrays are expanded or copied to the GPU.
        """
        expected_shape = expected_axes(expected_shape)
        reader = limit_reads(file_obj, max_bytes)
        header = load_object(reader, limit=HEADER_BYTES)
        if type(header) is tuple and header and type(header[0]) is str:
            from ._compact import _BITS, load_input
            if header[0] == _BITS:
                with thread_device(thr):
                    return load_input(
                        header, file_obj, thr, DEFAULT_MAX_BYTES if max_bytes is None else max_bytes,
                        expected_shape=expected_shape)
        return cls._load_arrays(reader, thr, header, expected_shape)

    @classmethod
    def _load_arrays(cls, file_obj, thr, params, expected_shape=None):
        _check_loaded_params(params, "a ciphertext")
        masks = load_array(file_obj, Torus32)
        if expected_shape is not None:
            check_expected("shape", expected_shape, masks.shape[:-1])
        arrays = [masks, load_array(file_obj, Torus32), load_array(file_obj, ErrorFloat)]
        return cls(params, *map(thr.to_device, arrays))

    @classmethod
    def loads(
            cls, s: bytes, thr: Thread, *, max_bytes: int | None = None,
            expected_shape: Shape | None = None) -> 'LweSampleArray':
        """
        Deserialize from the given bytestring
        using the thread ``thr`` to store arrays. The other arguments have the same
        meaning as in :py:meth:`load`. ``max_bytes`` also limits the size of ``s``.
        """
        return cls.load(
            open_bytes(s, max_bytes), thr, max_bytes=max_bytes, expected_shape=expected_shape)

    def __reduce__(self):
        if isinstance(self.a, numpy.ndarray):
            return type(self), (self.params, self.a, self.b, self.current_variances)
        return _restore_ciphertext, (
            self.params, self.a.get(), self.b.get(), self.current_variances.get())

    def __eq__(self, other: object) -> bool:
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and arrays_equal(self.a, other.a)
            and arrays_equal(self.b, other.b)
            and arrays_equal(self.current_variances, other.current_variances))


def _restore_ciphertext(params, a, b, variances):
    return LweSampleArray(params, cupy.asarray(a), cupy.asarray(b), cupy.asarray(variances))


class LweKeyswitchKey:

    def __init__(self, lwe: LweSampleArray):
        if len(lwe.shape) != 2:
            raise ValueError(
                f"Keyswitch key requires 2D shape (input_size, decomp_length), got {lwe.shape}")
        input_size, decomp_length = lwe.shape
        decomp_length = _validate_keyswitch_decomp(decomp_length)

        self.lwe = lwe
        self.params = lwe.params
        self.input_size = input_size # length of the input key: s'
        self.output_size = lwe.params.size # params of the output key s
        self.decomp_length = decomp_length # decomposition length

    @classmethod
    def from_tgsw_key(
            cls, thr, rng, ks_decomp_length: int,
            lwe_key: LweKey, tgsw_key: 'TGswKey', *, seeded=None):
        ks_decomp_length = _validate_keyswitch_decomp(ks_decomp_length)

        bk_params = tgsw_key.params
        accum_params = bk_params.tlwe_params
        extract_params = accum_params.extracted_lweparams
        extracted_key = LweKey.from_tlwe_key(extract_params, tgsw_key.tlwe_key)

        in_key = extracted_key
        out_key = lwe_key

        input_size = in_key.params.size
        output_size = out_key.params.size
        noise = out_key.params.min_noise

        if seeded is None:
            seeded = seeded_keyswitch_enabled()
        xp = array_module(in_key.key)
        if seeded:
            if xp is numpy:
                raise ValueError("Seeded key-switch keys can only be generated on an NVIDIA GPU")
            from .nvidia.seeded_keyswitch import build_bodies
            # The public mask seed is independent of the private noise draw.
            seed = thr.to_device(rng.uniform_torus32((8,)).view(numpy.uint32))
            bodies = rand_gaussian_torus32(thr, rng, 0, noise, (input_size, ks_decomp_length))
            build_bodies(bodies, seed, out_key.key, in_key.key)
            return SeededLweKeyswitchKey(out_key.params, seed, bodies)

        if xp is numpy:
            b = rand_gaussian_torus32(thr, rng, 0, noise, (input_size, ks_decomp_length))
            # The random words become the mask. A second array would double the memory.
            a = numpy.require(
                owned_sample(rng, rng.uniform_torus32((input_size, ks_decomp_length, output_size))),
                Torus32, ['C', 'W'])
            b += _mask_key_product(a, out_key)
            b += _wrap_torus32(
                in_key.key[:, None] * 2**(31 - numpy.arange(ks_decomp_length, dtype=numpy.int64)))
            return cls(LweSampleArray(out_key.params, a, b, numpy.full(b.shape, noise**2, ErrorFloat)))

        lwe = LweSampleArray.empty(thr, out_key.params, (input_size, ks_decomp_length))

        with keygen_scratch(xp):
            noises_b = rand_gaussian_torus32(
                thr, rng, 0, noise, (input_size, ks_decomp_length))
            # Keep the full RNG draw on the host so its shape and order stay the same.
            noises_a = rng.uniform_torus32((input_size, ks_decomp_length, output_size))

            js = xp.arange(ks_decomp_length, dtype=xp.int64)
            messages = (
                xp.asarray(in_key.key, dtype=xp.int64)[:, None]
                * (2**(31 - js[None, :])))

            out_key64 = xp.asarray(out_key.key, dtype=xp.int64)
            chunk_size = keygen_chunk_size(
                input_size, keyswitch_chunk_row_bytes(ks_decomp_length, output_size),
                KEYSWITCH_CHUNK_BYTES)
            for start in range(0, input_size, chunk_size):
                rows = slice(start, start + chunk_size)
                mask = thr.to_device(noises_a[rows])
                lwe.a[rows] = mask
                product = mask.astype(xp.int64)
                del mask
                product *= out_key64
                dot = product.sum(axis=-1, dtype=xp.int64)
                del product
                dot += noises_b[rows]
                dot += messages[rows]
                lwe.b[rows] = _wrap_torus32(dot)
                del dot
        lwe.current_variances[...] = noise**2
        return cls(lwe)

    def dump(self, file_obj):
        self.lwe.dump(file_obj)

    @classmethod
    def load(cls, file_obj, thr):
        header = load_object(file_obj)
        if isinstance(header, tuple):
            if header != SeededLweKeyswitchKey.format:
                raise ValueError(f"Unknown seeded keyswitch key format {header!r}")
            params = _check_loaded_params(load_object(file_obj), "a key-switch key")
            seed = thr.to_device(load_array(file_obj, numpy.uint32))
            bodies = thr.to_device(load_array(file_obj, Torus32))
            return SeededLweKeyswitchKey(params, seed, bodies)
        return cls(LweSampleArray._load_arrays(file_obj, thr, header))

    def __eq__(self, other):
        return (
            self.__class__ == other.__class__
            and self.lwe == other.lwe)


class SeededLweKeyswitchKey:
    format = ('veyl-tfhe-seeded-ksk-chacha20', 1)

    def __init__(self, params, seed, bodies):
        if seed.shape != (8,) or seed.dtype != numpy.uint32:
            raise ValueError(
                f"Expected a 256-bit ChaCha20 seed (shape (8,), dtype uint32), "
                f"got shape {seed.shape} and dtype {seed.dtype}")
        if (bodies.ndim != 2 or bodies.dtype != numpy.int32 or params.size <= 0
                or not seed.flags.c_contiguous or not bodies.flags.c_contiguous):
            raise ValueError(
                f"Invalid seeded keyswitch key dimensions or dtype: "
                f"bodies shape {bodies.shape}, dtype {bodies.dtype}, output_size {params.size}")
        self.params = params
        self.input_size, self.decomp_length = bodies.shape
        _validate_keyswitch_decomp(self.decomp_length)
        self.output_size = params.size
        self.seed = seed
        self.bodies = bodies

    def dump(self, file_obj):
        for value in (self.format, self.params, host_array(self.seed), host_array(self.bodies)):
            dump_object(value, file_obj)

    def __eq__(self, other):
        return (isinstance(other, SeededLweKeyswitchKey) and self.params == other.params
                and arrays_equal(self.seed, other.seed) and arrays_equal(self.bodies, other.bodies))


_LWE_KEYSWITCH_CUDA = None
_COMBINE_MUX_LWE_CUDA = None


class _ExtractedLweView:
    """Lightweight view over workspace-owned extracted LWE buffers for key switching."""

    __slots__ = ('a', 'b', '_memory_pool')

    def __init__(self, a, b):
        self.a = a
        self.b = b
        self._memory_pool = None


def _lwe_keyswitch_mux(thr, result: LweSampleArray, ks, ext_a, ext_b, mux_const: int):
    """Combine workspace-extracted (2*B) MUX branches with mux_const and key-switch into result."""
    batch_len = result.b.size
    if ext_b.size != 2 * batch_len:
        raise ValueError("MUX key-switch expects twice as many extracted lanes as result lanes")
    if batch_len == 0:
        return
    device_id = getattr(thr, 'device_id', None)
    with track_pooled_use(result, getattr(ks, 'lwe', None)):
        if isinstance(ks, SeededLweKeyswitchKey):
            global _COMBINE_MUX_LWE_CUDA
            if _COMBINE_MUX_LWE_CUDA is None:
                from .nvidia.primitives import combine_mux_lwe_cuda
                _COMBINE_MUX_LWE_CUDA = combine_mux_lwe_cuda
            from .nvidia.seeded_keyswitch import keyswitch
            _COMBINE_MUX_LWE_CUDA(
                ext_a,
                ext_b,
                mux_const=int(mux_const),
                batch_len=batch_len,
                input_size=ks.input_size,
                device_id=device_id)
            keyswitch(result, ks, _ExtractedLweView(ext_a[:batch_len], ext_b[:batch_len]))
            return
        global _LWE_KEYSWITCH_CUDA
        if _LWE_KEYSWITCH_CUDA is None:
            from .nvidia.primitives import lwe_keyswitch_cuda
            _LWE_KEYSWITCH_CUDA = lwe_keyswitch_cuda

        _LWE_KEYSWITCH_CUDA(
            result.a,
            result.b,
            result.current_variances,
            ks.lwe.a,
            ks.lwe.b,
            ks.lwe.current_variances,
            ext_a,
            ext_b,
            input_size=ks.input_size,
            output_size=ks.output_size,
            decomp_length=ks.decomp_length,
            mux_const=int(mux_const),
            device_id=device_id)


def lwe_keyswitch(thr, result: LweSampleArray, ks: LweKeyswitchKey, sample: LweSampleArray):
    """
    Translate the message of the result sample by -sum(a[i].s[i]) where s is the secret.
    """
    if sample.b.size != result.b.size:
        raise ValueError("Key-switch source and destination must have the same number of lanes")
    limit = _planner().keyswitch_lane_limit(ks, getattr(thr, 'device_id', None))
    # Fused extraction supplies disjoint, workspace-owned mask/body buffers.
    if isinstance(sample, LweSampleArray) and _needs_snapshot(result, sample, allow_inplace=False):
        sample = sample.copy()
    if result.b.size <= limit:
        _lwe_keyswitch_tile(thr, result, ks, sample)
        return

    if (isinstance(sample, LweSampleArray) and (len(result.shape) > 1 or len(sample.shape) > 1)
            and _contiguous_lanes(result) and _contiguous_lanes(sample)):
        result, sample = _flat_lanes(result), _flat_lanes(sample)
    for index in _planner().batch_slices(result.shape, limit):
        dest = result[index]
        if sample.shape == result.shape:
            src = sample[index]
        else:
            # Each destination tile is a contiguous interval in logical C order,
            # even for strided storage and when all full tiles precede the tails.
            start = int(numpy.ravel_multi_index(tuple(s.start or 0 for s in index), result.shape))
            stop = start + dest.b.size
            if len(sample.shape) == 1:
                src = sample[start:stop]
            else:
                xp = numpy if isinstance(sample.b, numpy.ndarray) else cupy
                src = sample[xp.unravel_index(xp.arange(start, stop), sample.shape)]
        _lwe_keyswitch_tile(thr, dest, ks, src)


def _lwe_keyswitch_tile(thr, result, ks, sample):
    with track_pooled_use(result, sample, getattr(ks, 'lwe', None)):
        if isinstance(ks, SeededLweKeyswitchKey):
            from .nvidia.seeded_keyswitch import keyswitch
            keyswitch(result, ks, sample)
            return
        global _LWE_KEYSWITCH_CUDA
        if _LWE_KEYSWITCH_CUDA is None:
            from .nvidia.primitives import lwe_keyswitch_cuda
            _LWE_KEYSWITCH_CUDA = lwe_keyswitch_cuda

        _LWE_KEYSWITCH_CUDA(
            result.a,
            result.b,
            result.current_variances,
            ks.lwe.a,
            ks.lwe.b,
            ks.lwe.current_variances,
            sample.a,
            sample.b,
            input_size=ks.input_size,
            output_size=ks.output_size,
            decomp_length=ks.decomp_length,
            device_id=getattr(thr, 'device_id', None))


# Bounds the uploaded mask and its product with the key, not the ciphertext itself.
_CRYPT_CHUNK_BYTES = 64 * 1024**2
# For each worker of a large CPU encryption with SecureRNG. The mask takes half of it.
_CPU_CRYPT_CHUNK_BYTES = 2 * 1024**2
_EINSUM_MIN_SIZE = 4096  # The setup of einsum is slower than matmul for a few short masks.


def _crypt_tiles(shape, mask_size, chunk_bytes=None):
    tiles = _planner().batch_slices(
        shape, max(1, (chunk_bytes or _CRYPT_CHUNK_BYTES) // (8 * mask_size)))
    # Logical order keeps the ciphertexts of a seeded generator independent of the chunk size.
    return sorted(tiles, key=lambda index: [part.start or 0 for part in index])


def _mask_key_product(mask, key: LweKey):
    # Keep raw key arrays out of the function arguments shown in tracebacks.
    # Unsigned arithmetic wraps modulo 2**32.
    if isinstance(mask, numpy.ndarray):
        left, right = mask.view(numpy.uint32), key.key.view(numpy.uint32)
        if left.size < _EINSUM_MIN_SIZE:
            return numpy.asarray(left @ right).view(numpy.int32)
        return numpy.asarray(numpy.einsum('...i,i->...', left, right)).view(numpy.int32)
    product = mask.view(cupy.uint32) * key.key.view(cupy.uint32)
    return product.sum(axis=-1, dtype=cupy.uint32).view(cupy.int32)


def lwe_encrypt(thr, rng, result: LweSampleArray, messages, noise: float, key: LweKey):
    """
    Encrypt a message with the secret key, with stdev `noise`.
    """
    check_same_memory(key.key, result.a)
    xp = array_module(key.key)
    with track_pooled_use(result):
        bodies = rand_gaussian_torus32(thr, rng, 0, noise, messages.shape)
        bodies += xp.asarray(messages, dtype=xp.int32)

        def fill(index):
            tile = bodies[(..., *index)]
            mask = rand_uniform_torus32(thr, rng, tile.shape + (key.params.size,))
            tile += _mask_key_product(mask, key)
            result.a[(..., *index, slice(None))] = mask

        # SecureRNG has no state, so threads can draw its masks in any order.
        if (type(rng) is SecureRNG and xp is numpy
                and 8 * bodies.size * key.params.size > 4 * _CPU_CRYPT_CHUNK_BYTES):
            run_in_threads(
                fill, _crypt_tiles(messages.shape, key.params.size, _CPU_CRYPT_CHUNK_BYTES))
        else:
            for index in _crypt_tiles(messages.shape, key.params.size):
                fill(index)
        result.b[...] = bodies
        result.current_variances.fill(noise**2)


def lwe_decrypt(thr, sample: LweSampleArray, key: LweKey):
    """
    Decrypt an LWE array with the secret key.
    """
    _check_lwe_params(key.params, sample)
    check_same_memory(key.key, sample.a)
    with track_pooled_use(sample):
        phases = sample.b.copy()
        for index in _crypt_tiles(sample.shape, key.params.size):
            phases[index] -= _mask_key_product(sample.a[_mask_index(index)], key)
        return host_array(phases)


def lwe_noiseless_trivial(thr, result: LweSampleArray, mus):
    """
    Initialize LWE samples with `(0, mu)` for each `mu` in `mus`.
    """
    with track_pooled_use(result):
        result.a.fill(0)
        result.b[...] = mus
        result.current_variances.fill(0)


def lwe_noiseless_trivial_constant(thr, result: LweSampleArray, mu):
    """
    Initialize LWE samples with `(0, mu)`.
    """
    with track_pooled_use(result):
        result.a.fill(0)
        result.b.fill(mu)
        result.current_variances.fill(0)


# Arithmetic operations on LWE samples


def lwe_negate(thr, result: LweSampleArray, source: LweSampleArray):
    """
    result = -sample
    """
    _lwe_linear_direct(thr, result, source, -1, False)


def lwe_copy(thr, result: LweSampleArray, source: LweSampleArray):
    """
    result = sample
    """
    _lwe_linear_direct(thr, result, source, 1, False)


def lwe_add_to(thr, result: LweSampleArray, source: LweSampleArray):
    """
    result += sample
    """
    _lwe_linear_direct(thr, result, source, 1, True)


def lwe_add_mul_to(thr, result: LweSampleArray, p: int, source: LweSampleArray):
    """
    result += p * sample
    """
    _lwe_linear_direct(thr, result, source, p, True)


def lwe_sub_to(thr, result: LweSampleArray, source: LweSampleArray):
    """
    result -= sample
    """
    _lwe_linear_direct(thr, result, source, -1, True)


def lwe_sub_mul_to(thr, result: LweSampleArray, p: int, source: LweSampleArray):
    """
    result -= p * sample
    """
    _lwe_linear_direct(thr, result, source, -p, True)


def concatenate(
        lwe_sample_arrays: Sequence[LweSampleArray], axis: int = 0,
        out: LweSampleArray | None = None) -> LweSampleArray:
    """
    Concatenates several ciphertext arrays along ``axis``.
    """
    if len(lwe_sample_arrays) == 0:
        raise ValueError("Need at least one ciphertext to concatenate")

    params = lwe_sample_arrays[0].params
    _check_lwe_params(params, *lwe_sample_arrays)
    if axis is None:
        raise ValueError("concatenate requires an integer axis")
    a_axis = axis - 1 if axis < 0 else axis
    if out is not None:
        _check_lwe_params(params, out)
        lwe_sample_arrays = [
            lwe.copy() if _needs_snapshot(out, lwe, allow_inplace=False) else lwe
            for lwe in lwe_sample_arrays]
    lwes_a = [lwe.a for lwe in lwe_sample_arrays]
    lwes_b = [lwe.b for lwe in lwe_sample_arrays]
    lwes_cv = [lwe.current_variances for lwe in lwe_sample_arrays]
    xp = array_module(lwes_a[0])
    with track_pooled_use(out, *lwe_sample_arrays):
        if out is None:
            out = _keep_noise_count(LweSampleArray(
                params,
                xp.concatenate(lwes_a, axis=a_axis),
                xp.concatenate(lwes_b, axis=axis),
                xp.concatenate(lwes_cv, axis=axis)), *lwe_sample_arrays)
        else:
            xp.concatenate(lwes_a, axis=a_axis, out=out.a)
            xp.concatenate(lwes_b, axis=axis, out=out.b)
            xp.concatenate(lwes_cv, axis=axis, out=out.current_variances)
            _raise_noise_count(out, *lwe_sample_arrays)

    return out


def stack(lwe_sample_arrays, axis=0, *, xp=None):
    """
    Stacks several ciphertext arrays along logical batch ``axis`` while fencing
    pooled source buffers against cross-stream reuse.
    """
    if len(lwe_sample_arrays) == 0:
        raise ValueError("Need at least one ciphertext to stack")

    mod = cupy if xp is None else xp
    params = lwe_sample_arrays[0].params
    _check_lwe_params(params, *lwe_sample_arrays)
    a_axis = axis - 1 if axis < 0 else axis
    with track_pooled_use(*lwe_sample_arrays):
        return _keep_noise_count(LweSampleArray(
            params,
            mod.stack([sample.a for sample in lwe_sample_arrays], axis=a_axis),
            mod.stack([sample.b for sample in lwe_sample_arrays], axis=axis),
            mod.stack([sample.current_variances for sample in lwe_sample_arrays], axis=axis),
        ), *lwe_sample_arrays)
