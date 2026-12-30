"""Signed-bit encrypted integer arithmetic and bitwise operations on Torus32.

Each bit ``b in {0, 1}`` is encoded symmetrically around zero as:

- :py:attr:`Encoding.SIGNED`: ``(2*b - 1) * SIGNED_THETA`` where
  ``SIGNED_THETA = round(2**32 / 12)`` (approximately ``+/- 1/12`` on the torus).
- :py:attr:`Encoding.BOOLEAN`: ``(2*b - 1) * BOOLEAN_MU`` where
  ``BOOLEAN_MU = phase_to_t32(1, 8)`` (``+/- 1/8``, identical to standard
  ``veyl_tfhe.encrypt`` / ``VirtualMachine.gate_*`` ciphertexts).

In signed-bit mode, 3-input linear combinations (full-adder sum/carry, borrow
propagation, 3-input AND3/OR3, majority) land on ``(-3, -1, +1, +3) * theta``
with input decision radius ``floor(2*N / 12) / (2*N)`` (``341/4096`` at
``N = 2048``) and squared-L1 noise gain at most ``9``, running on the existing
specialized ``N = 2048`` CUDA blind-rotation kernels with batched PBS waves.

A final bootstrap can emit either encoding directly. A copied bit may need
a bootstrap to change encoding. Parallel carries may refresh Boolean inputs
before addition or subtraction.

``LweSampleArray.current_variances`` is key-switch-only metadata that
omits PBS ring noise and shared-key covariance. :py:class:`BitArray` tracks
the compositional L1 norm separately and refuses linear combinations that exceed
the configured noise budget before bootstrapping.
"""

from __future__ import annotations

from collections import deque
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, replace
from enum import Enum
from functools import lru_cache
import io
import logging
import sys
import threading
from types import EllipsisType
from typing import Any, Callable, Literal, Protocol, Sequence, TypeVar, Union, overload
from typing import cast as typing_cast
import weakref

import math
import operator

import numpy
from numpy.typing import NDArray

from ._env import env_flag_enabled
from ._serialization import (
    DEFAULT_MAX_BYTES, HEADER_BYTES, check_expected, dump_object, expected_axes, limit_reads,
    load_object, open_bytes)
from ._typing import Bits, Integers, ReadableFile, Shape, Thread, WritableFile
from .api_low_level import (
    VeylCloudKey, VeylParameters, VeylSecretKey, _check_cloud_key_loaded,
    _check_context_open, _plaintext_bits, _validate_plaintext, _warn_insecure_rng,
    empty_ciphertext)
from .bootstrap import bootstrap_lut
from .cpu_client import CpuThread
from .cuda_env import thread_device as _thread_device
from .lwe import (
    DecryptOnlyInteger,
    LweSampleArray,
    _Ciphertext,
    _batch_views,
    _contiguous_lanes,
    _flat_lanes,
    _Transport,
    _check_transport,
    _transport_error,
    concatenate as lwe_concatenate,
    _check_lwe_params,
    _lwe_linear_pair,
    _planner,
    lwe_add_mul_to,
    lwe_add_to,
    lwe_copy,
    lwe_decrypt,
    lwe_encrypt,
    lwe_negate,
    lwe_noiseless_trivial,
    lwe_noiseless_trivial_constant,
    lwe_sub_mul_to,
    lwe_sub_to,
    stack as lwe_stack,
    )
from .memory_management import _POOL_CLEANUP, GPUMemoryPool
from .numeric_functions import Torus32, phase_to_t32
from .random_numbers import DeterministicRNG, SecureRNG


_Q = 1 << 32

BOOLEAN_MU: int = int(phase_to_t32(1, 8))          # 2^29 = 536870912 (+1/8)
QUARTER_T32: int = int(phase_to_t32(1, 4))         # 2^30 = 1073741824 (+1/4)
SIGNED_THETA: int = round(_Q / 12)                 # 357913941 (~+1/12)
# Forms that scale a signed bit by 3 reach 3 * SIGNED_THETA = 2^30 - 1, one unit short of 1/4.
MIXED_QUARTER_RADIUS: float = (QUARTER_T32 - 1) / _Q
DEFAULT_MAX_SIGNED_GAIN: int = 9
_BIT_ARRAY_TAG = 'veyl-tfhe-bit-array'
_RECORDED_ERROR = "This result is only recorded; pass it to run() of its batch and use the returned array"


class Encoding(str, Enum):
    """Ciphertext bit-amplitude encoding on Torus32."""

    BOOLEAN = 'boolean'
    SIGNED = 'signed'


class NoiseBudgetExceededError(ValueError):
    """Raised when a pre-PBS linear combination exceeds the allowed noise budget."""


def _as_encoding(encoding: Encoding | str) -> Encoding:
    if isinstance(encoding, Encoding):
        return encoding
    try:
        return Encoding(encoding)
    except ValueError as exc:
        raise ValueError(
            f"Unknown encoding {encoding!r}; expected 'signed' or 'boolean'") from exc


def encoding_amplitude(encoding: Encoding | str) -> int:
    """Return the positive Torus32 amplitude for ``encoding``."""
    enc = _as_encoding(encoding)
    return BOOLEAN_MU if enc is Encoding.BOOLEAN else SIGNED_THETA


def signed_input_radius(polynomial_degree: int) -> float:
    """Exact torus decision radius for signed-bit LUTs at ``polynomial_degree``."""
    if polynomial_degree < 12 or (polynomial_degree & (polynomial_degree - 1)) != 0:
        raise ValueError(
            f"polynomial_degree must be a power of two >= 16, got {polynomial_degree}")
    return ((2 * polynomial_degree) // 12) / float(2 * polynomial_degree)


def _wrap_i32(value: int) -> Torus32:
    return numpy.uint32(int(value) & 0xFFFFFFFF).view(Torus32)


def encode_bits_t32(
        bits: Bits, encoding: Encoding | str = Encoding.SIGNED) -> NDArray[numpy.int32]:
    """Encode boolean/0-1 array into Torus32 phases ``+/- amplitude``."""
    amp = numpy.int64(encoding_amplitude(encoding))
    return numpy.where(_plaintext_bits(bits), amp, -amp).astype(Torus32)


def decode_bits_t32(phases: Integers) -> NDArray[numpy.bool_] | Any:
    """Decode symmetric Torus32 phases (boolean or signed) into a boolean array."""
    return numpy.asarray(phases, dtype=Torus32) > 0


def _check_width(bit_width) -> int:
    if isinstance(bit_width, (bool, numpy.timedelta64)) or not isinstance(bit_width, (int, numpy.integer)):
        raise ValueError(f"bit_width must be a positive integer, got {bit_width!r}")
    if not 1 <= bit_width <= 64:
        raise ValueError(f"bit_width must be in [1, 64], got {bit_width}")
    return int(bit_width)


def _check_signed(signed) -> bool:
    if not isinstance(signed, (bool, numpy.bool_)):
        raise ValueError(f"signed must be True or False, got {signed!r}")
    return bool(signed)


def _split_integers(values, bit_width: int, signed: bool) -> numpy.ndarray:
    """Split integers into LSB-first bits, in two's complement if ``signed``."""
    _validate_plaintext(values)
    width = _check_width(bit_width)
    low, high = (-1 << (width - 1), 1 << (width - 1)) if _check_signed(signed) else (0, 1 << width)
    limits_error = "values must be in " + (
        f"[-2**{width - 1}, 2**{width - 1})" if signed else f"[0, 2**{width})")
    vals = numpy.asarray(values)
    if vals.dtype.kind in 'mM':  # NumPy converts some times to integers
        raise ValueError("values must be integers")
    if vals.dtype.kind not in 'iu':
        # Python sequences mixing magnitudes can infer float64 and lose low bits.
        exact = numpy.asarray(values, dtype=object)
        flat = exact.ravel()
        if not all(isinstance(v, (int, numpy.integer))
                   and not isinstance(v, (bool, numpy.timedelta64)) for v in flat):
            raise ValueError("values must be integers")
        if any(not low <= int(v) < high for v in flat):
            if not signed and any(int(v) < 0 for v in flat):
                raise ValueError(
                    f"{limits_error}. For negative values use signed=True with sufficient width, "
                    "or cast the encrypted operand to a sufficiently wide signed type.")
            raise ValueError(limits_error)
        vals = numpy.asarray([int(v) % (1 << 64) for v in flat], dtype=numpy.uint64).reshape(exact.shape)
    elif vals.size:
        limits = numpy.iinfo(vals.dtype)
        if ((limits.min < low and int(vals.min()) < low)
                or (limits.max >= high and int(vals.max()) >= high)):
            if not signed and limits.min < 0 and int(vals.min()) < 0:
                raise ValueError(
                    f"{limits_error}. For negative values use signed=True with sufficient width, "
                    "or cast the encrypted operand to a sufficiently wide signed type.")
            raise ValueError(limits_error)
    vals64 = numpy.asarray(vals, dtype=numpy.uint64)
    shifts = numpy.arange(width, dtype=numpy.uint64)
    return (((vals64[..., None] >> shifts) & numpy.uint64(1)) != 0)


def split_uint_to_bits(values: Integers, bit_width: int) -> NDArray[numpy.bool_]:
    """Split unsigned integers into LSB-first boolean arrays of shape ``(..., bit_width)``.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    return _split_integers(values, bit_width, False)


def combine_bits_to_uint(bits: Bits, bit_width: int | None = None) -> NDArray[numpy.integer[Any]] | Any:
    """Recombine LSB-first bit arrays of shape ``(..., bit_width)`` into unsigned integers."""
    arr = numpy.asarray(bits, dtype=numpy.bool_)
    if arr.ndim < 1:
        raise ValueError(f"Expected bit array with ndim >= 1, got shape {arr.shape}")
    width = arr.shape[-1]
    if bit_width is not None:
        if isinstance(bit_width, (bool, numpy.timedelta64)) or not isinstance(bit_width, (int, numpy.integer)):
            raise ValueError(f"bit_width must be a positive integer, got {bit_width!r}")
        if int(bit_width) != width:
            raise ValueError(f"Expected bit_width={int(bit_width)}, got shape {arr.shape}")
    if width < 1 or width > 64:
        raise ValueError(f"bit_width must be in [1, 64], got {width}")
    if width == 64:
        shifts = numpy.arange(width, dtype=numpy.uint64)
        return (arr.astype(numpy.uint64) << shifts).sum(axis=-1, dtype=numpy.uint64)
    shifts = numpy.arange(width, dtype=numpy.int64)
    return (arr.astype(numpy.int64) << shifts).sum(axis=-1, dtype=numpy.int64)


def _combine_integers(bits: numpy.ndarray, signed: bool) -> numpy.ndarray:
    if not signed:
        return combine_bits_to_uint(bits)
    width = bits.shape[-1]
    weights = numpy.int64(1) << numpy.arange(width, dtype=numpy.int64)
    weights[-1] = -1 << (width - 1)
    return (bits * weights).sum(axis=-1, dtype=numpy.int64)


# ---------------------------------------------------------------------------
# Signed-bit negacyclic LUT test polynomials
# ---------------------------------------------------------------------------


def signed_sign_lut(
        polynomial_degree: int,
        output_encoding: Encoding | str = Encoding.SIGNED) -> numpy.ndarray:
    """Sign/majority negacyclic test polynomial emitting ``+/- amp(output_encoding)``."""
    signed_input_radius(polynomial_degree)
    amp = encoding_amplitude(output_encoding)
    return numpy.full(polynomial_degree, amp, dtype=Torus32)


def signed_parity_lut(
        polynomial_degree: int,
        output_encoding: Encoding | str = Encoding.SIGNED) -> numpy.ndarray:
    """Parity negacyclic test polynomial with boundaries at multiples of ``1/6``."""
    signed_input_radius(polynomial_degree)
    amp = encoding_amplitude(output_encoding)
    first_half = numpy.arange(polynomial_degree, dtype=numpy.int64)
    return numpy.where((first_half * 3 // polynomial_degree) == 1, amp, -amp).astype(Torus32)


def _standard_signed_luts(polynomial_degree: int) -> dict[str, numpy.ndarray]:
    return {
        'sign_s': signed_sign_lut(polynomial_degree, Encoding.SIGNED),
        'sign_b': signed_sign_lut(polynomial_degree, Encoding.BOOLEAN),
        'parity_s': signed_parity_lut(polynomial_degree, Encoding.SIGNED),
        'parity_b': signed_parity_lut(polynomial_degree, Encoding.BOOLEAN),
    }


def _lut_name(kind: str, output_encoding: Encoding) -> str:
    return f"{kind}_{'b' if output_encoding is Encoding.BOOLEAN else 's'}"


# ---------------------------------------------------------------------------
# Typed ciphertext container and pre-PBS linear expression
# ---------------------------------------------------------------------------


@dataclass(repr=False)
class BitArray(_Ciphertext):
    """Encrypted (or CPU plaintext-phase) bit array with explicit encoding and L1 budget.

    ``bit_width is None`` marks a scalar bit array of shape ``batch_shape``
    (e.g. a comparison result). A positive ``bit_width`` marks an LSB-first
    integer of shape ``batch_shape + (bit_width,)``. With ``signed`` it is in two's
    complement. This is independent of ``encoding``, which describes single bits.

    ``l1_norm`` tracks the compositional L1 noise multiplier separately from
    ``LweSampleArray.current_variances`` (which only records key-switch noise).
    """

    data: LweSampleArray | NDArray[numpy.int32] | numpy.int32 | _Pending
    encoding: Encoding
    l1_norm: int = 1
    bit_width: int | None = None
    signed: bool = False

    def __post_init__(self):
        _check_transport(self.data)
        self.encoding = _as_encoding(self.encoding)
        if isinstance(self.l1_norm, (bool, numpy.timedelta64)) or not isinstance(self.l1_norm, (int, numpy.integer)):
            raise ValueError(f"l1_norm must be a nonnegative integer, got {self.l1_norm!r}")
        self.l1_norm = int(self.l1_norm)
        if self.l1_norm < 0:
            raise ValueError(f"l1_norm must be >= 0, got {self.l1_norm}")
        if self.bit_width is not None:
            if isinstance(self.bit_width, (bool, numpy.timedelta64)) or not isinstance(self.bit_width, (int, numpy.integer)):
                raise ValueError(f"bit_width must be a positive integer or None, got {self.bit_width!r}")
            self.bit_width = int(self.bit_width)
            if self.bit_width < 1:
                raise ValueError(f"bit_width must be >= 1, got {self.bit_width}")
            if len(self.shape) < 1 or self.shape[-1] != self.bit_width:
                raise ValueError(
                    f"data shape {self.shape} does not match bit_width={self.bit_width}")
        self.signed = _check_signed(self.signed)
        if self.signed:
            _check_width(self.bit_width)

    def __repr__(self):
        signed = "signed=True, " if self.signed else ""
        return (f"BitArray(batch_shape={self.batch_shape}, bit_width={self.bit_width}, {signed}"
                f"encoding={self.encoding.value!r}, l1_norm={self.l1_norm})")

    def __eq__(self, other: object) -> bool:
        if type(self) is not type(other):
            return NotImplemented
        assert isinstance(other, BitArray)
        if (self.encoding is not other.encoding
                or self.bit_width != other.bit_width
                or self.signed != other.signed
                or self.l1_norm != other.l1_norm):
            return False
        left, right = self.data, other.data
        if isinstance(left, (numpy.ndarray, numpy.generic)) and isinstance(right, (numpy.ndarray, numpy.generic)):
            return bool(numpy.array_equal(left, right))
        if isinstance(left, LweSampleArray) and isinstance(right, LweSampleArray):
            return bool(left == right)
        if isinstance(left, _Pending) and isinstance(right, _Pending):
            return left is right
        return False

    def __getitem__(self, index: Any) -> 'BitArray':
        """Index the batch axes. Each integer keeps all its bits."""
        if self.bit_width is not None:
            index = (index if isinstance(index, tuple) else (index,)) + (slice(None),)
        data = self.data[index]
        if isinstance(self.data, numpy.ndarray):
            data = numpy.asarray(data)
        return replace(self, data=data)

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    @property
    def batch_shape(self) -> tuple[int, ...]:
        return self.shape[:-1] if self.bit_width is not None else self.shape

    @property
    def lanes(self) -> int:
        bs = self.batch_shape
        return int(numpy.prod(bs, dtype=numpy.int64)) if bs else 1

    @property
    def noise_gain(self) -> int:
        return self.l1_norm * self.l1_norm

    @classmethod
    def from_boolean_ciphertext(
            cls,
            ciphertext: LweSampleArray,
            *,
            l1_norm: int,
            bit_width: int | None = None,
            signed: bool = False) -> 'BitArray':
        """Wrap an existing ``+/- 1/8`` Boolean ``LweSampleArray`` without copying.

        ``l1_norm`` states the input noise relative to one bootstrap output:
        ``1`` for fresh encryptions and single-bootstrap gates, ``2`` for
        ``gate_mux`` outputs (two bootstraps before one key switch).
        Understating it can skip a required refresh in a carry chain.
        """
        return cls(ciphertext, Encoding.BOOLEAN, l1_norm=l1_norm, bit_width=bit_width, signed=signed)

    def to_lwe(self, *, require_boolean: bool = False) -> LweSampleArray:
        """Return the underlying ``LweSampleArray`` without changing the encoding.

        It does not record ``bit_width``, ``signed`` or ``l1_norm``. Give them to
        :py:meth:`from_boolean_ciphertext` to wrap it again.

        For Boolean gates, request ``output_encoding='boolean'`` on the integer
        operation first and pass ``require_boolean=True`` to check the encoding
        tag. This validates the tag only and cannot verify manually supplied
        noise metadata. Signed bits have a smaller amplitude.
        """
        if not isinstance(self.data, LweSampleArray):
            if hasattr(self.data, 'batch'):
                raise TypeError(_RECORDED_ERROR)
            raise TypeError(f"Expected LweSampleArray backing data, got {type(self.data).__name__}")
        if require_boolean and self.encoding is not Encoding.BOOLEAN:
            raise ValueError(
                "Boolean gates require Boolean encoding. "
                "Use output_encoding='boolean' or integer.to_encoding(ev, x, 'boolean').")
        return self.data

    def dump(self, file_obj: WritableFile) -> None:
        """Serialize the ciphertext, encoding, type and noise count to a binary file object.

        Versions before 0.8.0 cannot read signed integers.
        """
        ciphertext = self.to_lwe()
        fields = (self.encoding.value, self.l1_norm, self.bit_width)
        header = (_BIT_ARRAY_TAG, 2, *fields, True, 'full') if self.signed else (_BIT_ARRAY_TAG, 1, *fields)
        dump_object(header, file_obj)
        ciphertext.dump(file_obj)

    def dumps(self) -> bytes:
        """Serialize into a bytestring."""
        file_obj = io.BytesIO()
        self.dump(file_obj)
        return file_obj.getvalue()

    def to_decrypt_only(self) -> DecryptOnlyInteger:
        """Round and pack this finished result into a smaller decrypt-only snapshot.

        Masks are rounded to 13 bits (round-half-to-even) with mean compensation on the
        body. GPU arrays are rounded on the GPU. Integer ``bit_width`` must be in
        ``1..64`` (or ``None`` for unsigned comparison bits). The returned object can
        only be saved or decrypted; it cannot be used in gates or integer operations.

        The documented 13-bit failure bounds cover standard single-bootstrap signed-bit
        outputs on ``integer-128``, standard Boolean gate outputs (including ``gate_mux``),
        and copies, negations, shifts or casts of them. Unrefreshed linear combinations
        or custom parameters have no general bound; refresh first (for example with
        :py:func:`to_encoding`) if the output margin is uncertain.
        """
        from ._compact import decrypt_only_bytes

        if self.bit_width is not None:
            _check_width(self.bit_width)
        ciphertext = self.to_lwe()
        data, offset = decrypt_only_bytes(
            ciphertext, integer_meta=(self.bit_width, self.signed))
        return DecryptOnlyInteger(
            data, ciphertext.params, offset, ciphertext.shape, self.bit_width, self.signed)

    @classmethod
    def load(
            cls, file_obj: ReadableFile, thr: Thread, *, max_bytes: int | None = None,
            expected_batch_shape: Shape | None = None,
            expected_bit_width: int | None | EllipsisType = ...,
            expected_signed: bool | None = None) -> 'BitArray':
        """Deserialize from a binary file object into the memory of the thread ``thr``.

        :param max_bytes: with a value, the limit for the bytes read from the file, and for a
            compact file also for the expanded arrays. By default compact files have a limit
            of 2 GiB, and full files have no limit.
        :param expected_batch_shape: with a value, reject another shape of the integer array.
            The shape does not include the bit axis.
        :param expected_bit_width: with a value, reject another bit width. ``None`` accepts
            only comparison flags. The default ``...`` accepts every width.
        :param expected_signed: with a value, reject the other signedness. Flags are unsigned.
        """
        expected = _expected_integer(expected_batch_shape, expected_bit_width, expected_signed)
        reader = limit_reads(file_obj, max_bytes)
        header = load_object(reader, limit=HEADER_BYTES)
        encoding, l1_norm, bit_width, signed, storage = _parse_header(header)
        _check_expected_type(expected, bit_width, signed)
        expected_shape = expected[0]
        if expected_shape is not None and bit_width is not None:
            expected_shape += (bit_width,)
        with _thread_device(thr):
            if storage == 'seeded':
                from ._compact import load_input
                try:
                    record = load_object(reader, limit=HEADER_BYTES)
                except EOFError:
                    raise ValueError("Missing ciphertext in seeded storage") from None
                data = load_input(
                    record, file_obj, thr, DEFAULT_MAX_BYTES if max_bytes is None else max_bytes,
                    bit_width=bit_width, expected_shape=expected_shape)
                return cls(data, encoding, l1_norm=l1_norm, bit_width=bit_width, signed=signed)
            # Check the shape in main memory before a transfer to the GPU.
            params = load_object(reader, limit=HEADER_BYTES)
            result = cls(LweSampleArray._load_arrays(reader, CpuThread(), params, expected_shape), encoding,
                         l1_norm=l1_norm, bit_width=bit_width, signed=signed)
            host = result.data
            result.data = LweSampleArray(
                host.params, *map(thr.to_device, (host.a, host.b, host.current_variances)))
        return result

    @classmethod
    def loads(
            cls, data: bytes, thr: Thread, *, max_bytes: int | None = None,
            expected_batch_shape: Shape | None = None,
            expected_bit_width: int | None | EllipsisType = ...,
            expected_signed: bool | None = None) -> 'BitArray':
        """Deserialize from a bytestring into the memory of the thread ``thr``.

        The other arguments have the same meaning as in :py:meth:`load`. ``max_bytes`` also
        limits the size of ``data``.
        """
        return cls.load(
            open_bytes(data, max_bytes), thr, max_bytes=max_bytes,
            expected_batch_shape=expected_batch_shape, expected_bit_width=expected_bit_width,
            expected_signed=expected_signed)


def _expected_integer(batch_shape, bit_width, signed):
    """Check the ``expected_*`` arguments before a file is read."""
    if bit_width is not None and bit_width is not ...:
        bit_width = operator.index(bit_width)
    if signed is not None and not isinstance(signed, (bool, numpy.bool_)):
        raise TypeError(f"expected_signed must be a bool or None, got {type(signed).__name__}")
    return expected_axes(batch_shape), bit_width, signed


def _check_expected_type(expected, bit_width, signed):
    _, expected_bit_width, expected_signed = expected
    if expected_bit_width is not ...:
        check_expected("bit_width", expected_bit_width, bit_width)
    if expected_signed is not None:
        check_expected("signed", bool(expected_signed), signed)


def _parse_header(header) -> tuple[str, int, int | None, bool, str]:
    """Return ``(encoding, l1_norm, bit_width, signed, storage)`` of a checked file header.

    Format 1 is ``(tag, 1, encoding, l1_norm, bit_width)`` for unsigned integers and bits.
    Format 2 is ``(tag, 2, encoding, l1_norm, bit_width, signed, storage)``. It covers signed
    integers and compact storage of fresh integers.
    """
    if type(header) is not tuple or not header or type(header[0]) is not str or header[0] != _BIT_ARRAY_TAG:
        if type(header) is tuple and header[:1] == ('veyl-tfhe-decrypt-only-integer',):
            raise ValueError(
                "The file contains decrypt-only integers; use Context.load_decrypt_only_integer")
        if type(header) is tuple and header[:1] == ('veyl-tfhe-decrypt-only-lwe',):
            raise ValueError(
                "The file contains a decrypt-only ciphertext; use Context.load_decrypt_only_ciphertext")
        raise ValueError(
            "Expected data written by BitArray.dump; Context.load_ciphertext loads "
            "ciphertexts of single bits")
    version = header[1] if len(header) > 1 else None
    if type(version) is not int or (version, len(header)) not in ((1, 5), (2, 7)):
        raise ValueError(f"Unsupported encrypted integer format {header!r}")
    encoding, l1_norm, bit_width = header[2:5]
    signed, storage = header[5:] if version == 2 else (False, 'full')
    if (type(encoding) is not str or encoding not in ('boolean', 'signed')
            or type(l1_norm) is not int or l1_norm < 0
            or not (bit_width is None or type(bit_width) is int and bit_width >= 1)
            or type(signed) is not bool or (signed and (bit_width is None or bit_width > 64))
            or type(storage) is not str or storage not in ('full', 'seeded')):
        raise ValueError(f"Invalid encrypted integer header {header!r}")
    if storage == 'seeded':
        if encoding != 'signed' or l1_norm != 1 or bit_width is None or bit_width > 64:
            raise ValueError("Invalid fresh integer metadata in seeded storage")
    elif version == 2 and not signed:
        raise ValueError(f"Invalid encrypted integer header {header!r}: format 2 needs signed integers")
    return encoding, l1_norm, bit_width, signed, storage


@dataclass
class _LinearExpr:
    data: object
    l1_norm: int
    decision_radius: float

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.data.shape)

    @property
    def noise_gain(self) -> int:
        return self.l1_norm * self.l1_norm


# ---------------------------------------------------------------------------
# GPU encrypt / decrypt helpers
# ---------------------------------------------------------------------------


def _require_unsigned(name: str, alternative: str, *operands):
    if any(isinstance(x, BitArray) and x.signed for x in operands):
        raise ValueError(f"{name} takes unsigned integers; use {alternative} for signed integers")


def encrypt_signed_bits(
        thr: Thread,
        rng: SecureRNG | DeterministicRNG,
        secret_key: VeylSecretKey,
        bits: Bits,
        *,
        encoding: Encoding | str = Encoding.SIGNED,
        memory_pool: GPUMemoryPool | None = None) -> BitArray:
    """Encrypt a boolean/0-1 array under ``encoding`` (default ``Encoding.SIGNED``)."""
    enc = _as_encoding(encoding)
    encoded = encode_bits_t32(bits, enc)
    _warn_insecure_rng(rng, secret_key.params, 'integer encryption')
    with _thread_device(thr):
        ct = empty_ciphertext(thr, secret_key.params, encoded.shape, memory_pool=memory_pool)
        lwe_encrypt(
            thr, rng, ct, thr.to_device(encoded),
            secret_key.params.in_out_params.min_noise, secret_key.lwe_key)
    return BitArray(ct, enc, l1_norm=1, bit_width=None)


def decrypt_signed_bits(
        thr: Thread, secret_key: VeylSecretKey,
        bit_array: BitArray | DecryptOnlyInteger) -> NDArray[numpy.bool_] | Any:
    """Decrypt a :py:class:`BitArray` or :py:class:`~veyl_tfhe.DecryptOnlyInteger` into booleans."""
    if isinstance(bit_array, DecryptOnlyInteger):
        from ._compact import decrypt_only_phases
        phases = decrypt_only_phases(
            bit_array._data, bit_array._payload_offset, bit_array._params,
            bit_array.shape, secret_key.lwe_key)
        return decode_bits_t32(phases)
    with _thread_device(thr):
        phases = lwe_decrypt(thr, bit_array.to_lwe(), secret_key.lwe_key)
    return decode_bits_t32(phases)


def encrypt_integer(
        thr: Thread,
        rng: SecureRNG | DeterministicRNG,
        secret_key: VeylSecretKey,
        values: Integers,
        bit_width: int,
        *,
        signed: bool = False,
        encoding: Encoding | str = Encoding.SIGNED,
        memory_pool: GPUMemoryPool | None = None) -> BitArray:
    """Encrypt integers as LSB-first bits under ``encoding``.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``, or outside
    ``[-2**(bit_width - 1), 2**(bit_width - 1))`` with ``signed=True``.
    """
    bits = encrypt_signed_bits(
        thr, rng, secret_key, _split_integers(values, bit_width, signed),
        encoding=encoding, memory_pool=memory_pool)
    return replace(bits, bit_width=bit_width, signed=signed)


def decrypt_integer(
        thr: Thread, secret_key: VeylSecretKey,
        ciphertext: BitArray | DecryptOnlyInteger) -> NDArray[numpy.integer[Any]] | Any:
    """Decrypt a :py:class:`BitArray` or :py:class:`~veyl_tfhe.DecryptOnlyInteger`. Signed integers give ``int64``."""
    if ciphertext.bit_width is None:
        raise ValueError("Expected encrypted integers; use decrypt_signed_bits for encrypted bits")
    return _combine_integers(decrypt_signed_bits(thr, secret_key, ciphertext), ciphertext.signed)


def encrypt_signed_uint(
        thr: Thread,
        rng: SecureRNG | DeterministicRNG,
        secret_key: VeylSecretKey,
        values: Integers,
        bit_width: int,
        *,
        encoding: Encoding | str = Encoding.SIGNED,
        memory_pool: GPUMemoryPool | None = None) -> BitArray:
    """Encrypt unsigned integers as LSB-first bits under ``encoding``.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    return encrypt_integer(
        thr, rng, secret_key, values, bit_width, encoding=encoding, memory_pool=memory_pool)


def decrypt_signed_uint(
        thr: Thread,
        secret_key: VeylSecretKey,
        ciphertext: BitArray | DecryptOnlyInteger,
        bit_width: int | None = None) -> NDArray[numpy.integer[Any]] | Any:
    """Decrypt a :py:class:`BitArray` or :py:class:`~veyl_tfhe.DecryptOnlyInteger` into unsigned NumPy integers."""
    if getattr(ciphertext, 'signed', False):
        raise ValueError("decrypt_signed_uint takes unsigned integers; use decrypt_integer for signed integers")
    width = ciphertext.bit_width if bit_width is None else bit_width
    if width is None:
        raise ValueError(
            "bit_width is required for a BitArray of single bits; "
            "use decrypt_signed_bits for a comparison result")
    bits = decrypt_signed_bits(thr, secret_key, ciphertext)
    return combine_bits_to_uint(bits, width)


def decrypt_signed_phases(
        thr: Thread, secret_key: VeylSecretKey, bit_array: BitArray) -> NDArray[numpy.int32]:
    """Return raw decrypted Torus32 phases for diagnostics and noise measurement."""
    with _thread_device(thr):
        return lwe_decrypt(thr, bit_array.to_lwe(), secret_key.lwe_key)


def phase_error_signed_torus(
        phases: Integers,
        expected_bits: Bits,
        encoding: Encoding | str = Encoding.SIGNED) -> NDArray[numpy.float64] | Any:
    """Signed torus phase error in ``[-0.5, 0.5)`` against ``+/- amp(encoding)``."""
    expected_t32 = encode_bits_t32(expected_bits, encoding)
    raw = numpy.asarray(phases, dtype=Torus32).view(numpy.uint32)
    exp = numpy.asarray(expected_t32, dtype=Torus32).view(numpy.uint32)
    with numpy.errstate(over='ignore'):
        diff = (raw - exp).view(numpy.int32)
    return diff.astype(numpy.float64) / float(_Q)


# ---------------------------------------------------------------------------
# Budget validation shared by CPU and GPU evaluators
# ---------------------------------------------------------------------------


def _validate_pre_pbs_budget(
        expr: _LinearExpr,
        lut_name: str,
        *,
        signed_radius: float,
        max_gain: int) -> tuple[int, float]:
    gain = expr.noise_gain
    # Parity LUT always has decision radius `signed_radius` (boundaries at multiples of 1/6).
    effective_radius = (
        min(expr.decision_radius, signed_radius)
        if lut_name.startswith('parity') else expr.decision_radius)
    if not (math.isfinite(effective_radius) and 0.0 < effective_radius <= 0.25):
        raise NoiseBudgetExceededError(
            f"Decision radius {effective_radius!r} before PBS ({lut_name}) is not in (0, 1/4]")
    # Allowed gain scales with radius^2; at the signed radius it is exactly max_gain.
    try:
        ratio = gain / (effective_radius * effective_radius)
    except OverflowError:
        raise NoiseBudgetExceededError(f"Noise gain too large before PBS ({lut_name})") from None
    limit = max_gain / (signed_radius * signed_radius)
    if ratio > limit * (1.0 + 1e-9):
        raise NoiseBudgetExceededError(
            f"Noise budget exceeded before PBS ({lut_name}): "
            f"gain={gain} (l1={expr.l1_norm}) at radius={effective_radius:.6f} "
            f"exceeds max_gain={max_gain} at radius={signed_radius:.6f}")
    return gain, gain / (effective_radius * effective_radius)


# ---------------------------------------------------------------------------
# Statistics shared by CPU and GPU evaluators
# ---------------------------------------------------------------------------


_MAX_RECENT_WAVES = 1024


class _EvaluatorStats:
    """
    Totals since the last reset and the sizes of the most recent waves.

    ``stats['waves']`` keeps the last 1024 sizes, and ``stats['waves_dropped']`` counts the
    older ones. The other entries are exact. While other threads use the evaluator, read
    :py:meth:`stats_snapshot` instead of ``stats``.
    """

    _maxima = {'max_gain_seen': 0, 'max_effective_ratio_seen': 0.0}
    # One lock for all evaluators keeps the CPU evaluators copyable. It is held for microseconds.
    _stats_lock = threading.Lock()

    def reset_stats(self) -> None:
        """Set all totals to zero and forget the recent waves."""
        with self._stats_lock:
            self.stats: dict[str, Any] = {
                'pbs_calls': 0, 'pbs_per_lane': 0, 'waves': [], 'waves_dropped': 0, **self._maxima}

    def stats_snapshot(self) -> dict[str, Any]:
        """Return a consistent and independent copy of ``stats``."""
        with self._stats_lock:
            return {**self.stats, 'waves': list(self.stats['waves'])}

    def _update_maxima(self, values):
        for name, value in zip(self._maxima, values):
            self.stats[name] = max(self.stats[name], value)

    def _record_maxima(self, *values):
        with self._stats_lock:
            self._update_maxima(values)

    def _record_wave(self, size, checked):
        """Count one wave. ``checked`` has the maxima of each item, which a reset may have cleared."""
        maxima = [max(values) for values in zip(*checked)]
        with self._stats_lock:
            stats = self.stats
            self._update_maxima(maxima)
            stats['pbs_calls'] += 1
            stats['pbs_per_lane'] += size
            stats['waves'].append(size)
            excess = len(stats['waves']) - _MAX_RECENT_WAVES
            if excess > 0:
                del stats['waves'][:excess]
                stats['waves_dropped'] += excess


_CLOSED_ERROR = "Evaluator is closed"
_Closable = TypeVar('_Closable', bound='_ClosableEvaluator')


class _ClosableEvaluator:
    _closed = False

    def close(self) -> None:
        """Reject later operations, also of batches of this evaluator.

        Results and ``stats`` stay valid. More calls have no effect.
        """
        self._closed = True

    def __enter__(self: _Closable) -> _Closable:
        self._check_open()
        return self

    def __exit__(self, exc_type: object, exc_val: object, exc_tb: object) -> None:
        self.close()

    def _check_open(self):
        if self._closed:
            raise RuntimeError(_CLOSED_ERROR)


# ---------------------------------------------------------------------------
# CPU exact-phase LUT evaluator (for exhaustive CPU testing without GPU)
# ---------------------------------------------------------------------------


class PlaintextSignedEvaluator(_ClosableEvaluator, _EvaluatorStats):
    """Exact Torus32-phase & negacyclic-LUT CPU evaluator with noise-budget enforcement.

    Several host threads can use one evaluator. :py:meth:`close` or a ``with`` block
    makes later operations raise ``RuntimeError``.
    """

    def __init__(
            self,
            polynomial_degree: int = 2048,
            *,
            max_gain: int = DEFAULT_MAX_SIGNED_GAIN):
        self.polynomial_degree = int(polynomial_degree)
        self.signed_radius = signed_input_radius(self.polynomial_degree)
        self.max_gain = int(max_gain)
        if self.max_gain < 1:
            raise ValueError(f"max_gain must be >= 1, got {self.max_gain}")
        self._luts = _standard_signed_luts(self.polynomial_degree)
        self.reset_stats()

    def _rotation_widths(self):
        return 1, 0

    def _bit_capacity(self):
        return 1 << 30

    def _wave_width(self, lanes):
        return 1 << 30

    def batch(self) -> Batch:
        """The analogue of :py:meth:`SignedIntegerEvaluator.batch`."""
        self._check_open()
        return Batch(self)

    def encrypt_bits(
            self, bits: Bits, *, encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
        """The analogue of :py:func:`encrypt_signed_bits`."""
        self._check_open()
        enc = _as_encoding(encoding)
        return BitArray(encode_bits_t32(bits, enc), enc, l1_norm=1, bit_width=None)

    def decrypt_bits(self, arr: BitArray) -> NDArray[numpy.bool_] | Any:
        """The analogue of :py:func:`decrypt_signed_bits`."""
        self._check_open()
        return decode_bits_t32(arr.data)

    def encrypt_uint(
            self, values: Integers, bit_width: int, *,
            encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
        """Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``."""
        return self.encrypt_integer(values, bit_width, encoding=encoding)

    def encrypt_integer(
            self, values: Integers, bit_width: int, *, signed: bool = False,
            encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
        """The analogue of :py:func:`encrypt_integer`."""
        bits = self.encrypt_bits(_split_integers(values, bit_width, signed), encoding=encoding)
        return replace(bits, bit_width=bit_width, signed=signed)

    def decrypt_integer(self, arr: BitArray) -> NDArray[numpy.integer[Any]] | Any:
        """The analogue of :py:func:`decrypt_integer`."""
        if arr.bit_width is None:
            raise ValueError("Expected integers; use decrypt_bits for single bits")
        return _combine_integers(self.decrypt_bits(arr), arr.signed)

    def decrypt_uint(
            self, arr: BitArray, bit_width: int | None = None) -> NDArray[numpy.integer[Any]] | Any:
        """The analogue of :py:func:`decrypt_signed_uint`."""
        _require_unsigned('decrypt_uint', 'decrypt_integer', arr)
        width = arr.bit_width if bit_width is None else bit_width
        if width is None:
            raise ValueError("bit_width is required when decrypting an untyped BitArray")
        return combine_bits_to_uint(self.decrypt_bits(arr), width)

    def unpack_bits(self, arr: BitArray) -> list[BitArray]:
        """Return the bits of integers, the lowest bit first."""
        self._check_open()
        _check_transport(arr)
        if arr.bit_width is None:
            raise ValueError("Cannot unpack a scalar BitArray without bit_width")
        if isinstance(arr.data, _Pending):
            raise TypeError(_RECORDED_ERROR)
        return [
            BitArray(arr.data[..., k].copy(), arr.encoding, l1_norm=arr.l1_norm, bit_width=None)
            for k in range(arr.bit_width)
        ]

    def pack_bits(self, bits: Sequence[BitArray], *, signed: bool = False) -> BitArray:
        """Make integers from encrypted bits, the lowest bit first."""
        self._check_open()
        if not bits:
            raise ValueError("Cannot pack an empty sequence of bits")
        if any(isinstance(b.data, _Pending) for b in bits):
            raise TypeError(_RECORDED_ERROR)
        enc = bits[0].encoding
        if any(b.encoding is not enc for b in bits):
            raise ValueError("All bits packed into an integer must share one encoding")
        stacked = numpy.stack([b.data for b in bits], axis=-1)
        return BitArray(
            stacked, enc, l1_norm=max(b.l1_norm for b in bits), bit_width=len(bits), signed=signed)

    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray:
        """Copy ``arr``, broadcast to ``shape`` if given."""
        self._check_open()
        if isinstance(arr.data, _Pending):
            raise TypeError(_RECORDED_ERROR)
        data = numpy.broadcast_to(arr.data, arr.shape if shape is None else shape).copy()
        return replace(arr, data=data)

    def negate_bit(self, arr: BitArray) -> BitArray:
        """Return NOT of each bit."""
        self._check_open()
        if isinstance(arr.data, _Pending):
            raise TypeError(_RECORDED_ERROR)
        neg = (-arr.data.astype(numpy.int64)).astype(Torus32)
        return replace(arr, data=neg)

    def trivial_constant(
            self,
            value: Bits,
            shape: tuple[int, ...],
            *,
            encoding: Encoding | str = Encoding.SIGNED,
            bit_width: int | None = None,
            signed: bool = False) -> BitArray:
        """Wrap public bits as noiseless ciphertexts of the given ``shape``."""
        self._check_open()
        enc = _as_encoding(encoding)
        phases = numpy.full(shape, encode_bits_t32(value, enc), dtype=Torus32)
        return BitArray(phases, enc, l1_norm=0, bit_width=bit_width, signed=signed)

    def linear_comb(
            self,
            terms: Sequence[tuple[int, BitArray]],
            *,
            constant_t32: int = 0,
            decision_radius: float | None = None) -> _LinearExpr:
        self._check_open()
        if not terms:
            raise ValueError("linear_comb requires at least one term")
        shape = numpy.broadcast_shapes(*(t.shape for _, t in terms))
        acc = numpy.full(shape, int(constant_t32), dtype=numpy.int64)
        l1 = 0
        for coeff, src in terms:
            if isinstance(src.data, _Pending):
                raise TypeError(_RECORDED_ERROR)
            c = int(coeff)
            if c != 0:
                acc = acc + c * src.data.astype(numpy.int64)
                l1 += abs(c) * src.l1_norm
        phases = (acc & numpy.int64(0xFFFFFFFF)).astype(numpy.uint32).view(Torus32)
        radius = self.signed_radius if decision_radius is None else float(decision_radius)
        return _LinearExpr(phases, l1_norm=l1, decision_radius=radius)

    def pbs_wave(self, items: Sequence[tuple[_LinearExpr, str]]) -> list[BitArray]:
        self._check_open()
        if not items:
            return []
        interval = _Q // (2 * self.polynomial_degree)
        half = interval // 2
        out, checked = [], []
        for expr, lut_name in items:
            gain, ratio = _validate_pre_pbs_budget(
                expr, lut_name, signed_radius=self.signed_radius, max_gain=self.max_gain)
            self._record_maxima(gain, ratio)
            checked.append((gain, ratio))

            lut = self._luts[lut_name]
            phases_u = expr.data.view(numpy.uint32).astype(numpy.int64)
            bins = ((phases_u + half) % _Q) // interval
            signs = numpy.where(bins < self.polynomial_degree, 1, -1)
            res = (signs * lut[bins % self.polynomial_degree].astype(numpy.int64)).astype(Torus32)
            out_enc = Encoding.BOOLEAN if lut_name.endswith('_b') else Encoding.SIGNED
            out.append(BitArray(res, out_enc, l1_norm=1, bit_width=None))

        self._record_wave(len(items), checked)
        return out


# ---------------------------------------------------------------------------
# GPU evaluator using existing fast N=2048 blind-rotation kernels
# ---------------------------------------------------------------------------


def _check_integer_params(params: VeylParameters):
    if params != VeylParameters(security_profile='integer-128'):
        raise ValueError(
            "The signed-bit noise budget is audited only for security_profile='integer-128' "
            "keys; create them with make_key_pair(security_profile='integer-128'), or pass "
            "allow_unaudited_params=True for research parameters")


# Room for 256 waves of 4096 lanes. Later index arrays are uploaded for each wave.
_LUT_IDX_CACHE_ENTRIES = 256
_LUT_IDX_CACHE_BYTES = 4 << 20


class _LutCacheEntry:
    __slots__ = ('array', 'writer_key', 'ready_event')

    def __init__(self, array, writer_key=None, ready_event=None):
        self.array = array
        self.writer_key = writer_key
        self.ready_event = ready_event


_LUT_LOGGER = logging.getLogger(__name__)


def _wave_slices(evaluator, shapes):
    """Bound each submission before the batch allocates its linear inputs."""
    if len(set(shapes)) == 1:
        width = evaluator._wave_width(math.prod(shapes[0]))
        for start in range(0, len(shapes), width):
            yield slice(start, start + width)
        return
    limit = evaluator._wave_width(1)
    start = used = 0
    for i, shape in enumerate(shapes):
        lanes = math.prod(shape)
        if i > start and (used + lanes > limit or not lanes or not used):
            yield slice(start, i)
            start, used = i, 0
        used += lanes
    if start < len(shapes):
        yield slice(start, len(shapes))


class _EvaluatorLuts(_EvaluatorStats):
    """Immutable device LUTs shared by all submission streams of one evaluator."""

    _lut_idx_bytes = 0
    _lut_has_device_arrays = False
    _lut_retired = False
    _lut_closing = False
    _lut_active_uses = 0

    def _wave_width(self, lanes):
        """Return the number of bootstraps with ``lanes`` lanes that fit in one submission."""
        limit = _planner().bootstrap_lane_limit(
            self.cloud_key.bootstrap_key, self.cloud_key.keyswitch_key,
            getattr(self.thr, 'device_id', None))
        return max(1, limit // max(1, lanes))

    def _bootstrap_wave(self, items, checked):
        """Submit consecutive groups of ciphertext/LUT pairs and preserve logical wave stats."""
        bk, ks = self.cloud_key.bootstrap_key, self.cloud_key.keyswitch_key
        shapes = [ct.shape for ct, _ in items]
        results = []
        with _thread_device(self.thr), self._track_lut_use():
            self._ensure_lut_ready(getattr(self, '_lut_table_entry', None))
            for part in _wave_slices(self, shapes):
                group = items[part]
                group_shapes = shapes[part]
                mixed = len(set(group_shapes)) > 1
                names = tuple(name for _, name in group)
                if len(group) == 1:
                    src = group[0][0]
                elif mixed:
                    src = lwe_concatenate([
                        _flat_lanes(ct if _contiguous_lanes(ct) else ct.copy()) for ct, _ in group])
                else:
                    src = lwe_stack([ct for ct, _ in group], axis=0, xp=self._cupy)
                out = empty_ciphertext(self.thr, self.params, src.shape, memory_pool=self.memory_pool)
                if len(set(names)) == 1:
                    tv, indices = self._device_luts[names[0]], None
                else:
                    lanes = tuple(map(math.prod, group_shapes)) if mixed else math.prod(group_shapes[0])
                    tv, indices = self._device_lut_table, self._get_lut_indices(names, lanes)
                bootstrap_lut(self.thr, out, bk, ks, tv, src, lut_indices=indices,
                              memory_pool=self.memory_pool)
                if len(group) == 1:
                    results.append(out)
                elif mixed:
                    results.extend(_batch_views(out, group_shapes))
                else:
                    results.extend(out[i] for i in range(len(group)))
        self._record_wave(len(items), checked)
        return results

    def _lut_device_id(self):
        return (
            getattr(self.thr, 'device_id', None)
            if getattr(self.thr, 'nvidia_backend', False) else None)

    def _is_device_array(self, array):
        ndarray_type = getattr(getattr(self, '_cupy', None), 'ndarray', None)
        return ndarray_type is not None and isinstance(array, ndarray_type)

    def _lut_record_ready(self, device_array):
        if not self._is_device_array(device_array):
            return None, None
        from .nvidia.streams import current_stream_and_key, record_stream_event
        stream, writer_key = current_stream_and_key(self._lut_device_id())
        return writer_key, record_stream_event(stream)

    def _record_lut_use(self):
        from .nvidia.streams import current_stream_and_key, record_use_event
        try:
            stream, owner = current_stream_and_key(self._lut_device_id())
            with self._lut_lock:
                if record_use_event(self._lut_use_events, owner, stream):
                    self._lut_use_quarantined = True
        except Exception:
            with self._lut_lock:
                self._lut_use_quarantined = True
            raise

    @contextmanager
    def _track_lut_use(self):
        if not self._lut_has_device_arrays:
            yield
            return
        with self._lut_lock:
            if self._lut_closing:
                raise RuntimeError(_CLOSED_ERROR)
            self._lut_active_uses += 1
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            try:
                self._record_lut_use()
            except Exception as exc:
                if failed:
                    _LUT_LOGGER.warning(
                        "Failed to record evaluator LUT use after submission error; "
                        "retaining LUT arrays until device synchronization: %s",
                        str(exc))
                else:
                    raise
            except BaseException:
                with self._lut_lock:
                    self._lut_use_quarantined = True
                raise
            finally:
                with self._lut_lock:
                    self._lut_active_uses -= 1
                    retire = self._lut_closing and not self._lut_active_uses
                if retire:
                    _POOL_CLEANUP.submit(self._retire_luts)

    def _close_luts(self):
        """Reject new waves and retire the LUTs after the last submitted wave."""
        if not self._lut_has_device_arrays:
            return
        with self._lut_lock:
            if self._lut_closing or self._lut_retired:
                return
            self._lut_closing = True
            retire = not self._lut_active_uses
        # A thread that still submits a wave retires the LUTs after it records its event.
        if retire:
            _POOL_CLEANUP.submit(self._retire_luts)

    def _retire_luts(self):
        # Cyclic GC clears _lut_self_ref and may already have finalized CuPy Event
        # handles; skip event queries and use a device barrier there.
        with self._lut_lock:
            if self._lut_retired:
                return
            needs_device_sync = (
                (self._lut_self_ref is not None and self._lut_self_ref() is None)
                or self._lut_use_quarantined)
            if needs_device_sync:
                pending_events = ()
            else:
                pending_events = list(self._lut_use_events.values())
                for entry in (getattr(self, '_lut_table_entry', None), *self._lut_idx_cache.values()):
                    if isinstance(entry, _LutCacheEntry) and entry.ready_event is not None:
                        pending_events.append(entry.ready_event)
                entry = None

        if pending_events or needs_device_sync:
            from .nvidia.streams import device_context, wait_events_or_flag_barrier
            dev_id = self._device_id
            on_nvidia = getattr(self.thr, 'nvidia_backend', False)
            dev_cls = getattr(getattr(getattr(self, '_cupy', None), 'cuda', None), 'Device', None)
            if dev_cls is None and on_nvidia:
                import cupy
                dev_cls = cupy.cuda.Device
            scope = device_context(dev_id) if dev_id is not None and on_nvidia else nullcontext()
            with scope:
                if (wait_events_or_flag_barrier(pending_events) or needs_device_sync) and dev_cls is not None:
                    with (dev_cls() if dev_id is None else dev_cls(dev_id)) as dev:
                        dev.synchronize()

        with self._lut_lock:
            self._device_lut_table = self._device_luts = self._lut_table_entry = None
            self._lut_idx_cache.clear()
            self._lut_use_events.clear()
            self._lut_idx_bytes = 0
            self._lut_use_quarantined = False
            self._lut_retired = True

    def __del__(self):
        try:
            if (getattr(self, '_lut_is_finalizing', None) is not None and self._lut_is_finalizing()
                    or (sys is not None and sys.is_finalizing())):
                return
            if self._lut_has_device_arrays and not self._lut_retired:
                _POOL_CLEANUP.submit(self._retire_luts)
        except Exception:
            pass

    def _ensure_lut_ready(self, entry):
        if entry is None:
            return
        ready_event = entry.ready_event
        if ready_event is None:
            return
        from .nvidia.streams import current_stream_and_key, event_status
        status = event_status(ready_event)
        if status == 'done':
            entry.ready_event = None
            return
        if status == 'failed':
            raise RuntimeError("Cached integer LUT upload failed")
        stream, current_key = current_stream_and_key(self._lut_device_id())
        if current_key != entry.writer_key:
            stream.wait_event(ready_event)

    def _upload_luts(self, table):
        self._lut_lock = threading.Lock()
        self._lut_idx_cache = {}
        self._lut_use_events = {}
        self._lut_use_quarantined = False
        self._lut_retired = False
        self._lut_has_device_arrays = False
        self._lut_self_ref = weakref.ref(self)
        self._lut_is_finalizing = sys.is_finalizing
        self._device_id = self._lut_device_id()
        with _thread_device(self.thr):
            self._device_lut_table = self._cupy.asarray(table, dtype=self._cupy.int32)
            if self._is_device_array(self._device_lut_table):
                self._lut_has_device_arrays = True
                _POOL_CLEANUP.start()
            try:
                writer_key, ready_event = self._lut_record_ready(self._device_lut_table)
            except Exception:
                self._lut_use_quarantined = True
                raise
            self._lut_table_entry = _LutCacheEntry(
                self._device_lut_table, writer_key, ready_event)
            self._device_luts = {
                name: self._device_lut_table[i] for i, name in enumerate(self._lut_names)
            }

    def _get_lut_indices(self, lut_names, lane_count):
        key = (lut_names, lane_count)
        with self._lut_lock:
            entry = self._lut_idx_cache.get(key)
        if entry is not None:
            if isinstance(entry, _LutCacheEntry):
                with _thread_device(self.thr):
                    self._ensure_lut_ready(entry)
                return entry.array
            return entry

        indices = numpy.repeat([self._lut_index[name] for name in lut_names], lane_count)
        with _thread_device(self.thr):
            uploaded = self._cupy.asarray(indices, dtype=self._cupy.int32)
            writer_key, ready_event = self._lut_record_ready(uploaded)
        new_entry = _LutCacheEntry(uploaded, writer_key, ready_event)
        with self._lut_lock:
            existing = self._lut_idx_cache.get(key)
            if existing is None:
                # Never evict: a freed array returns to the stream that uploaded it, while
                # another stream can still read it. An array that is not cached has one stream.
                size = self._lut_idx_bytes + uploaded.nbytes
                if len(self._lut_idx_cache) < _LUT_IDX_CACHE_ENTRIES and size <= _LUT_IDX_CACHE_BYTES:
                    self._lut_idx_cache[key] = new_entry
                    self._lut_idx_bytes = size
                return uploaded
        if isinstance(existing, _LutCacheEntry):
            with _thread_device(self.thr):
                self._ensure_lut_ready(existing)
            return existing.array
        return existing


class SignedIntegerEvaluator(_ClosableEvaluator, _EvaluatorLuts):
    """GPU evaluator executing signed-bit integer waves via batched ``bootstrap_lut``.

    Enforces the compositional L1 / radius noise budget before every PBS wave.

    Several host threads can use one evaluator, each with its own CUDA stream. The
    evaluator orders the use of its tables between streams. The caller orders the
    streams that produce and read a ciphertext. Use a batch from one host thread
    at a time.

    :py:meth:`close` or a ``with`` block releases the tables of the evaluator, not
    the cloud key. The evaluator still refers to the key.
    """

    def __init__(
            self,
            thr: Thread,
            cloud_key: VeylCloudKey,
            *,
            max_gain: int = DEFAULT_MAX_SIGNED_GAIN,
            memory_pool: GPUMemoryPool | None = None,
            allow_unaudited_params: bool = False):
        if not allow_unaudited_params:
            _check_integer_params(cloud_key.params)
        _check_cloud_key_loaded(cloud_key)
        import cupy

        self.thr = thr
        self.cloud_key = cloud_key
        self.params = cloud_key.params
        self.polynomial_degree = self.params.tgsw_params.tlwe_params.polynomial_degree
        self.signed_radius = signed_input_radius(self.polynomial_degree)
        self.max_gain = int(max_gain)
        if self.max_gain < 1:
            raise ValueError(f"max_gain must be >= 1, got {self.max_gain}")
        self.memory_pool = memory_pool
        self._cupy = cupy

        luts = _standard_signed_luts(self.polynomial_degree)
        self._lut_names = tuple(luts.keys())
        self._lut_index = {name: idx for idx, name in enumerate(self._lut_names)}
        host_table = numpy.ascontiguousarray(
            numpy.stack([luts[name] for name in self._lut_names], axis=0), dtype=Torus32)
        self._upload_luts(host_table)
        self.reset_stats()

    _context = None

    def batch(self) -> Batch:
        """Return a :py:class:`~veyl_tfhe.integer_batch.Batch` that records operations."""
        self._check_open()
        return Batch(self)

    def close(self) -> None:
        """Reject later operations, also of batches of this evaluator, and release its tables.

        The call does not wait for the GPU. The tables stay allocated until all submitted
        work that reads them has finished. Results, ``stats`` and the cloud key stay valid.
        More calls have no effect.

        Any host thread can call this. An operation or ``Batch.run`` that is active in
        another thread can finish its current wave, then raises ``RuntimeError``.
        """
        super().close()
        self._close_luts()

    def _check_open(self):
        super()._check_open()
        _check_context_open(self._context, self.thr)
        _check_cloud_key_loaded(getattr(self, 'cloud_key', None))

    def _rotation_widths(self):
        return _planner().rotation_widths(
            self.cloud_key.bootstrap_key, getattr(self.thr, 'device_id', None))

    def _bit_capacity(self):
        """Return the number of encrypted bits that fill half of the device memory.

        The keys and the inputs of a reduction need the rest.
        """
        from .nvidia._workspace import device_info
        device = device_info(getattr(self.thr, 'device_id', None) or 0)
        bit_bytes = 4 * (self.params.in_out_params.size + 2)
        return (device.total_global_mem if device else 1 << 32) // (2 * bit_bytes)

    def _ciphertext(self, arr: BitArray) -> LweSampleArray:
        ciphertext = arr.to_lwe()
        _check_lwe_params(self.params.in_out_params, ciphertext)
        if getattr(self.thr, 'nvidia_backend', False):
            expected = getattr(self.thr, 'device_id', None)
            for name in ('a', 'b', 'current_variances'):
                backing = getattr(ciphertext, name, None)
                if isinstance(backing, numpy.ndarray):
                    raise ValueError(
                        "Ciphertext arrays are in host memory, not on the GPU; "
                        "transfer x.dumps() with gpu.load_integer")
                dev = getattr(backing, 'device', None)
                if dev is not None and expected is not None and dev.id != expected:
                    raise ValueError(
                        f"Ciphertext arrays are on GPU {dev.id}, not on evaluator GPU {expected}")
        return ciphertext

    def unpack_bits(self, arr: BitArray) -> list[BitArray]:
        """Return the bits of integers, the lowest bit first."""
        self._check_open()
        _check_transport(arr)
        if arr.bit_width is None:
            raise ValueError("Cannot unpack a scalar BitArray without bit_width")
        ct = arr.to_lwe()
        lead = (slice(None),) * (len(ct.shape) - 1)
        return [
            BitArray(ct[lead + (k,)], arr.encoding, l1_norm=arr.l1_norm, bit_width=None)
            for k in range(arr.bit_width)
        ]

    def pack_bits(self, bits: Sequence[BitArray], *, signed: bool = False) -> BitArray:
        """Make integers from encrypted bits, the lowest bit first."""
        if not bits:
            raise ValueError("Cannot pack an empty sequence of bits")
        enc = bits[0].encoding
        if any(b.encoding is not enc for b in bits):
            raise ValueError("All bits packed into an integer must share one encoding")
        self._check_open()
        lwes = [self._ciphertext(b) for b in bits]
        with _thread_device(self.thr):
            ct = lwe_stack(lwes, axis=-1, xp=self._cupy)
        return BitArray(
            ct, enc, l1_norm=max(b.l1_norm for b in bits), bit_width=len(bits), signed=signed)

    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray:
        """Copy ``arr``, broadcast to ``shape`` if given."""
        self._check_open()
        src = self._ciphertext(arr)
        with _thread_device(self.thr):
            out = empty_ciphertext(
                self.thr, self.params, src.shape if shape is None else shape,
                memory_pool=self.memory_pool)
            lwe_copy(self.thr, out, src)
        return replace(arr, data=out)

    def negate_bit(self, arr: BitArray) -> BitArray:
        """Return NOT of each bit."""
        self._check_open()
        src = self._ciphertext(arr)
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, src.shape, memory_pool=self.memory_pool)
            lwe_negate(self.thr, out, src)
        return replace(arr, data=out)

    def trivial_constant(
            self,
            value: Bits,
            shape: tuple[int, ...],
            *,
            encoding: Encoding | str = Encoding.SIGNED,
            bit_width: int | None = None,
            signed: bool = False) -> BitArray:
        """Wrap public bits as noiseless ciphertexts of the given ``shape``."""
        self._check_open()
        enc = _as_encoding(encoding)
        phases = encode_bits_t32(value, enc)
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, shape, memory_pool=self.memory_pool)
            if phases.ndim:
                lwe_noiseless_trivial(self.thr, out, self.thr.to_device(phases))
            else:
                lwe_noiseless_trivial_constant(self.thr, out, phases[()])
        return BitArray(out, enc, l1_norm=0, bit_width=bit_width, signed=signed)

    def linear_comb(
            self,
            terms: Sequence[tuple[int, BitArray]],
            *,
            constant_t32: int = 0,
            decision_radius: float | None = None) -> _LinearExpr:
        self._check_open()
        if not terms:
            raise ValueError("linear_comb requires at least one term")
        shape = numpy.broadcast_shapes(*(t.shape for _, t in terms))
        terms = [(int(coeff), src, self._ciphertext(src)) for coeff, src in terms]
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, shape, memory_pool=self.memory_pool)
            const_val = _wrap_i32(constant_t32)
            start_idx = 0
            if (len(terms) >= 2 and getattr(self.thr, 'nvidia_backend', False)
                    and abs(terms[0][0]) in (1, 2) and abs(terms[1][0]) in (1, 2)
                    and env_flag_enabled('VEYL_NVIDIA_FUSED_GATE_PHASES')
                    and out.b.size <= _planner().linear_lane_limit(
                        out.params.size, getattr(self.thr, 'device_id', None))):
                (p, _, left), (q, _, right) = terms[:2]
                _lwe_linear_pair(out, left, right, const_val, (p, q))
                start_idx = 2
            elif constant_t32 != 0:
                lwe_noiseless_trivial_constant(self.thr, out, const_val)
            else:
                coeff0, src0, lwe0 = terms[0]
                if coeff0 == 1 and src0.shape == shape:
                    lwe_copy(self.thr, out, lwe0)
                    start_idx = 1
                elif coeff0 == -1 and src0.shape == shape:
                    lwe_negate(self.thr, out, lwe0)
                    start_idx = 1
                else:
                    lwe_noiseless_trivial_constant(self.thr, out, Torus32(0))

            for c, _, lwe in terms[start_idx:]:
                if c == 1:
                    lwe_add_to(self.thr, out, lwe)
                elif c == -1:
                    lwe_sub_to(self.thr, out, lwe)
                elif c > 0:
                    lwe_add_mul_to(self.thr, out, c, lwe)
                elif c < 0:
                    lwe_sub_mul_to(self.thr, out, -c, lwe)

        l1 = sum(abs(coeff) * src.l1_norm for coeff, src, _ in terms)
        radius = self.signed_radius if decision_radius is None else float(decision_radius)
        return _LinearExpr(out, l1_norm=l1, decision_radius=radius)

    def pbs_wave(self, items: Sequence[tuple[_LinearExpr, str]]) -> list[BitArray]:
        self._check_open()
        if not items:
            return []
        checked = []
        for expr, lut_name in items:
            gain, ratio = _validate_pre_pbs_budget(
                expr, lut_name, signed_radius=self.signed_radius, max_gain=self.max_gain)
            self._record_maxima(gain, ratio)
            checked.append((gain, ratio))

        outputs = self._bootstrap_wave([(expr.data, name) for expr, name in items], checked)
        return [
            BitArray(out, Encoding.BOOLEAN if name.endswith('_b') else Encoding.SIGNED,
                     l1_norm=1, bit_width=None)
            for out, (_, name) in zip(outputs, items)]


# ---------------------------------------------------------------------------
# Types for the annotations of the operations
# ---------------------------------------------------------------------------


class Evaluator(Protocol):
    """The methods that the operations call. Each evaluator and each batch has them."""

    signed_radius: float

    def _bit_capacity(self) -> int: ...
    def _rotation_widths(self) -> tuple[int, int]: ...
    def linear_comb(
        self, terms: Sequence[tuple[int, BitArray]], *, constant_t32: int = 0,
        decision_radius: float | None = None) -> _LinearExpr: ...
    def pbs_wave(self, items: Sequence[tuple[_LinearExpr, str]]) -> list[BitArray]: ...
    def unpack_bits(self, arr: BitArray) -> list[BitArray]: ...
    def pack_bits(self, bits: Sequence[BitArray], *, signed: bool = False) -> BitArray: ...
    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray: ...
    def negate_bit(self, arr: BitArray) -> BitArray: ...
    def trivial_constant(
        self, value: Bits, shape: tuple[int, ...], *, encoding: Encoding | str = Encoding.SIGNED,
        bit_width: int | None = None, signed: bool = False) -> BitArray: ...


# Public integers, or public booleans for single-bit arrays.
Public = Union[Integers, numpy.bool_, NDArray[numpy.bool_], Sequence[numpy.bool_]]
_Mode = Literal['auto', 'tree', 'ripple']

# Each decorator returns its function unchanged. Its type requires one encrypted operand.


class _Arithmetic(Protocol):
    @overload
    def __call__(
        self, ev: Evaluator, a: BitArray, b: BitArray | Integers, *,
        output_encoding: Encoding | str = ...) -> BitArray: ...
    @overload
    def __call__(
        self, ev: Evaluator, a: Integers, b: BitArray, *,
        output_encoding: Encoding | str = ...) -> BitArray: ...


def _arithmetic(function: Callable[..., BitArray]) -> _Arithmetic:
    return typing_cast(_Arithmetic, function)


class _Comparison(Protocol):
    @overload
    def __call__(
        self, ev: Evaluator, a: BitArray, b: BitArray | Integers, *, mode: _Mode = ...,
        output_encoding: Encoding | str = ...) -> BitArray: ...
    @overload
    def __call__(
        self, ev: Evaluator, a: Integers, b: BitArray, *, mode: _Mode = ...,
        output_encoding: Encoding | str = ...) -> BitArray: ...


def _comparison(function: Callable[..., BitArray]) -> _Comparison:
    return typing_cast(_Comparison, function)


class _Bitwise(Protocol):
    @overload
    def __call__(
        self, ev: Evaluator, a: BitArray, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = ...) -> BitArray: ...
    @overload
    def __call__(
        self, ev: Evaluator, a: Public, b: BitArray, *,
        output_encoding: Encoding | str | None = ...) -> BitArray: ...


def _bitwise(function: Callable[..., BitArray]) -> _Bitwise:
    return typing_cast(_Bitwise, function)


# ---------------------------------------------------------------------------
# Encoding conversion & bitwise gates (all 16 2-input + NOT + 3-input AND3/OR3)
# ---------------------------------------------------------------------------


def to_encoding(ev: Evaluator, arr: BitArray, encoding: Encoding | str) -> BitArray:
    """Convert ``arr`` to ``encoding`` via a single batched sign PBS (no-op if unchanged)."""
    enc = _as_encoding(encoding)
    if arr.encoding is enc:
        if getattr(arr.data, 'batch', ev) is not ev:
            raise ValueError(f"to_encoding: {_RECORDED_ERROR}")
        return arr
    radius = 0.125 if arr.encoding is Encoding.BOOLEAN else ev.signed_radius
    lut = _lut_name('sign', enc)
    if arr.bit_width is None:
        expr = ev.linear_comb([(1, arr)], decision_radius=radius)
        (res,) = ev.pbs_wave([(expr, lut)])
        return res
    bits = ev.unpack_bits(arr)
    items = [(ev.linear_comb([(1, b)], decision_radius=radius), lut) for b in bits]
    return ev.pack_bits(ev.pbs_wave(items), signed=arr.signed)


def bitwise_not(
        ev: Evaluator, a: BitArray, *, output_encoding: Encoding | str | None = None) -> BitArray:
    """Bitwise NOT. Zero PBS when ``output_encoding`` matches ``a.encoding``."""
    out_enc = a.encoding if output_encoding is None else _as_encoding(output_encoding)
    neg = ev.negate_bit(a)
    if out_enc is a.encoding:
        return neg
    return to_encoding(ev, neg, out_enc)


# 8 bootstrapped threshold gates: (coeff_a, coeff_b, sign_of_threshold_constant)
# For (S, S): constant = sign * SIGNED_THETA (radius 341/4096, gain 4).
# For (B, B): constant = sign * BOOLEAN_MU (radius 1/8, gain 4).
# For (B, S) or (S, B): constant = sign * BOOLEAN_MU (radius 341/4096, gain 4).
_THRESHOLD_GATES: dict[str, tuple[int, int, int]] = {
    'and': (1, 1, -1),
    'nand': (-1, -1, 1),
    'or': (1, 1, 1),
    'nor': (-1, -1, -1),
    'andny': (-1, 1, -1),
    'andyn': (1, -1, -1),
    'orny': (-1, 1, 1),
    'oryn': (1, -1, 1),
}

_ZERO_PBS_GATES = ('false', 'true', 'a', 'not_a', 'b', 'not_b')
_PARITY_GATES = ('xor', 'xnor')

ALL_TWO_INPUT_GATES: tuple[str, ...] = (
    _ZERO_PBS_GATES + tuple(_THRESHOLD_GATES.keys()) + _PARITY_GATES
)


def _two_input_expr_and_lut(
        ev, gate: str, a: BitArray, b: BitArray, out_enc: Encoding) -> tuple[_LinearExpr, str]:
    """Build the zero-conversion pre-PBS expression and LUT name for any bootstrapped 2-input gate."""
    ea, eb = a.encoding, b.encoding
    if gate in _THRESHOLD_GATES:
        ca, cb, csign = _THRESHOLD_GATES[gate]
        if ea is Encoding.SIGNED and eb is Encoding.SIGNED:
            const = csign * SIGNED_THETA
            radius = ev.signed_radius
        elif ea is Encoding.BOOLEAN and eb is Encoding.BOOLEAN:
            const = csign * BOOLEAN_MU
            radius = 0.125
        else:
            # Mixed (B, S) or (S, B): shifting by +/- 1/8 centers the two boundary
            # states at +/- 1/12 (distance 1/12 from 0, outer state at +/- 1/3).
            const = csign * BOOLEAN_MU
            radius = ev.signed_radius
        expr = ev.linear_comb([(ca, a), (cb, b)], constant_t32=const, decision_radius=radius)
        return expr, _lut_name('sign', out_enc)

    if gate in _PARITY_GATES:
        is_xnor = (gate == 'xnor')
        if ea is Encoding.SIGNED and eb is Encoding.SIGNED:
            const = SIGNED_THETA if is_xnor else -SIGNED_THETA
            expr = ev.linear_comb([(1, a), (1, b)], constant_t32=const, decision_radius=ev.signed_radius)
            return expr, _lut_name('parity', out_enc)
        if ea is Encoding.BOOLEAN and eb is Encoding.BOOLEAN:
            if is_xnor:
                expr = ev.linear_comb(
                    [(-2, a), (-2, b)], constant_t32=-QUARTER_T32, decision_radius=0.25)
            else:
                expr = ev.linear_comb(
                    [(2, a), (2, b)], constant_t32=QUARTER_T32, decision_radius=0.25)
            return expr, _lut_name('sign', out_enc)
        # Mixed (B, S) or (S, B): 2*B + 3*S aligns both amplitudes to +/- 1/4!
        # Adding +1/4 gives XOR; adding -1/4 gives XNOR (radius 1/4, gain 25).
        ca = 2 if ea is Encoding.BOOLEAN else 3
        cb = 2 if eb is Encoding.BOOLEAN else 3
        const = -QUARTER_T32 if is_xnor else QUARTER_T32
        expr = ev.linear_comb(
            [(ca, a), (cb, b)], constant_t32=const, decision_radius=MIXED_QUARTER_RADIUS)
        return expr, _lut_name('sign', out_enc)

    raise ValueError(f"Unsupported bootstrapped gate {gate!r}")


def constant(
        ev: Evaluator, values: Integers, bit_width: int, *, signed: bool = False,
        encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Wrap public integers as noiseless ciphertexts. The evaluator can read them.

    Raise ``ValueError`` for integers outside the range of the type, as :py:func:`encrypt_integer`.
    """
    bits = _split_integers(values, bit_width, signed)
    return ev.trivial_constant(bits, bits.shape, encoding=encoding, bit_width=bit_width, signed=signed)


def constant_uint(
        ev: Evaluator, values: Integers, bit_width: int, *,
        encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Wrap public unsigned integers as noiseless ciphertexts. The evaluator can read them.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    return constant(ev, values, bit_width, encoding=encoding)


def _public_bits(value, bit_width: int | None, signed: bool) -> numpy.ndarray:
    """Return the bits of public integers, or public booleans if ``bit_width`` is ``None``."""
    if bit_width is not None:
        return _split_integers(value, bit_width, signed)
    _validate_plaintext(value)
    bits = numpy.asarray(value)
    if bits.size and bits.dtype != numpy.bool_:
        raise ValueError("Public operands of single-bit arrays must be booleans")
    return bits


def _single_public_operand(a, b, *, require_integer: bool = False):
    """Return ``(x, bits, public_first)`` if one operand is one public value for all of ``x``.

    A value whose axes would change the batch shape of ``x`` does not count.

    Its bits then select the circuit, so they need no bootstraps. Return ``None`` for
    other operands. They use the circuits for two ciphertexts.
    """
    for x, value, public_first in ((a, b, False), (b, a, True)):
        if isinstance(x, BitArray) and not isinstance(value, BitArray):
            if require_integer and x.bit_width is None:
                return None
            bits = _public_bits(value, x.bit_width, x.signed)
            shape = bits.shape if x.bit_width is None else bits.shape[:-1]
            if math.prod(shape) == 1 and len(shape) <= len(x.batch_shape):
                return x, bits.ravel().tolist(), public_first
    return None


def _check_recorded(ev: Evaluator, *operands: object) -> None:
    for x in operands:
        if isinstance(x, BitArray) and getattr(x.data, 'batch', ev) is not ev:
            raise ValueError(_RECORDED_ERROR)


def _check_same_type(encrypted: Sequence[BitArray]) -> tuple[int | None, Encoding, bool]:
    width, encoding, signed = encrypted[0].bit_width, encrypted[0].encoding, encrypted[0].signed
    for x in encrypted[1:]:
        if x.signed != signed and None not in (width, x.bit_width):
            raise ValueError("Cannot mix signed and unsigned integers; use cast to convert one of them")
        if x.bit_width != width:
            if width is None or x.bit_width is None:
                raise ValueError(
                    "Cannot mix a single bit and an integer. "
                    "Use ev.pack_bits([flag]) to make a one-bit integer.")
            raise ValueError(
                f"Mismatched bit_width: {width} vs {x.bit_width}. "
                "Use integer.cast to match widths.")
    return width, encoding, signed


def _align_operands(ev, *operands, require_integer: bool = False) -> tuple[BitArray, ...]:
    """Convert public operands to constants and broadcast all operands to one shape."""
    _check_transport(operands)
    encrypted = [x for x in operands if isinstance(x, BitArray)]
    if not encrypted:
        raise TypeError("At least one operand must be a BitArray")
    width, encoding, signed = _check_same_type(encrypted)
    if require_integer and width is None:
        raise ValueError("Integer operations require BitArray operands with bit_width >= 1")
    _check_operands(ev, *encrypted)

    prepared = [x if isinstance(x, BitArray) else _public_bits(x, width, signed) for x in operands]
    try:
        shape = numpy.broadcast_shapes(*(x.shape for x in prepared))
    except ValueError:
        shapes = ' vs '.join(
            str(x.batch_shape if isinstance(x, BitArray) else (x.shape[:-1] if width is not None else x.shape))
            for x in prepared)
        raise ValueError(f"Mismatched shapes: {shapes}") from None

    def materialize(item):
        if not isinstance(item, BitArray):
            item = ev.trivial_constant(item, item.shape, encoding=encoding, bit_width=width, signed=signed)
        return item if item.shape == shape else ev.copy_bit(item, shape)

    return tuple(materialize(x) for x in prepared)


def _gate_value(gate: str, a: bool, b: bool) -> bool:
    if gate in _THRESHOLD_GATES:
        ca, cb, constant = _THRESHOLD_GATES[gate]
        return ca * (1 if a else -1) + cb * (1 if b else -1) + constant > 0
    return {'false': False, 'true': True, 'a': a, 'not_a': not a, 'b': b, 'not_b': not b,
            'xor': a != b, 'xnor': a == b}[gate]


def _is_unit_signed(x: BitArray) -> bool:
    return x.encoding is Encoding.SIGNED and x.l1_norm <= 1


# A term is a public bit or a pair (1 or -1, encrypted bit), where -1 means NOT.


def _refresh_item(ev, term, out_enc: Encoding) -> tuple[_LinearExpr, str]:
    """Bootstrap an encrypted term of any encoding to a bit of ``out_enc`` with unit noise."""
    radius = 0.125 if term[1].encoding is Encoding.BOOLEAN else ev.signed_radius
    return ev.linear_comb([term], decision_radius=radius), _lut_name('sign', out_enc)


def _term_bits(ev, terms, batch_shape, out_enc: Encoding) -> list[BitArray]:
    """Return new encrypted bits. Terms of another encoding share one wave."""
    converted = iter(ev.pbs_wave([
        _refresh_item(ev, term, out_enc) for term in terms
        if not isinstance(term, bool) and term[1].encoding is not out_enc]))
    bits = []
    for term in terms:
        if isinstance(term, bool):
            bits.append(ev.trivial_constant(term, batch_shape, encoding=out_enc))
        elif term[1].encoding is not out_enc:
            bits.append(next(converted))
        else:
            bits.append(ev.copy_bit(term[1]) if term[0] > 0 else ev.negate_bit(term[1]))
    return bits


def _unit_signed(ev, x: BitArray) -> BitArray:
    """Return the integer ``x`` itself if its bits are signed with unit noise, else refresh them."""
    if _is_unit_signed(x):
        return x
    return ev.pack_bits(ev.pbs_wave([
        _refresh_item(ev, (1, bit), Encoding.SIGNED) for bit in ev.unpack_bits(x)]), signed=x.signed)


def _bitwise_public(ev, gate, x, bits, public_first, out_enc) -> BitArray:
    """Each output bit is 0, 1, the input bit or its complement."""
    terms = []
    for bit, public in zip(_bit_list(ev, x), bits):
        zero, one = (_gate_value(gate, *((public, v) if public_first else (v, public)))
                     for v in (False, True))
        terms.append(zero if zero is one else (1 if one else -1, bit))
    results = _term_bits(ev, terms, x.batch_shape, out_enc)
    return results[0] if x.bit_width is None else ev.pack_bits(results, signed=x.signed)


@overload
def bitwise_gate(
    ev: Evaluator, gate: str, a: BitArray, b: BitArray | Public, *,
    output_encoding: Encoding | str | None = ...) -> BitArray: ...
@overload
def bitwise_gate(
    ev: Evaluator, gate: str, a: Public, b: BitArray, *,
    output_encoding: Encoding | str | None = ...) -> BitArray: ...
def bitwise_gate(
        ev: Evaluator,
        gate: str,
        a: BitArray | Public,
        b: BitArray | Public,
        *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """Evaluate any of the 16 two-input bitwise Boolean gates with zero input conversion.

    A public scalar needs no PBS if ``output_encoding`` is the
    encoding of the ciphertext and its ``l1_norm`` is at most 1.
    """
    name = gate.lower()
    _check_recorded(ev, a, b)
    if name not in ALL_TWO_INPUT_GATES:
        raise ValueError(
            f"Unknown two-input gate {gate!r}; expected one of {ALL_TWO_INPUT_GATES}")
    public = _single_public_operand(a, b)
    if public is not None and public[0].l1_norm <= 1:
        x = public[0]
        return _bitwise_public(
            ev, name, *public,
            x.encoding if output_encoding is None else _as_encoding(output_encoding))
    a, b = _align_operands(ev, a, b)

    if output_encoding is None:
        out_enc = (
            Encoding.BOOLEAN
            if (a.encoding is Encoding.BOOLEAN and b.encoding is Encoding.BOOLEAN)
            else Encoding.SIGNED)
    else:
        out_enc = _as_encoding(output_encoding)

    if name == 'false':
        return ev.trivial_constant(
            False, a.shape, encoding=out_enc, bit_width=a.bit_width, signed=a.signed)
    if name == 'true':
        return ev.trivial_constant(
            True, a.shape, encoding=out_enc, bit_width=a.bit_width, signed=a.signed)
    if name == 'a':
        return ev.copy_bit(a) if a.encoding is out_enc else to_encoding(ev, a, out_enc)
    if name == 'not_a':
        return bitwise_not(ev, a, output_encoding=out_enc)
    if name == 'b':
        return ev.copy_bit(b) if b.encoding is out_enc else to_encoding(ev, b, out_enc)
    if name == 'not_b':
        return bitwise_not(ev, b, output_encoding=out_enc)

    if a.bit_width is None:
        expr, lut = _two_input_expr_and_lut(ev, name, a, b, out_enc)
        (res,) = ev.pbs_wave([(expr, lut)])
        return res

    a_bits = ev.unpack_bits(a)
    b_bits = ev.unpack_bits(b)
    wave_items = [_two_input_expr_and_lut(ev, name, ai, bi, out_enc) for ai, bi in zip(a_bits, b_bits)]
    return ev.pack_bits(ev.pbs_wave(wave_items), signed=a.signed)


@_bitwise
def bitwise_and(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a and b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'and', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_nand(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``not (a and b)`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'nand', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_or(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a or b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'or', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_nor(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``not (a or b)`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'nor', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_xor(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a != b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'xor', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_xnor(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a == b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'xnor', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_andny(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``(not a) and b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'andny', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_andyn(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a and (not b)`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'andyn', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_orny(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``(not a) or b`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'orny', a, b, output_encoding=output_encoding)


@_bitwise
def bitwise_oryn(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``a or (not b)`` for each bit. See :py:func:`bitwise_gate`."""
    return bitwise_gate(ev, 'oryn', a, b, output_encoding=output_encoding)


def _three_input_threshold(
        ev,
        a: BitArray,
        b: BitArray,
        c: BitArray,
        *,
        const_theta_mult: int,
        output_encoding: Encoding | str) -> BitArray:
    a, b, c = _align_operands(ev, a, b, c)
    out_enc = _as_encoding(output_encoding)
    columns = [_bit_list(ev, x) for x in (a, b, c)]
    conversions = [bits for bits in columns if bits[0].encoding is Encoding.BOOLEAN]
    if conversions:
        converted = iter(ev.pbs_wave([
            (ev.linear_comb([(1, bit)], decision_radius=0.125), 'sign_s')
            for bits in conversions for bit in bits]))
        for bits in conversions:
            bits[:] = [next(converted) for _ in bits]

    const = const_theta_mult * SIGNED_THETA
    lut = _lut_name('sign', out_enc)
    results = ev.pbs_wave([
        (ev.linear_comb([(1, ai), (1, bi), (1, ci)], constant_t32=const), lut)
        for ai, bi, ci in zip(*columns)])
    return results[0] if a.bit_width is None else ev.pack_bits(results, signed=a.signed)


def bitwise_and3(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, c: BitArray | Public, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """3-input AND in 1 PBS (gain 9, radius 341/4096) on signed-bit operands."""
    return _three_input_threshold(ev, a, b, c, const_theta_mult=-2, output_encoding=output_encoding)


def bitwise_or3(
        ev: Evaluator, a: BitArray | Public, b: BitArray | Public, c: BitArray | Public, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """3-input OR in 1 PBS (gain 9, radius 341/4096) on signed-bit operands."""
    return _three_input_threshold(ev, a, b, c, const_theta_mult=2, output_encoding=output_encoding)


# ---------------------------------------------------------------------------
# Signed-bit integer circuits: add, sub, lt, le, eq, mul (Dadda & ripple CSA)
# ---------------------------------------------------------------------------


def _integer_operands(ev, a, b) -> tuple[BitArray, BitArray]:
    a, b = _align_operands(ev, a, b, require_integer=True)
    return a, b


def _bit_list(ev, arr: BitArray) -> list[BitArray]:
    return [arr] if arr.bit_width is None else ev.unpack_bits(arr)


def _ripple_operands(ev: Evaluator, a: BitArray, b: BitArray) -> tuple[BitArray, BitArray]:
    # Refresh noisy Boolean inputs together before adding a carry.
    operands = [a, b]
    refresh = [i for i, x in enumerate(operands)
               if x.encoding is Encoding.BOOLEAN and x.l1_norm > 1]
    if refresh:
        bits = ev.pbs_wave([
            (ev.linear_comb([(1, bit)], decision_radius=0.125), 'sign_s')
            for i in refresh for bit in _bit_list(ev, operands[i])])
        for i in refresh:
            if a.bit_width is None:
                operands[i] = bits.pop(0)
            else:
                operands[i] = ev.pack_bits(bits[:a.bit_width], signed=a.signed)
                bits = bits[a.bit_width:]
    return operands[0], operands[1]


def _widths_steps(widths, lanes: int, sms: int, small: int) -> float:
    """Device rotation steps for wave widths (total rotations when ``sms <= 1``)."""
    if sms <= 1:
        return float(sum(lanes * w for w in widths))
    return sum(0.5 if lanes * w <= small else math.ceil(lanes * w / sms) for w in widths if w)


def _prefix_can_gain(lanes: int, sms: int, small: int) -> bool:
    """Return True when extra prefix rotations can mathematically save device steps over ripple."""
    if not 0 < lanes < sms:
        return False
    ripple_step = 0.5 if 2 * lanes <= small else math.ceil(2 * lanes / sms)
    return 2 * lanes / sms < ripple_step


@lru_cache(maxsize=64)
def _prefix_partitions(n: int) -> tuple[tuple[int, ...], ...]:
    """Candidate carry-block partitions of ``n`` bits."""
    found = {(1,) * n}
    for lead in range(min(n, 5)):
        for blocks in range(1, min(n - lead, 12) + 1):
            for growth in (0, 1):
                rest = n - lead - growth * blocks * (blocks - 1) // 2
                if rest < blocks:
                    break
                base, more = divmod(rest, blocks)
                found.add((1,) * lead + tuple(
                    base + growth * i + (i >= blocks - more) for i in range(blocks)))
    return tuple(sorted(found))


def _prefix_fold(terms, *, symbolic: bool = False):
    """Fold a majority of three terms when two are bools or identical encrypted terms."""
    known = _fold_majority(terms)
    if known is not None:
        return known
    a, b, c = terms
    for x, y in ((a, b), (a, c), (b, c)):
        if not isinstance(x, bool) and not isinstance(y, bool) and (
                (x == y) if symbolic else (x[0] == y[0] and x[1] is y[1])):
            return x
    return None


@lru_cache(maxsize=256)
def _prefix_build_waves(blocks: tuple[int, ...], fast: bool):
    """Build carry-plan waves for ``blocks`` as ``('r', j, i)`` and ``('g', i, k, j)`` tasks."""
    ready: dict[tuple[Any, ...], int] = {('r', 0): 0}
    waves: list[list[tuple[Any, ...]]] = []

    def put(task, deps, out):
        level = max((ready[d] for d in deps if d in ready), default=0)
        waves.extend([] for _ in range(level + 1 - len(waves)))
        waves[level].append(task)
        ready[out] = level + 1

    start = 0
    for size in blocks:
        end = start + size

        def span(i, j):
            if j - i == 1 or ('g', i, j) in ready:
                return
            k = i + (1 << ((j - i - 1).bit_length() - 1)) if fast else j - 1
            span(i, k)
            span(k, j)
            put(('g', i, k, j), [('g', i, k), ('g', k, j)], ('g', i, j))

        for j in range(start + 1, end + 1):
            span(start, j)
            put(('r', j, start), [('r', start), ('g', start, j)], ('r', j))
        start = end
    return tuple(tuple(w) for w in waves)


def _prefix_simulate_widths(sym_pairs, r0_sym, sym_last, waves, convert_folded: bool) -> tuple[int, ...]:
    """Return exact unfolded PBS widths per wave for symbolic inputs."""
    n, nxt, count = len(sym_pairs), 0, 0
    r = {0: r0_sym}
    g = {(i, i + 1): p for i, p in enumerate(sym_pairs)}
    done: set[int] = set()
    widths: list[int] = []

    def sim(terms):
        nonlocal count, nxt
        val = _prefix_fold(terms, symbolic=True)
        if val is None:
            count += 1
            nxt += 1
            return ('v', nxt)
        return val

    for wave in (*waves, ()):
        count = 0
        updates: list[tuple[Any, ...]] = []
        for task in wave:
            if task[0] == 'r':
                _, j, i = task
                updates.append(('r', j, sim((*g[i, j], r[i]))))
            else:
                _, i, k, j = task
                low, high = g[i, k], g[k, j]
                updates.append(('g', i, j, (sim((*high, low[0])), sim((*high, low[1])))))
        for i in range(n):
            if i in r and i not in done:
                done.add(i)
                enc = [t for t in (*sym_last[i], r[i]) if not isinstance(t, bool)]
                count += len(enc) > 1 or (len(enc) == 1 and convert_folded)
        if count:
            widths.append(count)
        for upd in updates:
            if upd[0] == 'r':
                r[upd[1]] = upd[2]
            else:
                g[upd[1], upd[2]] = upd[3]
    return tuple(widths)


@lru_cache(maxsize=256)
def _carry_plan_cached(
        sym_pairs, r0_sym, sym_last, lanes: int, sms: int, small: int,
        convert_folded: bool = False):
    count = len(sym_pairs) - 1
    return min(
        ((waves, _prefix_simulate_widths(sym_pairs, r0_sym, sym_last, waves, convert_folded))
         for blocks in _prefix_partitions(count) for fast in (False, True)
         for waves in (_prefix_build_waves(blocks, fast),)),
        key=lambda item: (_widths_steps(item[1], lanes, sms, small), len(item[1]), sum(item[1])))


def _carry_plan(
        sym_pairs, r0_sym, sym_last, lanes: int, sms: int, small: int,
        convert_folded: bool = False):
    """Select carry waves minimizing device rotation steps, then wave count, then rotations."""
    count = len(sym_pairs) - 1
    if count <= 0:
        return (), _prefix_simulate_widths(sym_pairs, r0_sym, sym_last, (), convert_folded)
    has_public = any(isinstance(a, bool) or isinstance(b, bool) for a, b in sym_pairs)
    if not 0 < lanes < sms or (not has_public and not _prefix_can_gain(lanes, sms, small)):
        ripple = _prefix_build_waves((1,) * count, False)
        return ripple, _prefix_simulate_widths(sym_pairs, r0_sym, sym_last, ripple, convert_folded)
    return _carry_plan_cached(sym_pairs, r0_sym, sym_last, lanes, sms, small, convert_folded)


def _prefix_eval(ev, pairs, r0, last, batch_shape, out_enc: Encoding, plan) -> list[BitArray]:
    """Evaluate carries ``r_{i+1} = majority(*pairs[i], r_i)`` and sums ``parity(*last[i], r_i)``."""
    n = len(pairs)
    r: dict[int, Any] = {0: r0}
    g: dict[tuple[int, int], tuple[Any, Any]] = {(i, i + 1): p for i, p in enumerate(pairs)}
    out: dict[int, BitArray] = {}
    for wave in (*plan, ()):
        triples = []
        for task in wave:
            if task[0] == 'r':
                _, j, i = task
                triples.append((*g[i, j], r[i]))
            else:
                _, i, k, j = task
                low, high = g[i, k], g[k, j]
                triples += [(*high, low[0]), (*high, low[1])]
        sums = [i for i in range(n) if i in r and i not in out]
        known = [_prefix_fold(t) for t in triples]
        items = [
            (ev.linear_comb(
                [t for t in terms if not isinstance(t, bool)],
                constant_t32=sum(1 if t else -1 for t in terms if isinstance(t, bool)) * SIGNED_THETA),
             'sign_s')
            for terms, value in zip(triples, known) if value is None]
        folded: dict[int, BitArray] = {}
        for i in sums:
            terms = [*last[i], r[i]]
            enc = [t for t in terms if not isinstance(t, bool)]
            flip = sum(1 for t in terms if isinstance(t, bool) and t) % 2 == 1
            if not enc:
                folded[i] = ev.trivial_constant(flip, batch_shape, encoding=out_enc)
            elif len(enc) == 1 and enc[0][1].encoding is out_enc:
                sign, bit = enc[0]
                folded[i] = ev.negate_bit(bit) if (sign < 0) != flip else ev.copy_bit(bit)
            else:
                constant = (1 if flip else -1) * (1 if len(enc) % 2 == 0 else 0)
                if len(enc) % 2 and flip:
                    enc[0] = (-enc[0][0], enc[0][1])
                items.append((ev.linear_comb(enc, constant_t32=constant * SIGNED_THETA),
                              _lut_name('parity' if len(enc) > 1 else 'sign', out_enc)))
        res = iter(ev.pbs_wave(items))
        vals = iter([(1, next(res)) if v is None else v for v in known])
        for i in sums:
            out[i] = folded[i] if i in folded else next(res)
        for task in wave:
            if task[0] == 'r':
                r[task[1]] = next(vals)
            else:
                g[task[1], task[3]] = (next(vals), next(vals))
    return [out[i] for i in range(n)]


def _add_sub_core(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        subtract: bool,
        output_encoding: Encoding | str) -> BitArray:
    out_enc = _as_encoding(output_encoding)
    sms, small = ev._rotation_widths()
    convert_folded = out_enc is not Encoding.SIGNED

    _check_transport((a, b))
    public = None if isinstance(ev, Batch) else _single_public_operand(a, b, require_integer=True)
    if public is not None:
        x, pub_bits, public_first = public
        _check_operands(ev, x)
        K = x.bit_width
        assert K is not None
        eff_pub = [(not bit) if (subtract and not public_first) else bit for bit in pub_bits]
        sym_pairs = tuple((bit, ('x', i)) if public_first else (('x', i), bit)
                          for i, bit in enumerate(eff_pub))
        plan, widths = _carry_plan(
            sym_pairs, subtract, sym_pairs, max(1, x.lanes), sms, small, convert_folded)
        use_prefix = _is_unit_signed(x)
        if not use_prefix and 0 < x.lanes < sms and K >= 2:
            ripple_w = ((K,) if x.encoding is Encoding.BOOLEAN and x.l1_norm > 1 else ()) + (2,) * (K - 1) + (1,)
            use_prefix = _widths_steps((K,) + widths, x.lanes, sms, small) < _widths_steps(ripple_w, x.lanes, sms, small)
        if use_prefix:
            x_unit = _unit_signed(ev, x)
            x_terms = [(-1 if (subtract and public_first) else 1, bit) for bit in ev.unpack_bits(x_unit)]
            pairs = list(zip(eff_pub, x_terms) if public_first else zip(x_terms, eff_pub))
            return ev.pack_bits(
                _prefix_eval(ev, pairs, subtract, pairs, x.batch_shape, out_enc, plan), signed=x.signed)

    a, b = _integer_operands(ev, a, b)
    K = a.bit_width
    assert K is not None
    if _prefix_can_gain(a.lanes, sms, small) and K >= 2:
        sym_pairs = tuple((('a', i), ('b', i)) for i in range(K))
        plan, widths = _carry_plan(sym_pairs, subtract, sym_pairs, a.lanes, sms, small, convert_folded)
        if plan and len(widths) < K:
            ripple_ref = sum(K for x in (a, b) if x.encoding is Encoding.BOOLEAN and x.l1_norm > 1)
            prefix_ref = (
                (0 if _is_unit_signed(a) else K) if a is b
                else sum(K for x in (a, b) if not _is_unit_signed(x)))
            ripple_w = ((ripple_ref,) if ripple_ref else ()) + (2,) * (K - 1) + (1,)
            prefix_w = ((prefix_ref,) if prefix_ref else ()) + widths
            if _widths_steps(prefix_w, a.lanes, sms, small) < _widths_steps(ripple_w, a.lanes, sms, small):
                if prefix_ref:
                    a, b = _unit_signed_pair(ev, a, b)
                b_sign = -1 if subtract else 1
                pairs = [((1, ai), (b_sign, bi)) for ai, bi in zip(ev.unpack_bits(a), ev.unpack_bits(b))]
                return ev.pack_bits(
                    _prefix_eval(ev, pairs, subtract, pairs, a.batch_shape, out_enc, plan), signed=a.signed)

    a, b = _ripple_operands(ev, a, b)
    a_bits, b_bits = ev.unpack_bits(a), ev.unpack_bits(b)
    b_sign = -1 if subtract else 1
    if K == 1:
        expr, lut = _two_input_expr_and_lut(ev, 'xor', a_bits[0], b_bits[0], out_enc)
        return ev.pack_bits(ev.pbs_wave([(expr, lut)]), signed=a.signed)

    out_bits: list[BitArray] = []
    if Encoding.BOOLEAN in (a.encoding, b.encoding):
        # Every three-input stage uses two Boolean amplitudes and one signed.
        # Their majority has signed radius. Scaling B by 2 and S by 3
        # aligns parity at +/-1/4 (within one Torus32 unit), with L1 <= 7
        # on fresh inputs. Both sum and carry still pass the per-LUT guard.
        carry_enc = Encoding.SIGNED if a.encoding is b.encoding else Encoding.BOOLEAN
        sum0 = _two_input_expr_and_lut(ev, 'xor', a_bits[0], b_bits[0], out_enc)
        carry0 = _two_input_expr_and_lut(
            ev, 'oryn' if subtract else 'and', a_bits[0], b_bits[0], carry_enc)
        r0, carry = ev.pbs_wave([sum0, carry0])
        out_bits.append(r0)
        ca, cb, cc = (2 if enc is Encoding.BOOLEAN else 3
                      for enc in (a.encoding, b.encoding, carry_enc))
        for i in range(1, K):
            s_expr = ev.linear_comb(
                [(-ca, a_bits[i]), (-cb * b_sign, b_bits[i]), (-cc, carry)],
                decision_radius=MIXED_QUARTER_RADIUS)
            items = [(s_expr, _lut_name('sign', out_enc))]
            if i < K - 1:
                c_expr = ev.linear_comb([(1, a_bits[i]), (b_sign, b_bits[i]), (1, carry)])
                items.append((c_expr, _lut_name('sign', carry_enc)))
            result = ev.pbs_wave(items)
            out_bits.append(result[0])
            if i < K - 1:
                carry = result[1]
        return ev.pack_bits(out_bits, signed=a.signed)

    # Pure signed-bit path: a + b (cin=-theta) or a + (~b) + 1 (cin=+theta).
    c0_const = SIGNED_THETA if subtract else -SIGNED_THETA
    t0 = ev.linear_comb([(1, a_bits[0]), (b_sign, b_bits[0])], constant_t32=c0_const)
    sum_lut = _lut_name('parity', out_enc)
    carry_lut = _lut_name('sign', Encoding.SIGNED)
    r0, carry = ev.pbs_wave([(t0, sum_lut), (t0, carry_lut)])
    out_bits.append(r0)

    for i in range(1, K - 1):
        ti = ev.linear_comb([(1, a_bits[i]), (b_sign, b_bits[i]), (1, carry)])
        ri, carry = ev.pbs_wave([(ti, sum_lut), (ti, carry_lut)])
        out_bits.append(ri)

    t_last = ev.linear_comb([(1, a_bits[K - 1]), (b_sign, b_bits[K - 1]), (1, carry)])
    (r_last,) = ev.pbs_wave([(t_last, sum_lut)])
    out_bits.append(r_last)
    return ev.pack_bits(out_bits, signed=a.signed)


@_arithmetic
def add(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Addition ``(a + b) mod 2^K`` of two signed or two unsigned integers.

    A public operand takes the type of the ciphertext.
    """
    return _add_sub_core(ev, a, b, subtract=False, output_encoding=output_encoding)


@_arithmetic
def sub(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Subtraction ``(a - b) mod 2^K`` of two signed or two unsigned integers."""
    return _add_sub_core(ev, a, b, subtract=True, output_encoding=output_encoding)


def negative(
        ev: Evaluator, x: BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``-x mod 2^K`` with the type of ``x``. The smallest signed integer stays unchanged."""
    return sub(ev, 0, x, output_encoding=output_encoding)


@_arithmetic
def add_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Modular unsigned addition ``(a + b) mod 2^K``."""
    _require_unsigned('add_uint', 'add', a, b)
    return add(ev, a, b, output_encoding=output_encoding)


@_arithmetic
def sub_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Modular unsigned subtraction ``(a - b) mod 2^K`` via ``a + (~b) + 1``."""
    _require_unsigned('sub_uint', 'sub', a, b)
    return sub(ev, a, b, output_encoding=output_encoding)


def _check_compare_mode(mode: str) -> None:
    if mode not in ('auto', 'ripple', 'tree'):
        raise ValueError(f"Unknown compare mode {mode!r}; expected 'auto', 'ripple', or 'tree'")


def _compare_tree_widths(bit_width: int, unit_signed: bool) -> tuple[int, ...]:
    """Return the wave widths of the tree comparison of two encrypted integers."""
    widths, pairs = [], bit_width
    if not unit_signed:
        widths.append(2 * bit_width - 1)
        pairs -= 1
    while pairs:
        merged, alone = divmod(pairs - 1, 2)
        widths.append(1 + 2 * merged)
        pairs = merged + alone
    return tuple(widths)


def _compare_should_use_tree(
        a: BitArray, b: BitArray, mode: str, rotation_widths: tuple[int, int], pairs: int = 1) -> bool:
    """Select the circuit for ``pairs`` equal comparisons that share their waves."""
    if mode != 'auto':
        return mode == 'tree'
    K = a.bit_width
    assert K is not None
    unit_signed = _is_unit_signed(a) and _is_unit_signed(b)
    sms, small = rotation_widths
    known_steps = sms > 1
    lanes = a.lanes * (pairs if known_steps else 1)
    # Measured on a GTX 1650 Ti with integer-128 at 4, 8, 16 and 32 bits: the tree
    # is faster up to 4 lanes. From 6 lanes its additional PBS take longer than
    # the additional waves of the ripple. Other inputs need about twice the PBS.
    if K >= 4 and lanes <= (4 if unit_signed else 1):
        return True
    if not known_steps:
        return False
    # A GPU with more SMs can run the tree for more lanes. A tie keeps the measured rule.
    refresh = sum(K for x in (a, b) if x.encoding is Encoding.BOOLEAN and x.l1_norm > 1)
    ripple = (refresh,) + (1,) * K
    return (_widths_steps(_compare_tree_widths(K, unit_signed), lanes, sms, small)
            < _widths_steps(ripple, lanes, sms, small))


def _fold_majority(terms):
    """Return the majority of three terms if it needs no PBS, else ``None``."""
    public = [t for t in terms if isinstance(t, bool)]
    if len(public) < 2:
        return None
    if public[0] is public[1]:
        return public[0]
    return next((t for t in terms if not isinstance(t, bool)), public[-1])


def _majorities(ev, triples, lut):
    """Evaluate majorities of signed bits in one wave. Public bits only move the threshold."""
    results = [_fold_majority(terms) for terms in triples]
    items = []
    for terms, known in zip(triples, results):
        if known is None:
            constant = sum(1 if t else -1 for t in terms if isinstance(t, bool))
            items.append((ev.linear_comb(
                [t for t in terms if not isinstance(t, bool)],
                constant_t32=constant * SIGNED_THETA), lut))
    outputs = iter(ev.pbs_wave(items))
    return [(1, next(outputs)) if known is None else known for known in results]


def _ordered_bits(ev, a, b) -> tuple[list[BitArray], list[BitArray]]:
    """Unpack the operands of an unsigned comparison.

    The sign bit has a negative weight, so exchanging the sign bits gives the signed order.
    """
    a_bits, b_bits = ev.unpack_bits(a), ev.unpack_bits(b)
    if a.signed:
        a_bits[-1], b_bits[-1] = b_bits[-1], a_bits[-1]
    return a_bits, b_bits


def _compare_ripple(
        ev, a: BitArray, b: BitArray, *, inclusive: bool, out_enc: Encoding) -> BitArray:
    K = a.bit_width
    a, b = _ripple_operands(ev, a, b)
    # Equal input amplitudes can use signed borrow. For mixed inputs a
    # Boolean borrow gives the same B+B+S majority used by addition.
    borrow_enc = Encoding.SIGNED if a.encoding is b.encoding else Encoding.BOOLEAN
    a_bits, b_bits = _ordered_bits(ev, a, b)
    bit0_gate = 'orny' if inclusive else 'andny'

    if K == 1:
        expr, lut = _two_input_expr_and_lut(ev, bit0_gate, a_bits[0], b_bits[0], out_enc)
        (r,) = ev.pbs_wave([(expr, lut)])
        return r

    expr0, lut0 = _two_input_expr_and_lut(ev, bit0_gate, a_bits[0], b_bits[0], borrow_enc)
    (bor,) = ev.pbs_wave([(expr0, lut0)])
    mid_lut = _lut_name('sign', borrow_enc)
    for i in range(1, K - 1):
        expr = ev.linear_comb([(1, b_bits[i]), (-1, a_bits[i]), (1, bor)])
        (bor,) = ev.pbs_wave([(expr, mid_lut)])
    last_expr = ev.linear_comb([(1, b_bits[K - 1]), (-1, a_bits[K - 1]), (1, bor)])
    (res,) = ev.pbs_wave([(last_expr, _lut_name('sign', out_enc))])
    return res


def _compare_tree(ev, r, pairs, batch_shape, out_enc) -> BitArray:
    """Apply all ``pairs``, lowest first, to the borrow ``r`` as a prefix tree.

    A pair ``(p, q)`` maps ``r`` to ``majority(p, q, r)``. For fixed inputs this map is
    constant or the identity, so applying a high pair to both bits of a low pair composes
    the two maps. Each wave halves the pairs and applies the lowest one to ``r``.
    """
    while pairs:
        known = _fold_majority((*pairs[0], r))
        if known is not None:
            r, pairs = known, pairs[1:]
            continue
        final = len(pairs) == 1
        triples = [(*pairs[0], r)]
        rest = pairs[1:]
        for low, high in zip(rest[::2], rest[1::2]):
            triples += [(*high, low[0]), (*high, low[1])]
        r, *merged = _majorities(ev, triples, _lut_name('sign', out_enc if final else Encoding.SIGNED))
        if final:
            return r[1]
        pairs = list(zip(merged[::2], merged[1::2])) + rest[len(rest) // 2 * 2:]
    return _term_bits(ev, [r], batch_shape, out_enc)[0]


def _compare(ev, a, b, *, inclusive: bool, mode: str, output_encoding) -> BitArray:
    out_enc = _as_encoding(output_encoding)
    _check_compare_mode(mode)
    public = _single_public_operand(a, b, require_integer=True)
    if public is not None and _is_unit_signed(public[0]):
        _check_operands(ev, public[0])
        x, bits, public_first = public
        # Exchange the sign bits as in _ordered_bits.
        order = [public_first] * (x.bit_width - 1) + [public_first != x.signed]
        pairs = [((1, bit), not value) if first else (value, (-1, bit))
                 for bit, value, first in zip(ev.unpack_bits(x), bits, order)]
        return _compare_tree(ev, inclusive, pairs, x.batch_shape, out_enc)

    a, b = _integer_operands(ev, a, b)
    if not _compare_should_use_tree(a, b, mode, ev._rotation_widths()):
        return _compare_ripple(ev, a, b, inclusive=inclusive, out_enc=out_enc)
    a_bits, b_bits = _ordered_bits(ev, a, b)
    if _is_unit_signed(a) and _is_unit_signed(b):
        # The borrow out of bit i is majority(b_i, NOT a_i, r).
        pairs = [((1, bi), (-1, ai)) for ai, bi in zip(a_bits, b_bits)]
        return _compare_tree(ev, inclusive, pairs, a.batch_shape, out_enc)
    # Three raw bits would exceed the noise limit. Start with the borrow out of bit 0 and
    # with the borrows out of the other bits for r = 0 and r = 1.
    gates = ['orny' if inclusive else 'andny'] + ['andny', 'orny'] * (a.bit_width - 1)
    enc = out_enc if a.bit_width == 1 else Encoding.SIGNED
    r, *rest = ((1, bit) for bit in ev.pbs_wave([
        _two_input_expr_and_lut(ev, gate, a_bits[(i + 1) // 2], b_bits[(i + 1) // 2], enc)
        for i, gate in enumerate(gates)]))
    if not rest:
        return r[1]
    return _compare_tree(ev, r, list(zip(rest[::2], rest[1::2])), a.batch_shape, out_enc)


@_comparison
def lt(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a < b`` for two signed or two unsigned integers, as a scalar :py:class:`BitArray`.

    ``mode`` selects the circuit for two ciphertexts. A public scalar uses a smaller circuit.
    """
    return _compare(ev, a, b, inclusive=False, mode=mode, output_encoding=output_encoding)


@_comparison
def le(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a <= b``. See :py:func:`lt`."""
    return _compare(ev, a, b, inclusive=True, mode=mode, output_encoding=output_encoding)


@_comparison
def lt_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned strict less-than ``a < b``, returning a scalar :py:class:`BitArray`.

    ``mode`` selects the circuit for two ciphertexts. A public scalar uses a smaller circuit.
    """
    _require_unsigned('lt_uint', 'lt', a, b)
    return lt(ev, a, b, mode=mode, output_encoding=output_encoding)


@_comparison
def le_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned less-than-or-equal ``a <= b``, returning a scalar :py:class:`BitArray`.

    See :py:func:`lt_uint`.
    """
    _require_unsigned('le_uint', 'le', a, b)
    return le(ev, a, b, mode=mode, output_encoding=output_encoding)


@_arithmetic
def eq_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned equality ``a == b``. See :py:func:`eq`."""
    _require_unsigned('eq_uint', 'eq', a, b)
    return eq(ev, a, b, output_encoding=output_encoding)


def _threshold_trees(ev, trees, sign: int, out_enc: Encoding) -> list[tuple[int, BitArray]]:
    """Return the AND (``sign`` is -1) or the OR (1) of each nonempty list of unit signed terms.

    All trees share the waves of three-input gates. A list of one term gives this term, whatever
    its encoding.
    """
    trees = list(trees)
    while any(len(terms) > 1 for terms in trees):
        items, layout = [], []
        for terms in trees:
            lut = _lut_name('sign', out_enc if len(terms) <= 3 else Encoding.SIGNED)
            groups = [terms[i:i + 3] for i in range(0, len(terms), 3)]
            alone = groups.pop() if len(groups[-1]) == 1 else []
            items += [
                (ev.linear_comb(group, constant_t32=sign * (len(group) - 1) * SIGNED_THETA), lut)
                for group in groups]
            layout.append((len(groups), alone))
        outputs = iter(ev.pbs_wave(items))
        trees = [[(1, next(outputs)) for _ in range(count)] + alone for count, alone in layout]
    return [terms[0] for terms in trees]


@_arithmetic
def eq(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a == b`` for two signed or two unsigned integers, as a scalar :py:class:`BitArray`.

    Uses XNOR and a tree of 3-input AND gates. A public scalar needs no XNOR.
    """
    out_enc = _as_encoding(output_encoding)
    public = _single_public_operand(a, b, require_integer=True)
    if public is not None and _is_unit_signed(public[0]):
        _check_operands(ev, public[0])
        x, bits, _ = public
        terms = [(1 if public_bit else -1, bit) for bit, public_bit in zip(ev.unpack_bits(x), bits)]
        if len(terms) == 1:
            return _term_bits(ev, terms, x.batch_shape, out_enc)[0]
    else:
        a, b = _integer_operands(ev, a, b)
        # Per-bit XNOR emitting SIGNED (zero conversion for any input encodings).
        enc = out_enc if a.bit_width == 1 else Encoding.SIGNED
        terms = [(1, bit) for bit in ev.pbs_wave([
            _two_input_expr_and_lut(ev, 'xnor', ai, bi, enc)
            for ai, bi in zip(ev.unpack_bits(a), ev.unpack_bits(b))])]
    return _threshold_trees(ev, [terms], -1, out_enc)[0][1]


def _broadcast_condition(ev, cond, *branches) -> tuple[BitArray, ...]:
    batch_shape, width = branches[0].batch_shape, branches[0].bit_width
    try:
        batch = numpy.broadcast_shapes(cond.shape, batch_shape)
    except ValueError:
        raise ValueError(f"Mismatched shapes: {cond.shape} vs {batch_shape}") from None
    if batch_shape != batch:
        shape = batch if width is None else batch + (width,)
        branches = [ev.copy_bit(x, shape) for x in branches]
    if cond.shape != batch:
        cond = ev.copy_bit(cond, batch)
    return (cond, *branches)


@overload
def select(
    ev: Evaluator, cond: BitArray | LweSampleArray, if_true: BitArray, if_false: BitArray | Public, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
@overload
def select(
    ev: Evaluator, cond: BitArray | LweSampleArray, if_true: Public, if_false: BitArray, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
def select(
        ev: Evaluator,
        cond: BitArray | LweSampleArray,
        if_true: BitArray | Public,
        if_false: BitArray | Public,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Return ``if_true`` where the encrypted bit ``cond`` is 1 and ``if_false`` elsewhere.

    ``cond`` is a comparison result, or a Boolean ciphertext from ``Context.encrypt`` or a gate.
    It broadcasts over the batch axes, not over the bits of an integer.
    Uses 2 PBS per bit in 2 waves, or 1 PBS per bit if one branch is a public scalar.
    ``gate_mux`` outputs with ``l1_norm=2`` add a wave.
    """
    _check_transport((cond, if_true, if_false))
    if isinstance(cond, LweSampleArray):
        cond = BitArray.from_boolean_ciphertext(cond, l1_norm=2)  # the noise count of gate_mux
    if not isinstance(cond, BitArray) or cond.bit_width is not None:
        raise ValueError("cond must be a BitArray without bit_width, such as a comparison result")
    if not isinstance(if_true, BitArray) and not isinstance(if_false, BitArray):
        raise TypeError(
            "if_true or if_false must be a BitArray. "
            "Wrap one public integer in constant(ev, value, bit_width, signed=...).")
    out_enc = _as_encoding(output_encoding)
    public = _single_public_operand(if_true, if_false)
    if public is not None and cond.l1_norm + public[0].l1_norm <= 3:
        x, public_bits, public_true = public
        cond, x = _broadcast_condition(ev, cond, x)
        # A public 0 or 1 leaves an AND or an OR of the other branch with the condition.
        gates = ('andyn', 'or') if public_true else ('and', 'oryn')
        bits = ev.pbs_wave([
            _two_input_expr_and_lut(ev, gates[public_bit], bit, cond, out_enc)
            for bit, public_bit in zip(_bit_list(ev, x), public_bits)])
        return bits[0] if x.bit_width is None else ev.pack_bits(bits, signed=x.signed)

    cond, a, b = _broadcast_condition(ev, cond, *_align_operands(ev, if_true, if_false))
    a, b = _ripple_operands(ev, a, b)
    a_bits, b_bits = _bit_list(ev, a), _bit_list(ev, b)
    # tie = XNOR(cond, a) equals the selected bit wherever a and b differ,
    # so the majority of (a, b, tie) is the selected bit in every case.
    tie_enc = Encoding.SIGNED if a.encoding is b.encoding else Encoding.BOOLEAN
    ties = ev.pbs_wave([_two_input_expr_and_lut(ev, 'xnor', cond, x, tie_enc) for x in a_bits])
    lut = _lut_name('sign', out_enc)
    bits = ev.pbs_wave([
        (ev.linear_comb([(1, x), (1, y), (1, tie)]), lut)
        for x, y, tie in zip(a_bits, b_bits, ties)])
    return bits[0] if a.bit_width is None else ev.pack_bits(bits, signed=a.signed)


def _select_smaller(ev, a, b, *, smallest, mode, output_encoding):
    if _single_public_operand(a, b, require_integer=True) is None:
        a, b = _ripple_operands(ev, *_integer_operands(ev, a, b))
    chosen = (a, b) if smallest else (b, a)
    return select(ev, lt(ev, a, b, mode=mode), *chosen, output_encoding=output_encoding)


@_comparison
def minimum(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Elementwise minimum of two signed or two unsigned integers. ``mode`` is that of :py:func:`lt`."""
    return _select_smaller(ev, a, b, smallest=True, mode=mode, output_encoding=output_encoding)


@_comparison
def maximum(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Elementwise maximum of two signed or two unsigned integers. ``mode`` is that of :py:func:`lt`."""
    return _select_smaller(ev, a, b, smallest=False, mode=mode, output_encoding=output_encoding)


def absolute(
        ev: Evaluator, x: BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``|x|`` as an unsigned integer of the same width, which also holds the largest magnitude."""
    x = _encrypted_integer(x)
    out_enc = _as_encoding(output_encoding)
    _check_operands(ev, x)
    if x.signed and isinstance(ev, Batch):
        sign = ev.unpack_bits(x)[-1]
        return replace(select(ev, sign, negative(ev, x), x, output_encoding=out_enc), signed=False)
    if not x.signed or x.bit_width == 1:
        res = ev.copy_bit(x) if x.encoding is out_enc else to_encoding(ev, x, out_enc)
        return replace(res, signed=False) if x.signed else res
    x_unit = _unit_signed(ev, x)
    bits = [(1, b) for b in ev.unpack_bits(x_unit)]
    sign = bits[-1]
    K = x.bit_width
    sym_pairs = tuple(('s', ('x', i)) for i in range(K))
    sym_last = tuple((('x', i),) for i in range(K))
    sms, small = ev._rotation_widths()
    plan, _ = _carry_plan(
        sym_pairs, False, sym_last, max(1, x.lanes), sms, small, out_enc is not Encoding.SIGNED)
    # r becomes sign AND (x_0 OR .. OR x_{i-1}). Two's complement flips bits above the lowest 1.
    out = _prefix_eval(
        ev, [(sign, b) for b in bits], False, [(b,) for b in bits], x.batch_shape, out_enc, plan)
    return ev.pack_bits(out, signed=False)


@_comparison
def min_uint(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned elementwise minimum. ``mode`` selects the :py:func:`lt_uint` circuit."""
    _require_unsigned('min_uint', 'minimum', a, b)
    return minimum(ev, a, b, mode=mode, output_encoding=output_encoding)


@_comparison
def max_uint(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned elementwise maximum. ``mode`` selects the :py:func:`lt_uint` circuit."""
    _require_unsigned('max_uint', 'maximum', a, b)
    return maximum(ev, a, b, mode=mode, output_encoding=output_encoding)


@lru_cache(maxsize=64)
def _dadda_plan(heights):
    """Group the Dadda compressors and final ripple by their earliest ready wave.

    Wire numbers start with the partial products in column order. Each
    compressor consumes its input wires once and emits a sum and optional carry.
    Only the width-dependent wiring is cached.
    """
    width = len(heights)
    cols = []
    depths = []
    for height in heights:
        start = len(depths)
        cols.append(list(range(start, start + height)))
        depths.extend([0] * height)
    waves = []

    def compress(inputs, need_carry):
        level = max(depths[wire] for wire in inputs)
        if level == len(waves):
            waves.append([])
        outputs = (len(depths), len(depths) + 1) if need_carry else (len(depths),)
        waves[level].append((inputs, outputs))
        depths.extend([level + 1] * len(outputs))
        return outputs

    targets = [2]
    while targets[-1] < max(heights):
        targets.append(targets[-1] * 3 // 2)
    for target in reversed(targets[:-1]):
        incoming = []
        for c, col in enumerate(cols):
            full, half = divmod(max(0, len(col) + len(incoming) - target), 2)
            pos = 0
            sums, carries = [], []
            for size in [3] * full + [2] * half:
                outputs = compress(col[pos:pos + size], c + 1 < width)
                sums.append(outputs[0])
                carries.extend(outputs[1:])
                pos += size
            cols[c] = col[pos:] + incoming + sums
            incoming = carries

    result, carry = [], []
    for c, col in enumerate(cols):
        inputs = col + carry
        if len(inputs) > 1:
            outputs = compress(inputs, c + 1 < width)
            result.append(outputs[0])
            carry = list(outputs[1:])
        else:
            result.append(inputs[0] if inputs else None)
            carry = []
    return waves, result


@lru_cache(maxsize=64)
def _fa_plan(heights):
    """Reduce columns full-adders-first using per-depth queues, then finish each column."""
    width, next_wire, queues, counts = len(heights), 0, [], list(heights)
    for height in heights:
        queues.append([deque(range(next_wire, next_wire + height))] if height else [])
        next_wire += height
    waves: list[list[tuple[list[int], tuple[int, ...]]]] = []
    result: list[int | None] = []
    for c, qs in enumerate(queues):
        md, cnt = 0, counts[c]
        while cnt > 1:
            size = 3 if cnt != 2 else 2
            inputs, level = [], 0
            for _ in range(size):
                while not qs[md]:
                    md += 1
                inputs.append(qs[md].popleft())
                level = md
            cnt -= size
            waves.extend([] for _ in range(level + 1 - len(waves)))
            outputs = (next_wire, next_wire + 1) if c + 1 < width else (next_wire,)
            waves[level].append((inputs, outputs))
            next_wire += len(outputs)
            nxt = level + 1
            qs.extend(deque() for _ in range(nxt + 1 - len(qs)))
            qs[nxt].append(outputs[0])
            cnt += 1
            if c + 1 < width:
                queues[c + 1].extend(deque() for _ in range(nxt + 1 - len(queues[c + 1])))
                queues[c + 1][nxt].append(outputs[1])
                counts[c + 1] += 1
        if cnt:
            while not qs[md]:
                md += 1
            result.append(qs[md].popleft())
        else:
            result.append(None)
    return waves, result


@lru_cache(maxsize=64)
def _fa_wave_plan(heights):
    """Reduce columns full-adders-first wave by wave, finishing the lowest column when height is 2."""
    width, next_wire = len(heights), 0
    cols = []
    for height in heights:
        cols.append(deque(range(next_wire, next_wire + height)))
        next_wire += height
    waves: list[list[tuple[list[int], tuple[int, ...]]]] = []
    result: list[int | None] = [None] * width
    done_col = 0
    while done_col < width:
        while done_col < width and len(cols[done_col]) <= 1:
            result[done_col] = cols[done_col].popleft() if cols[done_col] else None
            done_col += 1
        if done_col >= width:
            break
        wave: list[tuple[list[int], tuple[int, ...]]] = []
        add_sums: list[list[int]] = [[] for _ in range(width)]
        add_carries: list[list[int]] = [[] for _ in range(width)]
        for c in range(done_col, width):
            col = cols[c]
            n_col = len(col)
            if n_col < 2:
                continue
            for _ in range(n_col // 3):
                inputs = [col.popleft(), col.popleft(), col.popleft()]
                outputs = (next_wire, next_wire + 1) if c + 1 < width else (next_wire,)
                next_wire += len(outputs)
                wave.append((inputs, outputs))
                add_sums[c].append(outputs[0])
                if len(outputs) > 1:
                    add_carries[c + 1].append(outputs[1])
            if c == done_col and len(col) == 2:
                inputs = [col.popleft(), col.popleft()]
                outputs = (next_wire, next_wire + 1) if c + 1 < width else (next_wire,)
                next_wire += len(outputs)
                wave.append((inputs, outputs))
                add_sums[c].append(outputs[0])
                if len(outputs) > 1:
                    add_carries[c + 1].append(outputs[1])
        for c in range(done_col, width):
            if add_sums[c]:
                cols[c].extend(add_sums[c])
            if add_carries[c]:
                cols[c].extend(add_carries[c])
        waves.append(wave)
    return waves, result


def _carry_wires(waves) -> frozenset[int]:
    return frozenset(outputs[1] for wave in waves for _, outputs in wave if len(outputs) == 2)


def _decouple_waves(waves):
    """Split each two-output compressor into independent carry and sum tasks."""
    decoupled = []
    for wave in waves:
        tasks = []
        for inputs, outputs in wave:
            if len(outputs) == 2:
                tasks.append((inputs, (outputs[1],)))
                tasks.append((inputs, (outputs[0],)))
            else:
                tasks.append((inputs, outputs))
        decoupled.append(tasks)
    return decoupled


def _right_pack_once(waves, lanes: int, sms: int, small: int):
    """Shift slack tasks into later waves within those waves' existing step capacities."""
    if not 0 < lanes < sms or len(waves) < 2:
        return waves
    n_waves = len(waves)
    small_cap = small // lanes

    def step_cap(count: int) -> int:
        if count == 0:
            return 0
        batch = lanes * count
        if batch <= small:
            return small_cap
        return math.ceil(batch / sms) * sms // lanes

    tasks = [(wave_idx, task) for wave_idx, wave in enumerate(waves) for task in wave]
    producer = {wire: idx for idx, (_, (_, outputs)) in enumerate(tasks) for wire in outputs}
    consumers: list[list[int]] = [[] for _ in range(len(tasks))]
    for idx, (_, (inputs, _)) in enumerate(tasks):
        for wire in inputs:
            if wire in producer:
                consumers[producer[wire]].append(idx)

    placed = [wave_idx for wave_idx, _ in tasks]
    widths = [sum(len(outputs) for _, outputs in wave) for wave in waves]
    caps = [step_cap(count) for count in widths]
    by_wave: list[list[int]] = [[] for _ in range(n_waves)]
    for idx, (wave_idx, _) in enumerate(tasks):
        by_wave[wave_idx].append(idx)

    out_waves: list[list[Any]] = [[] for _ in range(n_waves)]
    for idx in by_wave[n_waves - 1]:
        out_waves[n_waves - 1].append(tasks[idx][1])
    for wave_idx in range(n_waves - 2, -1, -1):
        items = [
            (min((placed[child] - 1 for child in consumers[idx]), default=n_waves - 1), idx)
            for idx in by_wave[wave_idx]]
        items.sort(key=lambda item: (-item[0], item[1]))
        for latest_wave, idx in items:
            task = tasks[idx][1]
            task_width = len(task[1])
            dest = wave_idx
            for target in range(latest_wave, wave_idx, -1):
                if widths[target] + task_width <= caps[target]:
                    dest = target
                    break
            if dest != wave_idx:
                widths[wave_idx] -= task_width
                widths[dest] += task_width
                placed[idx] = dest
                out_waves[dest].append(task)
            else:
                out_waves[wave_idx].append(task)
        caps[wave_idx] = step_cap(widths[wave_idx])
    return [wave for wave in out_waves if wave]


def _right_pack_waves(waves, lanes: int, sms: int, small: int):
    cur = waves
    cur_score = _plan_score(cur, lanes, sms, small)
    for _ in range(3):
        nxt = _right_pack_once(cur, lanes, sms, small)
        nxt_score = _plan_score(nxt, lanes, sms, small)
        if nxt_score < cur_score:
            cur, cur_score = nxt, nxt_score
        else:
            break
    return cur


def _same_raw_outputs(base, other, raw_count: int) -> bool:
    return all(
        a == b or (a is None or a >= raw_count) and (b is None or b >= raw_count)
        for a, b in zip(base, other))


def _wrap_first(waves, first):
    start = [((), (wire,)) for wire in first]
    if not start:
        return waves
    consumed = {wire for wave in waves for inputs, _ in wave for wire in inputs}
    return [start, *waves] if (not waves or not consumed.isdisjoint(first)) else [start + waves[0], *waves[1:]]


def _plan_score(waves, lanes: int, sms: int, small: int):
    widths = [sum(len(o) for _, o in wave) for wave in waves if wave]
    return (_widths_steps(widths, lanes, sms, small), sum(widths), len(widths))


@lru_cache(maxsize=64)
def _dadda_waves(heights, first, lanes, sms, small, recording=False):
    """Return ``(waves, result, carries)`` minimizing ``_plan_score``."""
    waves, result = _dadda_plan(heights)
    wrapped = _wrap_first(waves, first)
    best_waves = _fill_rotation_steps(wrapped, lanes, sms, small)
    best_result = result
    best_carries = _carry_wires(waves)
    if recording:
        return best_waves, best_result, best_carries

    best_score = _plan_score(best_waves, lanes, sms, small)
    raw_count = sum(heights)

    def consider(candidate, outputs, carries):
        nonlocal best_score, best_waves, best_result, best_carries
        score = _plan_score(candidate, lanes, sms, small)
        if score < best_score:
            best_score, best_waves, best_result, best_carries = score, candidate, outputs, carries

    if not 0 < lanes < sms:
        other, outputs = _fa_plan(heights)
        # Keep Dadda when raw input wires reaching the output differ, so source encodings stay exact.
        if _same_raw_outputs(result, outputs, raw_count):
            consider(_fill_rotation_steps(_wrap_first(other, first), lanes, sms, small),
                     outputs, _carry_wires(other))
        return best_waves, best_result, best_carries

    for plan_waves, outputs in ((waves, result), _fa_plan(heights), _fa_wave_plan(heights)):
        if not _same_raw_outputs(result, outputs, raw_count):
            continue
        carries = _carry_wires(plan_waves)
        plan_wrapped = wrapped if plan_waves is waves else _wrap_first(plan_waves, first)
        filled = best_waves if plan_waves is waves else _fill_rotation_steps(plan_wrapped, lanes, sms, small)
        consider(filled, outputs, carries)
        consider(_right_pack_waves(plan_wrapped, lanes, sms, small), outputs, carries)
        if filled is not plan_wrapped:
            consider(_right_pack_waves(filled, lanes, sms, small), outputs, carries)
        decoupled = _fill_rotation_steps(_wrap_first(_decouple_waves(plan_waves), first), lanes, sms, small)
        consider(decoupled, outputs, carries)
    return best_waves, best_result, best_carries


def _fill_rotation_steps(waves, lanes, sms, small):
    """Move tasks with slack to a later wave if this saves rotation steps.

    A task is a pair of input wires and output wires, with one PBS for each output.
    The GPU rotates one lane per SM at a time, and up to ``small`` lanes in about half
    that time. The number of waves and PBS stays the same. ``sms=1`` keeps the earliest order.
    """
    if not 0 < lanes < sms:
        return waves

    def width(tasks):
        return sum(len(outputs) for _, outputs in tasks)

    def steps(wave):
        batch = lanes * width(wave)
        return 0.5 if batch <= small else math.ceil(batch / sms)

    tasks = [task for wave in waves for task in wave]
    latest = {}

    def deadline(task):
        return min(latest.get(wire, len(waves) - 1) for wire in task[1])

    for task in reversed(tasks):
        last_start = deadline(task)
        for wire in task[0]:
            latest[wire] = min(latest.get(wire, len(waves)), last_start - 1)

    # Wake consumers once per distinct input wire. A wire with no producer is
    # already available. Original positions break deadline ties as before.
    consumers = {wire: [] for _, outputs in tasks for wire in outputs}
    missing = []
    ready = set()
    for pos, (inputs, _) in enumerate(tasks):
        dependencies = {wire for wire in inputs if wire in consumers}
        missing.append(len(dependencies))
        for wire in dependencies:
            consumers[wire].append(pos)
        if not dependencies:
            ready.add(pos)
    deadlines = list(map(deadline, tasks))
    moved = []
    for index in range(len(waves)):
        ordered = sorted(ready, key=lambda pos: (deadlines[pos], pos))
        due = width(tasks[pos] for pos in ordered if deadlines[pos] <= index)
        limit = width(tasks[pos] for pos in ordered)
        for cut in (limit * lanes // sms * sms // lanes, small // lanes):
            if cut >= max(due, 1):
                limit = cut
                break
        wave = []
        for pos in ordered:
            task = tasks[pos]
            limit -= len(task[1])
            if limit < 0:
                break
            wave.append(task)
            ready.remove(pos)
            for wire in task[1]:
                for child in consumers[wire]:
                    missing[child] -= 1
                    if not missing[child]:
                        ready.add(child)
        moved.append(wave)
    if sum(map(len, moved)) == len(tasks) and sum(map(steps, moved)) < sum(map(steps, waves)):
        return moved
    return waves


def _dadda_product(ev, sources, batch_shape, out_enc, *, signed=False, invert_top=False, skip=0):
    """Add the columns of ``sources``. ``invert_top`` inverts the highest bit of the sum.

    A source is a term, or a two-input gate name with two encrypted bits. The lowest ``skip``
    bits of the sum are not computed. The result starts with the next bit.
    """
    heights = tuple(map(len, sources))
    _, result = _dadda_plan(heights)
    final, unused = set(result), set(result[:skip])
    wires, first = {}, {}
    negated = {}
    for wire, source in enumerate(source for col in sources for source in col):
        if wire in unused:
            continue
        # Output bits that no compressor changes get the output encoding directly.
        enc = out_enc if wire in final else Encoding.SIGNED
        if isinstance(source, bool):
            wires[wire] = ev.trivial_constant(source, batch_shape, encoding=enc)
        elif isinstance(source[0], str):
            first[wire] = _two_input_expr_and_lut(ev, *source, enc)
        elif source[1].encoding is not enc or source[1].l1_norm > 1:
            first[wire] = _refresh_item(ev, source, enc)
        elif source[0] > 0:
            wires[wire] = source[1]
        else:
            key = id(source[1])
            if key not in negated:
                negated[key] = ev.negate_bit(source[1])
            wires[wire] = negated[key]
    waves, result, carries = _dadda_waves(
        heights, tuple(first), math.prod(batch_shape), *ev._rotation_widths(), isinstance(ev, Batch))
    final, unused = set(result), set(result[:skip])
    uses: dict[int, int] = {}
    for wave in waves:
        for inputs, outputs in wave:
            if inputs and any(wire not in unused for wire in outputs):
                for wire in inputs:
                    uses[wire] = uses.get(wire, 0) + 1
    for wave in waves:
        items, destinations = [], []
        expr_cache: dict[tuple[int, ...], _LinearExpr] = {}
        for inputs, outputs in wave:
            if not inputs:
                items.append(first.pop(outputs[0]))
                destinations.extend(outputs)
                continue
            active = [wire for wire in outputs if wire not in unused]
            if not active:
                continue
            expr_key = tuple(inputs)
            expr = expr_cache.get(expr_key)
            if expr is None:
                expr = ev.linear_comb(
                    [(1, wires[wire]) for wire in inputs],
                    constant_t32=-SIGNED_THETA if len(inputs) == 2 else 0)
                expr_cache[expr_key] = expr
            for wire in inputs:
                uses[wire] -= 1
                if uses[wire] == 0:
                    del wires[wire]
            for wire in active:
                kind = 'sign' if wire in carries else 'parity'
                enc = out_enc if wire in final else Encoding.SIGNED
                items.append((expr, _lut_name(kind, enc)))
                destinations.append(wire)
        wires.update(zip(destinations, ev.pbs_wave(items)))
    bits = [
        wires[wire] if wire is not None else ev.trivial_constant(False, batch_shape, encoding=out_enc)
        for wire in result[skip:]]
    if invert_top:
        bits[-1] = ev.negate_bit(bits[-1])
    return ev.pack_bits(bits, signed=signed)


def _reduce_columns_ripple_csa(
        ev, cols: list[list[BitArray]], width: int, out_enc: Encoding) -> list[list[BitArray]]:
    sum_mid_lut = _lut_name('parity', Encoding.SIGNED)
    sum_out_lut = _lut_name('parity', out_enc)
    carry_lut = _lut_name('sign', Encoding.SIGNED)

    while any(len(col) > 2 for col in cols):
        first_active = next((i for i, col in enumerate(cols) if len(col) > 1), width)
        next_cols: list[list[BitArray]] = [[] for _ in range(width)]
        wave_items: list[tuple[_LinearExpr, str]] = []
        wave_targets: list[int] = []

        for col_idx, col in enumerate(cols):
            n_items = len(col)
            if n_items <= 1:
                next_cols[col_idx].extend(col)
                continue
            # If this is the lowest active column and collapses to 1 bit in this wave,
            # no future carry can enter it, so emit out_enc directly (free signed->boolean).
            col_is_final = (col_idx == first_active and n_items in (2, 3))
            s_lut = sum_out_lut if col_is_final else sum_mid_lut
            pos = 0
            while pos < n_items:
                rem = n_items - pos
                if rem >= 3:
                    expr = ev.linear_comb([(1, col[pos]), (1, col[pos + 1]), (1, col[pos + 2])])
                    wave_items.append((expr, s_lut))
                    wave_targets.append(col_idx)
                    if col_idx + 1 < width:
                        wave_items.append((expr, carry_lut))
                        wave_targets.append(col_idx + 1)
                    pos += 3
                elif rem == 2:
                    expr = ev.linear_comb(
                        [(1, col[pos]), (1, col[pos + 1])], constant_t32=-SIGNED_THETA)
                    wave_items.append((expr, s_lut))
                    wave_targets.append(col_idx)
                    if col_idx + 1 < width:
                        wave_items.append((expr, carry_lut))
                        wave_targets.append(col_idx + 1)
                    pos += 2
                else:
                    next_cols[col_idx].append(col[pos])
                    pos += 1

        wave_out = ev.pbs_wave(wave_items)
        for bit, dest_col in zip(wave_out, wave_targets):
            next_cols[dest_col].append(bit)
        cols = next_cols
    return cols


def _final_column_add(
        ev,
        cols: list[list[BitArray]],
        batch_shape: tuple[int, ...],
        out_enc: Encoding) -> BitArray:
    """Ripple-add reduced columns of height <= 2, emitting ``out_enc`` directly."""
    width = len(cols)
    sum_lut = _lut_name('parity', out_enc)
    carry_mid_lut = _lut_name('sign', Encoding.SIGNED)
    carry_out_lut = _lut_name('sign', out_enc)

    out_bits: list[BitArray] = []
    carry: BitArray | None = None

    for c in range(width):
        items = list(cols[c])
        if carry is not None:
            items.append(carry)
        n_items = len(items)
        if n_items == 0:
            out_bits.append(ev.trivial_constant(False, batch_shape, encoding=out_enc))
            carry = None
            continue
        if n_items == 1:
            bit = items[0]
            out_bits.append(bit if bit.encoding is out_enc else to_encoding(ev, bit, out_enc))
            carry = None
            continue

        need_carry = (c + 1 < width)
        # If the next column is the last column and has 0 bits, this carry IS the final MSB!
        carry_is_final_msb = need_carry and (c + 1 == width - 1) and (len(cols[c + 1]) == 0)
        c_lut = carry_out_lut if carry_is_final_msb else carry_mid_lut

        if n_items == 2:
            expr = ev.linear_comb([(1, items[0]), (1, items[1])], constant_t32=-SIGNED_THETA)
        else:
            expr = ev.linear_comb([(1, items[0]), (1, items[1]), (1, items[2])])

        if need_carry:
            s_bit, carry = ev.pbs_wave([(expr, sum_lut), (expr, c_lut)])
            out_bits.append(s_bit)
        else:
            (s_bit,) = ev.pbs_wave([(expr, sum_lut)])
            out_bits.append(s_bit)
            carry = None

    return ev.pack_bits(out_bits)


def _signed_digits(value: int):
    """Write ``value`` as pairs ``(shift, 1 or -1)``: in binary, and with the fewest digits."""
    binary = [(j, 1 if value > 0 else -1)
              for j in range(abs(value).bit_length()) if abs(value) >> j & 1]
    naf = []
    while value:
        shift = (value & -value).bit_length() - 1
        digit = 2 - ((value >> shift) & 3)
        naf.append((shift, digit))
        value -= digit << shift
    return binary, naf


def _digit_corrections(bit_width: int, signed: bool) -> dict[int, int]:
    """Return for each digit how much too large ``digit * x`` becomes with NOT for each -x_i.

    -x_i * 2^k = (NOT x_i) * 2^k - 2^k
    """
    sign_weight = 1 << (bit_width - 1) if signed else 0
    return {1: sign_weight, -1: (1 << bit_width) - 1 - sign_weight}


def _append_multiple(cols, x_bits, shifts, signed: bool):
    """Append ``x`` times a public factor to the columns, without the corrections."""
    for shift, digit in shifts:
        for i, (col, bit) in enumerate(zip(cols[shift:], x_bits), 1):
            col.append((-digit if signed and i == len(x_bits) else digit, bit))


def _public_factor(bits, bit_width: int, width: int, signed: bool):
    """Write a public factor as signed powers of two with the smaller Dadda plan.

    Return ``(shifts, constant, invert_top)``. A product adds ``NOT x_i`` for each term with a
    negative weight, and ``constant`` corrects the difference modulo ``2**width``. With
    ``signed`` the highest bits of both factors have negative weights. Then ``invert_top``
    replaces a 1 in the highest column of ``constant``.
    """
    value = sum(1 << j for j, bit in enumerate(bits) if bit)
    if signed and bits[-1]:
        value -= 1 << bit_width
    corrections = _digit_corrections(bit_width, signed)
    candidates = []
    for shifts in _signed_digits(value):
        constant = sum(-corrections[digit] << j for j, digit in shifts) % (1 << width)
        invert_top = signed and constant >> (width - 1) == 1
        if invert_top:
            constant -= 1 << (width - 1)
        heights = [constant >> c & 1 for c in range(width)]
        for j, _ in shifts:
            for c in range(j, min(j + bit_width, width)):
                heights[c] += 1
        cost = 0
        if max(heights) > 1:
            waves, _ = _dadda_plan(tuple(heights))
            cost = sum(len(outputs) for wave in waves for _, outputs in wave)
        candidates.append((cost, shifts, constant, invert_top))
    return min(candidates, key=lambda candidate: candidate[0])[1:]


def _public_product(ev, x, bits, width: int, out_enc) -> BitArray:
    # The low bits of a product do not depend on the sign.
    full_signed = x.signed and width > x.bit_width
    if full_signed and sum(bits) == 1 and not bits[-1]:
        # A power of two only moves the bits of the extended factor.
        x, full_signed = cast(ev, x, width), False
    x_bits = ev.unpack_bits(x)
    shifts, constant, invert_top = _public_factor(bits, x.bit_width, width, full_signed)
    cols = [[True] if constant >> c & 1 else [] for c in range(width)]
    _append_multiple(cols, x_bits, shifts, full_signed)
    return _dadda_product(
        ev, cols, x.batch_shape, out_enc, signed=x.signed, invert_top=invert_top)


def _partial_product_gate(x, width: int, i: int, j: int) -> str:
    """Return the gate for the product of bits ``i`` and ``j`` of two factors like ``x``.

    In a full signed product the products of one sign bit and another bit have a negative
    weight. -p = NOT p - 1 replaces them with NAND and a constant.
    """
    top = x.bit_width - 1
    return 'nand' if x.signed and width > x.bit_width and (i == top) != (j == top) else 'and'


def _add_products(ev, cols, x, out_enc) -> BitArray:
    """Add the partial products and the constant for the NAND gates.

    The constant is ``2**K + 2**(2*K - 1)``. Its high part only inverts the highest bit.
    """
    K = x.bit_width
    corrected = x.signed and len(cols) > K > 1
    if corrected:
        cols[K].append(True)
    return _dadda_product(
        ev, cols, x.batch_shape, out_enc, signed=x.signed, invert_top=corrected)


def _square(ev, x, width: int, out_enc) -> BitArray:
    x_bits = ev.unpack_bits(x)
    cols = [[] for _ in range(2 * len(x_bits))]
    for i, bit in enumerate(x_bits):
        cols[2 * i].append((1, bit))  # x_i * x_i = x_i
        for j in range(i):  # x_i * x_j occurs twice
            cols[i + j + 1].append((_partial_product_gate(x, width, i, j), bit, x_bits[j]))
    return _add_products(ev, cols[:width], x, out_enc)


@overload
def mul(
    ev: Evaluator, a: BitArray, b: BitArray | Integers, *, full: bool = ...,
    output_encoding: Encoding | str = ...) -> BitArray: ...
@overload
def mul(
    ev: Evaluator, a: Integers, b: BitArray, *, full: bool = ...,
    output_encoding: Encoding | str = ...) -> BitArray: ...
def mul(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, full: bool = False,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Product of two signed or two unsigned integers of ``K`` bits.

    Return the low ``K`` bits, or the exact product with ``2*K`` bits if ``full``. The result
    has the type of the operands. A public scalar and ``mul(ev, x, x)`` use smaller circuits.
    """
    return _multiply(ev, a, b, full=full, mode='dadda', output_encoding=output_encoding)


@overload
def mul_uint(
    ev: Evaluator, a: BitArray, b: BitArray | Integers, *, full: bool = ...,
    mode: Literal['dadda', 'ripple'] = ..., output_encoding: Encoding | str = ...) -> BitArray: ...
@overload
def mul_uint(
    ev: Evaluator, a: Integers, b: BitArray, *, full: bool = ...,
    mode: Literal['dadda', 'ripple'] = ..., output_encoding: Encoding | str = ...) -> BitArray: ...
def mul_uint(
        ev: Evaluator,
        a: BitArray | Integers,
        b: BitArray | Integers,
        *,
        full: bool = False,
        mode: Literal['dadda', 'ripple'] = 'dadda',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned multiplication: low ``K`` bits (``full=False``) or full ``2*K`` bits (``full=True``).

    ``mode='dadda'`` (default) uses column reduction (176 PBS in 15 waves for full
    8x8 -> 16 under the Dadda schedule; automatic planning can pick a different
    schedule based on the device and batch shape); ``mode='ripple'`` uses greedy
    carry-save reduction (206 PBS in 16 waves for full 8x8 -> 16). Works with zero
    input conversion for any combination of ``Encoding.SIGNED`` and
    ``Encoding.BOOLEAN`` inputs.

    A factor that is a public scalar, and ``mul_uint(ev, x, x)``,
    use a smaller circuit, whatever the ``mode``.
    """
    _require_unsigned('mul_uint', 'mul', a, b)
    return _multiply(ev, a, b, full=full, mode=mode, output_encoding=output_encoding)


def _multiply(ev, a, b, *, full, mode, output_encoding) -> BitArray:
    public = _single_public_operand(a, b, require_integer=True)
    square = a is b and isinstance(a, BitArray)
    if public is not None:
        _check_operands(ev, public[0])
        a = b = public[0]
    else:
        public = None
        a, b = _integer_operands(ev, a, b)
    K = a.bit_width
    if mode not in ('dadda', 'ripple'):
        raise ValueError(f"Unknown mul mode {mode!r}; expected 'dadda' or 'ripple'")
    out_enc = _as_encoding(output_encoding)
    width = 2 * K if full else K
    if width > 64:
        raise ValueError(f"Product width {width} exceeds the 64-bit integer decoding limit")
    if public is not None:
        return _public_product(ev, a, public[1], width, out_enc)
    if square:
        return _square(ev, a, width, out_enc)
    a_bits = ev.unpack_bits(a)
    b_bits = ev.unpack_bits(b)

    if mode == 'dadda':
        cols = [[] for _ in range(width)]
        for i in range(K):
            for j in range(min(K, width - i)):
                cols[i + j].append((_partial_product_gate(a, width, i, j), a_bits[i], b_bits[j]))
        return _add_products(ev, cols, a, out_enc)

    # Wave 1: all partial products a[i] & b[j] with i + j < width.
    # Column 0 always has height 1 and never enters reduction, so emit out_enc directly.
    wave1_items: list[tuple[_LinearExpr, str]] = []
    wave1_cols: list[int] = []
    for i in range(K):
        for j in range(K):
            col_idx = i + j
            if col_idx >= width:
                continue
            target_enc = out_enc if col_idx == 0 else Encoding.SIGNED
            wave1_items.append(_two_input_expr_and_lut(ev, 'and', a_bits[i], b_bits[j], target_enc))
            wave1_cols.append(col_idx)

    wave1_out = ev.pbs_wave(wave1_items)
    cols: list[list[BitArray]] = [[] for _ in range(width)]
    for bit, col_idx in zip(wave1_out, wave1_cols):
        cols[col_idx].append(bit)

    cols = _reduce_columns_ripple_csa(ev, cols, width, out_enc)
    return _final_column_add(ev, cols, a.batch_shape, out_enc)


# ---------------------------------------------------------------------------
# Operations without bootstraps: type changes, public shifts, joined arrays
# ---------------------------------------------------------------------------


def _encrypted_integer(x) -> BitArray:
    _check_transport(x)
    if not isinstance(x, BitArray) or x.bit_width is None:
        raise TypeError(f"Expected a BitArray of integers, got {x!r}")
    return x


def cast(
        ev: Evaluator, x: BitArray, bit_width: int | None = None,
        signed: bool | None = None) -> BitArray:
    """Change the width or the type of encrypted integers. Omitted arguments keep that of ``x``.

    The result is ``x`` modulo ``2**bit_width`` in the new type. A larger width keeps
    the value of ``x``, unless it is negative and the new type is unsigned.
    """
    x = _encrypted_integer(x)
    width = x.bit_width if bit_width is None else _check_width(bit_width)
    signed = x.signed if signed is None else _check_signed(signed)
    return ev.pack_bits(_extended_bits(ev, x, width - x.bit_width)[:width], signed=signed)


def _zeros(ev, x, count: int) -> list[BitArray]:
    if count < 1:
        return []
    return [ev.trivial_constant(False, x.batch_shape, encoding=x.encoding)] * count


def _extended_bits(ev, x, count: int) -> list[BitArray]:
    """Return the bits of ``x`` and ``count`` higher bits: copies of the sign, or zeros."""
    bits = ev.unpack_bits(x)
    return bits + (bits[-1:] * count if x.signed else _zeros(ev, x, count))


def _check_operands(ev: Evaluator, *operands: BitArray) -> None:
    if isinstance(ev, Batch):
        ev._check(*operands)
        return
    for x in operands:
        if isinstance(x.data, _Pending):
            raise TypeError(_RECORDED_ERROR)
        if isinstance(ev, PlaintextSignedEvaluator) and isinstance(x.data, LweSampleArray):
            raise TypeError(
                "PlaintextSignedEvaluator cannot evaluate LweSampleArray ciphertexts; "
                "use Context.make_integer_evaluator on a GPU")
    check_open = getattr(ev, '_check_open', None)
    if check_open is not None:
        check_open()
    check_ct = getattr(ev, '_ciphertext', None)
    if check_ct is not None:
        for x in operands:
            check_ct(x)


def _unit_signed_pair(ev: Evaluator, a: BitArray, b: BitArray) -> tuple[BitArray, BitArray]:
    """Refresh one or both integers to unit signed bits, sharing one wave when both need it."""
    if a is b:
        u = _unit_signed(ev, a)
        return u, u
    if not _is_unit_signed(a) and not _is_unit_signed(b):
        wa = a.bit_width
        assert wa is not None
        bits = ev.unpack_bits(a) + ev.unpack_bits(b)
        refreshed = ev.pbs_wave([_refresh_item(ev, (1, bit), Encoding.SIGNED) for bit in bits])
        return (ev.pack_bits(refreshed[:wa], signed=a.signed),
                ev.pack_bits(refreshed[wa:], signed=b.signed))
    return _unit_signed(ev, a), _unit_signed(ev, b)


def _shift_operands(x: BitArray, amount: object) -> tuple[BitArray, int]:
    _check_transport(amount)
    if isinstance(amount, (bool, numpy.timedelta64)) or not isinstance(amount, (int, numpy.integer)) or amount < 0:
        raise ValueError(f"The shift amount must be one public nonnegative integer, got {amount!r}")
    return _encrypted_integer(x), int(amount)


def _shift_high_widths(n_high: int, top_fill: bool) -> list[int]:
    """Return the PBS width of each independent high-bit wave for an encrypted shift."""
    widths: list[int] = []
    rem = n_high
    while rem > 1:
        groups, alone = divmod(rem, 3)
        if alone == 2:
            groups += 1
            alone = 0
        widths.append(groups)
        rem = groups + alone
    if top_fill and n_high >= 1:
        widths.append(1)
    return widths


def _plan_shift_overlap(
        stage_widths: Sequence[int], high_widths: Sequence[int],
        lanes: int, sms: int, small: int) -> set[int]:
    """Choose stage wave indices to absorb independent high-bit waves for small GPU batches."""
    n_stage, n_high = len(stage_widths), len(high_widths)
    if not (n_stage and n_high and 0 < lanes < sms):
        return set()

    def half_steps(w: int) -> int:
        batch = lanes * w
        return 1 if batch <= small else 2 * ((batch + sms - 1) // sms)

    inf = (1 << 60, n_stage + n_high + 1)
    dp = [[inf] * (n_high + 1) for _ in range(n_stage + 1)]
    take = [[False] * (n_high + 1) for _ in range(n_stage)]
    for h in range(n_high + 1):
        rem = high_widths[h:]
        dp[n_stage][h] = (sum(half_steps(w) for w in rem), len(rem))
    for s in range(n_stage - 1, -1, -1):
        sw = stage_widths[s]
        for h in range(n_high, -1, -1):
            skip_steps, skip_waves = dp[s + 1][h]
            best = (skip_steps + half_steps(sw), skip_waves + 1)
            chosen = False
            if h < n_high:
                ov_steps, ov_waves = dp[s + 1][h + 1]
                cand = (ov_steps + half_steps(sw + high_widths[h]), ov_waves + 1)
                if cand < best:
                    best = cand
                    chosen = True
            dp[s][h] = best
            take[s][h] = chosen
    selected: set[int] = set()
    h = 0
    for s in range(n_stage):
        if h < n_high and take[s][h]:
            selected.add(s)
            h += 1
    return selected


def _encrypted_shift(
        ev: Evaluator, x: BitArray, amount: BitArray, *, left: bool, rotate: bool,
        output_encoding: Encoding | str | None) -> BitArray:
    x = _encrypted_integer(x)
    width = x.bit_width
    assert width is not None
    out_enc = x.encoding if output_encoding is None else _as_encoding(output_encoding)
    amt_width = amount.bit_width
    if amt_width is None:
        raise ValueError("The shift amount must be an unsigned integer")
    if amount.signed:
        raise ValueError("The shift amount must be unsigned; use cast to convert it")
    try:
        batch_shape = numpy.broadcast_shapes(x.batch_shape, amount.batch_shape)
    except ValueError:
        raise ValueError(f"Mismatched shapes: {x.batch_shape} vs {amount.batch_shape}") from None
    _check_operands(ev, x, amount)

    top_fill = x.signed and not left and not rotate
    same = x is amount
    if x.batch_shape != batch_shape:
        x = ev.copy_bit(x, batch_shape + (width,))
        same = False
    if amount.batch_shape != batch_shape:
        amount = ev.copy_bit(amount, batch_shape + (amt_width,))
        same = False
    if same:
        amount = x

    if width == 1 and (rotate or top_fill):
        return to_encoding(ev, x, out_enc) if x.encoding is not out_enc else ev.copy_bit(x)

    x, amount = _unit_signed_pair(ev, x, amount)
    cur = ev.unpack_bits(x)
    controls = ev.unpack_bits(amount)
    if rotate:
        stages = [(c, (1 << d) % width) for d, c in enumerate(controls) if (1 << d) % width]
        high: list[BitArray] = []
    else:
        n_stages = (width - 1).bit_length()
        stages = [(c, 1 << d) for d, c in enumerate(controls[:n_stages])]
        high = controls[n_stages:]

    stage_specs: list[tuple[BitArray, list[int], list[tuple[int, int]], list[int]]] = []
    stage_widths: list[int] = []
    for c, step in stages:
        zero_out: list[int] = []
        mux_targets: list[tuple[int, int]] = []
        unique_srcs: list[int] = []
        seen_srcs: set[int] = set()
        for i in range(width):
            if rotate:
                src_idx: int | None = (i - step) % width if left else (i + step) % width
            elif left:
                src_idx = i - step if i >= step else None
            else:
                src_idx = i + step if i + step < width else (width - 1 if top_fill else None)
            if src_idx == i:
                continue
            if src_idx is None:
                zero_out.append(i)
            else:
                mux_targets.append((i, src_idx))
                if src_idx not in seen_srcs:
                    seen_srcs.add(src_idx)
                    unique_srcs.append(src_idx)
        stage_specs.append((c, zero_out, mux_targets, unique_srcs))
        stage_widths.append(len(zero_out) + len(unique_srcs))
        if mux_targets:
            stage_widths.append(len(mux_targets))

    high_sign = 1 if top_fill else -1
    high_terms: list[tuple[int, BitArray]] = [(high_sign, c) for c in high]
    tie: BitArray | None = None
    overlap: set[int] = set()
    if high and stage_widths and not isinstance(ev, Batch):
        sms, small = ev._rotation_widths()
        overlap = _plan_shift_overlap(
            stage_widths, _shift_high_widths(len(high), top_fill), x.lanes, sms, small)

    def run_wave(wave_items: list[tuple[_LinearExpr, str]], wave_idx: int) -> list[BitArray]:
        nonlocal high_terms, tie
        if wave_idx not in overlap:
            return ev.pbs_wave(wave_items)
        base = len(wave_items)
        if len(high_terms) > 1:
            groups = [high_terms[k:k + 3] for k in range(0, len(high_terms), 3)]
            alone = groups.pop() if len(groups[-1]) == 1 else []
            extra = [
                (ev.linear_comb(group, constant_t32=high_sign * (len(group) - 1) * SIGNED_THETA), 'sign_s')
                for group in groups]
            out = ev.pbs_wave(wave_items + extra)
            high_terms = [(1, bit) for bit in out[base:]] + alone
            return out[:base]
        # top_fill with reduced high_terms: cur[-1] is the unchanged sign bit of x.
        extra = [_two_input_expr_and_lut(ev, 'xnor', high_terms[0][1], cur[-1], Encoding.SIGNED)]
        out = ev.pbs_wave(wave_items + extra)
        tie = out[base]
        return out[:base]

    wave_idx = 0
    for idx, (c, zero_out, mux_targets, unique_srcs) in enumerate(stage_specs):
        last_stage = (idx == len(stage_specs) - 1) and not high
        stage_enc = out_enc if last_stage else Encoding.SIGNED
        wave1 = [_two_input_expr_and_lut(ev, 'andyn', cur[i], c, stage_enc) for i in zero_out]
        wave1.extend(_two_input_expr_and_lut(ev, 'xnor', c, cur[s], Encoding.SIGNED) for s in unique_srcs)
        first = run_wave(wave1, wave_idx)
        wave_idx += 1
        nxt = list(cur)
        for i, bit in zip(zero_out, first):
            nxt[i] = bit
        ties = dict(zip(unique_srcs, first[len(zero_out):]))
        if mux_targets:
            lut = _lut_name('sign', stage_enc)
            wave2 = [
                (ev.linear_comb([(1, cur[s]), (1, cur[i]), (1, ties[s])]), lut)
                for i, s in mux_targets]
            convert_top = last_stage and top_fill and cur[-1].encoding is not stage_enc
            if convert_top:
                wave2.append(_refresh_item(ev, (1, cur[-1]), stage_enc))
            res = run_wave(wave2, wave_idx)
            wave_idx += 1
            for (i, _), bit in zip(mux_targets, res):
                nxt[i] = bit
            if convert_top:
                nxt[-1] = res[-1]
        cur = nxt

    if high:
        if len(high_terms) > 1:
            high_terms = [_threshold_trees(ev, [high_terms], high_sign, Encoding.SIGNED)[0]]
        if top_fill:
            if tie is None:
                (tie,) = ev.pbs_wave([
                    _two_input_expr_and_lut(ev, 'xnor', high_terms[0][1], cur[-1], Encoding.SIGNED)])
            lut = _lut_name('sign', out_enc)
            wave2 = [(ev.linear_comb([(1, cur[-1]), (1, cur[i]), (1, tie)]), lut) for i in range(width - 1)]
            convert_top = cur[-1].encoding is not out_enc
            if convert_top:
                wave2.append(_refresh_item(ev, (1, cur[-1]), out_enc))
            res = ev.pbs_wave(wave2)
            top = res[-1] if convert_top else cur[-1]
            return ev.pack_bits(res[:width - 1] + [top], signed=True)
        inside = high_terms[0]
        lut = _lut_name('sign', out_enc)
        cur = ev.pbs_wave([(ev.linear_comb([(1, b), inside], constant_t32=-SIGNED_THETA), lut) for b in cur])
    return ev.pack_bits(cur, signed=x.signed)


def shift_left(
        ev: Evaluator, x: BitArray, amount: int | BitArray, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``x * 2**amount`` modulo ``2**bit_width`` for an encrypted ``x`` and unsigned ``amount``.

    ``x`` must be a :py:class:`BitArray` of integers (wrap a public value with
    :py:func:`constant` first if needed). ``amount`` is a public nonnegative integer or an
    encrypted unsigned integer, which may have a different width and broadcasts batch shapes
    with ``x``.

    Amounts at or above ``x.bit_width`` give ``0``. A public amount needs no bootstraps when
    ``output_encoding`` matches ``x.encoding`` (the default); changing encoding adds one
    bootstrap per bit. An encrypted ``amount`` uses a barrel shifter.
    """
    if isinstance(amount, BitArray):
        return _encrypted_shift(ev, x, amount, left=True, rotate=False, output_encoding=output_encoding)
    x, shift = _shift_operands(x, amount)
    width = x.bit_width
    assert width is not None
    _check_recorded(ev, x)
    _check_operands(ev, x)
    out_enc = x.encoding if output_encoding is None else _as_encoding(output_encoding)
    shift = min(shift, width)
    bits = _zeros(ev, x, shift) + ev.unpack_bits(x)
    res = ev.pack_bits(bits[:width], signed=x.signed)
    return res if res.encoding is out_enc else to_encoding(ev, res, out_enc)


def shift_right(
        ev: Evaluator, x: BitArray, amount: int | BitArray, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """``x // 2**amount``, rounded down also for negative integers.

    ``x`` must be an encrypted integer, and ``amount`` is a public nonnegative integer or an
    encrypted unsigned integer (possibly of a different width). Amounts at or above
    ``x.bit_width`` give ``0`` for unsigned or nonnegative signed integers, and ``-1`` (all
    sign bits) for negative signed integers. See :py:func:`shift_left` for broadcasting and
    ``output_encoding``.
    """
    if isinstance(amount, BitArray):
        return _encrypted_shift(ev, x, amount, left=False, rotate=False, output_encoding=output_encoding)
    x, shift = _shift_operands(x, amount)
    width = x.bit_width
    assert width is not None
    _check_recorded(ev, x)
    _check_operands(ev, x)
    out_enc = x.encoding if output_encoding is None else _as_encoding(output_encoding)
    shift = min(shift, width)
    res = ev.pack_bits(_extended_bits(ev, x, shift)[shift:], signed=x.signed)
    return res if res.encoding is out_enc else to_encoding(ev, res, out_enc)


def rotate_left(
        ev: Evaluator, x: BitArray, amount: int | BitArray, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """Rotate the bits of encrypted ``x`` by ``amount mod x.bit_width`` towards the highest bit.

    ``amount`` is a public nonnegative integer or an encrypted unsigned integer (possibly of a
    different width), including for widths that are not powers of two. Rotating a 1-bit integer
    returns the broadcast identity. See :py:func:`shift_left` for broadcasting and
    ``output_encoding``.
    """
    if isinstance(amount, BitArray):
        return _encrypted_shift(ev, x, amount, left=True, rotate=True, output_encoding=output_encoding)
    x, shift = _shift_operands(x, amount)
    width = x.bit_width
    assert width is not None
    return rotate_right(ev, x, -shift % width, output_encoding=output_encoding)


def rotate_right(
        ev: Evaluator, x: BitArray, amount: int | BitArray, *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """Rotate the bits of encrypted ``x`` by ``amount mod x.bit_width`` towards the lowest bit.

    ``amount`` is a public nonnegative integer or an encrypted unsigned integer (possibly of a
    different width), including for widths that are not powers of two. Rotating a 1-bit integer
    returns the broadcast identity. See :py:func:`shift_left` for broadcasting and
    ``output_encoding``.
    """
    if isinstance(amount, BitArray):
        return _encrypted_shift(ev, x, amount, left=False, rotate=True, output_encoding=output_encoding)
    x, shift = _shift_operands(x, amount)
    width = x.bit_width
    assert width is not None
    _check_recorded(ev, x)
    _check_operands(ev, x)
    out_enc = x.encoding if output_encoding is None else _as_encoding(output_encoding)
    bits, shift = ev.unpack_bits(x), shift % width
    res = ev.pack_bits(bits[shift:] + bits[:shift], signed=x.signed)
    return res if res.encoding is out_enc else to_encoding(ev, res, out_enc)


def concatenate(arrays: Sequence[BitArray], axis: int = 0) -> BitArray:
    """Join encrypted integers or bits along a batch axis.

    The arrays need the same width, type and encoding. The result does not share memory with
    them and has their highest ``l1_norm``.
    """
    if isinstance(arrays, _Transport):
        raise _transport_error(arrays)
    arrays = [] if isinstance(arrays, BitArray) else list(arrays)
    _check_transport(arrays)
    if not arrays or not all(isinstance(x, BitArray) for x in arrays):
        raise TypeError("concatenate requires a nonempty sequence of BitArray")
    first = arrays[0]
    for name in ('bit_width', 'signed', 'encoding'):
        if any(getattr(x, name) != getattr(first, name) for x in arrays):
            raise ValueError(f"concatenate requires arrays with the same {name}")
    axis = _batch_axis(axis, first.batch_shape)
    if any(x.batch_shape[:axis] + x.batch_shape[axis + 1:]
           != first.batch_shape[:axis] + first.batch_shape[axis + 1:] for x in arrays):
        shapes = ' vs '.join(str(x.batch_shape) for x in arrays)
        raise ValueError(f"Mismatched shapes: {shapes}")

    data = [x.data for x in arrays]
    batch = next((x.batch for x in data if hasattr(x, 'batch')), None)
    if batch is not None:
        joined = batch._concatenate(arrays, axis)
        return replace(first, data=joined, l1_norm=max(x.l1_norm for x in arrays))
    encrypted = [isinstance(x, LweSampleArray) for x in data]
    if any(encrypted) != all(encrypted):
        raise TypeError("concatenate cannot join ciphertexts and plaintext phases")
    if encrypted[0]:
        devices = {None if isinstance(x.b, numpy.ndarray) else x.b.device.id for x in data}
        if len(devices) > 1:
            raise ValueError("concatenate requires arrays on the same device")
        with nullcontext() if devices == {None} else first.data.b.device:
            joined = lwe_concatenate(data, axis=axis)
    else:
        joined = numpy.concatenate(data, axis=axis)
    return replace(first, data=joined, l1_norm=max(x.l1_norm for x in arrays))


# ---------------------------------------------------------------------------
# Reductions: totals, public weights, counts, any, all
# ---------------------------------------------------------------------------


# The wiring of a reduction is a Python list with one entry for each added bit.
_MAX_REDUCTION_BITS = 1 << 16


def _batch_axis(axis, batch_shape) -> int:
    if isinstance(axis, (bool, numpy.bool_)):
        raise TypeError("axis must be an integer")
    axis, rank = operator.index(axis), len(batch_shape)
    if not -rank <= axis < rank:
        raise ValueError(f"axis {axis} is out of range for batch shape {batch_shape}")
    return axis % rank


def _check_reduction_size(ev, bits: int, batch_shape=()):
    if bits > _MAX_REDUCTION_BITS:
        raise ValueError(
            f"The reduction adds {bits} bits for each result, but the limit is "
            f"{_MAX_REDUCTION_BITS}; reduce parts and then their results")
    lanes = math.prod(batch_shape)
    if bits * lanes > ev._bit_capacity():
        raise ValueError(
            f"The reduction adds {bits} bits for each of {lanes} results, which needs too much "
            "device memory; use smaller batches")


def _require_axis_zero(axis, name: str):
    if isinstance(axis, (bool, numpy.bool_)) or operator.index(axis) != 0:
        raise ValueError(f"axis must be 0 for {name}, got {axis!r}")


def _reduction_operands(ev, x, axis) -> list[BitArray]:
    """Return the elements of a list, or the slices of a ``BitArray`` along a batch axis."""
    if isinstance(x, BitArray):
        axis = _batch_axis(axis, x.batch_shape)
        count = x.batch_shape[axis]
        _check_reduction_size(ev, count)
        operands = [x[(slice(None),) * axis + (i,)] for i in range(count)]
    else:
        if isinstance(x, _Transport):
            raise _transport_error(x)
        operands = list(x)
        _check_transport(operands)
        if not all(isinstance(v, BitArray) for v in operands):
            raise TypeError("Expected a BitArray or a list of BitArray")
        _require_axis_zero(axis, "a list")
    if not operands:
        raise ValueError("A reduction needs at least one operand")
    return operands


def _reduction_shape(operands) -> tuple[int, ...]:
    shapes = {v.batch_shape for v in operands}
    try:
        return numpy.broadcast_shapes(*shapes)
    except ValueError:
        raise ValueError(f"Mismatched shapes: {' vs '.join(map(str, sorted(shapes)))}") from None


def _public_integer(value, name: str) -> int:
    _check_transport(value)
    if (isinstance(value, (bool, numpy.timedelta64))
            or not isinstance(value, (int, numpy.integer))):
        raise ValueError(f"{name} must be a public integer, got {value!r}")
    return int(value)


def _integer_type(low: int, high: int) -> tuple[bool, int]:
    """Return ``(signed, bit_width)`` of the smallest type for integers from ``low`` to ``high``."""
    if low < 0:
        return True, 1 + max((~low).bit_length(), max(high, 0).bit_length())
    return False, max(high.bit_length(), 1)


def sum_of(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, bit_width: int | None = None, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Sum of encrypted integers. See :py:func:`weighted_sum` for ``x`` and the result type."""
    operands = _reduction_operands(ev, x, axis)
    return weighted_sum(
        ev, operands, [1] * len(operands), bit_width=bit_width, output_encoding=output_encoding)


def weighted_sum(
        ev: Evaluator, x: BitArray | Sequence[BitArray],
        weights: Sequence[int | numpy.integer[Any]] | NDArray[numpy.integer[Any]],
        axis: int = 0, offset: int = 0, bit_width: int | None = None, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``sum(weights[i] * x[i]) + offset`` with public integers ``weights`` and ``offset``.

    ``x`` is a :py:class:`BitArray` of integers, reduced along the batch axis ``axis``, or a
    list of them. The integers in a list can have different widths and types, and their
    batch shapes broadcast. Zero operands raise ``ValueError``. ``ev.pack_bits([flags])``
    makes 1-bit integers of encrypted bits.

    The result is signed if the ranges of the operands allow a negative sum. By default it has
    the smallest width that holds every possible sum. A larger sum than 64 bits needs
    ``bit_width``. Then the result is the sum modulo ``2**bit_width``.
    """
    operands = [_encrypted_integer(v) for v in _reduction_operands(ev, x, axis)]
    _check_recorded(ev, *operands)
    _check_operands(ev, *operands)
    out_enc = _as_encoding(output_encoding)
    weights = [_public_integer(w, "Each weight") for w in weights]
    if len(weights) != len(operands):
        raise ValueError(f"Expected {len(operands)} weights, one for each operand, got {len(weights)}")
    low = high = offset = _public_integer(offset, "offset")
    for weight, v in zip(weights, operands):
        smallest = -1 << (v.bit_width - 1) if v.signed else 0
        ends = weight * smallest, weight * (smallest + (1 << v.bit_width) - 1)
        low, high = low + min(ends), high + max(ends)
    signed, width = _integer_type(low, high)
    if bit_width is not None:
        width = _check_width(bit_width)
    elif width > 64:
        raise ValueError(
            f"The sum needs {width} bits, but integers have at most 64; "
            "pass bit_width to get the sum modulo 2**bit_width")

    batch_shape = _reduction_shape(operands)
    half = 1 << (width - 1)
    multiples = []
    terms = 0
    for weight, v in zip(weights, operands):
        # Weights are equal modulo 2**width. The smallest has the fewest digits.
        shifts = min(_signed_digits((weight + half) % (2 * half) - half), key=len)
        if shifts:
            terms += sum(min(v.bit_width, width - shift) for shift, _ in shifts)
            if terms > _MAX_REDUCTION_BITS:
                _check_reduction_size(ev, terms)
            multiples.append((v, shifts))
    _check_reduction_size(ev, max(terms, width), batch_shape)
    if len(multiples) == 1 and offset % (2 * half) == 0 and [d for _, d in multiples[0][1]] == [1]:
        # A power of two only moves the bits of the extended operand.
        v, shifts = multiples[0]
        multiples = [(cast(ev, v, width, signed=False), shifts)]

    constant = offset - sum(
        _digit_corrections(v.bit_width, v.signed)[digit] << shift
        for v, shifts in multiples for shift, digit in shifts)
    # A 1 in the highest column only inverts the highest bit.
    cols = [[True] if constant >> c & 1 and c < width - 1 else [] for c in range(width)]
    for v, shifts in multiples:
        bits = ev.unpack_bits(v)
        if v.batch_shape != batch_shape:
            bits[:width] = [ev.copy_bit(bit, batch_shape) for bit in bits[:width]]
        _append_multiple(cols, bits, shifts, v.signed)
    return _dadda_product(
        ev, cols, batch_shape, out_enc, signed=signed, invert_top=constant >> (width - 1) & 1 == 1)


def _reduction_flags(ev, x, axis) -> tuple[list[BitArray], tuple[int, ...]]:
    """Return the bits of each integer, or the flags along an axis or in a list, and their shape."""
    if isinstance(x, BitArray) and x.bit_width is not None:
        _require_axis_zero(axis, "integers, because the reduction is over their bits")
        flags = ev.unpack_bits(x)
    else:
        flags = _reduction_operands(ev, x, axis)
        if any(flag.bit_width is not None for flag in flags):
            raise TypeError("A list must contain encrypted bits, not integers")
    batch_shape = _reduction_shape(flags)
    _check_reduction_size(ev, len(flags), batch_shape)
    return [flag if flag.shape == batch_shape else ev.copy_bit(flag, batch_shape)
            for flag in flags], batch_shape


def count_ones(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Number of 1 bits as an unsigned integer with the smallest width for every possible count.

    For encrypted integers this counts the bits of each integer. For encrypted bits, such as
    comparison results, it counts along the batch axis ``axis``, or over a list of them.
    Zero bits raise ``ValueError``.
    """
    flags, batch_shape = _reduction_flags(ev, x, axis)
    cols = [[] for _ in range(len(flags).bit_length())]
    cols[0] = [(1, flag) for flag in flags]
    return _dadda_product(ev, cols, batch_shape, _as_encoding(output_encoding))


def _combine_flags(ev, x, axis, gate: str, sign: int, output_encoding) -> BitArray:
    out_enc = _as_encoding(output_encoding)
    flags, batch_shape = _reduction_flags(ev, x, axis)
    terms = [(1, flag) for flag in flags]
    if len(terms) == 1:
        return _term_bits(ev, terms, batch_shape, out_enc)[0]
    if any(flag.encoding is Encoding.BOOLEAN for flag in flags):
        # Three raw Boolean bits would exceed the noise limit.
        enc = out_enc if len(flags) == 2 else Encoding.SIGNED
        terms = [(1, bit) for bit in ev.pbs_wave([
            _two_input_expr_and_lut(ev, gate, *flags[i:i + 2], enc) if i + 1 < len(flags)
            else _refresh_item(ev, terms[i], enc)
            for i in range(0, len(flags), 2)])]
    return _threshold_trees(ev, [terms], sign, out_enc)[0][1]


def any_of(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Encrypted bit that is 1 if at least one bit is 1. See :py:func:`count_ones` for ``x``."""
    return _combine_flags(ev, x, axis, 'or', 1, output_encoding)


def all_of(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Encrypted bit that is 1 if every bit is 1. See :py:func:`count_ones` for ``x``."""
    return _combine_flags(ev, x, axis, 'and', -1, output_encoding)


# ---------------------------------------------------------------------------
# Division by a public integer and lookup in a public table
# ---------------------------------------------------------------------------


def _division_factors(bit_width: int, signed: bool, divisor: int):
    """Return ``(shift, factors, first, last)`` for an odd divisor above 1.

    Each constant from ``first`` to ``last`` gives
    ``x // divisor == (sum(factors[i] * x_i) + constant) >> shift`` for every ``x``.

    Let ``w_i`` be the weight of the bit ``x_i``, ``error_i = divisor * factors[i] - w_i * 2**shift``
    and ``x = divisor * q + r``. Then ``divisor`` times the sum is
    ``divisor * q * 2**shift + r * 2**shift + (errors of the 1 bits) + divisor * constant``.
    The shift gives ``q`` if everything after the first term is at least 0 and less than
    ``divisor * 2**shift`` for ``r = 0`` and ``r = divisor - 1`` with the extreme errors.
    """
    weights = [1 << i for i in range(bit_width)]
    if signed:
        weights[-1] = -weights[-1]
    shift = divisor.bit_length()
    while True:
        factors = [((w << (shift + 1)) + divisor) // (2 * divisor) for w in weights]  # nearest
        errors = [divisor * factor - (w << shift) for factor, w in zip(factors, weights)]
        first = -(sum(e for e in errors if e < 0) // divisor)
        last = ((1 << shift) - 1 - sum(e for e in errors if e > 0)) // divisor
        if first <= last:
            return shift, factors, first, last
        shift += 1


def _quotient(ev, x, divisor: int, out_enc: Encoding) -> BitArray:
    """``x // divisor`` with only the bits that this quotient needs."""
    if divisor >= 1 << (x.bit_width - x.signed):
        if not x.signed:
            return ev.trivial_constant(False, x.batch_shape + (1,), encoding=out_enc, bit_width=1)
        power, divisor = x.bit_width - 1, 1  # 0 or -1, a copy of the sign
    else:
        power = (divisor & -divisor).bit_length() - 1
        divisor >>= power
    if power:
        x = ev.pack_bits(ev.unpack_bits(x)[power:], signed=x.signed)
    if divisor == 1:
        return to_encoding(ev, x, out_enc)

    low = -1 << (x.bit_width - 1) if x.signed else 0
    _, width = _integer_type(low // divisor, (low + (1 << x.bit_width) - 1) // divisor)
    shift, factors, first, last = _division_factors(x.bit_width, x.signed, divisor)
    width += shift
    digits = [[(j, digit) for j, digit in min(_signed_digits(factor), key=len) if j < width]
              for factor in factors]
    _check_reduction_size(ev, sum(map(len, digits)), x.batch_shape)
    # A term with a negative weight is -b = NOT b - 1.
    correction = sum(1 << j for terms in digits for j, digit in terms if digit < 0)
    start = (first - correction) % (1 << width)
    constant = start + last - first
    while constant and constant & (constant - 1) >= start:  # fewest 1 bits in the range
        constant &= constant - 1
    # A 1 in the highest column only inverts the highest bit.
    cols = [[True] if constant >> c & 1 and c < width - 1 else [] for c in range(width)]
    for bit, terms in zip(ev.unpack_bits(_unit_signed(ev, x)), digits):
        for j, digit in terms:
            cols[j].append((digit, bit))
    return _dadda_product(
        ev, cols, x.batch_shape, out_enc, signed=x.signed,
        invert_top=constant >> (width - 1) & 1 == 1, skip=shift)


def _division_operands(x: object, divisor: object) -> tuple[BitArray, int]:
    x_arr, div = _encrypted_integer(x), _public_integer(divisor, "The divisor")
    if div < 1:
        raise ValueError(f"The divisor must be positive, got {div}")
    return x_arr, div


def _shared_and_trees(
        ev: Evaluator, trees: Sequence[Sequence[tuple[int, BitArray]]]
) -> list[tuple[int, BitArray]]:
    """Evaluate AND trees in shared waves, deduplicating identical groups per wave."""
    current = [list(terms) for terms in trees]
    while any(len(terms) > 1 for terms in current):
        unique: dict[tuple[tuple[int, int], ...], list[tuple[int, BitArray]]] = {}
        layout: list[tuple[list[tuple[tuple[int, int], ...]], list[tuple[int, BitArray]]]] = []
        for terms in current:
            groups = [terms[i:i + 3] for i in range(0, len(terms), 3)]
            alone = groups.pop() if len(groups[-1]) == 1 else []
            keys = []
            for group in groups:
                key = tuple((s, id(bit)) for s, bit in group)
                unique.setdefault(key, group)
                keys.append(key)
            layout.append((keys, alone))
        items = [
            (ev.linear_comb(group, constant_t32=-(len(group) - 1) * SIGNED_THETA), 'sign_s')
            for group in unique.values()]
        results = dict(zip(unique, ev.pbs_wave(items)))
        current = [[(1, results[key]) for key in keys] + alone for keys, alone in layout]
    return [terms[0] for terms in current]


def _sub_with_carry_out(
        ev: Evaluator, a_bits: Sequence[BitArray], b_bits: Sequence[BitArray],
        batch_shape: tuple[int, ...]) -> tuple[BitArray, BitArray]:
    """Return ``(a - b mod 2^n, carry_out)`` for equal-length unit signed bit lists.

    ``carry_out`` is 1 iff ``a >= b`` (no borrow).
    """
    n = len(a_bits)
    pairs: list[tuple[Any, Any]] = [((1, ai), (-1, bi)) for ai, bi in zip(a_bits, b_bits)]
    pairs.append((False, False))
    last: list[tuple[Any, ...]] = [*pairs[:-1], ()]
    sym_pairs = tuple((('a', j), ('b', j)) for j in range(n + 1))
    sym_last = (*sym_pairs[:-1], ())
    sms, small = ev._rotation_widths()
    plan, _ = _carry_plan(sym_pairs, True, sym_last, math.prod(batch_shape), sms, small)
    out = _prefix_eval(ev, pairs, True, last, batch_shape, Encoding.SIGNED, plan)
    return ev.pack_bits(out[:n]), out[n]


def _conditional_negate(
        ev: Evaluator, x: BitArray, flag: BitArray, init: bool | BitArray,
        out_enc: Encoding) -> BitArray:
    """Return ``(~x if init else -x) if flag else x`` for unit signed operands with ``init <= flag``."""
    bits = [(1, b) for b in ev.unpack_bits(x)]
    K = len(bits)
    flag_term = (1, flag)
    r0: bool | tuple[int, BitArray] = init if isinstance(init, bool) else (1, init)
    r0_sym: bool | tuple[str, int] = init if isinstance(init, bool) else ('r', 0)
    sym_pairs = tuple(('s', ('x', i)) for i in range(K))
    sym_last = tuple((('x', i),) for i in range(K))
    sms, small = ev._rotation_widths()
    plan, _ = _carry_plan(
        sym_pairs, r0_sym, sym_last, x.lanes, sms, small, out_enc is not Encoding.SIGNED)
    out = _prefix_eval(
        ev, [(flag_term, b) for b in bits], r0, [(b,) for b in bits], x.batch_shape, out_enc, plan)
    return ev.pack_bits(out, signed=True)


def _long_division(
        ev: Evaluator, a: BitArray, b: BitArray, *, need_remainder: bool, need_d_is_zero: bool,
        out_enc: Encoding) -> tuple[BitArray, BitArray | None, BitArray | None]:
    """Unsigned restoring division of equal-width unit signed integers.

    For ``b == 0`` the quotient has all 1 bits and the remainder is ``a``.
    """
    K = a.bit_width
    assert K is not None
    a_bits, b_bits = ev.unpack_bits(a), ev.unpack_bits(b)
    zero: dict[int, bool | tuple[int, BitArray]] = {K - 1: True}
    # Reverse suffixes from MSB downward so identical leading triples share gates.
    spans = [[(-1, b_bits[j]) for j in range(K - 1, i, -1)] for i in range(K - 1)]
    if need_d_is_zero:
        spans.append([(-1, b_bits[j]) for j in range(K - 1, -1, -1)])
    if spans:
        reduced = _shared_and_trees(ev, spans)
        if K > 1:
            zero.update(zip(range(K - 1), reduced[:K - 1]))
        if need_d_is_zero:
            z_sign, z_bit = reduced[-1]
            d_is_zero: BitArray | None = z_bit if z_sign > 0 else ev.negate_bit(z_bit)
        else:
            d_is_zero = None
    else:
        d_is_zero = None

    rest_bits: list[BitArray] = []
    quotient_bits: list[BitArray] = []
    remainder: BitArray | None = None

    for i in range(K - 1, -1, -1):
        rest_bits = [a_bits[i]] + rest_bits
        n = len(rest_bits)
        rest_arr = ev.pack_bits(rest_bits)
        if i == 0 and not need_remainder:
            quotient_bits.insert(0, le(ev, b, rest_arr))
            break
        diff, carry_out = _sub_with_carry_out(ev, rest_bits, b_bits[:n], a.batch_shape)
        guard = zero[n - 1]
        if isinstance(guard, bool):
            q_bit = carry_out
        else:
            (q_bit,) = ev.pbs_wave([
                (ev.linear_comb([(1, carry_out), guard], constant_t32=-SIGNED_THETA), 'sign_s')])
        quotient_bits.insert(0, q_bit)
        step_enc = out_enc if (i == 0 and not need_d_is_zero) else Encoding.SIGNED
        updated = select(ev, q_bit, diff, rest_arr, output_encoding=step_enc)
        if i == 0:
            remainder = updated
        else:
            rest_bits = ev.unpack_bits(updated)

    quotient = ev.pack_bits(quotient_bits)
    if not need_d_is_zero and quotient.encoding is not out_enc:
        quotient = to_encoding(ev, quotient, out_enc)
    return quotient, remainder, d_is_zero


def _encrypted_divide(
        ev: Evaluator, x: BitArray | Integers, divisor: BitArray, *, need_remainder: bool,
        output_encoding: Encoding | str) -> tuple[BitArray, BitArray | None]:
    out_enc = _as_encoding(output_encoding)
    width = divisor.bit_width
    if width is None:
        raise ValueError("Integer operations require BitArray operands with bit_width >= 1")
    if isinstance(x, BitArray):
        if x.bit_width is None:
            raise ValueError("Integer operations require BitArray operands with bit_width >= 1")
        _check_same_type((x, divisor))
        try:
            batch_shape = numpy.broadcast_shapes(x.batch_shape, divisor.batch_shape)
        except ValueError:
            raise ValueError(f"Mismatched shapes: {x.batch_shape} vs {divisor.batch_shape}") from None
        _check_operands(ev, x, divisor)
        same = x is divisor
        a = x if x.batch_shape == batch_shape else ev.copy_bit(x, batch_shape + (width,))
        b = a if same else (
            divisor if divisor.batch_shape == batch_shape else ev.copy_bit(divisor, batch_shape + (width,)))
    else:
        _check_operands(ev, divisor)
        bits = _public_bits(x, width, divisor.signed)
        try:
            batch_shape = numpy.broadcast_shapes(bits.shape[:-1], divisor.batch_shape)
        except ValueError:
            raise ValueError(f"Mismatched shapes: {bits.shape[:-1]} vs {divisor.batch_shape}") from None
        a_const = ev.trivial_constant(
            bits, bits.shape, encoding=divisor.encoding, bit_width=width, signed=divisor.signed)
        a = a_const if a_const.batch_shape == batch_shape else ev.copy_bit(a_const, batch_shape + (width,))
        b = divisor if divisor.batch_shape == batch_shape else ev.copy_bit(divisor, batch_shape + (width,))

    a, b = _unit_signed_pair(ev, a, b)
    if not a.signed:
        quotient, remainder, _ = _long_division(
            ev, a, b, need_remainder=need_remainder, need_d_is_zero=False, out_enc=out_enc)
        return quotient, remainder

    sa, sb = ev.unpack_bits(a)[-1], ev.unpack_bits(b)[-1]
    ax = absolute(ev, a)
    ad = ax if a is b else absolute(ev, b)
    q_u, r_u, d_is_zero = _long_division(
        ev, ax, ad, need_remainder=True, need_d_is_zero=True, out_enc=Encoding.SIGNED)
    assert r_u is not None and d_is_zero is not None
    diff_sign = bitwise_xor(ev, sa, sb, output_encoding=Encoding.SIGNED)
    rem_nz = any_of(ev, r_u)
    flag_items = [
        (ev.linear_comb([(1, diff_sign), (-1, d_is_zero)], constant_t32=-SIGNED_THETA), 'sign_s'),
        (ev.linear_comb(
            [(1, diff_sign), (-1, d_is_zero), (1, rem_nz)],
            constant_t32=-2 * SIGNED_THETA), 'sign_s'),
    ]
    if need_remainder:
        flag_items.append(
            (ev.linear_comb([(1, diff_sign), (1, rem_nz)], constant_t32=-SIGNED_THETA), 'sign_s'))
    flags = ev.pbs_wave(flag_items)
    diff_sign_q, q_init = flags[0], flags[1]
    quotient = _conditional_negate(ev, q_u, diff_sign_q, q_init, out_enc)
    if not need_remainder:
        return quotient, None
    adjust = flags[2]
    r_mag = select(ev, adjust, sub(ev, ad, r_u), r_u)
    remainder = _conditional_negate(ev, r_mag, sb, False, out_enc)
    return quotient, remainder


@overload
def floor_divide(
    ev: Evaluator, x: BitArray, divisor: int | BitArray, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
@overload
def floor_divide(
    ev: Evaluator, x: Integers, divisor: BitArray, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
def floor_divide(
        ev: Evaluator, x: BitArray | Integers, divisor: int | BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``x // divisor`` rounded down as in Python, for a public positive or encrypted ``divisor``.

    A public power of two needs no bootstraps when ``output_encoding`` matches ``x.encoding``.
    An encrypted ``divisor`` broadcasts batch shapes with ``x`` and must have the same width
    and type; a public ``x`` takes the type of ``divisor``. For signed integers, the overflow
    ``(-2**(bit_width - 1)) // -1`` wraps modulo ``2**bit_width``.

    Division by an encrypted zero cannot raise an error: the quotient has all 1 bits
    (``2**bit_width - 1`` for unsigned integers, ``-1`` for signed integers). Test the divisor
    with ``integer.eq(ev, divisor, 0)``. Unsigned ``floor_divide`` skips the final remainder
    step; signed ``floor_divide`` still computes the unsigned remainder internally for floor
    rounding. Encrypted division is sequential in ``bit_width`` and much slower than public
    division; prefer a public divisor when possible.
    """
    if isinstance(divisor, BitArray):
        quotient, _ = _encrypted_divide(
            ev, x, divisor, need_remainder=False, output_encoding=output_encoding)
        return quotient
    x_arr, pub_div = _division_operands(x, divisor)
    _check_recorded(ev, x_arr)
    _check_operands(ev, x_arr)
    return cast(ev, _quotient(ev, x_arr, pub_div, _as_encoding(output_encoding)), x_arr.bit_width)


@overload
def divide(
    ev: Evaluator, x: BitArray, divisor: int | BitArray, *,
    output_encoding: Encoding | str = ...) -> tuple[BitArray, BitArray]: ...
@overload
def divide(
    ev: Evaluator, x: Integers, divisor: BitArray, *,
    output_encoding: Encoding | str = ...) -> tuple[BitArray, BitArray]: ...
def divide(
        ev: Evaluator, x: BitArray | Integers, divisor: int | BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> tuple[BitArray, BitArray]:
    """Return ``(x // divisor, x % divisor)`` for a public positive or encrypted ``divisor``.

    The rounding is that of Python: -7 divided by 10 gives -1 and 3, and 7 divided by -3 gives
    -3 and -2. A nonzero remainder has the sign of ``divisor``. For a public ``divisor``, the
    quotient has the width and type of ``x``, and the remainder is unsigned with the smallest
    width for every possible remainder (raising ``ValueError`` if that needs more than 64 bits).

    An encrypted ``divisor`` broadcasts batch shapes with ``x`` and must have the same width
    and type (a public ``x`` takes the type of ``divisor``); both results keep that width and
    type. For signed integers, ``(-2**(bit_width - 1)) // -1`` wraps modulo ``2**bit_width``
    with remainder ``0``.

    Division by an encrypted zero cannot raise an error: the quotient has all 1 bits
    (``2**bit_width - 1`` for unsigned integers, ``-1`` for signed integers) and the remainder
    is ``x`` unchanged, so ``q * divisor + r == x`` modulo ``2**bit_width`` still holds. Test
    the divisor with ``integer.eq(ev, divisor, 0)`` and choose a fallback with
    :py:func:`select`. Encrypted division is sequential in ``bit_width`` and much slower than
    public division. :py:func:`floor_divide` returns only the quotient and can save bootstraps.
    """
    if isinstance(divisor, BitArray):
        quotient, remainder = _encrypted_divide(
            ev, x, divisor, need_remainder=True, output_encoding=output_encoding)
        assert remainder is not None
        return quotient, remainder
    x_arr, pub_div = _division_operands(x, divisor)
    x_width = x_arr.bit_width
    assert x_width is not None
    _check_recorded(ev, x_arr)
    _check_operands(ev, x_arr)
    out_enc = _as_encoding(output_encoding)
    below = not x_arr.signed and pub_div >= 1 << x_width  # x is the remainder
    _, width = _integer_type(0, (1 << x_width if below else pub_div) - 1)
    if width > 64:
        raise ValueError(
            f"The remainder needs {width} bits, but integers have at most 64; "
            "use floor_divide for the quotient")
    if below or pub_div & (pub_div - 1) == 0:
        # Both results are copies of the bits of x.
        x_arr = to_encoding(ev, x_arr, out_enc)
        quotient = _quotient(ev, x_arr, pub_div, out_enc)
    else:
        x_arr = _unit_signed(ev, x_arr)
        quotient = _quotient(ev, x_arr, pub_div, Encoding.SIGNED)
    weights = [0, 0] if pub_div == 1 else [1, 0 if below else -pub_div]
    remainder = weighted_sum(
        ev, [x_arr, quotient], weights, bit_width=width, output_encoding=out_enc)
    return (cast(ev, to_encoding(ev, quotient, out_enc), x_width),
            replace(remainder, signed=False))


def _check_lookup_index(size: int, index: BitArray) -> tuple[int, int]:
    """Validate ``size`` against an encrypted unsigned ``index``; return ``(index_width, low_width)``."""
    index = _encrypted_integer(index)
    index_width = index.bit_width
    assert index_width is not None
    if index.signed:
        raise ValueError("The index must be unsigned; use cast to convert it")
    if size < 1:
        raise ValueError("The table needs at least one entry")
    if size > 1 << index_width:
        raise ValueError(
            f"The table has {size} entries, but an index of {index_width} bits reaches only "
            f"{1 << index_width}")
    if size > _MAX_REDUCTION_BITS:
        raise ValueError(f"The table has {size} entries, but the limit is {_MAX_REDUCTION_BITS}")
    return index_width, (size - 1).bit_length()


def _decode_index_matches(
        ev: Evaluator, index: BitArray, low_width: int, values: Sequence[int]
) -> tuple[dict[int, tuple[int, BitArray]], list[tuple[int, BitArray]]]:
    """Return ``(matches, in_range)`` where ``matches[v]`` is the term ``index == v``."""
    bits = ev.unpack_bits(_unit_signed(ev, index))
    low, high = bits[:low_width], bits[low_width:]
    # Decode groups of low bits, so that a value and "high bits are 0" are at most three terms.
    parts = [part.tolist() for part in numpy.array_split(range(low_width), 2 if high else 3) if part.size]
    groups: dict[tuple[tuple[int, int], ...], list[tuple[int, BitArray]]] = {}
    for value in values:
        for part in parts:
            key = tuple((i, value >> i & 1) for i in part)
            groups[key] = [(1 if bit else -1, low[i]) for i, bit in key]
    trees = [*groups.values(), *([[(-1, bit) for bit in high]] if high else [])]
    decoded = _threshold_trees(ev, trees, -1, Encoding.SIGNED)
    in_range = decoded[len(groups):]
    decoded_groups = dict(zip(groups, decoded))
    matches = dict(zip(values, _threshold_trees(ev, [
        [decoded_groups[tuple((i, value >> i & 1) for i in part)] for part in parts] + in_range
        for value in values], -1, Encoding.SIGNED)))
    return matches, in_range


def _public_indices(index: Integers, size: int) -> NDArray[numpy.intp]:
    """Validate nonnegative public integer indices and clamp out-of-range values to ``size``."""
    _validate_plaintext(index)
    if isinstance(index, numpy.ndarray):
        if index.dtype.kind in 'iu':
            if index.size:
                if index.dtype.kind == 'i' and int(index.min()) < 0:
                    raise ValueError("The index must be nonnegative integers")
                if size > numpy.iinfo(index.dtype).max:
                    return index.astype(numpy.intp)
                limit = index.dtype.type(size)
                return numpy.where(index < limit, index, limit).astype(numpy.intp)
            return index.astype(numpy.intp, copy=False)
        if index.dtype.kind in 'mM':
            raise ValueError("The index must be nonnegative integers")
    exact = numpy.asarray(index, dtype=object)
    flat = exact.ravel()
    if not all(isinstance(v, (int, numpy.integer))
               and not isinstance(v, (bool, numpy.bool_, numpy.timedelta64)) for v in flat):
        raise ValueError("The index must be nonnegative integers")
    if any(int(v) < 0 for v in flat):
        raise ValueError("The index must be nonnegative integers")
    return numpy.asarray([min(int(v), size) for v in flat], dtype=numpy.intp).reshape(exact.shape)


def _index_table(ev: Evaluator, arr: BitArray, index: Any) -> BitArray:
    """Index ``arr`` along batch axes, deferring concrete-table gathers inside a ``Batch``."""
    if isinstance(ev, Batch) and not isinstance(arr.data, _Pending):
        full = (index if isinstance(index, tuple) else (index,)) + (slice(None),)
        return replace(arr, data=ev._index(arr.data, full))
    return arr[index]


def _lookup_encrypted_table(
        ev: Evaluator, table: BitArray, index: BitArray | Integers, out_enc: Encoding) -> BitArray:
    table = _encrypted_integer(table)
    width = table.bit_width
    assert width is not None
    if not table.batch_shape:
        raise ValueError("The table needs a batch axis")
    lead_shape, size = table.batch_shape[:-1], table.batch_shape[-1]
    signed = table.signed
    if size < 1:
        raise ValueError("The table needs at least one entry")

    if not isinstance(index, BitArray):
        clamped = _public_indices(index, size)
        try:
            batch_shape = numpy.broadcast_shapes(lead_shape, clamped.shape)
        except ValueError:
            raise ValueError(f"Mismatched shapes: {lead_shape} vs {clamped.shape}") from None
        _check_reduction_size(ev, width, batch_shape)
        _check_operands(ev, table)
        if math.prod(batch_shape) == 0 or bool((clamped == size).all()):
            return ev.trivial_constant(
                False, batch_shape + (width,), encoding=out_enc, bit_width=width, signed=signed)
        if clamped.ndim == 0:
            entry = _index_table(ev, table, (Ellipsis, int(clamped)))
            if entry.encoding is not out_enc:
                return to_encoding(ev, entry, out_enc)
            return entry if isinstance(ev, Batch) else ev.copy_bit(entry)
        in_range = clamped < size
        if bool(in_range.all()):
            source, mapped = table, clamped
        else:
            used = numpy.unique(clamped[in_range])
            sub_table = _index_table(ev, table, (Ellipsis, used))
            zero_entry = ev.trivial_constant(
                False, lead_shape + (1, width), encoding=table.encoding, bit_width=width, signed=signed)
            source = concatenate([sub_table, zero_entry], axis=-1)
            mapped = numpy.searchsorted(used, clamped)
        rank, lead_rank = len(batch_shape), len(lead_shape)
        lead_idx = tuple(
            numpy.zeros((1,) * rank, dtype=numpy.intp) if d == 1
            else numpy.arange(d, dtype=numpy.intp).reshape(
                (1,) * (rank - lead_rank + k) + (d,) + (1,) * (lead_rank - 1 - k))
            for k, d in enumerate(lead_shape))
        gathered = _index_table(ev, source, (*lead_idx, mapped))
        return gathered if gathered.encoding is out_enc else to_encoding(ev, gathered, out_enc)

    index_width, low_width = _check_lookup_index(size, index)
    terms = size * width
    if terms > _MAX_REDUCTION_BITS:
        raise ValueError(
            f"The lookup needs {terms} terms for each result, but the limit is "
            f"{_MAX_REDUCTION_BITS}; use a smaller table")
    try:
        batch_shape = numpy.broadcast_shapes(lead_shape, index.batch_shape)
    except ValueError:
        raise ValueError(f"Mismatched shapes: {lead_shape} vs {index.batch_shape}") from None
    high_bits = index_width - low_width
    _check_reduction_size(ev, max(terms, width, high_bits), batch_shape)
    _check_operands(ev, table, index)

    if size == 2 and index_width == 1:
        cond = ev.unpack_bits(index)[0]
        return select(
            ev, cond, _index_table(ev, table, (Ellipsis, 1)),
            _index_table(ev, table, (Ellipsis, 0)), output_encoding=out_enc)

    same = table is index and index.batch_shape == batch_shape
    if index.batch_shape != batch_shape:
        index = ev.copy_bit(index, batch_shape + (index_width,))
    if same:
        table_signed = index = _unit_signed(ev, table)
    else:
        table_signed = _unit_signed(ev, table)
    hot, _ = _decode_index_matches(ev, index, low_width, range(size))
    rows = [ev.unpack_bits(_index_table(ev, table_signed, (Ellipsis, j))) for j in range(size)]
    mask_lut = _lut_name('sign', out_enc if size == 1 else Encoding.SIGNED)
    masked = ev.pbs_wave([
        (ev.linear_comb([hot[j], (1, rows[j][k])], constant_t32=-SIGNED_THETA), mask_lut)
        for j in range(size) for k in range(width)])
    if size == 1:
        return ev.pack_bits(masked, signed=signed)
    groups = [[(1, masked[j * width + k]) for j in range(size)] for k in range(width)]
    merged = _threshold_trees(ev, groups, 1, out_enc)
    return ev.pack_bits([bit for _, bit in merged], signed=signed)


_TWO_BIT_LOOKUP_GATES: dict[tuple[bool, bool, bool, bool], str] = {
    (False, False, False, True): 'and',
    (True, True, True, False): 'nand',
    (False, True, True, True): 'or',
    (True, False, False, False): 'nor',
    (False, False, True, False): 'andny',
    (False, True, False, False): 'andyn',
    (True, False, True, True): 'orny',
    (True, True, False, True): 'oryn',
    (False, True, True, False): 'xor',
    (True, False, False, True): 'xnor',
}

_CANONICAL_TWO_BIT_GATES: dict[str, tuple[str, bool]] = {
    'and': ('and', False),
    'nand': ('and', True),
    'nor': ('nor', False),
    'or': ('nor', True),
    'andny': ('andny', False),
    'oryn': ('andny', True),
    'andyn': ('andyn', False),
    'orny': ('andyn', True),
    'xor': ('xor', False),
    'xnor': ('xor', True),
}

_MINTERM_GATE_SIGNS: dict[str, tuple[int, int]] = {
    'and': (1, 1),
    'andny': (-1, 1),
    'andyn': (1, -1),
    'nor': (-1, -1),
}

_OR_GATE_SIGNS: dict[str, tuple[int, int]] = {
    'or': (1, 1),
    'nand': (-1, -1),
    'orny': (-1, 1),
    'oryn': (1, -1),
}


def _lookup_term_bits(
        ev: Evaluator, terms: Sequence[bool | tuple[int, BitArray]],
        batch_shape: tuple[int, ...], out_enc: Encoding) -> list[BitArray]:
    """Convert repeated terms of another encoding once, then materialize via ``_term_bits``."""
    unique: dict[int, tuple[int, BitArray]] = {}
    need_count = 0
    for term in terms:
        if not isinstance(term, bool) and term[1].encoding is not out_enc:
            need_count += 1
            unique.setdefault(id(term[1]), term)
    if unique and len(unique) < need_count:
        converted = dict(zip(unique, ev.pbs_wave([
            _refresh_item(ev, term, out_enc) for term in unique.values()])))
        terms = [
            term if isinstance(term, bool) or term[1].encoding is out_enc
            else (1 if term[0] == unique[id(term[1])][0] else -1, converted[id(term[1])])
            for term in terms]
    return _term_bits(ev, terms, batch_shape, out_enc)


def _lookup_simple_public(
        ev: Evaluator, index_arr: BitArray, low_width: int,
        col_specs: Sequence[tuple[Any, ...]], out_enc: Encoding) -> list[BitArray]:
    """Evaluate public-table lookup when every column depends on at most two low bits."""
    index_width = index_arr.bit_width
    assert index_width is not None
    batch_shape = index_arr.batch_shape
    raw_bits = ev.unpack_bits(index_arr)
    used_low = sorted({
        idx for spec in col_specs
        for idx in (spec[1:2] if spec[0] == 'bit' else spec[1:3] if spec[0] == 'gate' else ())
    })
    high_indices = list(range(low_width, index_width))
    has_gates = any(spec[0] == 'gate' for spec in col_specs)

    if not high_indices:
        if not has_gates:
            if used_low and (index_arr.encoding is not out_enc or index_arr.l1_norm > 1):
                low_map = dict(zip(used_low, ev.pbs_wave([
                    _refresh_item(ev, (1, raw_bits[i]), out_enc) for i in used_low])))
            else:
                low_map = {i: raw_bits[i] for i in used_low}
            results: list[bool | tuple[int, BitArray]] = [
                spec[1] if spec[0] == 'const' else (spec[2], low_map[spec[1]])
                for spec in col_specs]
            return _term_bits(ev, results, batch_shape, out_enc)

        gate_keys: dict[tuple[int, int, str], None] = {}
        bit_indices: list[int] = []
        seen_bits: set[int] = set()
        for spec in col_specs:
            if spec[0] == 'gate':
                canon, _ = _CANONICAL_TWO_BIT_GATES[spec[3]]
                gate_keys.setdefault((spec[1], spec[2], canon), None)
            elif spec[0] == 'bit' and spec[1] not in seen_bits:
                seen_bits.add(spec[1])
                bit_indices.append(spec[1])

        if index_arr.l1_norm > 1:
            gate_low = {idx for i, j, _ in gate_keys for idx in (i, j)}
            low_map = dict(zip(used_low, ev.pbs_wave([
                _refresh_item(ev, (1, raw_bits[i]), Encoding.SIGNED if i in gate_low else out_enc)
                for i in used_low])))
        else:
            low_map = {i: raw_bits[i] for i in used_low}

        wave_items = [
            _two_input_expr_and_lut(ev, canon, low_map[i], low_map[j], out_enc)
            for i, j, canon in gate_keys]
        conv_bits = [i for i in bit_indices if low_map[i].encoding is not out_enc]
        wave_items.extend(_refresh_item(ev, (1, low_map[i]), out_enc) for i in conv_bits)
        wave_out = ev.pbs_wave(wave_items)
        n_gates = len(gate_keys)
        gate_res = dict(zip(gate_keys, wave_out[:n_gates]))
        for i, bit in zip(conv_bits, wave_out[n_gates:]):
            low_map[i] = bit

        results = []
        for spec in col_specs:
            if spec[0] == 'const':
                results.append(spec[1])
            elif spec[0] == 'bit':
                results.append((spec[2], low_map[spec[1]]))
            else:
                canon, neg = _CANONICAL_TWO_BIT_GATES[spec[3]]
                results.append((-1 if neg else 1, gate_res[(spec[1], spec[2], canon)]))
        return _term_bits(ev, results, batch_shape, out_enc)

    # All-constant columns with high-bit guard: every True column equals high_zero.
    if all(spec[0] == 'const' for spec in col_specs):
        high_raw = [raw_bits[j] for j in high_indices]
        if _is_unit_signed(index_arr):
            high_terms: list[tuple[int, BitArray]] = [(-1, b) for b in high_raw]
        elif index_arr.encoding is Encoding.BOOLEAN and index_arr.l1_norm <= 1:
            if len(high_raw) == 1:
                high_terms = [(-1, high_raw[0])]
            else:
                pair_enc = out_enc if len(high_raw) == 2 else Encoding.SIGNED
                high_terms = [(1, b) for b in ev.pbs_wave([
                    _two_input_expr_and_lut(ev, 'nor', high_raw[k], high_raw[k + 1], pair_enc)
                    if k + 1 < len(high_raw) else _refresh_item(ev, (-1, high_raw[k]), Encoding.SIGNED)
                    for k in range(0, len(high_raw), 2)])]
        else:
            ref_enc = out_enc if len(high_raw) == 1 else Encoding.SIGNED
            high_terms = [(1, b) for b in ev.pbs_wave([
                _refresh_item(ev, (-1, b), ref_enc) for b in high_raw])]
        high_zero = _threshold_trees(ev, [high_terms], -1, out_enc)[0]
        return _lookup_term_bits(
            ev, [high_zero if spec[1] else False for spec in col_specs], batch_shape, out_enc)

    # Single Boolean high bit with unit noise: direct 2-input gates without input conversion.
    if len(high_indices) == 1 and index_arr.encoding is Encoding.BOOLEAN and index_arr.l1_norm <= 1:
        h0 = raw_bits[high_indices[0]]
        bit_keys: dict[tuple[int, int], None] = {}
        gate_canon: dict[tuple[int, int, str], None] = {}
        gate_full: dict[tuple[int, int, str], None] = {}
        need_const_true = False
        for spec in col_specs:
            if spec[0] == 'const' and spec[1]:
                need_const_true = True
            elif spec[0] == 'bit':
                bit_keys.setdefault((spec[1], spec[2]), None)
            elif spec[0] == 'gate':
                canon, _ = _CANONICAL_TWO_BIT_GATES[spec[3]]
                gate_canon.setdefault((spec[1], spec[2], canon), None)
                gate_full.setdefault((spec[1], spec[2], spec[3]), None)

        wave1_items = [
            _two_input_expr_and_lut(ev, 'andyn' if s > 0 else 'nor', raw_bits[i], h0, out_enc)
            for i, s in bit_keys]
        wave1_items.extend(
            _two_input_expr_and_lut(ev, canon, raw_bits[i], raw_bits[j], Encoding.SIGNED)
            for i, j, canon in gate_canon)
        conv_h0 = need_const_true and out_enc is not Encoding.BOOLEAN
        if conv_h0:
            wave1_items.append(_refresh_item(ev, (-1, h0), out_enc))
        wave1_out = ev.pbs_wave(wave1_items)
        n_b, n_g = len(bit_keys), len(gate_canon)
        bit_res = dict(zip(bit_keys, wave1_out[:n_b]))
        canon_res = dict(zip(gate_canon, wave1_out[n_b:n_b + n_g]))
        high_zero_term: tuple[int, BitArray] = (1, wave1_out[-1]) if conv_h0 else (-1, h0)

        gate_res_h = dict(zip(gate_full, ev.pbs_wave([
            _two_input_expr_and_lut(
                ev, 'nor' if _CANONICAL_TWO_BIT_GATES[g][1] else 'andyn',
                canon_res[(i, j, _CANONICAL_TWO_BIT_GATES[g][0])], h0, out_enc)
            for i, j, g in gate_full]))) if gate_full else {}

        results = []
        for spec in col_specs:
            if spec[0] == 'const':
                results.append(high_zero_term if spec[1] else False)
            elif spec[0] == 'bit':
                results.append((1, bit_res[(spec[1], spec[2])]))
            else:
                results.append((1, gate_res_h[(spec[1], spec[2], spec[3])]))
        return _term_bits(ev, results, batch_shape, out_enc)

    # Bring used low bits and high bits to unit signed form.
    if _is_unit_signed(index_arr):
        low_map = {i: raw_bits[i] for i in used_low}
        high_terms = [(-1, raw_bits[j]) for j in high_indices]
    elif index_arr.encoding is Encoding.BOOLEAN and index_arr.l1_norm <= 1:
        high_raw = [raw_bits[j] for j in high_indices]
        pair_items = [
            _two_input_expr_and_lut(ev, 'nor', high_raw[k], high_raw[k + 1], Encoding.SIGNED)
            if k + 1 < len(high_raw) else _refresh_item(ev, (-1, high_raw[k]), Encoding.SIGNED)
            for k in range(0, len(high_raw), 2)]
        low_items = [_refresh_item(ev, (1, raw_bits[i]), Encoding.SIGNED) for i in used_low]
        w0 = ev.pbs_wave(pair_items + low_items)
        n_p = len(pair_items)
        high_terms = [(1, b) for b in w0[:n_p]]
        low_map = dict(zip(used_low, w0[n_p:]))
    else:
        need_idx = used_low + high_indices
        ref = ev.pbs_wave([_refresh_item(ev, (1, raw_bits[i]), Encoding.SIGNED) for i in need_idx])
        n_l = len(used_low)
        low_map = dict(zip(used_low, ref[:n_l]))
        high_terms = [(-1, b) for b in ref[n_l:]]

    need_const_true = False
    bit_keys = {}
    minterm_keys: dict[tuple[int, int, str], None] = {}
    nonmin_canon: dict[tuple[int, int, str], None] = {}
    nonmin_full: dict[tuple[int, int, str], None] = {}
    for spec in col_specs:
        if spec[0] == 'const' and spec[1]:
            need_const_true = True
        elif spec[0] == 'bit':
            bit_keys.setdefault((spec[1], spec[2]), None)
        elif spec[0] == 'gate':
            gate = spec[3]
            if gate in _MINTERM_GATE_SIGNS:
                minterm_keys.setdefault((spec[1], spec[2], gate), None)
            else:
                canon, _ = _CANONICAL_TWO_BIT_GATES[gate]
                nonmin_canon.setdefault((spec[1], spec[2], canon), None)
                nonmin_full.setdefault((spec[1], spec[2], gate), None)

    n_h = len(high_terms)
    need_reduce_high = (n_h >= 3) or (n_h == 2 and (need_const_true or bool(minterm_keys)))
    const_only_high = need_const_true and not minterm_keys and not nonmin_full and n_h == 2
    out_lut = _lut_name('sign', out_enc)

    # Wave 1: high-bit step 1 (if needed), canonical non-minterm 2-bit gates,
    # and any 1-bit / minterm columns that already fit in <= 3 inputs.
    wave1: list[tuple[_LinearExpr, str]] = []
    high_groups: list[list[tuple[int, BitArray]]] = []
    high_alone: list[tuple[int, BitArray]] = []
    if need_reduce_high:
        high_groups = [high_terms[k:k + 3] for k in range(0, len(high_terms), 3)]
        high_alone = high_groups.pop() if len(high_groups[-1]) == 1 else []
        h_lut = out_lut if const_only_high else 'sign_s'
        wave1.extend(
            (ev.linear_comb(group, constant_t32=-(len(group) - 1) * SIGNED_THETA), h_lut)
            for group in high_groups)
    wave1.extend(
        _two_input_expr_and_lut(ev, canon, low_map[i], low_map[j], Encoding.SIGNED)
        for i, j, canon in nonmin_canon)
    bit_wave1 = list(bit_keys) if n_h <= 2 else []
    wave1.extend(
        (ev.linear_comb([(s, low_map[i]), *high_terms], constant_t32=-n_h * SIGNED_THETA), out_lut)
        for i, s in bit_wave1)
    minterm_wave1 = list(minterm_keys) if n_h == 1 else []
    for i, j, gate in minterm_wave1:
        si, sj = _MINTERM_GATE_SIGNS[gate]
        wave1.append((
            ev.linear_comb([(si, low_map[i]), (sj, low_map[j]), high_terms[0]],
                           constant_t32=-2 * SIGNED_THETA),
            out_lut))
    conv_const_wave1 = need_const_true and n_h == 1 and out_enc is not Encoding.SIGNED
    if conv_const_wave1:
        wave1.append(_refresh_item(ev, high_terms[0], out_enc))

    w1_out = ev.pbs_wave(wave1)
    pos = 0
    if need_reduce_high:
        high_terms = [(1, b) for b in w1_out[:len(high_groups)]] + high_alone
        pos += len(high_groups)
    nonmin_res = dict(zip(nonmin_canon, w1_out[pos:pos + len(nonmin_canon)]))
    pos += len(nonmin_canon)
    bit_res = dict(zip(bit_wave1, w1_out[pos:pos + len(bit_wave1)]))
    pos += len(bit_wave1)
    minterm_res = dict(zip(minterm_wave1, w1_out[pos:pos + len(minterm_wave1)]))
    pos += len(minterm_wave1)
    const_true_term: tuple[int, BitArray] | None = (1, w1_out[pos]) if conv_const_wave1 else None

    if need_reduce_high and len(high_terms) > 1:
        high_terms = [_threshold_trees(ev, [high_terms], -1, Encoding.SIGNED)[0]]

    # Final wave: columns waiting on high_zero or non-minterm 2-bit gates.
    wave2: list[tuple[_LinearExpr, str]] = []
    bit_wave2 = list(bit_keys) if n_h >= 3 else []
    wave2.extend(
        (ev.linear_comb([(s, low_map[i]), high_terms[0]], constant_t32=-SIGNED_THETA), out_lut)
        for i, s in bit_wave2)
    minterm_wave2 = list(minterm_keys) if n_h >= 2 else []
    for i, j, gate in minterm_wave2:
        si, sj = _MINTERM_GATE_SIGNS[gate]
        wave2.append((
            ev.linear_comb([(si, low_map[i]), (sj, low_map[j]), high_terms[0]],
                           constant_t32=-2 * SIGNED_THETA),
            out_lut))
    nonmin_list = list(nonmin_full)
    for i, j, gate in nonmin_list:
        canon, neg = _CANONICAL_TWO_BIT_GATES[gate]
        g_term = (-1 if neg else 1, nonmin_res[(i, j, canon)])
        if n_h == 2 and not need_reduce_high:
            wave2.append((
                ev.linear_comb([g_term, high_terms[0], high_terms[1]], constant_t32=-2 * SIGNED_THETA),
                out_lut))
        else:
            wave2.append((
                ev.linear_comb([g_term, high_terms[0]], constant_t32=-SIGNED_THETA),
                out_lut))
    conv_const_wave2 = (
        need_const_true and const_true_term is None and not const_only_high
        and out_enc is not Encoding.SIGNED)
    if conv_const_wave2:
        wave2.append(_refresh_item(ev, high_terms[0], out_enc))

    if wave2:
        w2_out = ev.pbs_wave(wave2)
        pos = 0
        bit_res.update(zip(bit_wave2, w2_out[pos:pos + len(bit_wave2)]))
        pos += len(bit_wave2)
        minterm_res.update(zip(minterm_wave2, w2_out[pos:pos + len(minterm_wave2)]))
        pos += len(minterm_wave2)
        nonmin_out = dict(zip(nonmin_list, w2_out[pos:pos + len(nonmin_list)]))
        pos += len(nonmin_list)
        if conv_const_wave2:
            const_true_term = (1, w2_out[pos])
    else:
        nonmin_out = {}

    if need_const_true and const_true_term is None:
        const_true_term = high_terms[0]

    results = []
    for spec in col_specs:
        if spec[0] == 'const':
            assert not spec[1] or const_true_term is not None
            results.append(const_true_term if spec[1] else False)
        elif spec[0] == 'bit':
            results.append((1, bit_res[(spec[1], spec[2])]))
        else:
            key = (spec[1], spec[2], spec[3])
            bit = minterm_res[key] if spec[3] in _MINTERM_GATE_SIGNS else nonmin_out[key]
            results.append((1, bit))
    return _term_bits(ev, results, batch_shape, out_enc)


@overload
def lookup(
    ev: Evaluator, table: BitArray, index: BitArray | Integers, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
@overload
def lookup(
    ev: Evaluator, table: Sequence[int | numpy.integer[Any]] | NDArray[numpy.integer[Any]],
    index: BitArray, *,
    output_encoding: Encoding | str = ...) -> BitArray: ...
def lookup(
        ev: Evaluator,
        table: BitArray | Sequence[int | numpy.integer[Any]] | NDArray[numpy.integer[Any]],
        index: BitArray | Integers, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``table[index]`` for a public or encrypted table and an unsigned index.

    An index beyond the table gives ``0``. At least one of ``table`` and ``index`` must be
    encrypted: a public ``table`` requires an encrypted unsigned ``index``, while an encrypted
    ``table`` accepts either an encrypted unsigned ``index`` or a public nonnegative integer
    scalar or array.

    For a public table of integers, the result has the smallest width for all entries and is
    signed if an entry is negative; the evaluator can read the table.

    For an encrypted table (a :py:class:`BitArray` of integers), the last batch axis is the
    table axis, and any leading batch axes broadcast with ``index``. The result keeps the width
    and type of ``table``. A public ``index`` needs no bootstraps when ``output_encoding``
    matches ``table.encoding`` and has no 65536-entry table cap.

    For an encrypted index, only the lowest index bits that the table needs are decoded; higher
    bits are only compared with zero. An empty table or a table with entries that an encrypted
    index cannot reach raises ``ValueError``. An encrypted index limits the table to 65,536
    entries, even if all entries are zero. The term limit of 65536 applies to chosen terms
    for a public table, and to ``table_size * table.bit_width`` for an encrypted table with an
    encrypted index.
    """
    out_enc = _as_encoding(output_encoding)
    _check_transport((table, index))
    if isinstance(table, BitArray):
        return _lookup_encrypted_table(ev, table, index, out_enc)
    if isinstance(table, _Ciphertext):
        raise TypeError("The table must contain public integers or be a BitArray of integers")
    index_arr = _encrypted_integer(index)
    _check_recorded(ev, index_arr)
    _check_operands(ev, index_arr)
    size = len(table)
    index_width, low_width = _check_lookup_index(size, index_arr)
    entries = [_public_integer(value, "Each table entry") for value in table]
    signed, width = _integer_type(min(entries), max(entries))
    if width > 64:
        raise ValueError(f"The table needs {width} bits, but integers have at most 64")

    # An output bit is the OR of the index values with a 1, or NOT the OR of those with a 0.
    rows = numpy.zeros((1 << low_width, width), dtype=bool)
    rows[:size] = _split_integers(entries, width, signed)
    inverted = 2 * rows.sum(axis=0) > len(rows)
    chosen = rows != inverted
    terms = int(chosen.sum())
    if terms > _MAX_REDUCTION_BITS:
        raise ValueError(
            f"The lookup needs {terms} terms for each result, but the limit is "
            f"{_MAX_REDUCTION_BITS}; use a smaller table")
    high_bits = index_width - low_width if terms or inverted.any() else 0
    _check_reduction_size(ev, max(terms, width, high_bits), index_arr.batch_shape)

    if not (terms or inverted.any()):
        return ev.trivial_constant(
            False, index_arr.batch_shape + (width,), encoding=out_enc, bit_width=width, signed=signed)

    # Identify columns depending on 0, 1 or 2 low index bits for direct gate evaluation.
    dep_bits: list[list[int]] = [[] for _ in range(width)]
    for bit_i in range(low_width):
        view = rows.reshape(-1, 2, 1 << bit_i, width)
        for col_idx in numpy.flatnonzero((view[:, 0] != view[:, 1]).any(axis=(0, 1))).tolist():
            dep_bits[col_idx].append(bit_i)

    col_specs: list[tuple[Any, ...]] = []
    has_general = False
    for c in range(width):
        deps = dep_bits[c]
        if not deps:
            col_specs.append(('const', bool(rows[0, c])))
        elif len(deps) == 1:
            i = deps[0]
            col_specs.append(('bit', i, 1 if rows[1 << i, c] else -1))
        elif len(deps) == 2:
            i, j = deps
            tt = (bool(rows[0, c]), bool(rows[1 << i, c]),
                  bool(rows[1 << j, c]), bool(rows[(1 << i) | (1 << j), c]))
            col_specs.append(('gate', i, j, _TWO_BIT_LOOKUP_GATES[tt]))
        else:
            has_general = True
            col_specs.append(('general', bool(inverted[c]), tuple(numpy.flatnonzero(chosen[:, c]).tolist())))

    if not has_general:
        return ev.pack_bits(
            _lookup_simple_public(ev, index_arr, low_width, col_specs, out_enc), signed=signed)

    index_unit = _unit_signed(ev, index_arr)
    low = ev.unpack_bits(index_unit)[:low_width]
    values = sorted({v for spec in col_specs if spec[0] == 'general' for v in spec[2]})
    matches, in_range = _decode_index_matches(ev, index_unit, low_width, values)
    outside = [(-sign, bit) for sign, bit in in_range]

    extra_gate_keys: dict[tuple[int, int, str], None] = {}
    for spec in col_specs:
        if spec[0] == 'gate':
            gate = spec[3]
            if gate in ('xor', 'xnor') or (outside and gate in _OR_GATE_SIGNS):
                canon, _ = _CANONICAL_TWO_BIT_GATES[gate]
                extra_gate_keys.setdefault((spec[1], spec[2], canon), None)
    extra_gate_enc = Encoding.SIGNED if outside else out_enc
    extra_gates = dict(zip(extra_gate_keys, ev.pbs_wave([
        _two_input_expr_and_lut(ev, canon, low[i], low[j], extra_gate_enc)
        for i, j, canon in extra_gate_keys]))) if extra_gate_keys else {}

    # Equal columns share a tree.
    tree_keys: dict[Any, list[tuple[int, BitArray]]] = {}
    col_action: list[tuple[str, Any]] = []
    for spec in col_specs:
        kind = spec[0]
        if kind == 'const':
            if not spec[1]:
                col_action.append(('term', False))
            elif outside:
                col_action.append(('term', in_range[0]))
            else:
                col_action.append(('term', True))
        elif kind == 'bit':
            i, s = spec[1], spec[2]
            if not outside:
                col_action.append(('term', (s, low[i])))
            else:
                key = ('bit_and', i, s)
                tree_keys.setdefault(key, [(-s, low[i]), outside[0]])
                col_action.append(('tree_inv', key))
        elif kind == 'gate':
            i, j, gate = spec[1], spec[2], spec[3]
            if gate in _MINTERM_GATE_SIGNS:
                si, sj = _MINTERM_GATE_SIGNS[gate]
                key = ('minterm', i, j, gate)
                tree_keys.setdefault(key, [(-si, low[i]), (-sj, low[j])] + outside)
                col_action.append(('tree_inv', key))
            elif gate in _OR_GATE_SIGNS and not outside:
                si, sj = _OR_GATE_SIGNS[gate]
                key = ('or', i, j, gate)
                tree_keys.setdefault(key, [(si, low[i]), (sj, low[j])])
                col_action.append(('tree', key))
            else:
                canon, neg = _CANONICAL_TWO_BIT_GATES[gate]
                g_bit = extra_gates[(i, j, canon)]
                if not outside:
                    col_action.append(('term', (-1 if neg else 1, g_bit)))
                else:
                    key = ('gate_and', i, j, gate)
                    tree_keys.setdefault(key, [(1 if neg else -1, g_bit), outside[0]])
                    col_action.append(('tree_inv', key))
        else:
            invert, vals = spec[1], spec[2]
            key = ('gen', invert, vals)
            tree = [matches[v] for v in vals] + (outside if invert else [])
            if tree:
                tree_keys.setdefault(key, tree)
                col_action.append(('tree_inv' if invert else 'tree', key))
            else:
                col_action.append(('term', invert))

    merged = dict(zip(tree_keys, _threshold_trees(ev, tree_keys.values(), 1, out_enc)))
    results: list[bool | tuple[int, BitArray]] = []
    for action, payload in col_action:
        if action == 'term':
            results.append(payload)
        else:
            sign, bit = merged[payload]
            results.append((-sign if action == 'tree_inv' else sign, bit))
    return ev.pack_bits(_lookup_term_bits(ev, results, index_arr.batch_shape, out_enc), signed=signed)


_Bool = Union[bool, numpy.bool_, NDArray[numpy.bool_]]
Booleans = Union[
    _Bool, Sequence[_Bool], Sequence[Sequence[_Bool]], Sequence[Sequence[Sequence[_Bool]]]]


def constant_bit(
        ev: Evaluator, values: Booleans, *,
        encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Wrap public booleans as noiseless encrypted bits. The evaluator can read them.

    Raise ``ValueError`` for non-boolean values.
    """
    bits = _public_bits(values, None, False)
    return ev.trivial_constant(bits, bits.shape, encoding=encoding)


@_comparison
def gt(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a > b``. See :py:func:`lt`."""
    return _compare(ev, b, a, inclusive=False, mode=mode, output_encoding=output_encoding)


@_comparison
def ge(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *, mode: _Mode = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a >= b``. See :py:func:`lt`."""
    return _compare(ev, b, a, inclusive=True, mode=mode, output_encoding=output_encoding)


@_arithmetic
def ne(
        ev: Evaluator, a: BitArray | Integers, b: BitArray | Integers, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """``a != b``. Uses :py:func:`eq` and a free negation."""
    if isinstance(a, BitArray):
        equal = eq(ev, a, b, output_encoding=output_encoding)
    elif isinstance(b, BitArray):
        equal = eq(ev, a, b, output_encoding=output_encoding)
    else:
        _check_transport((a, b))
        raise TypeError("At least one operand must be a BitArray")
    return bitwise_not(ev, equal)


def _minmax_reduction(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int, *,
        want_max: bool, mode: _Mode, output_encoding: Encoding | str,
        want_value: bool = False, want_index: bool = False) -> list[BitArray]:
    """Return the wanted results: the extremum, then the index of its first occurrence."""
    out_enc = _as_encoding(output_encoding)
    _check_compare_mode(mode)
    if isinstance(x, BitArray):
        _encrypted_integer(x)
    operands = [_encrypted_integer(v) for v in _reduction_operands(ev, x, axis)]
    width, _, _ = _check_same_type(operands)
    assert width is not None
    _check_operands(ev, *operands)
    batch_shape = _reduction_shape(operands)
    input_bits = len(operands) * width
    if input_bits > _MAX_REDUCTION_BITS:
        raise ValueError(
            f"The reduction processes {input_bits} bits for each result, but the limit is "
            f"{_MAX_REDUCTION_BITS}; reduce parts and then their results")
    lanes = math.prod(batch_shape)
    live_factor = 4 if len(operands) > 1 else 1
    if live_factor * input_bits * lanes > ev._bit_capacity():
        raise ValueError(
            f"The reduction processes {input_bits} bits for each of {lanes} results, which needs "
            "too much device memory; use smaller batches")

    if len(operands) == 1:
        (x,), results = operands, []
        if want_value:
            results.append(ev.copy_bit(x) if x.encoding is out_enc else to_encoding(ev, x, out_enc))
        if want_index:
            results.append(constant(
                ev, numpy.zeros(batch_shape, dtype=numpy.int64), 1, signed=False, encoding=out_enc))
        return results

    internal_batch = (
        ev.batch()
        if isinstance(ev, (PlaintextSignedEvaluator, SignedIntegerEvaluator))
        else None)
    work: Evaluator = internal_batch if internal_batch is not None else ev
    target_shape = batch_shape + (width,)
    items = [v if v.shape == target_shape else work.copy_bit(v, target_shape) for v in operands]
    # A Batch reports no rotation widths. All pairs of a round share waves on its evaluator.
    rotation_widths = (ev._evaluator if isinstance(ev, Batch) else ev)._rotation_widths()

    nodes: list[tuple[BitArray | None, list[BitArray]]] = [(v, []) for v in items]
    while len(nodes) > 1:
        nxt: list[tuple[BitArray | None, list[BitArray]]] = []
        final = len(nodes) == 2
        enc = out_enc if final else Encoding.SIGNED
        for j in range(0, len(nodes) - 1, 2):
            (left, l_bits), (right, r_bits) = nodes[j], nodes[j + 1]
            assert left is not None and right is not None
            need_winner = want_value or not final
            if need_winner:
                left, right = _ripple_operands(work, left, right)
            cmp_enc = enc if want_index else Encoding.SIGNED
            low, high = (left, right) if want_max else (right, left)
            circuit: _Mode = 'tree' if _compare_should_use_tree(
                low, high, mode, rotation_widths, len(nodes) // 2) else 'ripple'
            take_right = lt(work, low, high, mode=circuit, output_encoding=cmp_enc)
            winner = select(work, take_right, right, left, output_encoding=enc) if need_winner else None
            bits = (
                [select(work, take_right, r_bits[k], l_bit, output_encoding=enc)
                 if k < len(r_bits) else
                 select(work, take_right, False, l_bit, output_encoding=enc)
                 for k, l_bit in enumerate(l_bits)] + [take_right]
                if want_index else [])
            nxt.append((winner, bits))
        if len(nodes) % 2:
            nxt.append(nodes[-1])
        nodes = nxt
    ((value, index_bits),) = nodes
    results = []
    if want_value:
        assert value is not None
        results.append(value)
    if want_index:
        results.append(work.pack_bits(index_bits, signed=False))
    return internal_batch.run(*results) if internal_batch is not None else results


def min_of(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Minimum of encrypted integers along ``axis`` or over a list of matching integers.

    Lists reduce at ``axis=0`` and broadcast; wrap public entries with :py:func:`constant`.
    Zero operands raise ``ValueError``. Direct calls with two or more operands run in an
    internal :py:class:`~veyl_tfhe.integer_batch.Batch` to share waves across pairs, so
    statistics count split waves and non-memory execution errors wrap as ``RuntimeError``.
    """
    return _minmax_reduction(
        ev, x, axis, want_max=False, want_value=True, mode=mode, output_encoding=output_encoding)[0]


def max_of(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Maximum of encrypted integers along ``axis`` or over a list of matching integers.

    See :py:func:`min_of` for list rules and internal batch execution.
    """
    return _minmax_reduction(
        ev, x, axis, want_max=True, want_value=True, mode=mode, output_encoding=output_encoding)[0]


def argmin(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Zero-based unsigned index of the first minimum along ``axis`` or over a list.

    The result has width ``max(1, (n - 1).bit_length())``. See :py:func:`min_of` for
    list rules and internal batch execution.
    """
    return _minmax_reduction(
        ev, x, axis, want_max=False, want_index=True, mode=mode, output_encoding=output_encoding)[0]


def argmax(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Zero-based unsigned index of the first maximum along ``axis`` or over a list.

    The result has width ``max(1, (n - 1).bit_length())``. See :py:func:`min_of` for
    list rules and internal batch execution.
    """
    return _minmax_reduction(
        ev, x, axis, want_max=True, want_index=True, mode=mode, output_encoding=output_encoding)[0]


def min_with_index(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED
) -> tuple[BitArray, BitArray]:
    """Return ``(minimum, index)`` along ``axis`` or over a list, from one set of comparisons.

    The results equal those of :py:func:`min_of` and :py:func:`argmin`, which need more
    bootstraps when called separately. The index is that of the first minimum. Both results
    use ``output_encoding`` and share no memory with each other or with ``x``. With a
    :py:class:`~veyl_tfhe.integer_batch.Batch`, pass both to ``run``.
    """
    value, index = _minmax_reduction(
        ev, x, axis, want_max=False, want_value=True, want_index=True, mode=mode,
        output_encoding=output_encoding)
    return value, index


def max_with_index(
        ev: Evaluator, x: BitArray | Sequence[BitArray], axis: int = 0, *,
        mode: _Mode = 'auto', output_encoding: Encoding | str = Encoding.SIGNED
) -> tuple[BitArray, BitArray]:
    """Return ``(maximum, index)`` along ``axis`` or over a list, from one set of comparisons.

    The index is that of the first maximum. See :py:func:`min_with_index`.
    """
    value, index = _minmax_reduction(
        ev, x, axis, want_max=True, want_value=True, want_index=True, mode=mode,
        output_encoding=output_encoding)
    return value, index


# integer_batch uses the names above.
from .integer_batch import Batch, _Pending


__all__ = [
    'ALL_TWO_INPUT_GATES',
    'BOOLEAN_MU',
    'BitArray',
    'DEFAULT_MAX_SIGNED_GAIN',
    'Encoding',
    'NoiseBudgetExceededError',
    'PlaintextSignedEvaluator',
    'SIGNED_THETA',
    'SignedIntegerEvaluator',
    'absolute',
    'add',
    'add_uint',
    'all_of',
    'any_of',
    'argmax',
    'argmin',
    'bitwise_and',
    'bitwise_and3',
    'bitwise_andny',
    'bitwise_andyn',
    'bitwise_gate',
    'bitwise_nand',
    'bitwise_nor',
    'bitwise_not',
    'bitwise_or',
    'bitwise_or3',
    'bitwise_orny',
    'bitwise_oryn',
    'bitwise_xnor',
    'bitwise_xor',
    'cast',
    'combine_bits_to_uint',
    'concatenate',
    'constant',
    'constant_bit',
    'constant_uint',
    'count_ones',
    'decode_bits_t32',
    'decrypt_integer',
    'decrypt_signed_bits',
    'decrypt_signed_phases',
    'decrypt_signed_uint',
    'divide',
    'encode_bits_t32',
    'encoding_amplitude',
    'encrypt_integer',
    'encrypt_signed_bits',
    'encrypt_signed_uint',
    'eq',
    'eq_uint',
    'floor_divide',
    'ge',
    'gt',
    'le',
    'le_uint',
    'lookup',
    'lt',
    'lt_uint',
    'max_of',
    'max_uint',
    'max_with_index',
    'maximum',
    'min_of',
    'min_uint',
    'min_with_index',
    'minimum',
    'mul',
    'mul_uint',
    'ne',
    'negative',
    'phase_error_signed_torus',
    'rotate_left',
    'rotate_right',
    'select',
    'shift_left',
    'shift_right',
    'signed_input_radius',
    'signed_parity_lut',
    'signed_sign_lut',
    'split_uint_to_bits',
    'sub',
    'sub_uint',
    'sum_of',
    'to_encoding',
    'weighted_sum',
]
