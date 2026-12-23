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

Converting signed outputs back to ``Encoding.BOOLEAN`` is free: pass
``output_encoding=Encoding.BOOLEAN`` to emit ``+/- 1/8`` directly from the final
LUT. Mixed-amplitude rules avoid conversions where valid (all 16 two-input
gates, add, subtract, compare, and multiply on fresh bits of either encoding).

``LweSampleArray.current_variances`` is key-switch-only metadata that
omits PBS ring noise and shared-key covariance. :py:class:`BitArray` tracks
the compositional L1 norm separately and refuses linear combinations that exceed
the configured noise budget before bootstrapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
import io
import pickle
import threading
from typing import Sequence

import math

import numpy

from ._serialization import load_object
from .api_low_level import (
    VeylCloudKey, VeylParameters, VeylSecretKey, _check_context_open, _plaintext_bits,
    _validate_plaintext, empty_ciphertext)
from .bootstrap import bootstrap_lut
from .cuda_env import thread_device as _thread_device
from .lwe import (
    LweSampleArray,
    _Ciphertext,
    _check_lwe_params,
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
from .numeric_functions import Torus32, phase_to_t32


_Q = 1 << 32

BOOLEAN_MU: int = int(phase_to_t32(1, 8))          # 2^29 = 536870912 (+1/8)
QUARTER_T32: int = int(phase_to_t32(1, 4))         # 2^30 = 1073741824 (+1/4)
SIGNED_THETA: int = round(_Q / 12)                 # 357913941 (~+1/12)
# Forms that scale a signed bit by 3 reach 3 * SIGNED_THETA = 2^30 - 1, one unit short of 1/4.
MIXED_QUARTER_RADIUS: float = (QUARTER_T32 - 1) / _Q
DEFAULT_MAX_SIGNED_GAIN: int = 9
_BIT_ARRAY_FORMAT = ('veyl-tfhe-bit-array', 1)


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


def encode_bits_t32(bits, encoding: Encoding | str = Encoding.SIGNED) -> numpy.ndarray:
    """Encode boolean/0-1 array into Torus32 phases ``+/- amplitude``."""
    amp = numpy.int64(encoding_amplitude(encoding))
    return numpy.where(_plaintext_bits(bits), amp, -amp).astype(Torus32)


def decode_bits_t32(phases) -> numpy.ndarray:
    """Decode symmetric Torus32 phases (boolean or signed) into a boolean array."""
    return numpy.asarray(phases, dtype=Torus32) > 0


def split_uint_to_bits(values, bit_width: int) -> numpy.ndarray:
    """Split unsigned integers into LSB-first boolean arrays of shape ``(..., bit_width)``.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    if isinstance(bit_width, bool) or not isinstance(bit_width, (int, numpy.integer)):
        raise ValueError(f"bit_width must be a positive integer, got {bit_width!r}")
    width = int(bit_width)
    if width < 1 or width > 64:
        raise ValueError(f"bit_width must be in [1, 64], got {width}")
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
        if any(int(v) < 0 or int(v) >= (1 << width) for v in flat):
            raise ValueError(f"values must be in [0, 2**{width})")
        vals = numpy.asarray([int(v) for v in flat], dtype=numpy.uint64).reshape(exact.shape)
    elif vals.size:
        limits = numpy.iinfo(vals.dtype)
        if ((limits.min < 0 and int(vals.min()) < 0)
                or (limits.max >= (1 << width) and int(vals.max()) >= (1 << width))):
            raise ValueError(f"values must be in [0, 2**{width})")
    vals64 = numpy.asarray(vals, dtype=numpy.uint64)
    shifts = numpy.arange(width, dtype=numpy.uint64)
    return (((vals64[..., None] >> shifts) & numpy.uint64(1)) != 0)


def combine_bits_to_uint(bits, bit_width: int | None = None) -> numpy.ndarray:
    """Recombine LSB-first bit arrays of shape ``(..., bit_width)`` into unsigned integers."""
    arr = numpy.asarray(bits, dtype=numpy.bool_)
    if arr.ndim < 1:
        raise ValueError(f"Expected bit array with ndim >= 1, got shape {arr.shape}")
    width = arr.shape[-1]
    if bit_width is not None:
        if isinstance(bit_width, bool) or not isinstance(bit_width, (int, numpy.integer)):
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
    unsigned integer of shape ``batch_shape + (bit_width,)``.

    ``l1_norm`` tracks the compositional L1 noise multiplier separately from
    ``LweSampleArray.current_variances`` (which only records key-switch noise).
    """

    data: object
    encoding: Encoding
    l1_norm: int = 1
    bit_width: int | None = None

    def __post_init__(self):
        self.encoding = _as_encoding(self.encoding)
        if isinstance(self.l1_norm, bool) or not isinstance(self.l1_norm, (int, numpy.integer)):
            raise ValueError(f"l1_norm must be a nonnegative integer, got {self.l1_norm!r}")
        self.l1_norm = int(self.l1_norm)
        if self.l1_norm < 0:
            raise ValueError(f"l1_norm must be >= 0, got {self.l1_norm}")
        if self.bit_width is not None:
            if isinstance(self.bit_width, bool) or not isinstance(self.bit_width, (int, numpy.integer)):
                raise ValueError(f"bit_width must be a positive integer or None, got {self.bit_width!r}")
            self.bit_width = int(self.bit_width)
            if self.bit_width < 1:
                raise ValueError(f"bit_width must be >= 1, got {self.bit_width}")
            if len(self.shape) < 1 or self.shape[-1] != self.bit_width:
                raise ValueError(
                    f"data shape {self.shape} does not match bit_width={self.bit_width}")

    def __repr__(self):
        return (f"BitArray(batch_shape={self.batch_shape}, bit_width={self.bit_width}, "
                f"encoding={self.encoding.value!r}, l1_norm={self.l1_norm})")

    def __getitem__(self, index) -> 'BitArray':
        """Index the batch axes. Each integer keeps all its bits."""
        if self.bit_width is not None:
            index = (index if isinstance(index, tuple) else (index,)) + (slice(None),)
        data = self.data[index]
        if isinstance(self.data, numpy.ndarray):
            data = numpy.asarray(data)
        return BitArray(data, self.encoding, l1_norm=self.l1_norm, bit_width=self.bit_width)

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
            bit_width: int | None = None) -> 'BitArray':
        """Wrap an existing ``+/- 1/8`` Boolean ``LweSampleArray`` without copying.

        ``l1_norm`` states the input noise relative to one bootstrap output:
        ``1`` for fresh encryptions and single-bootstrap gates, ``2`` for
        ``gate_mux`` outputs (two bootstraps before one key switch).
        Understating it can skip a required refresh in a carry chain.
        """
        return cls(ciphertext, Encoding.BOOLEAN, l1_norm=l1_norm, bit_width=bit_width)

    def to_lwe(self) -> LweSampleArray:
        """Return the underlying ``LweSampleArray`` without changing the encoding.

        For Boolean gates, request ``output_encoding='boolean'`` on the integer
        operation first. Signed bits have a smaller amplitude.
        """
        if not isinstance(self.data, LweSampleArray):
            raise TypeError(f"Expected LweSampleArray backing data, got {type(self.data).__name__}")
        return self.data

    def dump(self, file_obj):
        """Serialize the ciphertext, encoding, bit width and noise count to a binary file object."""
        ciphertext = self.to_lwe()
        pickle.dump(
            _BIT_ARRAY_FORMAT + (self.encoding.value, self.l1_norm, self.bit_width), file_obj)
        ciphertext.dump(file_obj)

    def dumps(self) -> bytes:
        """Serialize into a bytestring."""
        file_obj = io.BytesIO()
        self.dump(file_obj)
        return file_obj.getvalue()

    @classmethod
    def load(cls, file_obj, thr) -> 'BitArray':
        """Deserialize from a binary file object into the memory of the thread ``thr``."""
        header = load_object(file_obj)
        if not isinstance(header, tuple) or header[:1] != _BIT_ARRAY_FORMAT[:1]:
            raise ValueError(
                "Expected data written by BitArray.dump; Context.load_ciphertext loads "
                "ciphertexts of single bits")
        if header[:2] != _BIT_ARRAY_FORMAT or len(header) != 5:
            raise ValueError(f"Unsupported encrypted integer format {header!r}")
        encoding, l1_norm, bit_width = header[2:]
        with _thread_device(thr):
            ciphertext = LweSampleArray.load(file_obj, thr)
        return cls(ciphertext, encoding, l1_norm=l1_norm, bit_width=bit_width)

    @classmethod
    def loads(cls, data: bytes, thr) -> 'BitArray':
        """Deserialize from a bytestring into the memory of the thread ``thr``."""
        return cls.load(io.BytesIO(data), thr)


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


def encrypt_signed_bits(
        thr,
        rng,
        secret_key: VeylSecretKey,
        bits,
        *,
        encoding: Encoding | str = Encoding.SIGNED,
        memory_pool=None) -> BitArray:
    """Encrypt a boolean/0-1 array under ``encoding`` (default ``Encoding.SIGNED``)."""
    enc = _as_encoding(encoding)
    encoded = encode_bits_t32(bits, enc)
    with _thread_device(thr):
        ct = empty_ciphertext(thr, secret_key.params, encoded.shape, memory_pool=memory_pool)
        lwe_encrypt(
            thr, rng, ct, thr.to_device(encoded),
            secret_key.params.in_out_params.min_noise, secret_key.lwe_key)
    return BitArray(ct, enc, l1_norm=1, bit_width=None)


def decrypt_signed_bits(thr, secret_key: VeylSecretKey, bit_array: BitArray) -> numpy.ndarray:
    """Decrypt a :py:class:`BitArray` into a boolean NumPy array."""
    with _thread_device(thr):
        phases = lwe_decrypt(thr, bit_array.to_lwe(), secret_key.lwe_key)
    return decode_bits_t32(phases)


def encrypt_signed_uint(
        thr,
        rng,
        secret_key: VeylSecretKey,
        values,
        bit_width: int,
        *,
        encoding: Encoding | str = Encoding.SIGNED,
        memory_pool=None) -> BitArray:
    """Encrypt unsigned integers as LSB-first bits under ``encoding``.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    enc = _as_encoding(encoding)
    bits = split_uint_to_bits(values, bit_width)
    encoded = encode_bits_t32(bits, enc)
    with _thread_device(thr):
        ct = empty_ciphertext(thr, secret_key.params, encoded.shape, memory_pool=memory_pool)
        lwe_encrypt(
            thr, rng, ct, thr.to_device(encoded),
            secret_key.params.in_out_params.min_noise, secret_key.lwe_key)
    return BitArray(ct, enc, l1_norm=1, bit_width=int(bit_width))


def decrypt_signed_uint(
        thr,
        secret_key: VeylSecretKey,
        ciphertext: BitArray,
        bit_width: int | None = None) -> numpy.ndarray:
    """Decrypt a :py:class:`BitArray` integer into unsigned NumPy integers."""
    width = ciphertext.bit_width if bit_width is None else bit_width
    if width is None:
        raise ValueError(
            "bit_width is required for a BitArray of single bits; "
            "use decrypt_signed_bits for a comparison result")
    bits = decrypt_signed_bits(thr, secret_key, ciphertext)
    return combine_bits_to_uint(bits, width)


def decrypt_signed_phases(thr, secret_key: VeylSecretKey, bit_array: BitArray) -> numpy.ndarray:
    """Return raw decrypted Torus32 phases for diagnostics and noise measurement."""
    with _thread_device(thr):
        return lwe_decrypt(thr, bit_array.to_lwe(), secret_key.lwe_key)


def phase_error_signed_torus(
        phases,
        expected_bits,
        encoding: Encoding | str = Encoding.SIGNED) -> numpy.ndarray:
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
    ratio = gain / (effective_radius * effective_radius)
    limit = max_gain / (signed_radius * signed_radius)
    if ratio > limit * (1.0 + 1e-9):
        raise NoiseBudgetExceededError(
            f"Noise budget exceeded before PBS ({lut_name}): "
            f"gain={gain} (l1={expr.l1_norm}) at radius={effective_radius:.6f} "
            f"exceeds max_gain={max_gain} at radius={signed_radius:.6f}")
    return gain, gain / (effective_radius * effective_radius)


# ---------------------------------------------------------------------------
# CPU exact-phase LUT evaluator (for exhaustive CPU testing without GPU)
# ---------------------------------------------------------------------------


class PlaintextSignedEvaluator:
    """Exact Torus32-phase & negacyclic-LUT CPU evaluator with noise-budget enforcement."""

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

    def reset_stats(self):
        self.stats = {
            'pbs_calls': 0,
            'pbs_per_lane': 0,
            'waves': [],
            'max_gain_seen': 0,
            'max_effective_ratio_seen': 0.0,
        }

    def stats_snapshot(self) -> dict[str, object]:
        return {
            'pbs_calls': self.stats['pbs_calls'],
            'pbs_per_lane': self.stats['pbs_per_lane'],
            'waves': list(self.stats['waves']),
            'max_gain_seen': self.stats['max_gain_seen'],
            'max_effective_ratio_seen': self.stats['max_effective_ratio_seen'],
        }

    def _rotation_widths(self):
        return 1, 0

    def encrypt_bits(self, bits, *, encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
        enc = _as_encoding(encoding)
        return BitArray(encode_bits_t32(bits, enc), enc, l1_norm=1, bit_width=None)

    def decrypt_bits(self, arr: BitArray) -> numpy.ndarray:
        return decode_bits_t32(arr.data)

    def encrypt_uint(
            self, values, bit_width: int, *, encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
        """Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``."""
        enc = _as_encoding(encoding)
        bits = split_uint_to_bits(values, bit_width)
        return BitArray(encode_bits_t32(bits, enc), enc, l1_norm=1, bit_width=int(bit_width))

    def decrypt_uint(self, arr: BitArray, bit_width: int | None = None) -> numpy.ndarray:
        width = arr.bit_width if bit_width is None else bit_width
        if width is None:
            raise ValueError("bit_width is required when decrypting an untyped BitArray")
        return combine_bits_to_uint(self.decrypt_bits(arr), width)

    def unpack_bits(self, arr: BitArray) -> list[BitArray]:
        if arr.bit_width is None:
            raise ValueError("Cannot unpack a scalar BitArray without bit_width")
        return [
            BitArray(arr.data[..., k].copy(), arr.encoding, l1_norm=arr.l1_norm, bit_width=None)
            for k in range(arr.bit_width)
        ]

    def pack_bits(self, bits: Sequence[BitArray]) -> BitArray:
        if not bits:
            raise ValueError("Cannot pack an empty sequence of bits")
        enc = bits[0].encoding
        if any(b.encoding is not enc for b in bits):
            raise ValueError("All bits packed into an integer must share one encoding")
        stacked = numpy.stack([b.data for b in bits], axis=-1)
        return BitArray(
            stacked, enc, l1_norm=max(b.l1_norm for b in bits), bit_width=len(bits))

    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray:
        """Copy ``arr``, broadcast to ``shape`` if given."""
        data = numpy.broadcast_to(arr.data, arr.shape if shape is None else shape).copy()
        return BitArray(data, arr.encoding, l1_norm=arr.l1_norm, bit_width=arr.bit_width)

    def negate_bit(self, arr: BitArray) -> BitArray:
        neg = (numpy.uint32(0) - arr.data.view(numpy.uint32)).view(Torus32)
        return BitArray(neg, arr.encoding, l1_norm=arr.l1_norm, bit_width=arr.bit_width)

    def trivial_constant(
            self,
            value,
            shape: tuple[int, ...],
            *,
            encoding: Encoding | str = Encoding.SIGNED,
            bit_width: int | None = None) -> BitArray:
        enc = _as_encoding(encoding)
        phases = numpy.full(shape, encode_bits_t32(value, enc), dtype=Torus32)
        return BitArray(phases, enc, l1_norm=0, bit_width=bit_width)

    def linear_comb(
            self,
            terms: Sequence[tuple[int, BitArray]],
            *,
            constant_t32: int = 0,
            decision_radius: float | None = None) -> _LinearExpr:
        if not terms:
            raise ValueError("linear_comb requires at least one term")
        shape = numpy.broadcast_shapes(*(t.shape for _, t in terms))
        acc = numpy.full(shape, int(constant_t32), dtype=numpy.int64)
        l1 = 0
        for coeff, src in terms:
            c = int(coeff)
            if c != 0:
                acc = acc + c * src.data.astype(numpy.int64)
                l1 += abs(c) * src.l1_norm
        phases = (acc & numpy.int64(0xFFFFFFFF)).astype(numpy.uint32).view(Torus32)
        radius = self.signed_radius if decision_radius is None else float(decision_radius)
        return _LinearExpr(phases, l1_norm=l1, decision_radius=radius)

    def pbs_wave(self, items: Sequence[tuple[_LinearExpr, str]]) -> list[BitArray]:
        if not items:
            return []
        interval = _Q // (2 * self.polynomial_degree)
        half = interval // 2
        out = []
        for expr, lut_name in items:
            gain, ratio = _validate_pre_pbs_budget(
                expr, lut_name, signed_radius=self.signed_radius, max_gain=self.max_gain)
            self.stats['max_gain_seen'] = max(self.stats['max_gain_seen'], gain)
            self.stats['max_effective_ratio_seen'] = max(
                self.stats['max_effective_ratio_seen'], ratio)

            lut = self._luts[lut_name]
            phases_u = expr.data.view(numpy.uint32).astype(numpy.int64)
            bins = ((phases_u + half) % _Q) // interval
            signs = numpy.where(bins < self.polynomial_degree, 1, -1)
            res = (signs * lut[bins % self.polynomial_degree].astype(numpy.int64)).astype(Torus32)
            out_enc = Encoding.BOOLEAN if lut_name.endswith('_b') else Encoding.SIGNED
            out.append(BitArray(res, out_enc, l1_norm=1, bit_width=None))

        self.stats['pbs_calls'] += 1
        self.stats['pbs_per_lane'] += len(items)
        self.stats['waves'].append(len(items))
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


class _LutCacheEntry:
    __slots__ = ('array', 'writer_key', 'ready_event')

    def __init__(self, array, writer_key=None, ready_event=None):
        self.array = array
        self.writer_key = writer_key
        self.ready_event = ready_event


class _EvaluatorLuts:
    """Immutable device LUTs shared by all submission streams of one evaluator."""

    def _bootstrap_wave(self, items):
        """Submit consecutive groups of ciphertext/LUT pairs and preserve logical wave stats."""
        bk, ks = self.cloud_key.bootstrap_key, self.cloud_key.keyswitch_key
        shape = items[0][0].shape
        lanes = math.prod(shape)
        limit = _planner().bootstrap_lane_limit(bk, ks, getattr(self.thr, 'device_id', None))
        width = max(1, limit // lanes) if lanes else len(items)
        results = []
        with _thread_device(self.thr):
            self._ensure_lut_ready(getattr(self, '_lut_table_entry', None))
            for start in range(0, len(items), width):
                group = items[start:start + width]
                names = tuple(name for _, name in group)
                if len(group) == 1:
                    src = group[0][0]
                else:
                    src = lwe_stack([ct for ct, _ in group], axis=0, xp=self._cupy)
                out = empty_ciphertext(self.thr, self.params, src.shape, memory_pool=self.memory_pool)
                if len(set(names)) == 1:
                    tv, indices = self._device_luts[names[0]], None
                else:
                    tv, indices = self._device_lut_table, self._get_lut_indices(names, lanes)
                bootstrap_lut(self.thr, out, bk, ks, tv, src, lut_indices=indices,
                              memory_pool=self.memory_pool)
                if len(group) == 1:
                    results.append(out)
                else:
                    results.extend(out[i] for i in range(len(group)))
        self.stats['pbs_calls'] += 1
        self.stats['pbs_per_lane'] += len(items)
        self.stats['waves'].append(len(items))
        return results

    def _lut_device_id(self):
        return (
            getattr(self.thr, 'device_id', None)
            if getattr(self.thr, 'nvidia_backend', False) else None)

    def _lut_record_ready(self, device_array):
        ndarray_type = getattr(self._cupy, 'ndarray', None)
        if ndarray_type is None or not isinstance(device_array, ndarray_type):
            return None, None
        from .nvidia.streams import current_stream_and_key, record_stream_event
        stream, writer_key = current_stream_and_key(self._lut_device_id())
        return writer_key, record_stream_event(stream)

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
        with _thread_device(self.thr):
            self._device_lut_table = self._cupy.asarray(table, dtype=self._cupy.int32)
            writer_key, ready_event = self._lut_record_ready(self._device_lut_table)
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
                self._lut_idx_cache[key] = new_entry
                return uploaded
        if isinstance(existing, _LutCacheEntry):
            with _thread_device(self.thr):
                self._ensure_lut_ready(existing)
            return existing.array
        return existing


class SignedIntegerEvaluator(_EvaluatorLuts):
    """GPU evaluator executing signed-bit integer waves via batched ``bootstrap_lut``.

    Enforces the compositional L1 / radius noise budget before every PBS wave.
    """

    def __init__(
            self,
            thr,
            cloud_key: VeylCloudKey,
            *,
            max_gain: int = DEFAULT_MAX_SIGNED_GAIN,
            memory_pool=None,
            allow_unaudited_params: bool = False):
        if not allow_unaudited_params:
            _check_integer_params(cloud_key.params)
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

    def _check_open(self):
        _check_context_open(self._context, self.thr)

    def _rotation_widths(self):
        return _planner().rotation_widths(
            self.cloud_key.bootstrap_key, getattr(self.thr, 'device_id', None))

    def _ciphertext(self, arr: BitArray) -> LweSampleArray:
        ciphertext = arr.to_lwe()
        _check_lwe_params(self.params.in_out_params, ciphertext)
        return ciphertext

    def reset_stats(self):
        self.stats = {
            'pbs_calls': 0,
            'pbs_per_lane': 0,
            'waves': [],
            'max_gain_seen': 0,
            'max_effective_ratio_seen': 0.0,
        }

    def stats_snapshot(self) -> dict[str, object]:
        return {
            'pbs_calls': self.stats['pbs_calls'],
            'pbs_per_lane': self.stats['pbs_per_lane'],
            'waves': list(self.stats['waves']),
            'max_gain_seen': self.stats['max_gain_seen'],
            'max_effective_ratio_seen': self.stats['max_effective_ratio_seen'],
        }

    def unpack_bits(self, arr: BitArray) -> list[BitArray]:
        if arr.bit_width is None:
            raise ValueError("Cannot unpack a scalar BitArray without bit_width")
        ct = arr.to_lwe()
        lead = (slice(None),) * (len(ct.shape) - 1)
        return [
            BitArray(ct[lead + (k,)], arr.encoding, l1_norm=arr.l1_norm, bit_width=None)
            for k in range(arr.bit_width)
        ]

    def pack_bits(self, bits: Sequence[BitArray]) -> BitArray:
        if not bits:
            raise ValueError("Cannot pack an empty sequence of bits")
        enc = bits[0].encoding
        if any(b.encoding is not enc for b in bits):
            raise ValueError("All bits packed into an integer must share one encoding")
        self._check_open()
        lwes = [self._ciphertext(b) for b in bits]
        with _thread_device(self.thr):
            ct = lwe_stack(lwes, axis=-1, xp=self._cupy)
        return BitArray(ct, enc, l1_norm=max(b.l1_norm for b in bits), bit_width=len(bits))

    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray:
        """Copy ``arr``, broadcast to ``shape`` if given."""
        self._check_open()
        src = self._ciphertext(arr)
        with _thread_device(self.thr):
            out = empty_ciphertext(
                self.thr, self.params, src.shape if shape is None else shape,
                memory_pool=self.memory_pool)
            lwe_copy(self.thr, out, src)
        return BitArray(out, arr.encoding, l1_norm=arr.l1_norm, bit_width=arr.bit_width)

    def negate_bit(self, arr: BitArray) -> BitArray:
        self._check_open()
        src = self._ciphertext(arr)
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, src.shape, memory_pool=self.memory_pool)
            lwe_negate(self.thr, out, src)
        return BitArray(out, arr.encoding, l1_norm=arr.l1_norm, bit_width=arr.bit_width)

    def trivial_constant(
            self,
            value,
            shape: tuple[int, ...],
            *,
            encoding: Encoding | str = Encoding.SIGNED,
            bit_width: int | None = None) -> BitArray:
        self._check_open()
        enc = _as_encoding(encoding)
        phases = encode_bits_t32(value, enc)
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, shape, memory_pool=self.memory_pool)
            if phases.ndim:
                lwe_noiseless_trivial(self.thr, out, self.thr.to_device(phases))
            else:
                lwe_noiseless_trivial_constant(self.thr, out, phases[()])
        return BitArray(out, enc, l1_norm=0, bit_width=bit_width)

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
            if constant_t32 != 0:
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
        for expr, lut_name in items:
            gain, ratio = _validate_pre_pbs_budget(
                expr, lut_name, signed_radius=self.signed_radius, max_gain=self.max_gain)
            self.stats['max_gain_seen'] = max(self.stats['max_gain_seen'], gain)
            self.stats['max_effective_ratio_seen'] = max(
                self.stats['max_effective_ratio_seen'], ratio)

        outputs = self._bootstrap_wave([(expr.data, name) for expr, name in items])
        return [
            BitArray(out, Encoding.BOOLEAN if name.endswith('_b') else Encoding.SIGNED,
                     l1_norm=1, bit_width=None)
            for out, (_, name) in zip(outputs, items)]


# ---------------------------------------------------------------------------
# Encoding conversion & bitwise gates (all 16 2-input + NOT + 3-input AND3/OR3)
# ---------------------------------------------------------------------------


def to_encoding(ev, arr: BitArray, encoding: Encoding | str) -> BitArray:
    """Convert ``arr`` to ``encoding`` via a single batched sign PBS (no-op if unchanged)."""
    enc = _as_encoding(encoding)
    if arr.encoding is enc:
        return arr
    radius = 0.125 if arr.encoding is Encoding.BOOLEAN else ev.signed_radius
    lut = _lut_name('sign', enc)
    if arr.bit_width is None:
        expr = ev.linear_comb([(1, arr)], decision_radius=radius)
        (res,) = ev.pbs_wave([(expr, lut)])
        return res
    bits = ev.unpack_bits(arr)
    items = [(ev.linear_comb([(1, b)], decision_radius=radius), lut) for b in bits]
    return ev.pack_bits(ev.pbs_wave(items))


def bitwise_not(ev, a: BitArray, *, output_encoding: Encoding | str | None = None) -> BitArray:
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


def constant_uint(
        ev, values, bit_width: int, *, encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Wrap public unsigned integers as noiseless ciphertexts. The evaluator can read them.

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    _validate_plaintext(values)
    bits = split_uint_to_bits(values, bit_width)
    return ev.trivial_constant(bits, bits.shape, encoding=encoding, bit_width=bit_width)


def _public_bits(value, bit_width: int | None) -> numpy.ndarray:
    """Return the bits of public integers, or public booleans if ``bit_width`` is ``None``."""
    _validate_plaintext(value)
    if bit_width is not None:
        return split_uint_to_bits(value, bit_width)
    bits = numpy.asarray(value)
    if bits.size and bits.dtype != numpy.bool_:
        raise ValueError("Public operands of single-bit arrays must be booleans")
    return bits


def _single_public_operand(a, b):
    """Return ``(x, bits, public_first)`` if one operand is one public value for all of ``x``.

    A value whose axes would change the batch shape of ``x`` does not count.

    Its bits then select the circuit, so they need no bootstraps. Return ``None`` for
    other operands. They use the circuits for two ciphertexts.
    """
    for x, value, public_first in ((a, b, False), (b, a, True)):
        if isinstance(x, BitArray) and not isinstance(value, BitArray):
            bits = _public_bits(value, x.bit_width)
            shape = bits.shape if x.bit_width is None else bits.shape[:-1]
            if math.prod(shape) == 1 and len(shape) <= len(x.batch_shape):
                return x, bits.ravel().tolist(), public_first
    return None


def _align_operands(ev, *operands) -> tuple[BitArray, ...]:
    """Convert public operands to constants and broadcast all operands to one shape."""
    encrypted = [x for x in operands if isinstance(x, BitArray)]
    if not encrypted:
        raise TypeError("At least one operand must be a BitArray")
    width, encoding = encrypted[0].bit_width, encrypted[0].encoding
    for x in encrypted:
        if x.bit_width != width:
            raise ValueError(f"Mismatched bit_width: {width} vs {x.bit_width}")

    def convert(value):
        if isinstance(value, BitArray):
            return value
        bits = _public_bits(value, width)
        return ev.trivial_constant(bits, bits.shape, encoding=encoding, bit_width=width)

    aligned = [convert(x) for x in operands]
    try:
        shape = numpy.broadcast_shapes(*(x.shape for x in aligned))
    except ValueError:
        shapes = ' vs '.join(str(x.batch_shape) for x in aligned)
        raise ValueError(f"Mismatched shapes: {shapes}") from None
    return tuple(x if x.shape == shape else ev.copy_bit(x, shape) for x in aligned)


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


def _bitwise_public(ev, gate, x, bits, public_first, out_enc) -> BitArray:
    """Each output bit is 0, 1, the input bit or its complement."""
    terms = []
    for bit, public in zip(_bit_list(ev, x), bits):
        zero, one = (_gate_value(gate, *((public, v) if public_first else (v, public)))
                     for v in (False, True))
        terms.append(zero if zero is one else (1 if one else -1, bit))
    results = _term_bits(ev, terms, x.batch_shape, out_enc)
    return results[0] if x.bit_width is None else ev.pack_bits(results)


def bitwise_gate(
        ev,
        gate: str,
        a: BitArray,
        b: BitArray,
        *,
        output_encoding: Encoding | str | None = None) -> BitArray:
    """Evaluate any of the 16 two-input bitwise Boolean gates with zero input conversion.

    A public scalar needs no PBS if ``output_encoding`` is the
    encoding of the ciphertext and its ``l1_norm`` is at most 1.
    """
    name = gate.lower()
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
        return ev.trivial_constant(False, a.shape, encoding=out_enc, bit_width=a.bit_width)
    if name == 'true':
        return ev.trivial_constant(True, a.shape, encoding=out_enc, bit_width=a.bit_width)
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
    return ev.pack_bits(ev.pbs_wave(wave_items))


def bitwise_and(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'and', a, b, output_encoding=output_encoding)


def bitwise_nand(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'nand', a, b, output_encoding=output_encoding)


def bitwise_or(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'or', a, b, output_encoding=output_encoding)


def bitwise_nor(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'nor', a, b, output_encoding=output_encoding)


def bitwise_xor(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'xor', a, b, output_encoding=output_encoding)


def bitwise_xnor(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'xnor', a, b, output_encoding=output_encoding)


def bitwise_andny(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'andny', a, b, output_encoding=output_encoding)


def bitwise_andyn(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'andyn', a, b, output_encoding=output_encoding)


def bitwise_orny(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
    return bitwise_gate(ev, 'orny', a, b, output_encoding=output_encoding)


def bitwise_oryn(ev, a: BitArray, b: BitArray, *, output_encoding=None) -> BitArray:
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
    return results[0] if a.bit_width is None else ev.pack_bits(results)


def bitwise_and3(
        ev, a: BitArray, b: BitArray, c: BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """3-input AND in 1 PBS (gain 9, radius 341/4096) on signed-bit operands."""
    return _three_input_threshold(ev, a, b, c, const_theta_mult=-2, output_encoding=output_encoding)


def bitwise_or3(
        ev, a: BitArray, b: BitArray, c: BitArray, *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """3-input OR in 1 PBS (gain 9, radius 341/4096) on signed-bit operands."""
    return _three_input_threshold(ev, a, b, c, const_theta_mult=2, output_encoding=output_encoding)


# ---------------------------------------------------------------------------
# Signed-bit integer circuits: add, sub, lt, le, eq, mul (Dadda & ripple CSA)
# ---------------------------------------------------------------------------


def _uint_operands(ev, a, b) -> tuple[BitArray, BitArray]:
    a, b = _align_operands(ev, a, b)
    if a.bit_width is None:
        raise ValueError("Integer operations require BitArray operands with bit_width >= 1")
    return a, b


def _bit_list(ev, arr: BitArray) -> list[BitArray]:
    return [arr] if arr.bit_width is None else ev.unpack_bits(arr)


def _ripple_operands(ev, a, b):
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
                operands[i], bits = ev.pack_bits(bits[:a.bit_width]), bits[a.bit_width:]
    return tuple(operands)


def _add_sub_core(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        subtract: bool,
        output_encoding: Encoding | str) -> BitArray:
    out_enc = _as_encoding(output_encoding)
    a, b = _ripple_operands(ev, *_uint_operands(ev, a, b))
    K = a.bit_width
    a_bits, b_bits = ev.unpack_bits(a), ev.unpack_bits(b)
    b_sign = -1 if subtract else 1
    if K == 1:
        expr, lut = _two_input_expr_and_lut(ev, 'xor', a_bits[0], b_bits[0], out_enc)
        return ev.pack_bits(ev.pbs_wave([(expr, lut)]))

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
        return ev.pack_bits(out_bits)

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
    return ev.pack_bits(out_bits)


def add_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Modular unsigned addition ``(a + b) mod 2^K``."""
    return _add_sub_core(ev, a, b, subtract=False, output_encoding=output_encoding)


def sub_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Modular unsigned subtraction ``(a - b) mod 2^K`` via ``a + (~b) + 1``."""
    return _add_sub_core(ev, a, b, subtract=True, output_encoding=output_encoding)


def _compare_should_use_tree(bit_width: int, lanes: int, mode: str, unit_signed: bool) -> bool:
    if mode == 'tree':
        return True
    if mode == 'ripple':
        return False
    if mode == 'auto':
        # Measured on a GTX 1650 Ti with integer-128 at 4, 8, 16 and 32 bits: the tree
        # is faster up to 4 lanes. From 6 lanes its additional PBS take longer than
        # the additional waves of the ripple. Other inputs need about twice the PBS.
        return bit_width >= 4 and lanes <= (4 if unit_signed else 1)
    raise ValueError(f"Unknown compare mode {mode!r}; expected 'auto', 'ripple', or 'tree'")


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


def _compare_ripple(
        ev, a: BitArray, b: BitArray, *, inclusive: bool, out_enc: Encoding) -> BitArray:
    K = a.bit_width
    a, b = _ripple_operands(ev, a, b)
    # Equal input amplitudes can use signed borrow. For mixed inputs a
    # Boolean borrow gives the same B+B+S majority used by addition.
    borrow_enc = Encoding.SIGNED if a.encoding is b.encoding else Encoding.BOOLEAN
    a_bits = ev.unpack_bits(a)
    b_bits = ev.unpack_bits(b)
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
    _compare_should_use_tree(1, 1, mode, True)  # reject unknown modes
    public = _single_public_operand(a, b)
    if public is not None and _is_unit_signed(public[0]) and public[0].bit_width is not None:
        x, bits, public_first = public
        pairs = [((1, bit), not value) if public_first else (value, (-1, bit))
                 for bit, value in zip(ev.unpack_bits(x), bits)]
        return _compare_tree(ev, inclusive, pairs, x.batch_shape, out_enc)

    a, b = _uint_operands(ev, a, b)
    unit_signed = _is_unit_signed(a) and _is_unit_signed(b)
    if not _compare_should_use_tree(a.bit_width, a.lanes, mode, unit_signed):
        return _compare_ripple(ev, a, b, inclusive=inclusive, out_enc=out_enc)
    a_bits, b_bits = ev.unpack_bits(a), ev.unpack_bits(b)
    if unit_signed:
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


def lt_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        mode: str = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned strict less-than ``a < b``, returning a scalar :py:class:`BitArray`.

    ``mode`` selects the circuit for two ciphertexts. A public scalar uses a smaller circuit.
    """
    return _compare(ev, a, b, inclusive=False, mode=mode, output_encoding=output_encoding)


def le_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        mode: str = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned less-than-or-equal ``a <= b``, returning a scalar :py:class:`BitArray`.

    See :py:func:`lt_uint`.
    """
    return _compare(ev, a, b, inclusive=True, mode=mode, output_encoding=output_encoding)


def eq_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned equality ``a == b`` via XNOR + 3-input AND3 reduction tree.

    A public scalar needs no XNOR.
    """
    out_enc = _as_encoding(output_encoding)
    public = _single_public_operand(a, b)
    if public is not None and _is_unit_signed(public[0]) and public[0].bit_width is not None:
        x, bits, _ = public
        terms = [(1 if public_bit else -1, bit) for bit, public_bit in zip(ev.unpack_bits(x), bits)]
        if len(terms) == 1:
            return _term_bits(ev, terms, x.batch_shape, out_enc)[0]
    else:
        a, b = _uint_operands(ev, a, b)
        # Per-bit XNOR emitting SIGNED (zero conversion for any input encodings).
        enc = out_enc if a.bit_width == 1 else Encoding.SIGNED
        terms = [(1, bit) for bit in ev.pbs_wave([
            _two_input_expr_and_lut(ev, 'xnor', ai, bi, enc)
            for ai, bi in zip(ev.unpack_bits(a), ev.unpack_bits(b))])]
    while len(terms) > 1:
        lut = _lut_name('sign', out_enc if len(terms) <= 3 else Encoding.SIGNED)
        groups = [terms[i:i + 3] for i in range(0, len(terms), 3)]
        alone = groups.pop() if len(groups[-1]) == 1 else []
        terms = [(1, bit) for bit in ev.pbs_wave([
            (ev.linear_comb(group, constant_t32=(1 - len(group)) * SIGNED_THETA), lut)
            for group in groups])] + alone
    return terms[0][1]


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


def select(
        ev,
        cond: BitArray | LweSampleArray,
        if_true,
        if_false,
        *,
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Return ``if_true`` where the encrypted bit ``cond`` is 1 and ``if_false`` elsewhere.

    ``cond`` is a comparison result, or a Boolean ciphertext from ``Context.encrypt`` or a gate.
    It broadcasts over the batch axes, not over the bits of an integer.
    Uses 2 PBS per bit in 2 waves, or 1 PBS per bit if one branch is a public scalar.
    ``gate_mux`` outputs with ``l1_norm=2`` add a wave.
    """
    if isinstance(cond, LweSampleArray):
        cond = BitArray.from_boolean_ciphertext(cond, l1_norm=2)  # the noise count of gate_mux
    if not isinstance(cond, BitArray) or cond.bit_width is not None:
        raise ValueError("cond must be a BitArray without bit_width, such as a comparison result")
    if not isinstance(if_true, BitArray) and not isinstance(if_false, BitArray):
        raise TypeError("if_true or if_false must be a BitArray; wrap a public integer in constant_uint")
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
        return bits[0] if x.bit_width is None else ev.pack_bits(bits)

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
    return bits[0] if a.bit_width is None else ev.pack_bits(bits)


def _select_smaller(ev, a, b, *, smallest, mode, output_encoding):
    if _single_public_operand(a, b) is None:
        a, b = _ripple_operands(ev, *_uint_operands(ev, a, b))
    chosen = (a, b) if smallest else (b, a)
    return select(ev, lt_uint(ev, a, b, mode=mode), *chosen, output_encoding=output_encoding)


def min_uint(
        ev, a, b, *, mode: str = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned elementwise minimum. ``mode`` selects the :py:func:`lt_uint` circuit."""
    return _select_smaller(ev, a, b, smallest=True, mode=mode, output_encoding=output_encoding)


def max_uint(
        ev, a, b, *, mode: str = 'auto',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned elementwise maximum. ``mode`` selects the :py:func:`lt_uint` circuit."""
    return _select_smaller(ev, a, b, smallest=False, mode=mode, output_encoding=output_encoding)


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
def _dadda_waves(heights, first, lanes, sms, small):
    """Return the waves of ``_dadda_plan`` with the PBS of the input wires ``first``.

    The GPU rotates one lane per SM at a time, and up to ``small`` lanes in about half
    that time. Compressors with slack move to a later wave if this saves such steps.
    The number of waves and PBS stays the same. ``sms=1`` keeps the earliest order.
    """
    waves, _ = _dadda_plan(heights)
    start = [((), (wire,)) for wire in first]
    consumed = {wire for wave in waves for inputs, _ in wave for wire in inputs}
    if not waves or not consumed.isdisjoint(first):
        waves = [start, *waves]
    else:
        waves = [start + waves[0], *waves[1:]]
    if not 0 < lanes < sms:
        return waves

    def width(tasks):
        return sum(len(outputs) for _, outputs in tasks)

    def steps(wave):
        batch = lanes * width(wave)
        return 0.5 if batch <= small else math.ceil(batch / sms)

    left = [task for wave in waves for task in wave]
    latest = {}

    def deadline(task):
        return min(latest.get(wire, len(waves) - 1) for wire in task[1])

    for task in reversed(left):
        latest.update(dict.fromkeys(task[0], deadline(task) - 1))
    pending = {wire for _, outputs in left for wire in outputs}
    moved = []
    for index in range(len(waves)):
        ready = sorted((task for task in left if pending.isdisjoint(task[0])), key=deadline)
        due = width(task for task in ready if deadline(task) <= index)
        limit = width(ready)
        for cut in (limit * lanes // sms * sms // lanes, small // lanes):
            if cut >= max(due, 1):
                limit = cut
                break
        wave = []
        for task in ready:
            limit -= len(task[1])
            if limit < 0:
                break
            wave.append(task)
        moved.append(wave)
        pending.difference_update(wire for _, outputs in wave for wire in outputs)
        left = [task for task in left if not pending.isdisjoint(task[1])]
    return moved if sum(map(steps, moved)) < sum(map(steps, waves)) else waves


def _dadda_product(ev, sources, batch_shape, out_enc):
    """Add the columns of ``sources``.

    A source is a term, or a pair of encrypted bits for their AND.
    """
    heights = tuple(map(len, sources))
    _, result = _dadda_plan(heights)
    final = set(result)
    wires, first = {}, {}
    negated = {}
    for wire, source in enumerate(source for col in sources for source in col):
        # Output bits that no compressor changes get the output encoding directly.
        enc = out_enc if wire in final else Encoding.SIGNED
        if isinstance(source, bool):
            wires[wire] = ev.trivial_constant(source, batch_shape, encoding=enc)
        elif isinstance(source[0], BitArray):
            first[wire] = _two_input_expr_and_lut(ev, 'and', *source, enc)
        elif source[1].encoding is not enc or source[1].l1_norm > 1:
            first[wire] = _refresh_item(ev, source, enc)
        elif source[0] > 0:
            wires[wire] = source[1]
        else:
            key = id(source[1])
            if key not in negated:
                negated[key] = ev.negate_bit(source[1])
            wires[wire] = negated[key]
    for wave in _dadda_waves(heights, tuple(first), math.prod(batch_shape), *ev._rotation_widths()):
        items, destinations = [], []
        for inputs, outputs in wave:
            if not inputs:
                items.append(first.pop(outputs[0]))
                destinations.extend(outputs)
                continue
            expr = ev.linear_comb(
                [(1, wires.pop(wire)) for wire in inputs],
                constant_t32=-SIGNED_THETA if len(inputs) == 2 else 0)
            for kind, wire in zip(('parity', 'sign'), outputs):
                enc = out_enc if wire in final else Encoding.SIGNED
                items.append((expr, _lut_name(kind, enc)))
                destinations.append(wire)
        wires.update(zip(destinations, ev.pbs_wave(items)))
    return ev.pack_bits([
        wires[wire] if wire is not None else ev.trivial_constant(False, batch_shape, encoding=out_enc)
        for wire in result])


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


def _public_factor(bits, bit_width: int, width: int):
    """Write a public factor as signed powers of two with the smaller Dadda plan.

    Return ``(shifts, constant)``. For ``(shift, -1)`` the product adds ``NOT x`` instead of
    ``x``, and ``constant`` corrects the difference modulo ``2**width``.
    """
    binary = [(j, 1) for j, bit in enumerate(bits) if bit]
    value, naf = sum(1 << j for j, _ in binary), []
    while value:
        shift = (value & -value).bit_length() - 1
        digit = 2 - ((value >> shift) & 3)
        naf.append((shift, digit))
        value -= digit << shift

    candidates = []
    for shifts in (binary, naf):
        # -x * 2^j = (NOT x) * 2^j - (2^K - 1) * 2^j
        constant = sum(-((1 << bit_width) - 1) << j for j, digit in shifts if digit < 0) % (1 << width)
        heights = [constant >> c & 1 for c in range(width)]
        for j, _ in shifts:
            for c in range(j, min(j + bit_width, width)):
                heights[c] += 1
        cost = 0
        if max(heights) > 1:
            waves, _ = _dadda_plan(tuple(heights))
            cost = sum(len(outputs) for wave in waves for _, outputs in wave)
        candidates.append((cost, shifts, constant))
    return min(candidates, key=lambda candidate: candidate[0])[1:]


def _public_product(ev, x, bits, width: int, out_enc) -> BitArray:
    x_bits = ev.unpack_bits(x)
    shifts, constant = _public_factor(bits, x.bit_width, width)
    cols = [[True] if constant >> c & 1 else [] for c in range(width)]
    for shift, digit in shifts:
        for col, bit in zip(cols[shift:], x_bits):
            col.append((digit, bit))
    return _dadda_product(ev, cols, x.batch_shape, out_enc)


def _square(ev, x, width: int, out_enc) -> BitArray:
    x_bits = ev.unpack_bits(x)
    cols = [[] for _ in range(2 * len(x_bits))]
    for i, bit in enumerate(x_bits):
        cols[2 * i].append((1, bit))  # x_i * x_i = x_i
        for j in range(i):
            cols[i + j + 1].append((bit, x_bits[j]))  # x_i * x_j occurs twice
    return _dadda_product(ev, cols[:width], x.batch_shape, out_enc)


def mul_uint(
        ev,
        a: BitArray,
        b: BitArray,
        *,
        full: bool = False,
        mode: str = 'dadda',
        output_encoding: Encoding | str = Encoding.SIGNED) -> BitArray:
    """Unsigned multiplication: low ``K`` bits (``full=False``) or full ``2*K`` bits (``full=True``).

    ``mode='dadda'`` (default) uses Dadda column reduction (176 PBS in 15 waves
    for full 8x8 -> 16); ``mode='ripple'`` uses greedy carry-save reduction (206
    PBS in 16 waves for full 8x8 -> 16). Works with zero input conversion for any
    combination of ``Encoding.SIGNED`` and ``Encoding.BOOLEAN`` inputs.

    A factor that is a public scalar, and ``mul_uint(ev, x, x)``,
    use a smaller circuit, whatever the ``mode``.
    """
    public = _single_public_operand(a, b)
    square = a is b and isinstance(a, BitArray)
    if public is not None and public[0].bit_width is not None:
        a = b = public[0]
    else:
        public = None
        a, b = _uint_operands(ev, a, b)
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
                cols[i + j].append((a_bits[i], b_bits[j]))
        return _dadda_product(ev, cols, a.batch_shape, out_enc)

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
    'add_uint',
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
    'combine_bits_to_uint',
    'constant_uint',
    'decode_bits_t32',
    'decrypt_signed_bits',
    'decrypt_signed_phases',
    'decrypt_signed_uint',
    'encode_bits_t32',
    'encoding_amplitude',
    'encrypt_signed_bits',
    'encrypt_signed_uint',
    'eq_uint',
    'le_uint',
    'lt_uint',
    'max_uint',
    'min_uint',
    'mul_uint',
    'phase_error_signed_torus',
    'select',
    'signed_input_radius',
    'signed_parity_lut',
    'signed_sign_lut',
    'split_uint_to_bits',
    'sub_uint',
    'to_encoding',
]
