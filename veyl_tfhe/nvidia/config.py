from __future__ import annotations

from dataclasses import dataclass
import math

import numpy

try:
    import cupy
except Exception:  # pragma: no cover - optional CUDA dependency
    cupy = None


_SUPPORTED_COEFF_DTYPES = (numpy.dtype(numpy.int32), numpy.dtype(numpy.int64))
_SUPPORTED_FFT_DTYPES = (numpy.dtype(numpy.complex64), numpy.dtype(numpy.complex128))
_NTT_MODULUS = 2**64 - 2**32 + 1


def recommended_ring_degrees() -> tuple[int, ...]:
    return (1024, 2048, 4096, 8192, 16384)


@dataclass(frozen=True)
class RingConfig:
    degree: int
    coeff_dtype: numpy.dtype | type | str = numpy.int64
    fft_dtype: numpy.dtype | type | str = numpy.complex128

    def __post_init__(self):
        coeff_dtype = numpy.dtype(self.coeff_dtype)
        fft_dtype = numpy.dtype(self.fft_dtype)

        if self.degree < 2 or self.degree & (self.degree - 1):
            raise ValueError(f"Ring degree must be a positive power of two, got {self.degree}")
        if coeff_dtype not in _SUPPORTED_COEFF_DTYPES:
            raise ValueError(
                f"Unsupported coefficient dtype {coeff_dtype}; expected one of {_SUPPORTED_COEFF_DTYPES}")
        if fft_dtype not in _SUPPORTED_FFT_DTYPES:
            raise ValueError(
                f"Unsupported FFT dtype {fft_dtype}; expected one of {_SUPPORTED_FFT_DTYPES}")

        object.__setattr__(self, 'coeff_dtype', coeff_dtype)
        object.__setattr__(self, 'fft_dtype', fft_dtype)

    @property
    def fft_length(self) -> int:
        return self.degree * 2

    @property
    def mantissa_bits(self) -> int:
        return 52 if self.fft_dtype == numpy.dtype(numpy.complex128) else 23

    @property
    def _fft_limit(self) -> int:
        # Budget two rounding errors per stage for each of three FFTs,
        # plus the pointwise product and the final subtraction.
        stages = int(math.log2(self.fft_length))
        return (1 << self.mantissa_bits) // (6 * stages + 2)

    @property
    def max_exact_coefficient(self) -> int:
        return math.isqrt((self._fft_limit - 1) // self.degree)

    @property
    def ntt_modulus(self) -> int:
        return _NTT_MODULUS

    @property
    def max_exact_ntt_coefficient(self) -> int:
        return int(math.isqrt(((self.ntt_modulus // 2) - 1) // self.degree))

    def validate_precision(self, lhs, rhs):
        lhs, rhs, worst_case = _coefficient_pair(lhs, rhs, self.degree)
        if worst_case >= self._fft_limit:
            raise ValueError(
                "The requested coefficient magnitudes are too large for exact "
                f"{self.fft_dtype} negacyclic multiplication at ring degree {self.degree}; "
                f"keep |a_i|, |b_i| <= {self.max_exact_coefficient} or move to an exact NTT path")
        return lhs, rhs

    def validate_ntt_bounds(self, lhs, rhs):
        lhs, rhs, worst_case = _coefficient_pair(lhs, rhs, self.degree)
        if worst_case >= self.ntt_modulus // 2:
            raise ValueError(
                "The requested coefficient magnitudes are too large for exact "
                f"NTT negacyclic multiplication at ring degree {self.degree}; "
                f"keep |a_i|, |b_i| <= {self.max_exact_ntt_coefficient}")
        return lhs, rhs


def _integer_array(values, dtype=numpy.int64):
    if cupy is not None and isinstance(values, cupy.ndarray):
        array = values
    else:
        array = numpy.asarray(values)
        # Mixed signed and unsigned integers can promote to float64 and lose bits.
        if array.dtype.kind in 'fO' and isinstance(values, (list, tuple)):
            items = numpy.asarray(values, dtype=object)
            if all(isinstance(x, (int, numpy.integer)) and not isinstance(x, numpy.timedelta64)
                   for x in items.flat):
                try:
                    return items.astype(dtype)
                except OverflowError as exc:
                    raise ValueError(f"Polynomial coefficients are too large for {numpy.dtype(dtype)}") from exc
    if array.dtype.kind not in 'iu':
        raise TypeError(f"Polynomial coefficients must be integers, got {array.dtype}")
    return array


def _abs_max(array):
    if not array.size:
        return 0
    if cupy is not None and isinstance(array, cupy.ndarray):
        with cupy.cuda.Device(array.device.id):
            # The magnitude of the signed minimum fits only in the unsigned type.
            if array.dtype.kind == 'i':
                array = cupy.abs(array).view(f'u{array.dtype.itemsize}')
                return int(cupy.max(array).item())
            maximum = int(cupy.max(array).item())
    else:
        maximum = int(array.max())
        if array.dtype.kind == 'i':
            return max(maximum, -int(array.min()))
    if maximum >= 2**63:
        raise ValueError("Polynomial coefficients are too large for int64")
    return maximum


def _coefficient_pair(lhs, rhs, degree=None):
    lhs, rhs = _integer_array(lhs), _integer_array(rhs)
    if lhs.shape != rhs.shape:
        raise ValueError(f"Expected matching shapes, got {lhs.shape} and {rhs.shape}")
    if not lhs.shape or not lhs.shape[-1] or (degree is not None and lhs.shape[-1] != degree):
        raise ValueError(
            f"Expected the last axis to have length {degree or 'at least one'}, got shape {lhs.shape}")
    return lhs, rhs, lhs.shape[-1] * _abs_max(lhs) * _abs_max(rhs)


def _exact_product(lhs, rhs, bound):
    """Fold the product before checking int64 range, so cancellation is exact."""
    degree = lhs.shape[-1]
    result = numpy.empty(lhs.shape, dtype=numpy.int64)
    left, right = (x.astype(numpy.int64, copy=False).reshape(-1, degree) for x in (lhs, rhs))
    for dest, a, b in zip(result.reshape(-1, degree), left, right):
        if bound >= 2**63:
            # Sparse rows can still fit even when the batch bound is inconclusive.
            x, y = ([abs(v) for v in row.tolist()] for row in (a, b))
            if min(sum(x) * max(y), sum(y) * max(x)) >= 2**63:
                a, b = a.astype(object), b.astype(object)
        conv = numpy.convolve(a, b)
        conv[:degree - 1] -= conv[degree:]
        try:
            dest[:] = conv[:degree]
        except OverflowError as exc:
            raise ValueError("Polynomial product is too large for int64") from exc
    return result
