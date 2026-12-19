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
        lhs_arr, rhs_arr = self._coefficient_pair(lhs, rhs)

        if lhs_arr.shape != rhs_arr.shape:
            raise ValueError(f"Expected matching shapes, got {lhs_arr.shape} and {rhs_arr.shape}")
        if not lhs_arr.shape or lhs_arr.shape[-1] != self.degree:
            raise ValueError(
                f"Expected the last axis to have length {self.degree}, got shape {lhs_arr.shape}")

        lhs_max, rhs_max = self._pair_abs_max(lhs_arr, rhs_arr)
        exact_limit = self._fft_limit
        worst_case = self.degree * lhs_max * rhs_max

        if worst_case >= exact_limit:
            raise ValueError(
                "The requested coefficient magnitudes are too large for exact "
                f"{self.fft_dtype} negacyclic multiplication at ring degree {self.degree}; "
                f"keep |a_i|, |b_i| <= {self.max_exact_coefficient} or move to an exact NTT path")

    def validate_ntt_bounds(self, lhs, rhs):
        lhs_arr, rhs_arr = self._coefficient_pair(lhs, rhs)

        if lhs_arr.shape != rhs_arr.shape:
            raise ValueError(f"Expected matching shapes, got {lhs_arr.shape} and {rhs_arr.shape}")
        if not lhs_arr.shape or lhs_arr.shape[-1] != self.degree:
            raise ValueError(
                f"Expected the last axis to have length {self.degree}, got shape {lhs_arr.shape}")

        lhs_max, rhs_max = self._pair_abs_max(lhs_arr, rhs_arr)
        worst_case = self.degree * lhs_max * rhs_max

        if worst_case >= self.ntt_modulus // 2:
            raise ValueError(
                "The requested coefficient magnitudes are too large for exact "
                f"NTT negacyclic multiplication at ring degree {self.degree}; "
                f"keep |a_i|, |b_i| <= {self.max_exact_ntt_coefficient}")

    def _coefficient_pair(self, lhs, rhs):
        if cupy is not None and (
                isinstance(lhs, cupy.ndarray) or isinstance(rhs, cupy.ndarray)):
            operand = lhs if isinstance(lhs, cupy.ndarray) else rhs
            with cupy.cuda.Device(operand.device.id):
                return (
                    cupy.asarray(lhs, dtype=numpy.int64),
                    cupy.asarray(rhs, dtype=numpy.int64))

        return (
            numpy.asarray(lhs, dtype=numpy.int64),
            numpy.asarray(rhs, dtype=numpy.int64))

    def _pair_abs_max(self, lhs_arr, rhs_arr):
        # int64's minimum has magnitude 2**63; compare magnitudes as uint64.
        if cupy is not None and isinstance(lhs_arr, cupy.ndarray):
            with cupy.cuda.Device(lhs_arr.device.id):
                lhs_max = int(cupy.max(cupy.abs(lhs_arr).view(cupy.uint64)).item()) if lhs_arr.size else 0
                rhs_max = int(cupy.max(cupy.abs(rhs_arr).view(cupy.uint64)).item()) if rhs_arr.size else 0
            return lhs_max, rhs_max

        lhs_max = int(numpy.max(numpy.abs(lhs_arr).view(numpy.uint64), initial=0))
        rhs_max = int(numpy.max(numpy.abs(rhs_arr).view(numpy.uint64), initial=0))
        return lhs_max, rhs_max
