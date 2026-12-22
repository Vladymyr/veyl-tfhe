"""
Batched polynomial operations for improved throughput.

Batched host-side multiplication uses the NVIDIA backends when available.
A deterministic CPU reference handles other inputs.
"""

from __future__ import annotations

from functools import lru_cache
from typing import List, Union

import numpy

from .._env import env_int


def get_default_batch_size() -> int:
    """
    Get the default batch size from environment variable or return sensible default.

    :return: Default batch size for polynomial operations
    """
    return env_int('VEYL_BATCH_SIZE', 32)


def _is_power_of_two(value: int) -> bool:
    return value >= 2 and (value & (value - 1)) == 0


@lru_cache(maxsize=1)
def _nvidia_backend_available() -> bool:
    try:
        from ..nvidia import NvidiaRuntime
        return NvidiaRuntime.device_count() > 0
    except Exception:
        return False


def _normalize_polynomial_inputs(
        pols_a: Union[List, numpy.ndarray], pols_b: Union[List, numpy.ndarray]):
    if isinstance(pols_a, numpy.ndarray) and pols_a.ndim == 1:
        pols_a = pols_a[numpy.newaxis, :]
    if isinstance(pols_b, numpy.ndarray) and pols_b.ndim == 1:
        pols_b = pols_b[numpy.newaxis, :]

    if len(pols_a) != len(pols_b):
        raise ValueError(f"Input lists must have same length: {len(pols_a)} vs {len(pols_b)}")

    if len(pols_a) == 0:
        return None, None, None, None

    if isinstance(pols_a, list):
        reference_shape = pols_a[0].shape
        for index, (poly_a, poly_b) in enumerate(zip(pols_a, pols_b)):
            if poly_a.shape != reference_shape or poly_b.shape != reference_shape:
                raise ValueError(
                    "All polynomials must have same shape; "
                    f"expected {reference_shape}, got {poly_a.shape}, {poly_b.shape} at index {index}")

    try:
        batch_a = numpy.asarray(pols_a)
        batch_b = numpy.asarray(pols_b)
    except ValueError as exc:
        raise ValueError("All polynomials must have same shape") from exc

    if batch_a.shape != batch_b.shape:
        raise ValueError(f"Input arrays must have matching shapes: {batch_a.shape} vs {batch_b.shape}")
    if batch_a.ndim != 2:
        raise ValueError(
            "Expected a batch of one-dimensional polynomials with shape "
            f"(batch, degree), got {batch_a.shape}")

    if not numpy.issubdtype(batch_a.dtype, numpy.integer) or not numpy.issubdtype(batch_b.dtype, numpy.integer):
        raise TypeError("Polynomial coefficients must be integer-valued")

    for batch in (batch_a, batch_b):
        if batch.size and int(batch.max()) >= 2**63:
            raise ValueError("Polynomial coefficients are too large for int64")

    fits_int32 = all(numpy.can_cast(batch.dtype, numpy.int32) for batch in (batch_a, batch_b))
    output_dtype = numpy.dtype(numpy.int32 if fits_int32 else numpy.int64)
    batch_a = numpy.asarray(batch_a, dtype=output_dtype)
    batch_b = numpy.asarray(batch_b, dtype=output_dtype)

    return batch_a, batch_b, batch_a.shape[-1], output_dtype


def _reference_negacyclic_multiplication(
        poly_a: numpy.ndarray, poly_b: numpy.ndarray, output_dtype: numpy.dtype) -> numpy.ndarray:
    poly_a64 = numpy.asarray(poly_a, dtype=numpy.int64)
    poly_b64 = numpy.asarray(poly_b, dtype=numpy.int64)

    if poly_a64.shape != poly_b64.shape:
        raise ValueError(f"Polynomial shapes must match: {poly_a64.shape} vs {poly_b64.shape}")

    # An int32 result is defined modulo 2**32, so int64 wraparound is harmless there.
    if output_dtype == numpy.int64:
        magnitudes_a = numpy.abs(poly_a64).view(numpy.uint64).tolist()
        magnitudes_b = numpy.abs(poly_b64).view(numpy.uint64).tolist()
        bound = min(
            sum(magnitudes_a) * max(magnitudes_b, default=0),
            max(magnitudes_a, default=0) * sum(magnitudes_b))
        if bound >= 2**63:
            raise ValueError(
                "The requested coefficient magnitudes are too large for exact "
                "int64 negacyclic multiplication")

    degree = poly_a64.shape[-1]
    convolution = numpy.convolve(poly_a64, poly_b64)
    padded = numpy.zeros(degree * 2, dtype=numpy.int64)
    padded[:convolution.shape[0]] = convolution
    wrapped = padded[:degree] - padded[degree:]
    return wrapped.astype(output_dtype, copy=False)


def _reference_batch_multiplication(
        batch_a: numpy.ndarray, batch_b: numpy.ndarray, output_dtype: numpy.dtype) -> List[numpy.ndarray]:
    return [
        _reference_negacyclic_multiplication(poly_a, poly_b, output_dtype)
        for poly_a, poly_b in zip(batch_a, batch_b)
        ]


def _resolve_transform_method(
        method: str, polynomial_degree: int) -> str:
    method_normalized = method.upper()
    if method_normalized in ('FFT', 'NTT'):
        return method_normalized
    if method.lower() != 'auto':
        raise ValueError(f"Unsupported transform method {method!r}")

    if _nvidia_backend_available():
        try:
            from ..performance import choose_transform
            return choose_transform(polynomial_degree, 'cuda')
        except Exception:
            pass

    return 'FFT'


def _build_nvidia_multiplier(polynomial_degree: int, method: str, coeff_dtype: numpy.dtype):
    from ..nvidia import NegacyclicCuFFTMultiplier, NegacyclicNTT, RingConfig

    ring = RingConfig(polynomial_degree, coeff_dtype=coeff_dtype)
    if method == 'FFT':
        return NegacyclicCuFFTMultiplier(ring)
    if method == 'NTT':
        return NegacyclicNTT(ring)

    raise ValueError(f"Unsupported transform method {method!r}")


def _nvidia_batch_multiplication(
        batch_a: numpy.ndarray, batch_b: numpy.ndarray, multiplier, output_dtype: numpy.dtype) -> List[numpy.ndarray]:
    result = multiplier.multiply(batch_a, batch_b)
    result_array = numpy.asarray(result, dtype=output_dtype)
    if result_array.ndim == 1:
        result_array = result_array[numpy.newaxis, :]
    return [result_array[index].copy() for index in range(result_array.shape[0])]


def batch_poly_mul(
    pols_a: Union[List, numpy.ndarray],
    pols_b: Union[List, numpy.ndarray],
    method: str = 'auto',
    batch_size: int = None) -> List:
    """
    Perform batched polynomial multiplication for improved throughput.

    This function takes two lists/arrays of polynomials and multiplies them pairwise
    in batches to improve GPU utilization and reduce kernel launch overhead.
    Inputs that fit int32 give int32 results modulo 2**32. Other integer inputs
    give int64 results, or ``ValueError`` if a result could be inexact.

    :param pols_a: List or array of TorusPolynomials (first operands)
    :param pols_b: List or array of TorusPolynomials (second operands)
    :param method: Transform method to use ('FFT', 'NTT', or 'auto')
    :param batch_size: Number of polynomial pairs to process per batch (default from env/32)
    :return: List of resulting polynomials from multiplication
    """
    batch_a, batch_b, polynomial_degree, output_dtype = _normalize_polynomial_inputs(pols_a, pols_b)
    if batch_a is None:
        return []

    if batch_size is None:
        batch_size = get_default_batch_size()
    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    resolved_method = _resolve_transform_method(method, polynomial_degree)
    use_gpu = _is_power_of_two(polynomial_degree) and _nvidia_backend_available()
    multiplier = None
    results = []
    for start in range(0, batch_a.shape[0], batch_size):
        lhs = batch_a[start:start + batch_size]
        rhs = batch_b[start:start + batch_size]
        if use_gpu:
            try:
                if multiplier is None:
                    multiplier = _build_nvidia_multiplier(polynomial_degree, resolved_method, output_dtype)
                results.extend(_nvidia_batch_multiplication(lhs, rhs, multiplier, output_dtype))
                continue
            except ValueError:
                if method.lower() != 'auto' or resolved_method != 'FFT':
                    raise
                resolved_method = 'NTT'
                multiplier = _build_nvidia_multiplier(polynomial_degree, resolved_method, output_dtype)
                results.extend(_nvidia_batch_multiplication(lhs, rhs, multiplier, output_dtype))
                continue
            except Exception:
                use_gpu = False

        results.extend(_reference_batch_multiplication(lhs, rhs, output_dtype))

    return results


def estimate_optimal_batch_size(
    polynomial_degree: int,
    num_pairs: int) -> int:
    """
    Estimate optimal batch size based on polynomial degree and hardware.

    This function provides heuristics for choosing batch sizes that balance
    GPU utilization with memory constraints.

    :param polynomial_degree: Degree of polynomials to be multiplied
    :param num_pairs: Total number of polynomial pairs to process
    :return: Recommended batch size
    """
    if polynomial_degree <= 512:
        base_batch_size = 64
    elif polynomial_degree <= 1024:
        base_batch_size = 32
    elif polynomial_degree <= 2048:
        base_batch_size = 16
    else:
        base_batch_size = 8

    if num_pairs <= base_batch_size:
        return min(num_pairs, 8)

    return min(base_batch_size, num_pairs)


def poly_multiply_batch(
    pols_a: Union[List, numpy.ndarray],
    pols_b: Union[List, numpy.ndarray],
    method: str = "auto",
    batch_size: int | None = None,
):
    """High-level entry point for batched negacyclic polynomial multiplication."""

    return batch_poly_mul(
        pols_a,
        pols_b,
        method=method,
        batch_size=batch_size,
    )


__all__ = [
    "batch_poly_mul",
    "poly_multiply_batch",
    "get_default_batch_size",
    "estimate_optimal_batch_size",
]
