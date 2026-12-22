"""
Torus LWE functions.
"""

from functools import lru_cache

import numpy

from ._keygen import BOOTSTRAP_CHUNK_BYTES, bootstrap_chunk_row_bytes, keygen_chunk_size
from .cpu_client import CpuThread, binary_key_multiplier
from .memory_management import track_pooled_use
from .numeric_functions import ErrorFloat
from .lwe import LweParams, LweSampleArray, _wrap_torus32
from .polynomials import TorusPolynomialArray, IntPolynomialArray
from .random_numbers import rand_gaussian_torus32, rand_uniform_bool, rand_uniform_torus32
from .utils import array_module

try:
    import cupy
except Exception:  # pragma: no cover - optional dependency
    cupy = None


_MULTIPLIER_DEVICES = set()


@lru_cache(maxsize=8)
def _nvidia_polynomial_multiplier(polynomial_degree: int, device_id: int):
    from .nvidia import NegacyclicNTT, RingConfig

    result = NegacyclicNTT(
        RingConfig(polynomial_degree, coeff_dtype=numpy.int64), device_id=device_id)
    _MULTIPLIER_DEVICES.add(int(device_id))
    return result


class TLweParams:

    def __init__(
            self, polynomial_degree: int, mask_size: int,
            min_noise: float, max_noise: float, transform_type):

        self.polynomial_degree = polynomial_degree # must be a power of 2
        self.mask_size = mask_size # number of polynomials in the mask
        self.min_noise = min_noise # minimum noise s.t. the sample is secure
        self.max_noise = max_noise # maximum noise s.t. we can decrypt
        self.extracted_lweparams = LweParams(
            polynomial_degree * mask_size, min_noise, max_noise) # LWE params if one extracts
        self.transform_type = transform_type

    def __eq__(self, other: 'TLweParams'):
        return (
            self.__class__ == other.__class__
            and self.polynomial_degree == other.polynomial_degree
            and self.mask_size == other.mask_size
            and self.min_noise == other.min_noise
            and self.max_noise == other.max_noise
            and self.transform_type == other.transform_type)

    def __hash__(self):
        return hash((
            self.__class__, self.polynomial_degree, self.mask_size,
            self.min_noise, self.max_noise, self.transform_type))


class TLweKey:

    def __init__(self, params: TLweParams, key):
        self.params = params
        self.key = key

    @classmethod
    def from_rng(cls, thr, params: TLweParams, rng):
        polynomial_degree = params.polynomial_degree
        mask_size = params.mask_size

        # `mask_size` binary polynomials
        key = IntPolynomialArray(rand_uniform_bool(thr, rng, (mask_size, polynomial_degree)))

        return cls(params, key)


class TLweSampleArray:

    def __init__(self, params: TLweParams, a, current_variances):
        self.a = a
        self.current_variances = current_variances
        self.shape = current_variances.shape
        self.params = params
        self._memory_pool = None
        self._pooled_buffer = None

    def __del__(self):
        """Return buffer to memory pool when object is garbage collected."""
        if hasattr(self, '_memory_pool') and self._memory_pool is not None and \
           hasattr(self, '_pooled_buffer') and self._pooled_buffer is not None:
            try:
                self._memory_pool.finalize_buffers((self._pooled_buffer,))
            except Exception:
                # Ignore errors during cleanup to avoid issues during shutdown
                pass

    @classmethod
    def empty(cls, thr, params: TLweParams, shape, memory_pool=None):
        # array of length mask size + 1: mask + right term
        a = TorusPolynomialArray.empty(
            thr, params.polynomial_degree, shape + (params.mask_size + 1,), memory_pool=memory_pool)

        # avg variance of the sample (use memory pool if available)
        if memory_pool is not None:
            # Calculate size for ErrorFloat array
            variance_size_bytes = int(numpy.prod(shape, dtype=numpy.int64)) * numpy.dtype(ErrorFloat).itemsize
            variance_buffer = None
            try:
                variance_buffer = memory_pool.get_buffer(variance_size_bytes, dtype=ErrorFloat)
                # Zero the buffer
                variance_buffer.fill(0)
                current_variances = variance_buffer.reshape(shape)
                # Create instance and transfer pool ownership only once complete.
                instance = cls(params, a, current_variances)
                instance._memory_pool = memory_pool
                memory_pool.record_buffers_use((variance_buffer,))
                instance._pooled_buffer = variance_buffer
                return instance
            except BaseException:
                if variance_buffer is not None:
                    memory_pool.return_buffer(variance_buffer)
                raise
        else:
            current_variances = thr.to_device(numpy.zeros(shape, ErrorFloat))
            return cls(params, a, current_variances)


# result = (0,mu)
def tlwe_noiseless_trivial(thr, result: TLweSampleArray, mu: TorusPolynomialArray):
    with track_pooled_use(result, mu):
        mask_size = result.params.mask_size
        coeffs = result.a.coeffs.reshape(-1, mask_size + 1, result.params.polynomial_degree)
        coeffs[:, :mask_size, :] = 0
        coeffs[:, mask_size, :] = mu.coeffs.reshape(-1, result.params.polynomial_degree)
        result.current_variances.fill(0)


def tlwe_extract_lwe_samples(thr, result: LweSampleArray, x: TLweSampleArray):
    with track_pooled_use(result, x):
        _extract_lwe_coefficients(result, x.a.coeffs, x.params, x.shape)


_EXTRACT_LWE_CUDA = None


def _extract_lwe_coefficients(result, coeffs, params, shape):
    mask_size = params.mask_size
    polynomial_degree = params.polynomial_degree
    batch_len = (
        int(shape[0]) if len(shape) == 1
        else (1 if len(shape) == 0 else int(numpy.prod(shape, dtype=numpy.int64))))
    if (
            cupy is not None
            and type(result.a) is cupy.ndarray
            and type(result.b) is cupy.ndarray
            and type(coeffs) is cupy.ndarray
            and result.a.dtype == cupy.int32
            and result.b.dtype == cupy.int32
            and coeffs.dtype == cupy.int32
            and result.a.flags.c_contiguous
            and result.b.flags.c_contiguous
            and coeffs.flags.c_contiguous
            and batch_len > 0
            and mask_size > 0
            and polynomial_degree > 0
            and result.a.size == batch_len * mask_size * polynomial_degree
            and result.b.size == batch_len
            and coeffs.size == batch_len * (mask_size + 1) * polynomial_degree):
        global _EXTRACT_LWE_CUDA
        if _EXTRACT_LWE_CUDA is None:
            from .nvidia.primitives import extract_lwe_from_tlwe_cuda
            _EXTRACT_LWE_CUDA = extract_lwe_from_tlwe_cuda
        _EXTRACT_LWE_CUDA(
            result.a,
            result.b,
            coeffs,
            batch_len=batch_len,
            mask_size=mask_size,
            degree=polynomial_degree)
        return
    result_a = result.a.reshape(shape + (mask_size, polynomial_degree))
    tlwe_a = coeffs.reshape(shape + (mask_size + 1, polynomial_degree))
    result_a[..., 0] = tlwe_a[..., :mask_size, 0]
    cupy.negative(tlwe_a[..., :mask_size, :0:-1], out=result_a[..., 1:])
    result.b[...] = tlwe_a[..., mask_size, 0]


def _key_multiplier(thr, key_coeffs):
    """Return a function that multiplies polynomials of shape ``(rows, mask_size, N)`` by the key."""
    if isinstance(thr, CpuThread):
        return binary_key_multiplier(key_coeffs)
    polynomial_degree = key_coeffs.shape[-1]
    multiplier = _nvidia_polynomial_multiplier(polynomial_degree, thr.device_id)
    key_coeffs = cupy.asarray(key_coeffs, dtype=cupy.int64)

    def multiply(coeffs):
        key_batch = cupy.broadcast_to(key_coeffs, coeffs.shape).reshape(-1, polynomial_degree)
        return multiplier.multiply(
            coeffs.reshape(-1, polynomial_degree), key_batch,
            return_device=True).reshape(coeffs.shape)

    return multiply


# create an homogeneous tlwe sample
def tlwe_encrypt_zero(
        thr, rng, result: TLweSampleArray, noise: float, key: TLweKey):
    with track_pooled_use(result):
        polynomial_degree = key.params.polynomial_degree
        mask_size = key.params.mask_size

        noises1 = rand_uniform_torus32(thr, rng, result.shape + (mask_size, polynomial_degree))
        noises2 = rand_gaussian_torus32(thr, rng, 0, noise, result.shape + (polynomial_degree,))

        batch_len = int(numpy.prod(result.shape, dtype=numpy.int64)) if len(result.shape) > 0 else 1
        xp = array_module(key.key.coeffs)
        noises1_view = noises1.reshape(batch_len, mask_size, polynomial_degree)
        noises2_view = noises2.reshape(batch_len, polynomial_degree)

        result_a = result.a.coeffs.reshape(batch_len, mask_size + 1, polynomial_degree)
        result_a[:, :mask_size, :] = noises1_view
        if batch_len:
            multiply = _key_multiplier(thr, key.key.coeffs)
            chunk_size = keygen_chunk_size(
                batch_len, bootstrap_chunk_row_bytes(polynomial_degree, mask_size),
                BOOTSTRAP_CHUNK_BYTES)
            for start in range(0, batch_len, chunk_size):
                rows = slice(start, min(start + chunk_size, batch_len))
                products = multiply(noises1_view[rows])
                result_a[rows, mask_size, :] = _wrap_torus32(
                    products.sum(axis=1, dtype=xp.int64) + noises2_view[rows].astype(xp.int64))
                del products
        result.current_variances.fill(noise**2)
