import numpy

from .memory_management import track_pooled_use
from .numeric_functions import Torus32, Int32


def _negacyclic_shift_device(result, source, powers, *, powers_view=False, powers_idx=0, minus_one=False, invert_powers=False):
    from .nvidia.primitives import negacyclic_shift_cuda

    negacyclic_shift_cuda(
        result,
        source,
        powers,
        powers_view=powers_view,
        powers_idx=powers_idx,
        minus_one=minus_one,
        invert_powers=invert_powers)


# This structure represents an integer polynomial modulo X^N+1
class IntPolynomialArray:

    def __init__(self, coeffs):
        assert coeffs.dtype == Int32
        self.coeffs = coeffs
        self.shape = coeffs.shape[:-1]
        self.polynomial_degree = coeffs.shape[-1]


# This structure represents an torus polynomial modulo X^N+1
class TorusPolynomialArray:

    def __init__(self, coeffs):
        assert coeffs.dtype == Torus32
        self.coeffs = coeffs
        self.shape = coeffs.shape[:-1]
        self.polynomial_degree = coeffs.shape[-1]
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
    def empty(cls, thr, polynomial_degree: int, shape, memory_pool=None):
        if memory_pool is not None:
            total_size = int(numpy.prod(shape + (polynomial_degree,), dtype=numpy.int64))
            size_bytes = total_size * numpy.dtype(Torus32).itemsize
            raw_coeffs = None
            try:
                raw_coeffs = memory_pool.get_buffer(size_bytes, dtype=Torus32)
                coeffs = raw_coeffs.reshape(shape + (polynomial_degree,))
                # Create instance and transfer pool ownership only once complete.
                instance = cls(coeffs)
                instance._memory_pool = memory_pool
                instance._pooled_buffer = coeffs
                return instance
            except BaseException:
                if raw_coeffs is not None:
                    memory_pool.return_buffer(raw_coeffs)
                raise
        else:
            coeffs = thr.array(shape + (polynomial_degree,), Torus32)
            return cls(coeffs)


# result = X^(2N - pwr) * source
def shift_tp_inverted_power(
        thr, result: TorusPolynomialArray, powers, source: TorusPolynomialArray):
    with track_pooled_use(result, source):
        _negacyclic_shift_device(
            result.coeffs, source.coeffs, powers, invert_powers=True)


# result = (X^pwr - 1) * source
def shift_tp_minus_one_power_from_array(
        thr, result: TorusPolynomialArray, powers, power_idx: int, source: TorusPolynomialArray):
    with track_pooled_use(result, source):
        _negacyclic_shift_device(
            result.coeffs, source.coeffs, powers,
            powers_view=True, powers_idx=power_idx, minus_one=True)
