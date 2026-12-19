"""Reversible Goldilocks bootstrap-key layout for the fused blind rotations."""

from functools import lru_cache

from ..cuda_env import ensure_cuda_path

ensure_cuda_path()

import cupy
import numpy

from .field_arithmetic import GOLDILOCKS_PRELUDE


_LOW_BITS = {1024: 8, 2048: 8, 4096: 9, 8192: 11}

_SOURCE = GOLDILOCKS_PRELUDE + r"""
extern "C" __global__ void convert_key_layout(
        unsigned long long *key, int low_bits, int high_bits, unsigned long long scale)
{
    // Each permutation is two independent bit reversals. Its cycles have
    // length one or two, so one thread can safely transform each pair in place.
    unsigned int degree = 1u << (low_bits + high_bits);
    unsigned long long *poly = key + (size_t)blockIdx.x * degree;
    for (unsigned int i = threadIdx.x; i < degree; i += blockDim.x) {
        unsigned int j = (__brev(i) >> (32 - low_bits))
            | ((__brev(i >> low_bits) >> (32 - high_bits)) << low_bits);
        if (i <= j) {
            unsigned long long a = poly[i], b = poly[j];
            poly[i] = mul_mod(b, scale);
            if (i != j) poly[j] = mul_mod(a, scale);
        }
    }
}
"""


@lru_cache(maxsize=1)
def _kernel():
    return cupy.RawKernel(_SOURCE, 'convert_key_layout', options=('--device-int128',))


def convert_key_layout(coeffs, *, fused):
    if coeffs.size == 0:
        return
    degree = coeffs.shape[-1]
    low = _LOW_BITS[degree]
    high = degree.bit_length() - 1 - low
    modulus = (1 << 64) - (1 << 32) + 1
    scale = pow(degree, -1, modulus) if fused else degree
    _kernel()((coeffs.size // degree,), (256,),
              (coeffs, numpy.int32(low), numpy.int32(high), numpy.uint64(scale)))


def natural_host_coeffs(host):
    """Undo the fused layout on a downloaded key without device scratch."""
    degree = host.shape[-1]
    log_degree = degree.bit_length() - 1
    low = _LOW_BITS[degree]

    def reverse(i, bits):
        return int(format(i, f'0{bits}b')[::-1], 2)

    indices = [reverse(i & ((1 << low) - 1), low)
               | (reverse(i >> low, log_degree - low) << low) for i in range(degree)]
    polys = host.reshape(-1, degree)
    eps = numpy.uint64(2**32 - 1)
    modulus = numpy.uint64(2**64 - 2**32 + 1)
    for start in range(0, len(polys), 64):
        tile = polys[start:start + 64]
        v = tile[:, indices]
        # Fold the high bits of v*N using 2^64 == 2^32-1 mod p.
        lo = v << log_degree
        folded = lo + (v >> (64 - log_degree)) * eps
        folded += (folded < lo) * eps
        tile[:] = numpy.where(folded >= modulus, folded - modulus, folded)
