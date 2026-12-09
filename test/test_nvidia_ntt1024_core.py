"""Host-table and GPU exactness checks for the fused-twist degree-1024 NTT core."""

import numpy
import pytest

from veyl_tfhe.nvidia.ntt1024_core import fused_ntt1024_host_tables
from veyl_tfhe.transform import ntt_cpu


DEGREE = 1024
MODULUS = 2**64 - 2**32 + 1


def test_fused_1024_host_tables_structure_and_roots():
    tables = fused_ntt1024_host_tables()
    fwd = tables['forward_twiddles']
    inv = tables['inverse_twiddles']
    assert fwd.dtype == numpy.uint64 and inv.dtype == numpy.uint64
    assert fwd.shape == (DEGREE - 8,) and inv.shape == (DEGREE - 4,)
    assert numpy.all(fwd < MODULUS) and numpy.all(inv < MODULUS)
    assert numpy.all(fwd > 0) and numpy.all(inv > 0)
    psi = int(ntt_cpu.root_of_unity(2 * DEGREE).val)
    assert pow(psi, DEGREE, MODULUS) == MODULUS - 1
    assert pow(psi, 2 * DEGREE, MODULUS) == 1


_MICRO_KERNEL_SOURCE = r"""
extern "C" __global__ void test_ntt1024_fused_conv(
        const int *digits,
        const unsigned long long *key_natural,
        long long *output,
        const unsigned long long *fwd_twiddles,
        const unsigned long long *inv_twiddles)
{
    __shared__ unsigned long long scratch[2 * 1024];
    __shared__ unsigned long long key_prep[1024];
    unsigned int tid = threadIdx.x;
    unsigned int grp = tid >> 7;
    unsigned int tid128 = tid & 127U;
    unsigned int base = blockIdx.x * 1024U;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned int i = tid + 256U * k;
        scratch[i ^ ((i >> 4) & 15U)] = key_natural[base + i];
    }
    __syncthreads();
    unsigned int br8 = __brev(tid) >> 24;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned int br2 = ((k & 1U) << 1) | (k >> 1);
        unsigned int src_i = 256U * br2 + br8;
        key_prep[tid + 256U * k] = ntt2048_mul_pow2_fixed<182>(
            scratch[src_i ^ ((src_i >> 4) & 15U)]);
    }
    __syncthreads();

    unsigned long long r[8];
    r[0] = ntt2048_digit_twist_p1<0>(digits[base + tid128]);
    r[1] = ntt2048_digit_twist_p1<1>(digits[base + tid128 + 128U]);
    r[2] = ntt2048_digit_twist_p1<2>(digits[base + tid128 + 256U]);
    r[3] = ntt2048_digit_twist_p1<3>(digits[base + tid128 + 384U]);
    r[4] = ntt2048_digit_twist_p1<4>(digits[base + tid128 + 512U]);
    r[5] = ntt2048_digit_twist_p1<5>(digits[base + tid128 + 640U]);
    r[6] = ntt2048_digit_twist_p1<6>(digits[base + tid128 + 768U]);
    r[7] = ntt2048_digit_twist_p1<7>(digits[base + tid128 + 896U]);
    ntt1024_fused_forward_from_twisted_p1<false>(
        r, scratch + grp * 1024U, fwd_twiddles, tid128);
    if (grp == 0U)
    {
        #pragma unroll
        for (unsigned int u = 0U; u < 2U; ++u)
        {
            unsigned int base4 = 4U * (tid128 + 128U * u);
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
                scratch[ntt1024_fwd_swizzle(base4 + k)] = r[4U * u + k];
        }
    }
    __syncthreads();

    unsigned long long own[4];
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long a = scratch[ntt1024_fwd_swizzle(4U * tid + k)];
        own[k] = mul_mod(a, key_prep[tid + 256U * k]);
    }
    __syncthreads();

    ntt1024_fused_inverse_registers<false, false>(own, scratch, inv_twiddles, tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
        output[base + tid + 256U * k] = field_to_signed(own[k]);
}
"""


@pytest.mark.gpu
def test_fused_1024_negacyclic_conv_matches_existing_ntt():
    cupy = pytest.importorskip('cupy')
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f'CUDA unavailable: {type(exc).__name__}: {exc}')
    if count == 0:
        pytest.skip('No CUDA device available')

    from veyl_tfhe.nvidia import NegacyclicNTT, RingConfig
    from veyl_tfhe.nvidia._driver import compile_module, launch_blockwise
    from veyl_tfhe.nvidia.field_arithmetic import GOLDILOCKS_PRELUDE
    from veyl_tfhe.nvidia.ntt1024_core import NTT1024_CORE_SOURCE
    from veyl_tfhe.nvidia.ntt2048_core import NTT2048_CORE_SOURCE

    device = cupy.cuda.Device()
    module, load = compile_module(
        device.id,
        f'compute_{device.compute_capability}',
        GOLDILOCKS_PRELUDE + NTT2048_CORE_SOURCE + NTT1024_CORE_SOURCE + _MICRO_KERNEL_SOURCE,
        'test_ntt1024_core.cu')
    fused_conv = load('test_ntt1024_fused_conv')

    ntt = NegacyclicNTT(RingConfig(DEGREE))
    fused_tables = {k: cupy.asarray(v) for k, v in fused_ntt1024_host_tables().items()}
    rng = numpy.random.default_rng(102455)
    digits = rng.integers(-512, 512, size=(4, DEGREE), dtype=numpy.int32)
    digits[0] = numpy.resize(numpy.array([0, -512, 511, -1, 1], dtype=numpy.int32), DEGREE)
    rhs = rng.integers(-2**31, 2**31, size=(4, DEGREE), dtype=numpy.int64)
    key_nat = ntt.forward(rhs, return_device=True)
    expected = ntt.multiply(digits.astype(numpy.int64), rhs)
    output = cupy.empty((4, DEGREE), dtype=numpy.int64)
    launch_blockwise(
        fused_conv, 4, 256, cupy.cuda.get_current_stream().ptr,
        cupy.asarray(digits), key_nat, output,
        fused_tables['forward_twiddles'], fused_tables['inverse_twiddles'])
    numpy.testing.assert_array_equal(cupy.asnumpy(output), expected)
    del module
