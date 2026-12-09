"""Fused-twist negacyclic 1024 NTT core for monolithic and cooperative blind rotation.

The CUDA source requires GOLDILOCKS_PRELUDE and NTT2048_CORE_SOURCE (reusing
its Goldilocks radix-4/radix-8 DIF/DIT butterflies, power-of-two shift helpers,
and Pass-1 digit-twist converter).

Forward and inverse cores share one coalesced bit-reversed frequency layout:
slot `256 * k + b` (`k` in 0..3, `b` in 0..255) holds standard negacyclic
frequency `256 * bitrev2(k) + bitrev8(b)`:
- Forward (`ntt1024_fused_forward_*`): 128 threads x 8 elements, CT-DIF radix
  8-4-8-4 (natural -> bit-reversed), folding the negacyclic psi twist into the
  radix passes.
- Inverse (`ntt1024_fused_inverse_registers`): 256 threads x 4 elements, GS-DIT
  radix 4-4-4-4-4 (bit-reversed -> natural), using all 256 threads per
  transform in both cooperative (256 threads, 1 inverse) and chunked (512
  threads, 2 parallel inverses) blind rotation.
"""

from functools import lru_cache

import numpy

from ..transform import ntt_cpu


_FUSED_NTT1024_MODULUS = 2**64 - 2**32 + 1


def _bitrev(value: int, bits: int) -> int:
    return int(f'{value:0{bits}b}'[::-1], 2)


@lru_cache(maxsize=1)
def fused_ntt1024_host_tables() -> dict[str, numpy.ndarray]:
    """Build packed forward (1016 u64) and inverse (1020 u64) twiddle tables.

    Forward layout (radix 8-4-8-4, striped by lane k-1 for coalesced __ldg):
    - [0..23]:    Pass 2 (radix-4, h=32, B=8):   (k-1)*8 + b
    - [24..247]:  Pass 3 (radix-8, h=4,  B=32):  24 + (k-1)*32 + b
    - [248..1015]: Pass 4 (radix-4, h=1, B=256): 248 + (k-1)*256 + b

    Inverse layout (radix 4-4-4-4-4, striped by lane k-1):
    - [0..11]:    Pass 4 (radix-4, h=64, B=4):   (k-1)*4 + b
    - [12..59]:   Pass 3 (radix-4, h=16, B=16):  12 + (k-1)*16 + b
    - [60..251]:  Pass 2 (radix-4, h=4,  B=64):  60 + (k-1)*64 + b
    - [252..1019]: Pass 1 (radix-4, h=1, B=256): 252 + (k-1)*256 + b
    """
    psi = int(ntt_cpu.root_of_unity(2048).val)
    psi_inv = pow(psi, -1, _FUSED_NTT1024_MODULUS)

    fwd = numpy.empty(1016, dtype=numpy.uint64)
    for k in range(1, 4):
        for b in range(8):
            exp = (2 * _bitrev(b, 3) + 1) * 32 * k
            fwd[(k - 1) * 8 + b] = pow(psi, exp, _FUSED_NTT1024_MODULUS)
    for k in range(1, 8):
        for b in range(32):
            exp = (2 * _bitrev(b, 5) + 1) * 4 * k
            fwd[24 + (k - 1) * 32 + b] = pow(psi, exp, _FUSED_NTT1024_MODULUS)
    for k in range(1, 4):
        for b in range(256):
            exp = (2 * _bitrev(b, 8) + 1) * k
            fwd[248 + (k - 1) * 256 + b] = pow(psi, exp, _FUSED_NTT1024_MODULUS)

    inv = numpy.empty(1020, dtype=numpy.uint64)
    for k in range(1, 4):
        for b in range(4):
            exp = (2 * _bitrev(b, 2) + 1) * 64 * k
            inv[(k - 1) * 4 + b] = pow(psi_inv, exp, _FUSED_NTT1024_MODULUS)
    for k in range(1, 4):
        for b in range(16):
            exp = (2 * _bitrev(b, 4) + 1) * 16 * k
            inv[12 + (k - 1) * 16 + b] = pow(psi_inv, exp, _FUSED_NTT1024_MODULUS)
    for k in range(1, 4):
        for b in range(64):
            exp = (2 * _bitrev(b, 6) + 1) * 4 * k
            inv[60 + (k - 1) * 64 + b] = pow(psi_inv, exp, _FUSED_NTT1024_MODULUS)
    for k in range(1, 4):
        for b in range(256):
            exp = (2 * _bitrev(b, 8) + 1) * k
            inv[252 + (k - 1) * 256 + b] = pow(psi_inv, exp, _FUSED_NTT1024_MODULUS)

    return {
        'forward_twiddles': fwd,
        'inverse_twiddles': inv,
    }


NTT1024_CORE_SOURCE = r"""
// ---------------------------------------------------------------------------
// Fused-twist negacyclic 1024 NTT core:
// - Forward: 128 threads x 8 elements, CT-DIF radix 8-4-8-4 (1-way conflict-free
//   under ntt1024_fwd_swizzle).
// - Inverse: 256 threads x 4 elements, GS-DIT radix 4-4-4-4-4 (1-way
//   conflict-free under ntt1024_inv_swizzle).
// Both share frequency layout 256*k + b -> 256*bitrev2(k) + bitrev8(b).
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int ntt1024_fwd_swizzle(unsigned int i)
{
    return i ^ ((i >> 3) & 12U) ^ ((i >> 4) & 3U);
}

__device__ __forceinline__ unsigned int ntt1024_inv_swizzle(unsigned int i)
{
    unsigned int s = (i >> 4) & 3U;
    return i ^ s ^ (s << 2);
}

// Forward CT-DIF 8-4-8-4 for 128 threads (`tid` in 0..127) starting from
// registers r[k] = a[tid + 128*k] * 2^(12*k), with r[0] in [0, 2^64) and
// r[1..7] canonical < p.
// Output stays in r[4*u + k] (u in 0..1, k in 0..3) in [0, 2^64), holding
// negacyclic frequency 256*bitrev2(k) + bitrev8(tid + 128*u).
template<bool Narrow = false>
__device__ __forceinline__ void ntt1024_fused_forward_from_twisted_p1(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid)
{
    // Pass 1: radix-8, h=128, B=1.
    // ntt1024_fwd_swizzle only inspects bits 6..4, so swizzle(128*k + tid)
    // equals 128*k + swizzle(tid).
    ntt2048_dif_radix8<Narrow>(r);
    unsigned int swiz_tid = ntt1024_fwd_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[swiz_tid + 128U * k] = r[k];
    __syncthreads();

    // Pass 2: radix-4, h=32, B=8 (2 cells per thread)
    unsigned int b0 = tid >> 5;
    unsigned int j2 = tid & 31U;
    #pragma unroll
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = b0 + 4U * u;
        unsigned int base = 128U * b + j2;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long val = scratch[ntt1024_fwd_swizzle(base + 32U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + (k - 1U) * 8U + b));
            r[k] = val;
        }
        ntt2048_dif_radix4<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            scratch[ntt1024_fwd_swizzle(base + 32U * k)] = r[k];
    }
    __syncthreads();

    // Pass 3: radix-8, h=4, B=32 (1 cell per thread)
    unsigned int b3 = tid >> 2;
    unsigned int base3 = 32U * b3 + (tid & 3U);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt1024_fwd_swizzle(base3 + 4U * k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + 24U + (k - 1U) * 32U + b3));
        r[k] = val;
    }
    ntt2048_dif_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[ntt1024_fwd_swizzle(base3 + 4U * k)] = r[k];
    __syncthreads();

    // Pass 4: radix-4, h=1, B=256 (2 cells per thread -> registers)
    #pragma unroll
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = tid + 128U * u;
        unsigned int base4 = 4U * b;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long val = scratch[ntt1024_fwd_swizzle(base4 + k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + 248U + (k - 1U) * 256U + b));
            r[4U * u + k] = val;
        }
        ntt2048_dif_radix4<Narrow>(r + 4U * u);
    }
}

// Inverse GS-DIT 4-4-4-4-4 for 256 threads (`tid` in 0..255) directly from
// coalesced bit-reversed registers r[k] (slot 256*k + tid) to natural-order
// registers r[k] (index tid + 256*k).
// Requires r[0] in [0, 2^64) and r[1..3] canonical < p.
// When ScaleNInv is true, all outputs r[0..3] are canonical < p.
// When ScaleNInv is false, N^-1 = 2^182 mod p is folded into the prepared key,
// and r[0] may be in [0, 2^64) (ff_to_i32 and field_to_signed handle all u64).
template<bool Narrow = false, bool ScaleNInv = false>
__device__ __forceinline__ void ntt1024_fused_inverse_registers(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ inv_twiddles,
        unsigned int tid)
{
    // Pass 1: GS radix-4, h=1, B=256 directly from registers.
    // Canonicalizing only k==0 (mul_mod canonicalizes k>0) guarantees every
    // scratch entry entering Passes 2..5 is canonical < p.
    ntt2048_dit_inv_radix4<Narrow>(r);
    unsigned int base1 = 4U * tid;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 252U + (k - 1U) * 256U + tid));
        scratch[ntt1024_inv_swizzle(base1 + k)] = val;
    }
    __syncthreads();

    // Pass 2: GS radix-4, h=4, B=64
    unsigned int b2 = tid >> 2;
    unsigned int base2 = 16U * b2 + (tid & 3U);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
        r[k] = scratch[ntt1024_inv_swizzle(base2 + 4U * k)];
    ntt2048_dit_inv_radix4<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 60U + (k - 1U) * 64U + b2));
        scratch[ntt1024_inv_swizzle(base2 + 4U * k)] = val;
    }
    __syncthreads();

    // Pass 3: GS radix-4, h=16, B=16
    unsigned int b3 = tid >> 4;
    unsigned int base3 = 64U * b3 + (tid & 15U);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
        r[k] = scratch[ntt1024_inv_swizzle(base3 + 16U * k)];
    ntt2048_dit_inv_radix4<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 12U + (k - 1U) * 16U + b3));
        scratch[ntt1024_inv_swizzle(base3 + 16U * k)] = val;
    }
    __syncthreads();

    // Pass 4: GS radix-4, h=64, B=4
    unsigned int b4 = tid >> 6;
    unsigned int base4 = 256U * b4 + (tid & 63U);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
        r[k] = scratch[ntt1024_inv_swizzle(base4 + 64U * k)];
    ntt2048_dit_inv_radix4<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 4U + b4));
        scratch[ntt1024_inv_swizzle(base4 + 64U * k)] = val;
    }
    __syncthreads();

    // Pass 5: GS radix-4, h=256, B=1 -> natural-order registers tid + 256*k.
    // ntt1024_inv_swizzle only inspects bits 5..4, so swizzle(256*k + tid)
    // equals 256*k + swizzle(tid).
    unsigned int swiz_tid = ntt1024_inv_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
        r[k] = scratch[swiz_tid + 256U * k];
    ntt2048_dit_inv_radix4<Narrow>(r);
    if constexpr (ScaleNInv)
    {
        r[0] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<182, Narrow>(r[0]));
        r[1] = ntt2048_mul_pow2_fixed<158, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<134, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<110, Narrow>(r[3]);
    }
    else
    {
        r[1] = ntt2048_mul_pow2_fixed<168, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<144, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<120, Narrow>(r[3]);
    }
}
"""
