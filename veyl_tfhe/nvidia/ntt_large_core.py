"""Fused-twist negacyclic 4096 and 8192 NTT cores for large-ring blind rotation.

The CUDA source requires GOLDILOCKS_PRELUDE and NTT2048_CORE_SOURCE (reusing
its Goldilocks radix-4/radix-8 DIF/DIT butterflies, power-of-two shift helpers,
canonicalizer, Pass-1 digit-twist converter, and 4096 swizzle).

Both degrees run 512 threads per block (one block per polynomial transform):
- Degree 4096: 8 elements/thread, 32 KiB shared memory (fits default 48 KiB
  without opt-in), 4 passes of radix 8-8-8-8 (3 barriers), 1-way
  bank-conflict-free under `ntt2048_fused_swizzle`. Frequency layout:
  slot `512*k + b` (`k` in 0..7, `b` in 0..511) holds standard negacyclic
  frequency `512*bitrev3(k) + bitrev9(b)`.
- Degree 8192: 16 elements/thread processed in 8- or 4-element register tiles,
  64 KiB dynamic shared memory (exact sm_75 opt-in limit), 5 passes of forward
  radix 8-8-8-4-4 / inverse radix 4-4-8-8-8 (4 barriers), 1-way
  bank-conflict-free under `ntt8192_fused_swizzle`. Frequency layout:
  slot `2048*k + b` (`k` in 0..3, `b` in 0..2047) holds standard negacyclic
  frequency `2048*bitrev2(k) + bitrev11(b)`.
"""

from functools import lru_cache

import numpy

from ..transform import ntt_cpu


_FUSED_LARGE_NTT_MODULUS = 2**64 - 2**32 + 1


def _bitrev(value: int, bits: int) -> int:
    return int(f'{value:0{bits}b}'[::-1], 2)


@lru_cache(maxsize=1)
def fused_ntt4096_host_tables() -> dict[str, numpy.ndarray]:
    """Build packed forward/inverse twiddle tables (4088 u64 each) for degree 4096.

    Layout within each 4088-element table (striped by radix lane k-1 for
    coalesced warp __ldg accesses):
    - [0..55]:     Pass 2 (fwd radix-8, h=64, B=8)   / Pass 3 (inv): (k-1)*8 + b
    - [56..503]:   Pass 3 (fwd radix-8, h=8,  B=64)  / Pass 2 (inv): 56 + (k-1)*64 + b
    - [504..4087]: Pass 4 (fwd radix-8, h=1,  B=512) / Pass 1 (inv): 504 + (k-1)*512 + b
    """
    psi = int(ntt_cpu.root_of_unity(8192).val)
    psi_inv = pow(psi, -1, _FUSED_LARGE_NTT_MODULUS)

    def _build(root: int) -> numpy.ndarray:
        table = numpy.empty(4088, dtype=numpy.uint64)
        for k in range(1, 8):
            for b in range(8):
                exp = (2 * _bitrev(b, 3) + 1) * 64 * k
                table[(k - 1) * 8 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        for k in range(1, 8):
            for b in range(64):
                exp = (2 * _bitrev(b, 6) + 1) * 8 * k
                table[56 + (k - 1) * 64 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        for k in range(1, 8):
            for b in range(512):
                exp = (2 * _bitrev(b, 9) + 1) * k
                table[504 + (k - 1) * 512 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        return table

    return {
        'forward_twiddles': _build(psi),
        'inverse_twiddles': _build(psi_inv),
    }


@lru_cache(maxsize=1)
def fused_ntt8192_host_tables() -> dict[str, numpy.ndarray]:
    """Build packed forward/inverse twiddle tables (8184 u64 each) for degree 8192.

    Layout within each 8184-element table (striped by radix lane k-1 for
    coalesced warp __ldg accesses):
    - [0..55]:      Pass 2 (fwd radix-8, h=128, B=8)    / Pass 4 (inv): (k-1)*8 + b
    - [56..503]:    Pass 3 (fwd radix-8, h=16,  B=64)   / Pass 3 (inv): 56 + (k-1)*64 + b
    - [504..2039]:  Pass 4 (fwd radix-4, h=4,   B=512)  / Pass 2 (inv): 504 + (k-1)*512 + b
    - [2040..8183]: Pass 5 (fwd radix-4, h=1,   B=2048) / Pass 1 (inv): 2040 + (k-1)*2048 + b
    """
    psi = int(ntt_cpu.root_of_unity(16384).val)
    psi_inv = pow(psi, -1, _FUSED_LARGE_NTT_MODULUS)

    def _build(root: int) -> numpy.ndarray:
        table = numpy.empty(8184, dtype=numpy.uint64)
        for k in range(1, 8):
            for b in range(8):
                exp = (2 * _bitrev(b, 3) + 1) * 128 * k
                table[(k - 1) * 8 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        for k in range(1, 8):
            for b in range(64):
                exp = (2 * _bitrev(b, 6) + 1) * 16 * k
                table[56 + (k - 1) * 64 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        for k in range(1, 4):
            for b in range(512):
                exp = (2 * _bitrev(b, 9) + 1) * 4 * k
                table[504 + (k - 1) * 512 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        for k in range(1, 4):
            for b in range(2048):
                exp = (2 * _bitrev(b, 11) + 1) * k
                table[2040 + (k - 1) * 2048 + b] = pow(root, exp, _FUSED_LARGE_NTT_MODULUS)
        return table

    return {
        'forward_twiddles': _build(psi),
        'inverse_twiddles': _build(psi_inv),
    }


NTT_LARGE_CORE_SOURCE = r"""
// ---------------------------------------------------------------------------
// Fused-twist negacyclic 4096 NTT core (512 threads, CT-DIF forward 8-8-8-8,
// GS-DIT inverse 8-8-8-8). Every half-warp access across all 4 passes is
// 1-way bank-conflict-free under ntt2048_fused_swizzle.
// ---------------------------------------------------------------------------

// Forward CT-DIF 8-8-8-8 starting from registers r[k] = a[tid + 512*k] * 2^(12*k)
// with r[0] in [0, 2^64) and r[1..7] canonical < p.
// Output stays in r[k] in [0, 2^64) at coalesced bit-reversed slot 512*k + tid,
// holding standard negacyclic frequency 512*bitrev3(k) + bitrev9(tid).
template<bool Narrow = false>
__device__ __forceinline__ void ntt4096_fused_forward_from_twisted_p1(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid,
        bool trailing_sync = false)
{
    // Pass 1: radix-8, h=512, B=1.
    // ((512*k) >> 3) & 15 == 0, so swizzle(512*k + tid) == 512*k + swizzle(tid).
    ntt2048_dif_radix8<Narrow>(r);
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[swiz_tid + 512U * k] = r[k];
    __syncthreads();

    // Pass 2: radix-8, h=64, B=8
    unsigned int b2 = tid >> 6;
    unsigned int base2 = 512U * b2 + (tid & 63U);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt2048_fused_swizzle(base2 + 64U * k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + (k - 1U) * 8U + b2));
        r[k] = val;
    }
    ntt2048_dif_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[ntt2048_fused_swizzle(base2 + 64U * k)] = r[k];
    __syncthreads();

    // Pass 3: radix-8, h=8, B=64
    unsigned int b3 = tid >> 3;
    unsigned int base3 = 64U * b3 + (tid & 7U);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt2048_fused_swizzle(base3 + 8U * k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + 56U + (k - 1U) * 64U + b3));
        r[k] = val;
    }
    ntt2048_dif_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[ntt2048_fused_swizzle(base3 + 8U * k)] = r[k];
    __syncthreads();

    // Pass 4: radix-8, h=1, B=512 -> registers
    unsigned int base4 = 8U * tid;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt2048_fused_swizzle(base4 + k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + 504U + (k - 1U) * 512U + tid));
        r[k] = val;
    }
    if (trailing_sync) __syncthreads();
    ntt2048_dif_radix8<Narrow>(r);
}

// General canonical-u64 entry (r[0..7] < p) for 512-thread forward 4096 CT-DIF.
template<bool Narrow = false>
__device__ __forceinline__ void ntt4096_fused_forward_registers(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid,
        bool trailing_sync = false)
{
    r[1] = ntt2048_mul_pow2_fixed<12, Narrow>(r[1]);
    r[2] = ntt2048_mul_pow2_fixed<24, Narrow>(r[2]);
    r[3] = ntt2048_mul_pow2_fixed<36, Narrow>(r[3]);
    r[4] = ntt2048_mul_pow2_fixed<48, Narrow>(r[4]);
    r[5] = ntt2048_mul_pow2_fixed<60, Narrow>(r[5]);
    r[6] = ntt2048_mul_pow2_fixed<72, Narrow>(r[6]);
    r[7] = ntt2048_mul_pow2_fixed<84, Narrow>(r[7]);
    ntt4096_fused_forward_from_twisted_p1<Narrow>(
        r, scratch, twiddles, tid, trailing_sync);
}

// Inverse GS-DIT 8-8-8-8 directly from coalesced bit-reversed registers r[k]
// (slot 512*k + tid) to natural-order registers r[k] (index tid + 512*k).
// Requires r[0] in [0, 2^64) and r[1..7] canonical < p.
// When ScaleNInv is true, multiplies by N^-1 = 2^180 mod p and returns all
// r[0..7] strictly canonical < p.
// When ScaleNInv is false and FoldFinalNeg is true, r[3..7] are returned
// negated (-val mod p) so callers subtract ff_to_i32(r[k]).
template<bool Narrow = false, bool ScaleNInv = false, bool FoldFinalNeg = false>
__device__ __forceinline__ void ntt4096_fused_inverse_registers(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ inv_twiddles,
        unsigned int tid)
{
    // Pass 1: GS radix-8, h=1, B=512 directly from registers.
    ntt2048_dit_inv_radix8<Narrow>(r);
    unsigned int base1 = 8U * tid;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 504U + (k - 1U) * 512U + tid));
        scratch[ntt2048_fused_swizzle(base1 + k)] = val;
    }
    __syncthreads();

    // Pass 2: GS radix-8, h=8, B=64
    unsigned int b2 = tid >> 3;
    unsigned int base2 = 64U * b2 + (tid & 7U);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = scratch[ntt2048_fused_swizzle(base2 + 8U * k)];
    ntt2048_dit_inv_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 56U + (k - 1U) * 64U + b2));
        scratch[ntt2048_fused_swizzle(base2 + 8U * k)] = val;
    }
    __syncthreads();

    // Pass 3: GS radix-8, h=64, B=8
    unsigned int b3 = tid >> 6;
    unsigned int base3 = 512U * b3 + (tid & 63U);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = scratch[ntt2048_fused_swizzle(base3 + 64U * k)];
    ntt2048_dit_inv_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b3));
        scratch[ntt2048_fused_swizzle(base3 + 64U * k)] = val;
    }
    __syncthreads();

    // Pass 4: GS radix-8, h=512, B=1 -> natural-order registers tid + 512*k.
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = scratch[swiz_tid + 512U * k];
    ntt2048_dit_inv_radix8<Narrow>(r);
    if constexpr (ScaleNInv)
    {
        // Exponents 180 - 12*k: 180 and 168 can return lazy values >= p;
        // 96 is pure negation (sub_mod(0, x)) and requires canonical input < p.
        r[0] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<180, Narrow>(r[0]));
        r[1] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<168, Narrow>(r[1]));
        r[2] = ntt2048_mul_pow2_fixed<156, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<144, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<132, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<120, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<108, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<96, Narrow>(ntt2048_canonicalize<Narrow>(r[7]));
    }
    else if constexpr (FoldFinalNeg)
    {
        r[1] = ntt2048_mul_pow2_fixed<180, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<168, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<60, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<48, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<36, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<24, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<12, Narrow>(r[7]);
    }
    else
    {
        r[1] = ntt2048_mul_pow2_fixed<180, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<168, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<156, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<144, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<132, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<120, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<108, Narrow>(r[7]);
    }
}

// ---------------------------------------------------------------------------
// Fused-twist negacyclic 8192 NTT core (512 threads, 64 KiB dynamic scratch,
// CT-DIF forward 8-8-8-4-4, GS-DIT inverse 4-4-8-8-8). Every half-warp access
// across all 5 passes is 1-way bank-conflict-free under ntt8192_fused_swizzle.
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int ntt8192_fused_swizzle(unsigned int i)
{
    return i ^ ((i >> 2) & 12U) ^ ((i >> 4) & 15U);
}

// Complete Pass 1 for one 8-element slice tid_eff = tid + 512*u (u in 0..1)
// from twisted registers r[k] = a[tid_eff + 1024*k] * 2^(12*k).
template<bool Narrow = false>
__device__ __forceinline__ void ntt8192_fused_forward_pass1_chunk(
        unsigned long long *r,
        unsigned long long *scratch,
        unsigned int tid_eff)
{
    ntt2048_dif_radix8<Narrow>(r);
    // ntt8192_fused_swizzle only reads bits 7..4, so swizzle(1024*k + t) == 1024*k + swizzle(t).
    unsigned int swiz_t = ntt8192_fused_swizzle(tid_eff);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[swiz_t + 1024U * k] = r[k];
}

// Passes 2..5 of forward CT-DIF 8-8-8-4-4 after Pass 1 + __syncthreads().
// Writes coalesced bit-reversed output[2048*k + b] (k in 0..3, b in 0..2047),
// holding standard negacyclic frequency 2048*bitrev2(k) + bitrev11(b).
template<bool Narrow = false, bool CanonicalOut = false>
__device__ __forceinline__ void ntt8192_fused_forward_passes2345_store(
        unsigned long long *scratch,
        unsigned long long *__restrict__ output,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid)
{
    unsigned long long r[8];

    // Pass 2: radix-8, h=128, B=8 (2 cells per thread)
    unsigned int b2_0 = tid >> 7;
    unsigned int j2 = tid & 127U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = b2_0 + 4U * u;
        unsigned int base = 1024U * b + j2;
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = scratch[ntt8192_fused_swizzle(base + 128U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + (k - 1U) * 8U + b));
            r[k] = val;
        }
        ntt2048_dif_radix8<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            scratch[ntt8192_fused_swizzle(base + 128U * k)] = r[k];
    }
    __syncthreads();

    // Pass 3: radix-8, h=16, B=64 (2 cells per thread)
    unsigned int b3_0 = tid >> 4;
    unsigned int j3 = tid & 15U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = b3_0 + 32U * u;
        unsigned int base = 128U * b + j3;
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = scratch[ntt8192_fused_swizzle(base + 16U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + 56U + (k - 1U) * 64U + b));
            r[k] = val;
        }
        ntt2048_dif_radix8<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            scratch[ntt8192_fused_swizzle(base + 16U * k)] = r[k];
    }
    __syncthreads();

    // Pass 4: radix-4, h=4, B=512 (4 cells per thread)
    unsigned int b4_0 = tid >> 2;
    unsigned int j4 = tid & 3U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = b4_0 + 128U * u;
        unsigned int base = 16U * b + j4;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long val = scratch[ntt8192_fused_swizzle(base + 4U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + 504U + (k - 1U) * 512U + b));
            r[k] = val;
        }
        ntt2048_dif_radix4<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            scratch[ntt8192_fused_swizzle(base + 4U * k)] = r[k];
    }
    __syncthreads();

    // Pass 5: radix-4, h=1, B=2048 (4 cells per thread -> coalesced global store)
    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = tid + 512U * u;
        unsigned int base = 4U * b;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long val = scratch[ntt8192_fused_swizzle(base + k)];
            if (k != 0U) val = mul_mod(val, __ldg(twiddles + 2040U + (k - 1U) * 2048U + b));
            r[k] = val;
        }
        ntt2048_dif_radix4<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long out_v = CanonicalOut
                ? ntt2048_canonicalize<Narrow>(r[k])
                : r[k];
            output[2048U * k + b] = out_v;
        }
    }
}

// Pass 1 of inverse GS-DIT 4-4-8-8-8 for one 4-element slice b = tid + 512*u.
// Requires r[0] in [0, 2^64) and r[1..3] canonical < p.
template<bool Narrow = false>
__device__ __forceinline__ void ntt8192_fused_inverse_pass1_chunk(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ inv_twiddles,
        unsigned int b)
{
    ntt2048_dit_inv_radix4<Narrow>(r);
    unsigned int base = 4U * b;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 2040U + (k - 1U) * 2048U + b));
        scratch[ntt8192_fused_swizzle(base + k)] = val;
    }
}

// Passes 2..4 of inverse GS-DIT 4-4-8-8-8 after Pass 1 + __syncthreads().
// Leaves all 8192 entries in scratch strictly canonical < p and synced.
template<bool Narrow = false>
__device__ __forceinline__ void ntt8192_fused_inverse_passes234(
        unsigned long long *scratch,
        const unsigned long long *__restrict__ inv_twiddles,
        unsigned int tid)
{
    unsigned long long r[8];

    // Pass 2: GS radix-4, h=4, B=512 (4 cells per thread)
    unsigned int b2_0 = tid >> 2;
    unsigned int j2 = tid & 3U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = b2_0 + 128U * u;
        unsigned int base = 16U * b + j2;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            r[k] = scratch[ntt8192_fused_swizzle(base + 4U * k)];
        ntt2048_dit_inv_radix4<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned long long val = (k == 0U)
                ? ntt2048_canonicalize<Narrow>(r[0])
                : mul_mod(r[k], __ldg(inv_twiddles + 504U + (k - 1U) * 512U + b));
            scratch[ntt8192_fused_swizzle(base + 4U * k)] = val;
        }
    }
    __syncthreads();

    // Pass 3: GS radix-8, h=16, B=64 (2 cells per thread)
    unsigned int b3_0 = tid >> 4;
    unsigned int j3 = tid & 15U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = b3_0 + 32U * u;
        unsigned int base = 128U * b + j3;
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            r[k] = scratch[ntt8192_fused_swizzle(base + 16U * k)];
        ntt2048_dit_inv_radix8<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = (k == 0U)
                ? ntt2048_canonicalize<Narrow>(r[0])
                : mul_mod(r[k], __ldg(inv_twiddles + 56U + (k - 1U) * 64U + b));
            scratch[ntt8192_fused_swizzle(base + 16U * k)] = val;
        }
    }
    __syncthreads();

    // Pass 4: GS radix-8, h=128, B=8 (2 cells per thread)
    unsigned int b4_0 = tid >> 7;
    unsigned int j4 = tid & 127U;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int b = b4_0 + 4U * u;
        unsigned int base = 1024U * b + j4;
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            r[k] = scratch[ntt8192_fused_swizzle(base + 128U * k)];
        ntt2048_dit_inv_radix8<Narrow>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = (k == 0U)
                ? ntt2048_canonicalize<Narrow>(r[0])
                : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b));
            scratch[ntt8192_fused_swizzle(base + 128U * k)] = val;
        }
    }
    __syncthreads();
}

// Pass 5 of inverse GS-DIT 4-4-8-8-8 for one 8-element slice tid_eff = tid + 512*u.
// Returns natural-order r[k] for coefficient tid_eff + 1024*k.
// When ScaleNInv is true, multiplies by N^-1 = 2^179 mod p and returns all
// r[0..7] strictly canonical < p.
template<bool Narrow = false, bool ScaleNInv = false, bool FoldFinalNeg = false>
__device__ __forceinline__ void ntt8192_fused_inverse_pass5_chunk(
        unsigned long long *r,
        const unsigned long long *scratch,
        unsigned int tid_eff)
{
    unsigned int swiz_t = ntt8192_fused_swizzle(tid_eff);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = scratch[swiz_t + 1024U * k];
    ntt2048_dit_inv_radix8<Narrow>(r);
    if constexpr (ScaleNInv)
    {
        // Exponents 179 - 12*k: 179 and 167 can return lazy values >= p;
        // 95 is in [64..95] (negated branch) and requires canonical input < p.
        r[0] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<179, Narrow>(r[0]));
        r[1] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<167, Narrow>(r[1]));
        r[2] = ntt2048_mul_pow2_fixed<155, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<143, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<131, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<119, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<107, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<95, Narrow>(ntt2048_canonicalize<Narrow>(r[7]));
    }
    else if constexpr (FoldFinalNeg)
    {
        r[1] = ntt2048_mul_pow2_fixed<180, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<168, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<60, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<48, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<36, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<24, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<12, Narrow>(r[7]);
    }
    else
    {
        r[1] = ntt2048_mul_pow2_fixed<180, Narrow>(r[1]);
        r[2] = ntt2048_mul_pow2_fixed<168, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<156, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<144, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<132, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<120, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<108, Narrow>(r[7]);
    }
}
"""
