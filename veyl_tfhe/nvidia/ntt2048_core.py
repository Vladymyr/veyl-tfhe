"""Register-radix 2048 NTT cores used by grouped and cooperative blind rotation.

The CUDA source requires GOLDILOCKS_PRELUDE and a 2048-u64 shared buffer
per 256-thread group. All block threads call the core together, using local
IDs and separate buffers when two groups share a block.

Available cores for per-kernel A/B selection:
- Classic cyclic core (`ntt2048_core`): radix 8, 4, 8, 8 with bit-reversed
  input, natural-order output, and external twist/untwist passes.
- Fused-twist negacyclic core (`ntt2048_fused_forward_*` /
  `ntt2048_fused_inverse_registers`): forward CT-DIF (radix 8, 4, 8, 8)
  natural -> bit-reversed, and inverse GS-DIT (radix 8, 8, 4, 8)
  bit-reversed -> natural, folding the negacyclic psi twists into the radix
  passes and removing all external twists, bit-reverse scatters, and entry
  warp-shuffle transposes.
"""

from functools import lru_cache

import numpy

from ..transform import ntt_cpu


_FUSED_NTT2048_MODULUS = 2**64 - 2**32 + 1


def _bitrev(value: int, bits: int) -> int:
    return int(f'{value:0{bits}b}'[::-1], 2)


@lru_cache(maxsize=1)
def fused_ntt2048_host_tables() -> dict[str, numpy.ndarray]:
    """Build packed forward/inverse twiddle tables (2040 u64 each) for the fused 2048 core.

    Layout within each 2040-element table (striped by radix lane k-1 for
    coalesced warp __ldg accesses):
    - [0..23]:     Pass 2 (fwd radix-4, h=64, B=8) / Pass 3 (inv): (k-1)*8 + b
    - [24..247]:   Pass 3 (fwd radix-8, h=8, B=32) / Pass 2 (inv): 24 + (k-1)*32 + b
    - [248..2039]: Pass 4 (fwd radix-8, h=1, B=256) / Pass 1 (inv): 248 + (k-1)*256 + tid
    """
    psi = int(ntt_cpu.root_of_unity(4096).val)
    psi_inv = pow(psi, -1, _FUSED_NTT2048_MODULUS)

    def _build(root: int) -> numpy.ndarray:
        table = numpy.empty(2040, dtype=numpy.uint64)
        for k in range(1, 4):
            for b in range(8):
                exp = (2 * _bitrev(b, 3) + 1) * 64 * k
                table[(k - 1) * 8 + b] = pow(root, exp, _FUSED_NTT2048_MODULUS)
        for k in range(1, 8):
            for b in range(32):
                exp = (2 * _bitrev(b, 5) + 1) * 8 * k
                table[24 + (k - 1) * 32 + b] = pow(root, exp, _FUSED_NTT2048_MODULUS)
        for k in range(1, 8):
            for b in range(256):
                exp = (2 * _bitrev(b, 8) + 1) * k
                table[248 + (k - 1) * 256 + b] = pow(root, exp, _FUSED_NTT2048_MODULUS)
        return table

    return {
        'forward_twiddles': _build(psi),
        'inverse_twiddles': _build(psi_inv),
    }


NTT2048_CORE_SOURCE = r"""
// Canonical inputs. Narrow selects the 32-bit-operand add_mod/sub_mod; on
// sm_75 the grouped kernel needs it to avoid spills, while coop2 runs faster
// with the 64-bit form. Adding epsilon cannot overflow:
// a + epsilon <= 2^64 - 1; the carry of (a + epsilon) + b selects reduction.
template<bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_add(
        unsigned long long a, unsigned long long b)
{
    if constexpr (Narrow) return add_mod(a, b);
    unsigned long long out;
    asm("{ .reg .u64 s,m; .reg .u32 c;\n"
        "add.u64 s,%1,%3;\n"
        "add.cc.u64 s,s,%2;\n"
        "addc.u32 c,0xffffffff,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 %0,s,m; }"
        : "=l"(out) : "l"(a), "l"(b), "l"(0xffffffffULL));
    return out;
}

template<bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_sub(
        unsigned long long a, unsigned long long b)
{
    if constexpr (Narrow) return sub_mod(a, b);
    unsigned long long out;
    // A borrow needs subtraction of epsilon from the wrapped difference.
    asm("{ .reg .u64 s,m; .reg .u32 c;\n"
        "sub.cc.u64 s,%1,%2;\n"
        "subc.u32 c,0,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 %0,s,m; }"
        : "=l"(out) : "l"(a), "l"(b));
    return out;
}

// Single-fold lazy addition into [0, 2^64). Valid whenever a + b < 2^64 + p
// (in particular when at least one operand is canonical < p). Uses carry c in
// {0, 1} and c * eps = (c << 32) - c so s1 + c - borrow fuses into one IADD3.X.
template<bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_add_lazy(
        unsigned long long a, unsigned long long b)
{
    if constexpr (Narrow)
    {
        unsigned int a0 = (unsigned int)a;
        unsigned int a1 = (unsigned int)(a >> 32);
        unsigned int b0 = (unsigned int)b;
        unsigned int b1 = (unsigned int)(b >> 32);
        unsigned int r0, r1;
        asm("{ .reg .u32 s0,s1,c;\n"
            "add.cc.u32 s0,%2,%4;\n"
            "addc.cc.u32 s1,%3,%5;\n"
            "addc.u32 c,0,0;\n"
            "sub.cc.u32 %0,s0,c;\n"
            "subc.u32 %1,s1,0;\n"
            "add.u32 %1,%1,c; }"
            : "=r"(r0), "=r"(r1) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
        return ((unsigned long long)r1 << 32) | r0;
    }
    unsigned long long out;
    asm("{ .reg .u64 s; .reg .u32 s0,s1,c,r0,r1;\n"
        "add.cc.u64 s,%1,%2;\n"
        "addc.u32 c,0,0;\n"
        "mov.b64 {s0,s1},s;\n"
        "sub.cc.u32 r0,s0,c;\n"
        "subc.u32 r1,s1,0;\n"
        "add.u32 r1,r1,c;\n"
        "mov.b64 %0,{r0,r1}; }"
        : "=l"(out) : "l"(a), "l"(b));
    return out;
}

// Canonicalize any 64-bit value x in [0, 2^64) into [0, p).
// x + eps overflows 2^64 iff x >= p, in which case (x + eps) mod 2^64 = x - p.
template<bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_canonicalize(
        unsigned long long x)
{
    if constexpr (Narrow)
    {
        unsigned int x0 = (unsigned int)x;
        unsigned int x1 = (unsigned int)(x >> 32);
        unsigned int r0, r1;
        asm("{ .reg .u32 s0,s1,c;\n"
            "add.cc.u32 s0,%2,0xffffffff;\n"
            "addc.cc.u32 s1,%3,0;\n"
            "addc.u32 c,0xffffffff,0;\n"
            "sub.cc.u32 %0,s0,c;\n"
            "subc.u32 %1,s1,0; }"
            : "=r"(r0), "=r"(r1) : "r"(x0), "r"(x1));
        return ((unsigned long long)r1 << 32) | r0;
    }
    unsigned long long out;
    asm("{ .reg .u64 s,m; .reg .u32 c;\n"
        "add.cc.u64 s,%1,%2;\n"
        "addc.u32 c,0xffffffff,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 %0,s,m; }"
        : "=l"(out) : "l"(x), "l"(0xffffffffULL));
    return out;
}

// 0 <= k < 192. Accepts any u64 for k in [1..63], [97..159], and [160..191]
// (the last returns u in [0, p + (eps-1)/2^d] < 2^64). Canonical x is required
// only for k in [64..95] (negated branch) or when canonical output is needed.
template<bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_mul_pow2(
        unsigned long long x, unsigned int k)
{
    bool negate = k >= 96;
    if (negate) k -= 96;
    unsigned long long result;
    if (k == 0)
    {
        result = x;
    }
    else if (k <= 32)
    {
        result = goldilocks_reduce96(x << k, (unsigned int)(x >> (64 - k)));
    }
    else if (k < 64)
    {
        result = goldilocks_reduce128(x << k, x >> (64 - k));
    }
    else
    {
        // 2^96 = -1. For d=96-k, u=(x+(-x mod 2^d)*p)/2^d is in [0,p).
        unsigned int d = 96 - k;
        unsigned long long mask = (1ULL << d) - 1;
        unsigned long long r = x & mask;
        unsigned long long t = (0ULL - r) & mask;
        unsigned long long u = (x >> d) + (t << (64 - d))
            - (t << (32 - d)) + (r != 0);
        return negate ? u : ntt2048_sub<Narrow>(0, u);
    }
    return negate ? ntt2048_sub<Narrow>(0, result) : result;
}

template<unsigned int K, bool Narrow = false>
__device__ __forceinline__ unsigned long long ntt2048_mul_pow2_fixed(
        unsigned long long value)
{
    static_assert(K < 192, "Goldilocks power-of-two exponent out of range");
    return ntt2048_mul_pow2<Narrow>(value, K);
}

template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_butterfly(
        unsigned long long &a, unsigned long long &b)
{
    unsigned long long u = a;
    a = ntt2048_add<Narrow>(u, b);
    b = ntt2048_sub<Narrow>(u, b);
}

template<bool Inverse, bool Narrow = false>
__device__ __forceinline__ void ntt2048_radix4(unsigned long long *r)
{
    ntt2048_butterfly<Narrow>(r[0], r[2]);
    ntt2048_butterfly<Narrow>(r[1], r[3]);
    r[3] = ntt2048_mul_pow2_fixed<Inverse ? 144 : 48, Narrow>(r[3]);
    ntt2048_butterfly<Narrow>(r[0], r[1]);
    ntt2048_butterfly<Narrow>(r[2], r[3]);
    unsigned long long t = r[1]; r[1] = r[2]; r[2] = t;
}

template<bool Inverse, bool Narrow = false>
__device__ __forceinline__ void ntt2048_radix8(unsigned long long *r)
{
    ntt2048_butterfly<Narrow>(r[0], r[4]);
    ntt2048_butterfly<Narrow>(r[1], r[5]);
    ntt2048_butterfly<Narrow>(r[2], r[6]);
    ntt2048_butterfly<Narrow>(r[3], r[7]);
    r[5] = ntt2048_mul_pow2_fixed<Inverse ? 168 : 24, Narrow>(r[5]);
    r[6] = ntt2048_mul_pow2_fixed<Inverse ? 144 : 48, Narrow>(r[6]);
    r[7] = ntt2048_mul_pow2_fixed<Inverse ? 120 : 72, Narrow>(r[7]);
    ntt2048_butterfly<Narrow>(r[0], r[2]);
    ntt2048_butterfly<Narrow>(r[1], r[3]);
    ntt2048_butterfly<Narrow>(r[4], r[6]);
    ntt2048_butterfly<Narrow>(r[5], r[7]);
    r[3] = ntt2048_mul_pow2_fixed<Inverse ? 144 : 48, Narrow>(r[3]);
    r[7] = ntt2048_mul_pow2_fixed<Inverse ? 144 : 48, Narrow>(r[7]);
    ntt2048_butterfly<Narrow>(r[0], r[1]);
    ntt2048_butterfly<Narrow>(r[2], r[3]);
    ntt2048_butterfly<Narrow>(r[4], r[5]);
    ntt2048_butterfly<Narrow>(r[6], r[7]);
    unsigned long long t = r[1]; r[1] = r[4]; r[4] = t;
    t = r[3]; r[3] = r[6]; r[6] = t;
}

__device__ __forceinline__ unsigned long long ntt2048_shuffle_xor(
        unsigned long long value, unsigned int mask)
{
    unsigned int lo = __shfl_xor_sync(0xffffffffU, (unsigned int)value, mask);
    unsigned int hi = __shfl_xor_sync(0xffffffffU, (unsigned int)(value >> 32), mask);
    return ((unsigned long long)hi << 32) | lo;
}

// Transpose eight register slots across each group of eight lanes. Arithmetic
// after this entry exchange uses complete register butterflies on every lane.
__device__ __forceinline__ void ntt2048_entry_transpose(
        unsigned long long *r, unsigned int tid)
{
    #pragma unroll
    for (unsigned int bit = 1; bit <= 4; bit <<= 1)
    {
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
        {
            if ((k & bit) == 0)
            {
                unsigned long long a = r[k], b = r[k | bit];
                unsigned long long send = (tid & bit) ? a : b;
                unsigned long long received = ntt2048_shuffle_xor(send, bit);
                r[k] = (tid & bit) ? received : a;
                r[k | bit] = (tid & bit) ? b : received;
            }
        }
    }
}

__device__ __forceinline__ unsigned int ntt2048_swizzle(unsigned int i)
{
    return i ^ ((i >> 4) & 15) ^ ((i >> 8) & 7) ^ ((i >> 2) & 8);
}

template<bool Inverse, bool KeepRegisters = false, bool SwizzledInput = false,
         bool Narrow = false>
__device__ __forceinline__ void ntt2048_core(
        unsigned long long *data, const unsigned long long *twiddles,
        unsigned int tid, unsigned long long *register_output = nullptr)
{
    unsigned long long r[8];
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k)
    {
        unsigned int index = tid + 256 * k;
        if constexpr (SwizzledInput) index = ntt2048_swizzle(index);
        r[k] = data[index];
    }
    __syncthreads(); // 1: protect input before the first swizzled store.
    ntt2048_entry_transpose(r, tid);
    unsigned int cell = (tid >> 3) + 32 * (tid & 7);
    // Radix 8, m=1. The incoming bitrev11 layout reverses this radix digit.
    unsigned long long t = r[1]; r[1] = r[4]; r[4] = t;
    t = r[3]; r[3] = r[6]; r[6] = t;
    ntt2048_radix8<Inverse, Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k) data[ntt2048_swizzle(8 * cell + k)] = r[k];
    __syncthreads(); // 2: first radix complete.

    // Radix 4, m=8. Two disjoint four-value cells per thread; each thread
    // writes exactly the locations it read, so no read/store barrier is needed.
    #pragma unroll
    for (unsigned int u = 0; u < 2; ++u)
    {
        unsigned int b = tid + 256 * u;
        unsigned int j = b & 7;
        unsigned int base = (b >> 3) * 32 + j;
        #pragma unroll
        for (unsigned int k = 0; k < 4; ++k)
        {
            unsigned int reverse = ((k & 1) << 1) | (k >> 1);
            unsigned long long value = data[ntt2048_swizzle(base + 8 * reverse)];
            if (k != 0) value = mul_mod(value, __ldg(twiddles + 64 * j * k));
            r[4 * u + k] = value;
        }
        ntt2048_radix4<Inverse, Narrow>(r + 4 * u);
        #pragma unroll
        for (unsigned int k = 0; k < 4; ++k)
            data[ntt2048_swizzle(base + 8 * k)] = r[4 * u + k];
    }
    __syncthreads(); // 3: second radix complete.

    // Radix 8, m=32.
    unsigned int j = tid & 31;
    unsigned int base = (tid >> 5) * 256 + j;
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k)
    {
        unsigned int reverse = ((k & 1) << 2) | (k & 2) | (k >> 2);
        unsigned long long value = data[ntt2048_swizzle(base + 32 * reverse)];
        if (k != 0) value = mul_mod(value, __ldg(twiddles + 8 * j * k));
        r[k] = value;
    }
    ntt2048_radix8<Inverse, Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k) data[ntt2048_swizzle(base + 32 * k)] = r[k];
    __syncthreads(); // 4: third radix complete.

    // Radix 8, m=256. The last scatter returns to linear natural order.
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k)
    {
        unsigned int reverse = ((k & 1) << 2) | (k & 2) | (k >> 2);
        unsigned long long value = data[ntt2048_swizzle(tid + 256 * reverse)];
        if (k != 0) value = mul_mod(value, __ldg(twiddles + tid * k));
        r[k] = value;
    }
    __syncthreads(); // 5: all swizzled inputs read before linear overwrites.
    ntt2048_radix8<Inverse, Narrow>(r);
    if constexpr (KeepRegisters)
    {
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k) register_output[k] = r[k];
    }
    else
    {
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k) data[tid + 256 * k] = r[k];
        __syncthreads(); // 6: shared natural-order output is ready.
    }
}

// Five block barriers. output[k] is natural coefficient tid + 256*k.
template<bool SwizzledInput = false, bool Narrow = false>
__device__ __forceinline__ void ntt2048_forward_core_registers(
        unsigned long long *data, const unsigned long long *twiddles,
        unsigned int tid, unsigned long long *output)
{
    ntt2048_core<false, true, SwizzledInput, Narrow>(data, twiddles, tid, output);
}

template<bool SwizzledInput = false, bool Narrow = false>
__device__ __forceinline__ void ntt2048_forward_core(
        unsigned long long *data, const unsigned long long *twiddles,
        unsigned int tid)
{
    ntt2048_core<false, false, SwizzledInput, Narrow>(data, twiddles, tid);
}

template<bool SwizzledInput = false, bool Narrow = false>
__device__ __forceinline__ void ntt2048_inverse_core_unscaled(
        unsigned long long *data, const unsigned long long *twiddles,
        unsigned int tid)
{
    ntt2048_core<true, false, SwizzledInput, Narrow>(data, twiddles, tid);
}

// ---------------------------------------------------------------------------
// Fused-twist negacyclic 2048 NTT core (CT-DIF forward 8-4-8-8, GS-DIT
// inverse 8-8-4-8). Every half-warp access across all 4 passes is 1-way
// bank-conflict-free under ntt2048_fused_swizzle.
// ---------------------------------------------------------------------------

__device__ __forceinline__ unsigned int ntt2048_fused_swizzle(unsigned int i)
{
    return i ^ ((i >> 3) & 15U);
}

// Lazy butterfly for a in [0, 2^64) and canonical b in [0, p).
// Both outputs are in [0, 2^64); b is canonical < p when a < p.
template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_butterfly_lazy(
        unsigned long long &a, unsigned long long &b)
{
    unsigned long long u = a;
    a = ntt2048_add_lazy<Narrow>(u, b);
    b = ntt2048_sub<Narrow>(u, b);
}

// Sign-folded lazy butterfly: given b_neg = -b mod p (canonical < p) and
// a in [0, 2^64), computes (a + b, a - b) = (a - b_neg, a + b_neg).
// Output a is canonical < p whenever input a < p.
template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_butterfly_lazy_neg(
        unsigned long long &a, unsigned long long &b)
{
    unsigned long long u = a;
    a = ntt2048_sub<Narrow>(u, b);
    b = ntt2048_add_lazy<Narrow>(u, b);
}

// All fused radix helpers accept r[0] in [0, 2^64) and r[1..R-1] canonical < p,
// and return r[0..R-1] in [0, 2^64).
template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_dif_radix4(unsigned long long *r)
{
    ntt2048_butterfly_lazy<Narrow>(r[0], r[2]);
    ntt2048_butterfly<Narrow>(r[1], r[3]);
    r[3] = ntt2048_mul_pow2_fixed<48, Narrow>(r[3]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[1]);
    ntt2048_butterfly_lazy<Narrow>(r[2], r[3]);
}

template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_dit_inv_radix4(unsigned long long *r)
{
    ntt2048_butterfly_lazy<Narrow>(r[0], r[1]);
    ntt2048_butterfly<Narrow>(r[2], r[3]);
    // 2^144 = -2^48; fold the negation into the following (r[1], r[3]) butterfly.
    r[3] = ntt2048_mul_pow2_fixed<48, Narrow>(r[3]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[2]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[1], r[3]);
}

template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_dif_radix8(unsigned long long *r)
{
    ntt2048_butterfly_lazy<Narrow>(r[0], r[4]);
    ntt2048_butterfly<Narrow>(r[1], r[5]);
    ntt2048_butterfly<Narrow>(r[2], r[6]);
    ntt2048_butterfly<Narrow>(r[3], r[7]);
    r[5] = ntt2048_mul_pow2_fixed<24, Narrow>(r[5]);
    r[6] = ntt2048_mul_pow2_fixed<48, Narrow>(r[6]);
    // 2^72 = -2^168; mul_pow2<168> skips the trailing negation and turns
    // the Stage-2 r[5] sum into a canonical sub(r[5], v) < p.
    r[7] = ntt2048_mul_pow2_fixed<168, Narrow>(r[7]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[2]);
    ntt2048_butterfly<Narrow>(r[1], r[3]);
    ntt2048_butterfly_lazy<Narrow>(r[4], r[6]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[5], r[7]);
    r[3] = ntt2048_mul_pow2_fixed<48, Narrow>(r[3]);
    r[7] = ntt2048_mul_pow2_fixed<48, Narrow>(r[7]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[1]);
    ntt2048_butterfly_lazy<Narrow>(r[2], r[3]);
    ntt2048_butterfly_lazy<Narrow>(r[4], r[5]);
    ntt2048_butterfly_lazy<Narrow>(r[6], r[7]);
}

template<bool Narrow = false>
__device__ __forceinline__ void ntt2048_dit_inv_radix8(unsigned long long *r)
{
    ntt2048_butterfly_lazy<Narrow>(r[0], r[1]);
    ntt2048_butterfly<Narrow>(r[2], r[3]);
    ntt2048_butterfly<Narrow>(r[4], r[5]);
    ntt2048_butterfly<Narrow>(r[6], r[7]);
    // Fold all four negating twiddles (144 -> -48, 120 -> -24) into downstream
    // butterflies; Stage-2 (r[5], r[7]) keeps r[5] canonical < p for mul_pow2<168>.
    r[3] = ntt2048_mul_pow2_fixed<48, Narrow>(r[3]);
    r[7] = ntt2048_mul_pow2_fixed<48, Narrow>(r[7]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[2]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[1], r[3]);
    ntt2048_butterfly<Narrow>(r[4], r[6]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[5], r[7]);
    r[5] = ntt2048_mul_pow2_fixed<168, Narrow>(r[5]);
    r[6] = ntt2048_mul_pow2_fixed<48, Narrow>(r[6]);
    r[7] = ntt2048_mul_pow2_fixed<24, Narrow>(r[7]);
    ntt2048_butterfly_lazy<Narrow>(r[0], r[4]);
    ntt2048_butterfly_lazy<Narrow>(r[1], r[5]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[2], r[6]);
    ntt2048_butterfly_lazy_neg<Narrow>(r[3], r[7]);
}

// Convert a balanced decomposition digit |digit| <= 32768 (bs_log2_base <= 16)
// into canonical field element (digit * 2^(12*K)) mod p, fusing Pass-1 psi^(256*K).
template<unsigned int K>
__device__ __forceinline__ unsigned long long ntt2048_digit_twist_p1(int digit)
{
    if constexpr (K <= 4)
    {
        unsigned long long u = ((unsigned long long)(long long)digit) << (12U * K);
        return u - (unsigned long long)(unsigned int)(digit >> 31);
    }
    else if constexpr (K == 5)
    {
        // digit = 16*d_hi + d_lo; d_hi*2^64 = d_hi*(2^32 - 1) mod p.
        unsigned long long d_lo = (unsigned long long)(digit & 15);
        unsigned long long d_hi = (unsigned long long)(long long)(digit >> 4);
        unsigned long long u = (d_lo << 60) + (d_hi << 32) - d_hi;
        unsigned long long corr = (d_lo == 0ULL && digit < 0) ? 0xffffffffULL : 0ULL;
        return u - corr;
    }
    else if constexpr (K == 6)
    {
        // 2^72 = 2^40 - 2^8 mod p.
        unsigned long long d = (unsigned long long)(long long)digit;
        unsigned long long u = (d << 40) - (d << 8);
        return u - (unsigned long long)(unsigned int)(digit >> 31);
    }
    else
    {
        // digit = 4096*d_hi + d_lo; 4096*2^84 = 2^96 = -1, 2^84 = 2^52 - 2^20 mod p.
        unsigned long long d_lo = (unsigned long long)(digit & 4095);
        unsigned long long d_hi = (unsigned long long)(long long)(digit >> 12);
        unsigned long long u = (d_lo << 52) - (d_lo << 20) - d_hi;
        unsigned long long corr = (d_lo == 0ULL && digit > 0) ? 0xffffffffULL : 0ULL;
        return u - corr;
    }
}

// Forward CT-DIF 8-4-8-8 starting from registers r[k] = a[tid + 256*k] * 2^(12*k).
// Output stays in r[k] at coalesced bit-reversed layout 256*k + tid, which equals
// standard negacyclic frequency 256*bitrev3(k) + bitrev8(tid).
template<bool Narrow = false, bool UnrollP2 = true>
__device__ __forceinline__ void ntt2048_fused_forward_from_twisted_p1(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid,
        bool trailing_sync = true)
{
    // Pass 1: radix-8, h=256, B=1.
    // Since ((256*k) >> 3) & 15 == 0, swizzle(256*k + tid) == 256*k + swizzle(tid).
    ntt2048_dif_radix8<Narrow>(r);
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
        scratch[swiz_tid + 256U * k] = r[k];
    __syncthreads();

    // Pass 2: radix-4, h=64, B=8
    unsigned int b0 = tid >> 6;
    unsigned int j2 = tid & 63U;
    if constexpr (UnrollP2)
    {
        #pragma unroll
        for (unsigned int u = 0; u < 2U; ++u)
        {
            unsigned int b = b0 + 4U * u;
            unsigned int base = 256U * b + j2;
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
            {
                unsigned long long val = scratch[ntt2048_fused_swizzle(base + 64U * k)];
                if (k != 0U) val = mul_mod(val, __ldg(twiddles + (k - 1U) * 8U + b));
                r[k] = val;
            }
            ntt2048_dif_radix4<Narrow>(r);
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
                scratch[ntt2048_fused_swizzle(base + 64U * k)] = r[k];
        }
    }
    else
    {
        #pragma unroll 1
        for (unsigned int u = 0; u < 2U; ++u)
        {
            unsigned int b = b0 + 4U * u;
            unsigned int base = 256U * b + j2;
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
            {
                unsigned long long val = scratch[ntt2048_fused_swizzle(base + 64U * k)];
                if (k != 0U) val = mul_mod(val, __ldg(twiddles + (k - 1U) * 8U + b));
                r[k] = val;
            }
            ntt2048_dif_radix4<Narrow>(r);
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
                scratch[ntt2048_fused_swizzle(base + 64U * k)] = r[k];
        }
    }
    __syncthreads();

    // Pass 3: radix-8, h=8, B=32
    unsigned int b3 = tid >> 3;
    unsigned int base3 = 64U * b3 + (tid & 7U);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt2048_fused_swizzle(base3 + 8U * k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + 24U + (k - 1U) * 32U + b3));
        r[k] = val;
    }
    ntt2048_dif_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
        scratch[ntt2048_fused_swizzle(base3 + 8U * k)] = r[k];
    __syncthreads();

    // Pass 4: radix-8, h=1, B=256 -> registers
    unsigned int base4 = 8U * tid;
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
    {
        unsigned long long val = scratch[ntt2048_fused_swizzle(base4 + k)];
        if (k != 0U) val = mul_mod(val, __ldg(twiddles + 248U + (k - 1U) * 256U + tid));
        r[k] = val;
    }
    if (trailing_sync) __syncthreads();
    ntt2048_dif_radix8<Narrow>(r);
}

// Inverse GS-DIT 8-8-4-8 directly from coalesced bit-reversed registers r[k]
// (index 256*k + tid) to natural-order registers r[k] (index tid + 256*k).
// Requires r[0] in [0, 2^64) and r[1..7] canonical < p.
// When ScaleNInv is false, N^-1 = 2^181 mod p is folded into the prepared key,
// and r[0..2] may be in [0, 2^64) (ff_to_i32 and field_to_signed handle all u64).
// When FoldFinalNeg is true (with ScaleNInv == false), r[3..7] are returned
// negated (-val mod p) so callers subtract ff_to_i32(r[k]) instead of negating in F_p.
template<bool Narrow = false, bool UnrollP2 = true, bool ScaleNInv = false,
         bool FoldFinalNeg = false>
__device__ __forceinline__ void ntt2048_fused_inverse_registers(
        unsigned long long *r,
        unsigned long long *scratch,
        const unsigned long long *__restrict__ inv_twiddles,
        unsigned int tid)
{
    // Pass 1: GS radix-8, h=1, B=256 directly from registers.
    // Canonicalizing only k==0 (mul_mod canonicalizes k>0) guarantees every
    // scratch entry entering Passes 2, 3, and 4 is canonical < p.
    ntt2048_dit_inv_radix8<Narrow>(r);
    unsigned int base1 = 8U * tid;
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 248U + (k - 1U) * 256U + tid));
        scratch[ntt2048_fused_swizzle(base1 + k)] = val;
    }
    __syncthreads();

    // Pass 2: GS radix-8, h=8, B=32
    unsigned int b2 = tid >> 3;
    unsigned int base2 = 64U * b2 + (tid & 7U);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
        r[k] = scratch[ntt2048_fused_swizzle(base2 + 8U * k)];
    ntt2048_dit_inv_radix8<Narrow>(r);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
    {
        unsigned long long val = (k == 0U)
            ? ntt2048_canonicalize<Narrow>(r[0])
            : mul_mod(r[k], __ldg(inv_twiddles + 24U + (k - 1U) * 32U + b2));
        scratch[ntt2048_fused_swizzle(base2 + 8U * k)] = val;
    }
    __syncthreads();

    // Pass 3: GS radix-4, h=64, B=8
    unsigned int b0 = tid >> 6;
    unsigned int j3 = tid & 63U;
    if constexpr (UnrollP2)
    {
        #pragma unroll
        for (unsigned int u = 0; u < 2U; ++u)
        {
            unsigned int b = b0 + 4U * u;
            unsigned int base = 256U * b + j3;
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
                r[k] = scratch[ntt2048_fused_swizzle(base + 64U * k)];
            ntt2048_dit_inv_radix4<Narrow>(r);
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<Narrow>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b));
                scratch[ntt2048_fused_swizzle(base + 64U * k)] = val;
            }
        }
    }
    else
    {
        #pragma unroll 1
        for (unsigned int u = 0; u < 2U; ++u)
        {
            unsigned int b = b0 + 4U * u;
            unsigned int base = 256U * b + j3;
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
                r[k] = scratch[ntt2048_fused_swizzle(base + 64U * k)];
            ntt2048_dit_inv_radix4<Narrow>(r);
            #pragma unroll
            for (unsigned int k = 0; k < 4U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<Narrow>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b));
                scratch[ntt2048_fused_swizzle(base + 64U * k)] = val;
            }
        }
    }
    __syncthreads();

    // Pass 4: GS radix-8, h=256, B=1 -> natural-order registers tid + 256*k
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    #pragma unroll
    for (unsigned int k = 0; k < 8U; ++k)
        r[k] = scratch[swiz_tid + 256U * k];
    ntt2048_dit_inv_radix8<Narrow>(r);
    if constexpr (ScaleNInv)
    {
        r[0] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<181, Narrow>(r[0]));
        r[1] = ntt2048_canonicalize<Narrow>(ntt2048_mul_pow2_fixed<169, Narrow>(r[1]));
        r[2] = ntt2048_mul_pow2_fixed<157, Narrow>(r[2]);
        r[3] = ntt2048_mul_pow2_fixed<145, Narrow>(r[3]);
        r[4] = ntt2048_mul_pow2_fixed<133, Narrow>(r[4]);
        r[5] = ntt2048_mul_pow2_fixed<121, Narrow>(r[5]);
        r[6] = ntt2048_mul_pow2_fixed<109, Narrow>(r[6]);
        r[7] = ntt2048_mul_pow2_fixed<97, Narrow>(r[7]);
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
