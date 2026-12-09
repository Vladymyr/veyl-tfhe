"""Shared CUDA device functions for arithmetic in the Goldilocks field.

The NTT modulus is p = 2^64 - 2^32 + 1 ("Goldilocks"). This prelude is
prepended to every kernel source that needs field arithmetic so that the
implementation exists in exactly one place.

``test/test_nvidia_ntt2048_core.py`` models the PTX sequences instruction by
instruction and checks them against Python integers; the GPU NTT tests check
the compiled kernels.
"""

GOLDILOCKS_PRELUDE = r"""
#define MODULUS 0xffffffff00000001ULL

// Canonical inputs (< MODULUS). 32-bit PTX operands avoid 64-bit register-pair
// pressure and let 0xffffffff stay an immediate.
__device__ __forceinline__ unsigned long long add_mod(
        unsigned long long a, unsigned long long b)
{
    unsigned int a0 = (unsigned int)a;
    unsigned int a1 = (unsigned int)(a >> 32);
    unsigned int b0 = (unsigned int)b;
    unsigned int b1 = (unsigned int)(b >> 32);
    unsigned int r0, r1;
    asm("{ .reg .u32 s0,s1,c;\n"
        "add.cc.u32 s0,%2,0xffffffff;\n"
        "addc.u32 s1,%3,0;\n"
        "add.cc.u32 s0,s0,%4;\n"
        "addc.cc.u32 s1,s1,%5;\n"
        "addc.u32 c,0xffffffff,0;\n"
        "sub.cc.u32 %0,s0,c;\n"
        "subc.u32 %1,s1,0; }"
        : "=r"(r0), "=r"(r1) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    return ((unsigned long long)r1 << 32) | r0;
}

__device__ __forceinline__ unsigned long long sub_mod(
        unsigned long long a, unsigned long long b)
{
    unsigned int a0 = (unsigned int)a;
    unsigned int a1 = (unsigned int)(a >> 32);
    unsigned int b0 = (unsigned int)b;
    unsigned int b1 = (unsigned int)(b >> 32);
    unsigned int r0, r1;
    asm("{ .reg .u32 s0,s1,c;\n"
        "sub.cc.u32 s0,%2,%4;\n"
        "subc.cc.u32 s1,%3,%5;\n"
        "subc.u32 c,0,0;\n"
        "sub.cc.u32 %0,s0,c;\n"
        "subc.u32 %1,s1,0; }"
        : "=r"(r0), "=r"(r1) : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
    return ((unsigned long long)r1 << 32) | r0;
}

// Reduce (hi_lo * 2^64 + lo) mod p for any 64-bit lo and 32-bit hi_lo.
// With eps = 2^32 - 1, mid = hi_lo * eps satisfies mid + eps = (hi_lo << 32) | ~hi_lo <= p - 1,
// so lo + (mid + eps) <= 2^64 + p - 2 and one carry folds wrap and canonical reduction.
__device__ __forceinline__ unsigned long long goldilocks_reduce96(
        unsigned long long lo, unsigned int hi_lo)
{
    unsigned long long mid_eps =
        ((unsigned long long)hi_lo << 32) | (unsigned int)~hi_lo;
    unsigned long long out;
    asm("{ .reg .u64 s,m; .reg .u32 c;\n"
        "add.cc.u64 s,%1,%2;\n"
        "addc.u32 c,0xffffffff,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 %0,s,m; }"
        : "=l"(out) : "l"(lo), "l"(mid_eps));
    return out;
}

// Reduce (hi * 2^64 + lo) mod p for any 128-bit unsigned value.
// Uses 2^96 = -1 and 2^64 = eps (mod p): borrow-fold t = lo - hi_hi, then
// carry-fold t + (mid + eps) where mid + eps = (hi_lo << 32) | ~hi_lo.
__device__ __forceinline__ unsigned long long goldilocks_reduce128(
        unsigned long long lo, unsigned long long hi)
{
    unsigned long long hi_hi = hi >> 32;
    unsigned int hi_lo = (unsigned int)hi;
    unsigned long long mid_eps =
        ((unsigned long long)hi_lo << 32) | (unsigned int)~hi_lo;
    unsigned long long out;
    asm("{ .reg .u64 t,m,s; .reg .u32 c;\n"
        "sub.cc.u64 t,%1,%2;\n"
        "subc.u32 c,0,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 t,t,m;\n"
        "add.cc.u64 s,t,%3;\n"
        "addc.u32 c,0xffffffff,0;\n"
        "cvt.u64.u32 m,c;\n"
        "sub.u64 %0,s,m; }"
        : "=l"(out) : "l"(lo), "l"(hi_hi), "l"(mid_eps));
    return out;
}

__device__ __forceinline__ unsigned long long mul_mod(
        unsigned long long a, unsigned long long b)
{
    unsigned __int128 prod = (unsigned __int128)a * b;
    return goldilocks_reduce128(
        (unsigned long long)prod, (unsigned long long)(prod >> 64));
}

__device__ inline unsigned long long signed_to_field(long long value)
{
    if (value >= 0)
    {
        return (unsigned long long)value;
    }

    unsigned long long magnitude = (unsigned long long)(-(value + 1LL)) + 1ULL;
    return magnitude == 0ULL ? 0ULL : MODULUS - magnitude;
}

__device__ inline long long field_to_signed(unsigned long long value)
{
    unsigned long long half = MODULUS >> 1;
    if (value <= half)
    {
        return (long long)value;
    }
    return -(long long)(MODULUS - value);
}
"""
