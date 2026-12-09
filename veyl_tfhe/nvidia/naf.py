"""Device functions shared by expanded and seeded key switching."""

NAF_SOURCE = r"""
__device__ __forceinline__ long long round_half_even_div2(long long r)
{
    return (r + ((r >> 1) & 1LL)) >> 1;
}

__device__ __forceinline__ long long ks_residual_i64(
        unsigned int tmp,
        unsigned int round_offset,
        unsigned int rem_mask)
{
    return (long long)(tmp & rem_mask) - (long long)round_offset;
}

// Branchless centered NAF of x = (int)tmp >> (32 - decomp_length) in [-2^(l-1), 2^(l-1)),
// where tmp = (unsigned int)a + (1u << (31 - decomp_length)) and 1 <= l <= 31.
// Returns disjoint bitmasks aligned to bit 31 so key level k in [0, l) (NAF bit p = l - 1 - k)
// sits at bit (31 - k): d[k] = ((pos_aligned >> (31 - k)) & 1) - ((neg_aligned >> (31 - k)) & 1).
__device__ __forceinline__ void centered_naf_aligned(
        unsigned int tmp,
        int decomp_length,
        unsigned int &pos_aligned,
        unsigned int &neg_aligned)
{
    int shift = 32 - decomp_length;
    int x = (int)tmp >> shift;
    unsigned int neg_sign = (unsigned int)(x >> 31);
    unsigned int m = ((unsigned int)x ^ neg_sign) - neg_sign;
    unsigned int xh = m >> 1;
    unsigned int x3 = m + xh;
    unsigned int c = xh ^ x3;
    unsigned int pos_u = x3 & c;
    unsigned int neg_u = xh & c;
    unsigned int diff = (pos_u ^ neg_u) & neg_sign;
    unsigned int pos = pos_u ^ diff;
    unsigned int neg = neg_u ^ diff;
    pos_aligned = pos << shift;
    neg_aligned = neg << shift;
}
"""
