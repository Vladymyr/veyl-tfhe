"""Dual-28-bit CRT negacyclic degree-2048 NTT core (1-barrier warp-shuffle, Montgomery L1).

Pairs two 28-bit NTT primes p1 = 268361729 (65518*2^12 + 1) and
p2 = 268369921 (65520*2^12 + 1), both satisfying 16*p < 2^32, p == 1 (mod 4096),
and p1 < p2 so Garner subtraction (r2 - r1 + p2) never underflows.
With (p1*p2 - 1)/2 = 36,010,109,842,796,544 (~2^55.0), single external products
for standard degree-2048 parameters (bound 4*N*2^(base_log-1)*2^31 = 2^53 at
base_log=10, 4.00x headroom; 2^54 at base_log=11, 2.00x headroom) reconstruct
bit-identically to Goldilocks over Z mod 2^32 via Garner's algorithm.

Because 16*p < 2^32, all three stages of each radix-8 butterfly (2p -> 4p ->
8p -> 16p) and both stages of radix-4 run with zero inner reductions; lazy
Shoup, 32-bit PTX ``madc`` Montgomery multiplication, and 2-IMAD Barrett-2p
each map any uint32 (< 16*p) back into [0, 2*p).

Each 256-thread group uses a 2048-uint2 shared buffer (16 KiB) with a single
``__syncthreads()`` barrier between Pass 1 and Pass 2 (forward) or Pass 3 and
Pass 4 (inverse); Pass 3 and Pass 4 (forward) / Pass 1 and Pass 2 (inverse)
transpose in registers via warp shuffles. Pass-2/3 warp-uniform Shoup twiddles
are stored in ``__constant__`` memory (56 uint4 = 896 B each) and Pass-3/4 Montgomery
twiddles are packed as ``uint2`` (1984 uint2 = 15,872 B each; 31.0 KiB total),
fitting inside the 32 KiB L1 cache at carveout 100.
"""

from __future__ import annotations

from functools import lru_cache
import os

import numpy


NTT2048_FIELD_ENV = 'VEYL_NVIDIA_NTT2048_FIELD'
NTT2048_FIELD_GOLDILOCKS = 'goldilocks'
NTT2048_FIELD_CRT28 = 'crt28'
NTT2048_VALID_FIELDS = (NTT2048_FIELD_GOLDILOCKS, NTT2048_FIELD_CRT28)

NTT2048_CRT28_P1 = 268_361_729
NTT2048_CRT28_P2 = 268_369_921
NTT2048_CRT28_PRODUCT = NTT2048_CRT28_P1 * NTT2048_CRT28_P2
NTT2048_CRT28_HALF_PRODUCT = (NTT2048_CRT28_PRODUCT - 1) // 2
NTT2048_DEGREE = 2048
NTT2048_CRT28_CONST_TWIDDLE_COUNT = 56
NTT2048_CRT28_GLOBAL_TWIDDLE_COUNT = 1984


def _bitrev(value: int, bits: int) -> int:
    return int(f'{value:0{bits}b}'[::-1], 2)


def crt28_shfl_freq_index(tid: int, k: int) -> int:
    """Return the standard negacyclic frequency index stored at ``tid + 256 * k``."""
    warp, lane = tid >> 5, tid & 31
    b4 = (warp << 5) | (((lane >> 2) & 1) << 4) | ((lane >> 3) << 2) | (lane & 3)
    return 256 * _bitrev(k, 3) + _bitrev(b4, 8)


def primitive_root_4096(p: int) -> int:
    """Return the canonical primitive 4096th root of unity modulo p."""
    if (p - 1) % 4096 != 0:
        raise ValueError(f"Modulus {p} does not satisfy p == 1 (mod 4096)")
    exp = (p - 1) // 4096
    for g in range(2, p):
        psi = pow(g, exp, p)
        if pow(psi, 2048, p) == p - 1:
            return psi
    raise RuntimeError(f"No primitive 4096th root of unity modulo {p}")


def shoup_precomp(w: int, p: int) -> int:
    """Shoup quotient precomputation floor(w * 2^32 / p)."""
    return (w << 32) // p


def normalize_ntt2048_field(value: str | None) -> str:
    """Normalize and validate an NTT-2048 field name."""
    if value is None:
        return NTT2048_FIELD_GOLDILOCKS
    normalized = str(value).strip().lower()
    if not normalized:
        return NTT2048_FIELD_GOLDILOCKS
    if normalized not in NTT2048_VALID_FIELDS:
        expected = ', '.join(repr(item) for item in NTT2048_VALID_FIELDS)
        raise ValueError(
            f"Unknown {NTT2048_FIELD_ENV} value {value!r}; expected one of {expected}")
    return normalized


def requested_ntt2048_field(degree: int) -> str | None:
    """Return the field forced by VEYL_NVIDIA_NTT2048_FIELD for ``degree``.

    ``None`` (variable unset) selects CRT28 when the parameters allow it.
    Non-2048 degrees always stay on Goldilocks.
    """
    if degree != NTT2048_DEGREE:
        return NTT2048_FIELD_GOLDILOCKS
    value = os.getenv(NTT2048_FIELD_ENV, '').strip()
    return normalize_ntt2048_field(value) if value else None


def crt28_ntt2048_max_external_product(params) -> int:
    """Worst-case integer magnitude of a single degree-2048 external product."""
    tlwe = params.tlwe_params
    num_terms = (int(tlwe.mask_size) + 1) * int(params.decomp_length)
    degree = int(tlwe.polynomial_degree)
    max_digit = 1 << (int(params.bs_log2_base) - 1)
    max_key = 1 << 31
    return num_terms * degree * max_digit * max_key


def validate_crt28_ntt2048_bounds(params) -> None:
    """Validate that a single external product fits exactly in (-P1*P2/2, P1*P2/2)."""
    tlwe = params.tlwe_params
    degree = int(tlwe.polynomial_degree)
    if degree != NTT2048_DEGREE:
        raise ValueError(
            f"CRT28 NTT field only supports ring degree {NTT2048_DEGREE}, got {degree}")
    bs_log2_base = int(params.bs_log2_base)
    if bs_log2_base < 1:
        raise ValueError(f"bs_log2_base must be at least 1, got {bs_log2_base}")
    max_abs = crt28_ntt2048_max_external_product(params)
    # 2 * max_abs < P1 * P2 is exact for max_abs < (P1 * P2) / 2 (P1*P2 is odd).
    if 2 * max_abs >= NTT2048_CRT28_PRODUCT:
        raise ValueError(
            "CRT28 exactness bound exceeded for degree-2048 external product: "
            f"worst-case magnitude {max_abs} >= (p1*p2)/2 "
            f"({NTT2048_CRT28_HALF_PRODUCT}) for mask_size={tlwe.mask_size}, "
            f"decomp_length={params.decomp_length}, bs_log2_base={bs_log2_base}; "
            f"use {NTT2048_FIELD_ENV}={NTT2048_FIELD_GOLDILOCKS!r} instead")


def select_ntt2048_field(
        params,
        *,
        crt28_available: bool = True,
        requested: str | None = None,
        use_env: bool = True) -> str:
    """Resolve the active NTT field for ``params`` (``'crt28'`` or ``'goldilocks'``).

    When ``requested`` is omitted and ``use_env`` is True, honors
    ``VEYL_NVIDIA_NTT2048_FIELD`` for degree 2048. Automatic mode selects
    ``'crt28'`` when ``params`` uses the specialized degree-2048 2x2 layout,
    ``crt28_available`` is True, and the exactness bound holds; otherwise it
    falls back to ``'goldilocks'``.
    """
    tlwe = params.tlwe_params
    degree = int(tlwe.polynomial_degree)
    if requested is None and use_env:
        field = requested_ntt2048_field(degree)
    elif degree != NTT2048_DEGREE:
        field = NTT2048_FIELD_GOLDILOCKS
    elif requested is not None:
        field = normalize_ntt2048_field(requested)
    else:
        field = None

    if field == NTT2048_FIELD_GOLDILOCKS:
        return NTT2048_FIELD_GOLDILOCKS

    specialized_2x2 = (int(tlwe.mask_size) == 1 and int(params.decomp_length) == 2)
    supported = specialized_2x2 and crt28_available
    if field is None:
        if not supported:
            return NTT2048_FIELD_GOLDILOCKS
        try:
            validate_crt28_ntt2048_bounds(params)
        except ValueError:
            return NTT2048_FIELD_GOLDILOCKS
        return NTT2048_FIELD_CRT28

    validate_crt28_ntt2048_bounds(params)
    if not supported:
        raise ValueError(
            "VEYL_NVIDIA_NTT2048_FIELD='crt28' requires degree-2048 2x2 fused "
            "CRT28 blind-rotation support")
    return NTT2048_FIELD_CRT28


def _build_single_prime_twiddles(
        p: int) -> tuple[numpy.ndarray, numpy.ndarray, numpy.ndarray, numpy.ndarray]:
    """Build 1-barrier shuffle twiddles for prime ``p``.

    Returns ``(fwd_p2_shoup, inv_p3_shoup, fwd_p34_mont, inv_p34_mont)`` where
    the ``p2``/``p3`` arrays have shape ``(56, 2)`` (``[w, wp]``) and the
    ``p34`` arrays have shape ``(1984,)`` (Montgomery ``(w * 2^32) % p``).
    """
    psi = primitive_root_4096(p)
    psi_inv = pow(psi, -1, p)

    def _build(root: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        p2_shoup = numpy.empty((NTT2048_CRT28_CONST_TWIDDLE_COUNT, 2), dtype=numpy.uint32)
        p34_mont = numpy.empty(NTT2048_CRT28_GLOBAL_TWIDDLE_COUNT, dtype=numpy.uint32)
        for warp in range(8):
            for k in range(1, 8):
                val = pow(root, (2 * _bitrev(warp, 3) + 1) * 32 * k, p)
                idx = (k - 1) * 8 + warp
                p2_shoup[idx, 0] = val
                p2_shoup[idx, 1] = shoup_precomp(val, p)
        for u in range(2):
            for p3_idx in range(32):
                warp = p3_idx >> 2
                l_hi = p3_idx & 3
                b3 = (warp << 3) | (u << 2) | l_hi
                w_base = pow(root, (2 * _bitrev(b3, 6) + 1) * 8, p)
                for k in range(1, 4):
                    val = pow(w_base, k, p)
                    idx = ((u * 3 + (k - 1)) << 5) + p3_idx
                    p34_mont[idx] = (val << 32) % p
        for tid in range(256):
            warp, lane = tid >> 5, tid & 31
            b4 = (warp << 5) | (((lane >> 2) & 1) << 4) | ((lane >> 3) << 2) | (lane & 3)
            w_base = pow(root, 2 * _bitrev(b4, 8) + 1, p)
            for k in range(1, 8):
                val = pow(w_base, k, p)
                idx = 192 + (k - 1) * 256 + tid
                p34_mont[idx] = (val << 32) % p
        return p2_shoup, p34_mont

    fwd_p2, fwd_p34 = _build(psi)
    inv_p3, inv_p34 = _build(psi_inv)
    return fwd_p2, inv_p3, fwd_p34, inv_p34


@lru_cache(maxsize=1)
def crt28_ntt2048_host_tables() -> dict[str, numpy.ndarray]:
    """Build packed CRT28 1-barrier shuffle twiddle tables.

    - ``forward_twiddles`` / ``inverse_twiddles``: ``(1984, 2)`` ``uint32``
      matching CUDA ``uint2`` Montgomery pairs ``[w1_mont, w2_mont]`` (15,872 B each).
    - ``forward_p2_twiddles`` / ``inverse_p3_twiddles``: ``(56, 4)`` ``uint32``
      matching CUDA ``__constant__ uint4`` Shoup rows ``[w1, wp1, w2, wp2]`` (896 B each).
    """
    fwd_p2_1, inv_p3_1, fwd_p34_1, inv_p34_1 = _build_single_prime_twiddles(NTT2048_CRT28_P1)
    fwd_p2_2, inv_p3_2, fwd_p34_2, inv_p34_2 = _build_single_prime_twiddles(NTT2048_CRT28_P2)
    forward = numpy.ascontiguousarray(numpy.stack([fwd_p34_1, fwd_p34_2], axis=1))
    inverse = numpy.ascontiguousarray(numpy.stack([inv_p34_1, inv_p34_2], axis=1))
    forward_p2 = numpy.ascontiguousarray(numpy.concatenate([fwd_p2_1, fwd_p2_2], axis=1))
    inverse_p3 = numpy.ascontiguousarray(numpy.concatenate([inv_p3_1, inv_p3_2], axis=1))
    return {
        'forward_twiddles': forward,
        'inverse_twiddles': inverse,
        'forward_p2_twiddles': forward_p2,
        'inverse_p3_twiddles': inverse_p3,
    }


def _prime_struct_cpp(name: str, p: int) -> str:
    psi = primitive_root_4096(p)
    psi_inv = pow(psi, -1, p)
    w8 = pow(psi, 512, p)
    w4 = pow(psi, 1024, p)
    w8_3 = pow(psi, 1536, p)
    iw8 = pow(psi_inv, 512, p)
    iw4 = pow(psi_inv, 1024, p)
    iw8_3 = pow(psi_inv, 1536, p)
    p_inv_neg = (-pow(p, -1, 1 << 32)) & 0xFFFFFFFF
    mont_ninv = (pow(NTT2048_DEGREE, -1, p) * (1 << 32)) % p

    lines = [
        f'struct {name} {{',
        f'    static constexpr unsigned int P = {p}U;',
        f'    static constexpr unsigned int P2 = {2 * p}U;',
        f'    static constexpr unsigned int P_INV_NEG = {p_inv_neg}U;',
        f'    static constexpr unsigned int MONT_NINV = {mont_ninv}U, '
        f'MONT_NINV_P = {shoup_precomp(mont_ninv, p)}U;',
        f'    static constexpr unsigned int W8 = {w8}U, W8_P = {shoup_precomp(w8, p)}U;',
        f'    static constexpr unsigned int W4 = {w4}U, W4_P = {shoup_precomp(w4, p)}U;',
        f'    static constexpr unsigned int W8_3 = {w8_3}U, W8_3_P = {shoup_precomp(w8_3, p)}U;',
        f'    static constexpr unsigned int IW8 = {iw8}U, IW8_P = {shoup_precomp(iw8, p)}U;',
        f'    static constexpr unsigned int IW4 = {iw4}U, IW4_P = {shoup_precomp(iw4, p)}U;',
        f'    static constexpr unsigned int IW8_3 = {iw8_3}U, IW8_3_P = {shoup_precomp(iw8_3, p)}U;',
    ]
    for k in range(8):
        fw = pow(psi, 256 * k, p)
        iw = pow(psi_inv, 256 * k, p)
        lines.append(
            f'    static constexpr unsigned int P1_FW{k} = {fw}U, '
            f'P1_FW{k}_P = {shoup_precomp(fw, p)}U;')
        lines.append(
            f'    static constexpr unsigned int P4_IW{k} = {iw}U, '
            f'P4_IW{k}_P = {shoup_precomp(iw, p)}U;')
    lines.append('};')
    return '\n'.join(lines)


def _const_uint4_array_cpp(name: str, table: numpy.ndarray) -> str:
    rows = [
        f'    {{{int(row[0])}U, {int(row[1])}U, {int(row[2])}U, {int(row[3])}U}}'
        for row in table
    ]
    return f'__constant__ uint4 {name}[{len(rows)}] = {{\n' + ',\n'.join(rows) + '\n};'


def _build_crt28_consts_source() -> str:
    tables = crt28_ntt2048_host_tables()
    return '\n'.join((
        _prime_struct_cpp('Prime28A', NTT2048_CRT28_P1),
        _prime_struct_cpp('Prime28B', NTT2048_CRT28_P2),
        f'static constexpr unsigned int CRT28_INV = {pow(NTT2048_CRT28_P1, -1, NTT2048_CRT28_P2)}U;',
        _const_uint4_array_cpp('c_crt28_shfl_fwd_p2', tables['forward_p2_twiddles']),
        _const_uint4_array_cpp('c_crt28_shfl_inv_p3', tables['inverse_p3_twiddles']),
    ))


_CRT28_CONSTS_SOURCE = _build_crt28_consts_source()


NTT2048_CRT28_CORE_SOURCE = _CRT28_CONSTS_SOURCE + r"""

// Harvey-lazy 28-bit Shoup multiplication: accepts any uint32 x, returns [0, 2*P).
template<typename Pr>
__device__ __forceinline__ unsigned int crt28_shoup_lazy(
        unsigned int x, unsigned int w, unsigned int wp)
{
    unsigned int q = __umulhi(x, wp);
    return x * w - q * Pr::P;
}

// 2-IMAD Barrett reduction: accepts any uint32 x (including < 16*P), returns [0, 2*P).
template<typename Pr>
__device__ __forceinline__ unsigned int crt28_barrett_2p(unsigned int x)
{
    constexpr unsigned int INV1 = (unsigned int)((1ULL << 32) / Pr::P);
    unsigned int q = __umulhi(x, INV1);
    return x - q * Pr::P;
}

template<typename Pr>
__device__ __forceinline__ unsigned int crt28_reduce_p(unsigned int x)
{
    unsigned int t = x - Pr::P;
    return (t < x) ? t : x;
}

// 32-bit PTX madc lazy Montgomery multiply: accepts any uint32 a (< 16*P) and canonical b < P.
// Returns (a * b * 2^-32) mod P in [0, 2*P).
template<typename Pr>
__device__ __forceinline__ unsigned int crt28_mont_mul_lazy(unsigned int a, unsigned int b)
{
    unsigned int lo = a * b;
    unsigned int hi = __umulhi(a, b);
    unsigned int m = lo * Pr::P_INV_NEG;
    unsigned int res;
    asm("mad.lo.cc.u32 %0, %2, %3, %0;\n\t"
        "madc.hi.u32 %1, %2, %3, %4;"
        : "+&r"(lo), "=r"(res) : "r"(m), "r"(Pr::P), "r"(hi));
    return res;
}

// Convert arbitrary signed int32 to canonical [0, P).
template<typename Pr>
__device__ __forceinline__ unsigned int crt28_i32_to_mod(int v)
{
    if (v >= 0) return (unsigned int)v % Pr::P;
    unsigned int mag = (0U - (unsigned int)v) % Pr::P;
    return (mag == 0U) ? 0U : (Pr::P - mag);
}

// Deferred-reduction butterflies for 16*P < 2^32:
// bfly2: [0, 2*P) -> [0, 4*P), bfly4: [0, 4*P) -> [0, 8*P), bfly8: [0, 8*P) -> [0, 16*P).
template<typename Pr>
__device__ __forceinline__ void crt28_bfly2(unsigned int &a, unsigned int &b)
{
    unsigned int u = a, v = b;
    a = u + v;
    b = u + Pr::P2 - v;
}

template<typename Pr>
__device__ __forceinline__ void crt28_bfly4(unsigned int &a, unsigned int &b)
{
    unsigned int u = a, v = b;
    a = u + v;
    b = u + (Pr::P2 << 1) - v;
}

template<typename Pr>
__device__ __forceinline__ void crt28_bfly8(unsigned int &a, unsigned int &b)
{
    unsigned int u = a, v = b;
    a = u + v;
    b = u + (Pr::P2 << 2) - v;
}

template<typename Pr>
__device__ __forceinline__ void crt28_r4_fwd(unsigned int *r)
{
    crt28_bfly2<Pr>(r[0], r[2]);
    crt28_bfly2<Pr>(r[1], r[3]);
    r[3] = crt28_shoup_lazy<Pr>(r[3], Pr::W4, Pr::W4_P);
    crt28_bfly4<Pr>(r[0], r[1]);
    crt28_bfly4<Pr>(r[2], r[3]);
}

template<typename Pr>
__device__ __forceinline__ void crt28_r8_fwd(unsigned int *r)
{
    crt28_bfly2<Pr>(r[0], r[4]);
    crt28_bfly2<Pr>(r[1], r[5]);
    crt28_bfly2<Pr>(r[2], r[6]);
    crt28_bfly2<Pr>(r[3], r[7]);
    r[5] = crt28_shoup_lazy<Pr>(r[5], Pr::W8, Pr::W8_P);
    r[6] = crt28_shoup_lazy<Pr>(r[6], Pr::W4, Pr::W4_P);
    r[7] = crt28_shoup_lazy<Pr>(r[7], Pr::W8_3, Pr::W8_3_P);
    crt28_bfly4<Pr>(r[0], r[2]);
    crt28_bfly4<Pr>(r[1], r[3]);
    crt28_bfly4<Pr>(r[4], r[6]);
    crt28_bfly2<Pr>(r[5], r[7]);
    r[3] = crt28_shoup_lazy<Pr>(r[3], Pr::W4, Pr::W4_P);
    r[7] = crt28_shoup_lazy<Pr>(r[7], Pr::W4, Pr::W4_P);
    crt28_bfly8<Pr>(r[0], r[1]);
    crt28_bfly8<Pr>(r[2], r[3]);
    crt28_bfly8<Pr>(r[4], r[5]);
    crt28_bfly4<Pr>(r[6], r[7]);
}

template<typename Pr>
__device__ __forceinline__ void crt28_r4_inv(unsigned int *r)
{
    crt28_bfly2<Pr>(r[0], r[1]);
    crt28_bfly2<Pr>(r[2], r[3]);
    r[3] = crt28_shoup_lazy<Pr>(r[3], Pr::IW4, Pr::IW4_P);
    crt28_bfly4<Pr>(r[0], r[2]);
    crt28_bfly4<Pr>(r[1], r[3]);
}

template<typename Pr>
__device__ __forceinline__ void crt28_r8_inv(unsigned int *r)
{
    crt28_bfly2<Pr>(r[0], r[1]);
    crt28_bfly2<Pr>(r[2], r[3]);
    crt28_bfly2<Pr>(r[4], r[5]);
    crt28_bfly2<Pr>(r[6], r[7]);
    r[3] = crt28_shoup_lazy<Pr>(r[3], Pr::IW4, Pr::IW4_P);
    r[7] = crt28_shoup_lazy<Pr>(r[7], Pr::IW4, Pr::IW4_P);
    crt28_bfly4<Pr>(r[0], r[2]);
    crt28_bfly4<Pr>(r[1], r[3]);
    crt28_bfly4<Pr>(r[4], r[6]);
    crt28_bfly4<Pr>(r[5], r[7]);
    r[5] = crt28_shoup_lazy<Pr>(r[5], Pr::IW8, Pr::IW8_P);
    r[6] = crt28_shoup_lazy<Pr>(r[6], Pr::IW4, Pr::IW4_P);
    r[7] = crt28_shoup_lazy<Pr>(r[7], Pr::IW8_3, Pr::IW8_3_P);
    crt28_bfly8<Pr>(r[0], r[4]);
    crt28_bfly8<Pr>(r[1], r[5]);
    crt28_bfly8<Pr>(r[2], r[6]);
    crt28_bfly8<Pr>(r[3], r[7]);
}

__device__ __forceinline__ void crt28_shfl_swap_pair(
        unsigned int &a, unsigned int &b, unsigned int mask_bit, int xor_lane)
{
    unsigned int send = mask_bit ? a : b;
    unsigned int got = __shfl_xor_sync(0xFFFFFFFFU, send, xor_lane);
    if (mask_bit) a = got; else b = got;
}

__device__ __forceinline__ void crt28_shfl_transpose_4x2(unsigned int *r, unsigned int lane)
{
    unsigned int b3 = lane & 8U;
    crt28_shfl_swap_pair(r[0], r[1], b3, 8);
    crt28_shfl_swap_pair(r[2], r[3], b3, 8);
    crt28_shfl_swap_pair(r[4], r[5], b3, 8);
    crt28_shfl_swap_pair(r[6], r[7], b3, 8);
    unsigned int b4 = lane & 16U;
    crt28_shfl_swap_pair(r[0], r[2], b4, 16);
    crt28_shfl_swap_pair(r[1], r[3], b4, 16);
    crt28_shfl_swap_pair(r[4], r[6], b4, 16);
    crt28_shfl_swap_pair(r[5], r[7], b4, 16);
}

__device__ __forceinline__ void crt28_shfl_transpose_8(unsigned int *r, unsigned int lane)
{
    unsigned int b0 = lane & 1U;
    crt28_shfl_swap_pair(r[0], r[1], b0, 1);
    crt28_shfl_swap_pair(r[2], r[3], b0, 1);
    crt28_shfl_swap_pair(r[4], r[5], b0, 1);
    crt28_shfl_swap_pair(r[6], r[7], b0, 1);
    unsigned int b1 = lane & 2U;
    crt28_shfl_swap_pair(r[0], r[2], b1, 2);
    crt28_shfl_swap_pair(r[1], r[3], b1, 2);
    crt28_shfl_swap_pair(r[4], r[6], b1, 2);
    crt28_shfl_swap_pair(r[5], r[7], b1, 2);
    unsigned int b2 = lane & 4U;
    crt28_shfl_swap_pair(r[0], r[4], b2, 4);
    crt28_shfl_swap_pair(r[1], r[5], b2, 4);
    crt28_shfl_swap_pair(r[2], r[6], b2, 4);
    crt28_shfl_swap_pair(r[3], r[7], b2, 4);
}

// Forward CT-DIF 8-8-4-8 starting from Pass-1 twisted inputs r1[k] < 2*P1, r2[k] < 2*P2.
// Uses 1 __syncthreads() barrier + warp-shuffle transposes and L1-resident Montgomery uint2
// Pass-3/4 twiddles. Leaves lazy outputs r1[k] < 16*P1, r2[k] < 16*P2 in 1bar_shfl layout 256*k + tid.
__device__ __forceinline__ void crt28_dual_fwd_1bar_shfl_mont(
        unsigned int *r1,
        unsigned int *r2,
        uint2 *scratch,
        const uint2 *__restrict__ fwd_tw_p34_mont,
        unsigned int tid,
        bool trailing_sync = true)
{
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31U;
    crt28_r8_fwd<Prime28A>(r1);
    crt28_r8_fwd<Prime28B>(r2);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        scratch[256U * k + tid] = make_uint2(r1[k], r2[k]);
    __syncthreads();
    {
        uint2 v0 = scratch[256U * warp + lane];
        r1[0] = crt28_barrett_2p<Prime28A>(v0.x);
        r2[0] = crt28_barrett_2p<Prime28B>(v0.y);
        #pragma unroll
        for (unsigned int k = 1U; k < 8U; ++k)
        {
            uint2 v = scratch[256U * warp + 32U * k + lane];
            uint4 tw = c_crt28_shfl_fwd_p2[(k - 1U) * 8U + warp];
            r1[k] = crt28_shoup_lazy<Prime28A>(v.x, tw.x, tw.y);
            r2[k] = crt28_shoup_lazy<Prime28B>(v.y, tw.z, tw.w);
        }
    }
    if (trailing_sync) __syncthreads();
    crt28_r8_fwd<Prime28A>(r1);
    crt28_r8_fwd<Prime28B>(r2);
    crt28_shfl_transpose_4x2(r1, lane);
    crt28_shfl_transpose_4x2(r2, lane);
    unsigned int p3_idx = (warp << 2) | (lane >> 3);
    #pragma unroll
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int off = 4U * u;
        r1[off] = crt28_barrett_2p<Prime28A>(r1[off]);
        r2[off] = crt28_barrett_2p<Prime28B>(r2[off]);
        #pragma unroll
        for (unsigned int k = 1U; k < 4U; ++k)
        {
            uint2 tw = __ldg(fwd_tw_p34_mont + ((u * 3U + (k - 1U)) << 5) + p3_idx);
            r1[off + k] = crt28_mont_mul_lazy<Prime28A>(r1[off + k], tw.x);
            r2[off + k] = crt28_mont_mul_lazy<Prime28B>(r2[off + k], tw.y);
        }
        crt28_r4_fwd<Prime28A>(r1 + off);
        crt28_r4_fwd<Prime28B>(r2 + off);
    }
    crt28_shfl_transpose_8(r1, lane);
    crt28_shfl_transpose_8(r2, lane);
    r1[0] = crt28_barrett_2p<Prime28A>(r1[0]);
    r2[0] = crt28_barrett_2p<Prime28B>(r2[0]);
    #pragma unroll
    for (unsigned int k = 1U; k < 8U; ++k)
    {
        uint2 tw = __ldg(fwd_tw_p34_mont + 192U + (k - 1U) * 256U + tid);
        r1[k] = crt28_mont_mul_lazy<Prime28A>(r1[k], tw.x);
        r2[k] = crt28_mont_mul_lazy<Prime28B>(r2[k], tw.y);
    }
    crt28_r8_fwd<Prime28A>(r1);
    crt28_r8_fwd<Prime28B>(r2);
}

// Inverse GS-DIT 8-4-8-8 from 1bar_shfl layout r1[k] < 2*P1, r2[k] < 2*P2
// to canonical natural-order r1[k] < P1, r2[k] < P2 (N^-1 folded into key).
__device__ __forceinline__ void crt28_dual_inv_1bar_shfl_mont(
        unsigned int *r1,
        unsigned int *r2,
        uint2 *scratch,
        const uint2 *__restrict__ inv_tw_p34_mont,
        unsigned int tid)
{
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31U;
    crt28_r8_inv<Prime28A>(r1);
    crt28_r8_inv<Prime28B>(r2);
    r1[0] = crt28_barrett_2p<Prime28A>(r1[0]);
    r2[0] = crt28_barrett_2p<Prime28B>(r2[0]);
    #pragma unroll
    for (unsigned int k = 1U; k < 8U; ++k)
    {
        uint2 tw = __ldg(inv_tw_p34_mont + 192U + (k - 1U) * 256U + tid);
        r1[k] = crt28_mont_mul_lazy<Prime28A>(r1[k], tw.x);
        r2[k] = crt28_mont_mul_lazy<Prime28B>(r2[k], tw.y);
    }
    crt28_shfl_transpose_8(r1, lane);
    crt28_shfl_transpose_8(r2, lane);
    unsigned int p3_idx = (warp << 2) | (lane >> 3);
    #pragma unroll
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int off = 4U * u;
        crt28_r4_inv<Prime28A>(r1 + off);
        crt28_r4_inv<Prime28B>(r2 + off);
        r1[off] = crt28_barrett_2p<Prime28A>(r1[off]);
        r2[off] = crt28_barrett_2p<Prime28B>(r2[off]);
        #pragma unroll
        for (unsigned int k = 1U; k < 4U; ++k)
        {
            uint2 tw = __ldg(inv_tw_p34_mont + ((u * 3U + (k - 1U)) << 5) + p3_idx);
            r1[off + k] = crt28_mont_mul_lazy<Prime28A>(r1[off + k], tw.x);
            r2[off + k] = crt28_mont_mul_lazy<Prime28B>(r2[off + k], tw.y);
        }
    }
    crt28_shfl_transpose_4x2(r1, lane);
    crt28_shfl_transpose_4x2(r2, lane);
    crt28_r8_inv<Prime28A>(r1);
    crt28_r8_inv<Prime28B>(r2);
    scratch[256U * warp + lane] = make_uint2(
        crt28_barrett_2p<Prime28A>(r1[0]), crt28_barrett_2p<Prime28B>(r2[0]));
    #pragma unroll
    for (unsigned int k = 1U; k < 8U; ++k)
    {
        uint4 tw = c_crt28_shfl_inv_p3[(k - 1U) * 8U + warp];
        scratch[256U * warp + 32U * k + lane] = make_uint2(
            crt28_shoup_lazy<Prime28A>(r1[k], tw.x, tw.y),
            crt28_shoup_lazy<Prime28B>(r2[k], tw.z, tw.w));
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        uint2 v = scratch[256U * k + tid];
        r1[k] = v.x;
        r2[k] = v.y;
    }
    crt28_r8_inv<Prime28A>(r1);
    crt28_r8_inv<Prime28B>(r2);
    r1[0] = crt28_reduce_p<Prime28A>(crt28_barrett_2p<Prime28A>(r1[0]));
    r2[0] = crt28_reduce_p<Prime28B>(crt28_barrett_2p<Prime28B>(r2[0]));
    r1[1] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[1], Prime28A::P4_IW1, Prime28A::P4_IW1_P));
    r2[1] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[1], Prime28B::P4_IW1, Prime28B::P4_IW1_P));
    r1[2] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[2], Prime28A::P4_IW2, Prime28A::P4_IW2_P));
    r2[2] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[2], Prime28B::P4_IW2, Prime28B::P4_IW2_P));
    r1[3] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[3], Prime28A::P4_IW3, Prime28A::P4_IW3_P));
    r2[3] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[3], Prime28B::P4_IW3, Prime28B::P4_IW3_P));
    r1[4] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[4], Prime28A::P4_IW4, Prime28A::P4_IW4_P));
    r2[4] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[4], Prime28B::P4_IW4, Prime28B::P4_IW4_P));
    r1[5] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[5], Prime28A::P4_IW5, Prime28A::P4_IW5_P));
    r2[5] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[5], Prime28B::P4_IW5, Prime28B::P4_IW5_P));
    r1[6] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[6], Prime28A::P4_IW6, Prime28A::P4_IW6_P));
    r2[6] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[6], Prime28B::P4_IW6, Prime28B::P4_IW6_P));
    r1[7] = crt28_reduce_p<Prime28A>(crt28_shoup_lazy<Prime28A>(r1[7], Prime28A::P4_IW7, Prime28A::P4_IW7_P));
    r2[7] = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(r2[7], Prime28B::P4_IW7, Prime28B::P4_IW7_P));
}

// Exact Garner CRT reconstruction mod 2^32 for |x| <= (P1*P2 - 1)/2.
// Accepts canonical r1 in [0, P1), r2 in [0, P2).
__device__ __forceinline__ unsigned int crt28_recon_u32(unsigned int r1, unsigned int r2)
{
    constexpr unsigned int C_P = (unsigned int)(((unsigned long long)CRT28_INV << 32) / Prime28B::P);
    constexpr unsigned int P_LO = (unsigned int)((unsigned long long)Prime28A::P * Prime28B::P);
    constexpr unsigned int HALF_P1 = (Prime28A::P - 1U) >> 1;
    constexpr unsigned int HALF_P2 = (Prime28B::P - 1U) >> 1;
    unsigned int d = (r2 >= r1) ? (r2 - r1) : (r2 - r1 + Prime28B::P);
    unsigned int t = crt28_reduce_p<Prime28B>(crt28_shoup_lazy<Prime28B>(d, CRT28_INV, C_P));
    unsigned int lo = r1 + t * Prime28A::P;
    if (t > HALF_P2 || (t == HALF_P2 && r1 > HALF_P1)) lo -= P_LO;
    return lo;
}
"""


# ---------------------------------------------------------------------------
# Exact CPU reference & 32-bit unsigned deferred-reduction emulation for testing
# ---------------------------------------------------------------------------

def _crt28_chk_u32(value: int) -> int:
    if not (0 <= value < (1 << 32)):
        raise OverflowError(f"CRT28 uint32 overflow/underflow: {value}")
    return value


def _crt28_shoup_lazy_cpu(x: int, w: int, wp: int, p: int) -> int:
    _crt28_chk_u32(x)
    q = (x * wp) >> 32
    y = (x * w - q * p) & 0xFFFFFFFF
    if y >= 2 * p:
        raise AssertionError(f"Shoup lazy range violation: {y} >= {2 * p}")
    return y


def _crt28_barrett_2p_cpu(x: int, p: int) -> int:
    _crt28_chk_u32(x)
    inv1 = (1 << 32) // p
    q = (x * inv1) >> 32
    y = (x - q * p) & 0xFFFFFFFF
    if y >= 2 * p:
        raise AssertionError(f"Barrett-2p range violation: {y} >= {2 * p}")
    return y


def _crt28_reduce_p_cpu(x: int, p: int) -> int:
    _crt28_chk_u32(x)
    return x - p if x >= p else x


def _crt28_mont_mul_lazy_cpu(a: int, b: int, p: int, p_inv_neg: int) -> int:
    _crt28_chk_u32(a)
    if not (0 <= b < p):
        raise AssertionError(f"Montgomery key operand out of range: {b} >= {p}")
    prod = a * b
    m = (prod & 0xFFFFFFFF) * p_inv_neg & 0xFFFFFFFF
    res = (prod + m * p) >> 32
    if res >= 2 * p:
        raise AssertionError(f"Montgomery lazy range violation: {res} >= {2 * p}")
    return res


def _shfl_transpose_4x2_cpu(state: list[list[int]]) -> list[list[int]]:
    cur = [row[:] for row in state]
    for bit, pairs in (
        (8, ((0, 1), (2, 3), (4, 5), (6, 7))),
        (16, ((0, 2), (1, 3), (4, 6), (5, 7))),
    ):
        nxt = [row[:] for row in cur]
        for tid in range(256):
            partner = tid ^ bit
            if tid & bit:
                for i0, i1 in pairs:
                    nxt[tid][i0] = cur[partner][i1]
            else:
                for i0, i1 in pairs:
                    nxt[tid][i1] = cur[partner][i0]
        cur = nxt
    return cur


def _shfl_transpose_8_cpu(state: list[list[int]]) -> list[list[int]]:
    cur = [row[:] for row in state]
    for bit, pairs in (
        (1, ((0, 1), (2, 3), (4, 5), (6, 7))),
        (2, ((0, 2), (1, 3), (4, 6), (5, 7))),
        (4, ((0, 4), (1, 5), (2, 6), (3, 7))),
    ):
        nxt = [row[:] for row in cur]
        for tid in range(256):
            partner = tid ^ bit
            if tid & bit:
                for i0, i1 in pairs:
                    nxt[tid][i0] = cur[partner][i1]
            else:
                for i0, i1 in pairs:
                    nxt[tid][i1] = cur[partner][i0]
        cur = nxt
    return cur


def crt28_emulate_forward_cpu(poly_i32: numpy.ndarray, p: int) -> list[int]:
    """Exact 32-bit unsigned emulation of crt28_dual_fwd_1bar_shfl_mont for prime ``p``.

    Returns 2048 lazy uint32 values (< 16*p) in 1-barrier shuffle layout ``256*k + tid``.
    """
    arr = numpy.asarray(poly_i32)
    if arr.shape != (NTT2048_DEGREE,):
        raise ValueError(f"Expected shape ({NTT2048_DEGREE},), got {arr.shape}")
    psi = primitive_root_4096(p)
    fwd_p2, _, fwd_p34_mont, _ = _build_single_prime_twiddles(p)
    p2 = 2 * p
    p4 = 4 * p
    p8 = 8 * p
    p_inv_neg = (-pow(p, -1, 1 << 32)) & 0xFFFFFFFF
    w8, w8p = pow(psi, 512, p), shoup_precomp(pow(psi, 512, p), p)
    w4, w4p = pow(psi, 1024, p), shoup_precomp(pow(psi, 1024, p), p)
    w83, w83p = pow(psi, 1536, p), shoup_precomp(pow(psi, 1536, p), p)
    p1_fw = [(pow(psi, 256 * k, p), shoup_precomp(pow(psi, 256 * k, p), p)) for k in range(8)]

    def bfly(r, i, j, bias):
        u, v = r[i], r[j]
        r[i] = _crt28_chk_u32(u + v)
        r[j] = _crt28_chk_u32(u + bias - v)

    def r4_fwd(r):
        bfly(r, 0, 2, p2)
        bfly(r, 1, 3, p2)
        r[3] = _crt28_shoup_lazy_cpu(r[3], w4, w4p, p)
        bfly(r, 0, 1, p4)
        bfly(r, 2, 3, p4)

    def r8_fwd(r):
        for i in range(4):
            bfly(r, i, i + 4, p2)
        r[5] = _crt28_shoup_lazy_cpu(r[5], w8, w8p, p)
        r[6] = _crt28_shoup_lazy_cpu(r[6], w4, w4p, p)
        r[7] = _crt28_shoup_lazy_cpu(r[7], w83, w83p, p)
        bfly(r, 0, 2, p4)
        bfly(r, 1, 3, p4)
        bfly(r, 4, 6, p4)
        bfly(r, 5, 7, p2)
        r[3] = _crt28_shoup_lazy_cpu(r[3], w4, w4p, p)
        r[7] = _crt28_shoup_lazy_cpu(r[7], w4, w4p, p)
        bfly(r, 0, 1, p8)
        bfly(r, 2, 3, p8)
        bfly(r, 4, 5, p8)
        bfly(r, 6, 7, p4)

    buf = [0] * NTT2048_DEGREE
    for tid in range(256):
        r = []
        for k in range(8):
            u = int(arr[tid + 256 * k]) % p
            r.append(u if k == 0 else _crt28_shoup_lazy_cpu(u, p1_fw[k][0], p1_fw[k][1], p))
        r8_fwd(r)
        for k in range(8):
            buf[tid + 256 * k] = r[k]

    regs: list[list[int]] = []
    for tid in range(256):
        warp, lane = tid >> 5, tid & 31
        r = [_crt28_barrett_2p_cpu(buf[256 * warp + lane], p)]
        for k in range(1, 8):
            idx = (k - 1) * 8 + warp
            r.append(_crt28_shoup_lazy_cpu(
                buf[256 * warp + 32 * k + lane],
                int(fwd_p2[idx, 0]), int(fwd_p2[idx, 1]), p))
        r8_fwd(r)
        regs.append(r)

    regs = _shfl_transpose_4x2_cpu(regs)
    for tid in range(256):
        warp, lane = tid >> 5, tid & 31
        p3_idx = (warp << 2) | (lane >> 3)
        r = regs[tid]
        for u in range(2):
            off = 4 * u
            sub = [_crt28_barrett_2p_cpu(r[off], p)]
            for k in range(1, 4):
                idx = ((u * 3 + (k - 1)) << 5) + p3_idx
                sub.append(_crt28_mont_mul_lazy_cpu(r[off + k], int(fwd_p34_mont[idx]), p, p_inv_neg))
            r4_fwd(sub)
            r[off:off + 4] = sub

    regs = _shfl_transpose_8_cpu(regs)
    out = [0] * NTT2048_DEGREE
    for tid in range(256):
        r = regs[tid]
        r[0] = _crt28_barrett_2p_cpu(r[0], p)
        for k in range(1, 8):
            idx = 192 + (k - 1) * 256 + tid
            r[k] = _crt28_mont_mul_lazy_cpu(r[k], int(fwd_p34_mont[idx]), p, p_inv_neg)
        r8_fwd(r)
        for k in range(8):
            out[tid + 256 * k] = r[k]
    return out


def crt28_emulate_inverse_cpu(freq_u32: list[int] | numpy.ndarray, p: int) -> numpy.ndarray:
    """Exact 32-bit unsigned emulation of crt28_dual_inv_1bar_shfl_mont (N^-1 folded into key).

    Accepts 2048 values in [0, 2*p) in 1-barrier shuffle layout; returns
    canonical uint32 values in [0, p) in natural order.
    """
    psi = primitive_root_4096(p)
    psi_inv = pow(psi, -1, p)
    _, inv_p3, _, inv_p34_mont = _build_single_prime_twiddles(p)
    p2 = 2 * p
    p4 = 4 * p
    p8 = 8 * p
    p_inv_neg = (-pow(p, -1, 1 << 32)) & 0xFFFFFFFF
    iw8, iw8p = pow(psi_inv, 512, p), shoup_precomp(pow(psi_inv, 512, p), p)
    iw4, iw4p = pow(psi_inv, 1024, p), shoup_precomp(pow(psi_inv, 1024, p), p)
    iw83, iw83p = pow(psi_inv, 1536, p), shoup_precomp(pow(psi_inv, 1536, p), p)
    p4_iw = [(pow(psi_inv, 256 * k, p), shoup_precomp(pow(psi_inv, 256 * k, p), p)) for k in range(8)]

    def bfly(r, i, j, bias):
        u, v = r[i], r[j]
        r[i] = _crt28_chk_u32(u + v)
        r[j] = _crt28_chk_u32(u + bias - v)

    def r4_inv(r):
        bfly(r, 0, 1, p2)
        bfly(r, 2, 3, p2)
        r[3] = _crt28_shoup_lazy_cpu(r[3], iw4, iw4p, p)
        bfly(r, 0, 2, p4)
        bfly(r, 1, 3, p4)

    def r8_inv(r):
        bfly(r, 0, 1, p2)
        bfly(r, 2, 3, p2)
        bfly(r, 4, 5, p2)
        bfly(r, 6, 7, p2)
        r[3] = _crt28_shoup_lazy_cpu(r[3], iw4, iw4p, p)
        r[7] = _crt28_shoup_lazy_cpu(r[7], iw4, iw4p, p)
        bfly(r, 0, 2, p4)
        bfly(r, 1, 3, p4)
        bfly(r, 4, 6, p4)
        bfly(r, 5, 7, p4)
        r[5] = _crt28_shoup_lazy_cpu(r[5], iw8, iw8p, p)
        r[6] = _crt28_shoup_lazy_cpu(r[6], iw4, iw4p, p)
        r[7] = _crt28_shoup_lazy_cpu(r[7], iw83, iw83p, p)
        for i in range(4):
            bfly(r, i, i + 4, p8)

    regs: list[list[int]] = []
    for tid in range(256):
        r = [int(freq_u32[tid + 256 * k]) for k in range(8)]
        r8_inv(r)
        r[0] = _crt28_barrett_2p_cpu(r[0], p)
        for k in range(1, 8):
            idx = 192 + (k - 1) * 256 + tid
            r[k] = _crt28_mont_mul_lazy_cpu(r[k], int(inv_p34_mont[idx]), p, p_inv_neg)
        regs.append(r)

    regs = _shfl_transpose_8_cpu(regs)
    for tid in range(256):
        warp, lane = tid >> 5, tid & 31
        p3_idx = (warp << 2) | (lane >> 3)
        r = regs[tid]
        for u in range(2):
            off = 4 * u
            sub = r[off:off + 4]
            r4_inv(sub)
            sub[0] = _crt28_barrett_2p_cpu(sub[0], p)
            for k in range(1, 4):
                idx = ((u * 3 + (k - 1)) << 5) + p3_idx
                sub[k] = _crt28_mont_mul_lazy_cpu(sub[k], int(inv_p34_mont[idx]), p, p_inv_neg)
            r[off:off + 4] = sub

    regs = _shfl_transpose_4x2_cpu(regs)
    buf = [0] * NTT2048_DEGREE
    for tid in range(256):
        warp, lane = tid >> 5, tid & 31
        r = regs[tid]
        r8_inv(r)
        buf[256 * warp + lane] = _crt28_barrett_2p_cpu(r[0], p)
        for k in range(1, 8):
            idx = (k - 1) * 8 + warp
            buf[256 * warp + 32 * k + lane] = _crt28_shoup_lazy_cpu(
                r[k], int(inv_p3[idx, 0]), int(inv_p3[idx, 1]), p)

    out = numpy.empty(NTT2048_DEGREE, dtype=numpy.uint32)
    for tid in range(256):
        r = [buf[tid + 256 * k] for k in range(8)]
        r8_inv(r)
        out[tid] = _crt28_reduce_p_cpu(_crt28_barrett_2p_cpu(r[0], p), p)
        for k in range(1, 8):
            out[tid + 256 * k] = _crt28_reduce_p_cpu(
                _crt28_shoup_lazy_cpu(r[k], p4_iw[k][0], p4_iw[k][1], p), p)
    return out


def crt28_recon_i32_cpu(r1: numpy.ndarray, r2: numpy.ndarray) -> numpy.ndarray:
    """Bit-exact CPU model of ``crt28_recon_u32`` returning signed int32."""
    p1, p2 = NTT2048_CRT28_P1, NTT2048_CRT28_P2
    c_inv = pow(p1, -1, p2)
    c_p = shoup_precomp(c_inv, p2)
    p_lo = (p1 * p2) & 0xFFFFFFFF
    half_p1 = (p1 - 1) >> 1
    half_p2 = (p2 - 1) >> 1
    r1_arr = numpy.asarray(r1, dtype=numpy.uint32)
    r2_arr = numpy.asarray(r2, dtype=numpy.uint32)
    if r1_arr.shape != r2_arr.shape:
        raise ValueError(f"Mismatched CRT residue shapes: {r1_arr.shape} vs {r2_arr.shape}")
    out = numpy.empty(r1_arr.size, dtype=numpy.int32)
    flat1 = r1_arr.ravel()
    flat2 = r2_arr.ravel()
    for idx in range(r1_arr.size):
        a1 = int(flat1[idx])
        a2 = int(flat2[idx])
        d = (a2 - a1) if a2 >= a1 else (a2 - a1 + p2)
        t = _crt28_reduce_p_cpu(_crt28_shoup_lazy_cpu(d, c_inv, c_p, p2), p2)
        lo = (a1 + t * p1) & 0xFFFFFFFF
        if t > half_p2 or (t == half_p2 and a1 > half_p1):
            lo = (lo - p_lo) & 0xFFFFFFFF
        out[idx] = numpy.uint32(lo).view(numpy.int32)
    return out.reshape(r1_arr.shape)


def crt28_transform_poly_cpu(samples) -> numpy.ndarray:
    """Transform ``(..., 2048)`` int32 polynomials into packed CRT28 uint64 key layout.

    Each uint64 holds ``uint32(k1) | (uint64(k2) << 32)`` = little-endian ``uint2``,
    in 1-barrier shuffle layout with ``N^-1 * 2^32`` Montgomery scaling baked in.
    """
    arr = numpy.asarray(samples)
    if arr.ndim < 1 or arr.shape[-1] != NTT2048_DEGREE:
        raise ValueError(f"Expected last axis {NTT2048_DEGREE}, got {arr.shape}")
    flat = arr.reshape(-1, NTT2048_DEGREE)
    p1, p2 = NTT2048_CRT28_P1, NTT2048_CRT28_P2
    s1 = (pow(NTT2048_DEGREE, -1, p1) * (1 << 32)) % p1
    s1_p = shoup_precomp(s1, p1)
    s2 = (pow(NTT2048_DEGREE, -1, p2) * (1 << 32)) % p2
    s2_p = shoup_precomp(s2, p2)

    out = numpy.empty(flat.shape, dtype=numpy.uint64)
    for row in range(flat.shape[0]):
        f1 = crt28_emulate_forward_cpu(flat[row], p1)
        f2 = crt28_emulate_forward_cpu(flat[row], p2)
        k1 = numpy.fromiter(
            (_crt28_reduce_p_cpu(_crt28_shoup_lazy_cpu(v, s1, s1_p, p1), p1) for v in f1),
            dtype=numpy.uint64, count=NTT2048_DEGREE)
        k2 = numpy.fromiter(
            (_crt28_reduce_p_cpu(_crt28_shoup_lazy_cpu(v, s2, s2_p, p2), p2) for v in f2),
            dtype=numpy.uint64, count=NTT2048_DEGREE)
        out[row] = k1 | (k2 << numpy.uint64(32))
    return out.reshape(arr.shape)


def crt28_external_product_cpu(accum, transformed_key_row, params) -> numpy.ndarray:
    """Bit-exact CPU emulation of a CRT28 degree-2048 external product.

    ``accum`` has shape ``(mask_size + 1, 2048)`` (int32).
    ``transformed_key_row`` has shape ``(mask_size + 1, decomp_length, mask_size + 1, 2048)``
    (packed uint64 from ``crt28_transform_poly_cpu`` or ``transform_tgsw_2048_crt28``).
    """
    validate_crt28_ntt2048_bounds(params)
    tlwe = params.tlwe_params
    n_polys = int(tlwe.mask_size) + 1
    decomp_len = int(params.decomp_length)
    log2_base = int(params.bs_log2_base)
    mask = (1 << log2_base) - 1
    half_base = 1 << (log2_base - 1)
    offset = int(numpy.int32(params.offset))

    accum_i32 = numpy.asarray(accum, dtype=numpy.int32)
    key_u64 = numpy.asarray(transformed_key_row, dtype=numpy.uint64)
    if accum_i32.shape != (n_polys, NTT2048_DEGREE):
        raise ValueError(f"Expected accum shape {(n_polys, NTT2048_DEGREE)}, got {accum_i32.shape}")
    expected_key = (n_polys, decomp_len, n_polys, NTT2048_DEGREE)
    if key_u64.shape != expected_key:
        raise ValueError(f"Expected key row shape {expected_key}, got {key_u64.shape}")

    p1, p2 = NTT2048_CRT28_P1, NTT2048_CRT28_P2
    p1_inv_neg = (-pow(p1, -1, 1 << 32)) & 0xFFFFFFFF
    p2_inv_neg = (-pow(p2, -1, 1 << 32)) & 0xFFFFFFFF

    acc1 = [[0] * NTT2048_DEGREE for _ in range(n_polys)]
    acc2 = [[0] * NTT2048_DEGREE for _ in range(n_polys)]
    first = True
    defer_mac = (n_polys * decomp_len <= 8)
    for src_poly in range(n_polys):
        vals = accum_i32[src_poly].astype(numpy.int64)
        for level in range(decomp_len):
            shift = 32 - (level + 1) * log2_base
            digits = (((vals + offset) >> shift) & mask) - half_base
            f1 = crt28_emulate_forward_cpu(digits, p1)
            f2 = crt28_emulate_forward_cpu(digits, p2)
            for dst_poly in range(n_polys):
                krow = key_u64[src_poly, level, dst_poly]
                for idx in range(NTT2048_DEGREE):
                    kv = int(krow[idx])
                    k1 = kv & 0xFFFFFFFF
                    k2 = kv >> 32
                    m1 = _crt28_mont_mul_lazy_cpu(f1[idx], k1, p1, p1_inv_neg)
                    m2 = _crt28_mont_mul_lazy_cpu(f2[idx], k2, p2, p2_inv_neg)
                    if first:
                        acc1[dst_poly][idx] = m1
                        acc2[dst_poly][idx] = m2
                    elif defer_mac:
                        acc1[dst_poly][idx] = _crt28_chk_u32(acc1[dst_poly][idx] + m1)
                        acc2[dst_poly][idx] = _crt28_chk_u32(acc2[dst_poly][idx] + m2)
                    else:
                        acc1[dst_poly][idx] = _crt28_barrett_2p_cpu(acc1[dst_poly][idx] + m1, p1)
                        acc2[dst_poly][idx] = _crt28_barrett_2p_cpu(acc2[dst_poly][idx] + m2, p2)
            first = False

    out = numpy.empty((n_polys, NTT2048_DEGREE), dtype=numpy.int32)
    for dst_poly in range(n_polys):
        if defer_mac:
            red1 = [_crt28_barrett_2p_cpu(v, p1) for v in acc1[dst_poly]]
            red2 = [_crt28_barrett_2p_cpu(v, p2) for v in acc2[dst_poly]]
        else:
            red1 = acc1[dst_poly]
            red2 = acc2[dst_poly]
        r1 = crt28_emulate_inverse_cpu(red1, p1)
        r2 = crt28_emulate_inverse_cpu(red2, p2)
        out[dst_poly] = crt28_recon_i32_cpu(r1, r2)
    return out
