"""Exact CPU emulation of the CRT28 kernels, with range checks for every lazy 32-bit value."""

from __future__ import annotations

import numpy

from veyl_tfhe.nvidia.ntt2048_crt import (
    NTT2048_CRT28_P1,
    NTT2048_CRT28_P2,
    NTT2048_DEGREE,
    primitive_root_4096,
    shoup_precomp,
    _build_single_prime_twiddles,
    validate_crt28_ntt2048_bounds,
)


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
