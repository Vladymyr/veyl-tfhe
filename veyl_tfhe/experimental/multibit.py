"""Experimental multi-bit programmable bootstrapping (PBS) prototype on Torus32.

Research-only module (NOT part of the stable public API). Implements:
- Padded p-ary encoding mu(j) = j / (2p) on Torus32 and phase-error diagnostics
- Negacyclic LUT test-polynomial construction with padding-bit wrap handling
- Research VeylParameters sets for multi-bit PBS
- Batched radix-2^m integer circuits (add, unsigned lt, 8x8 low/full mul)
- Plaintext/mocked evaluator and a small-ring CPU PBS-LUT reference
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Sequence

import numpy

from ..api_low_level import VeylParameters, VeylSecretKey, VeylCloudKey, empty_ciphertext
from ..bootstrap import bootstrap_lut
from ..cuda_env import thread_device as _thread_device
from ..integer import _EvaluatorLuts, split_uint_to_bits
from ..lwe import (
    _noise_count,
    LweSampleArray,
    lwe_add_mul_to,
    lwe_add_to,
    lwe_copy,
    lwe_decrypt,
    lwe_encrypt,
    lwe_noiseless_trivial_constant,
    lwe_sub_mul_to,
    lwe_sub_to,
    stack as lwe_stack,
    )
from ..lwe_cpu import (
    LweDecryptReference,
    LweEncryptReference,
    LweKeyswitchReference,
    MakeLweKeyswitchKeyReference,
    )
from ..numeric_functions import Torus32
from ..numeric_functions_cpu import modulus_switch_phases_reference
from ..tlwe_cpu import TLweExtractLweSamplesReference


_DEN_LOG2 = 2.0 * math.log(2.0)


@dataclass(frozen=True)
class BlockLayout:
    """Message/carry block layout with 1 padding bit on Torus32."""

    name: str
    message_bits: int
    carry_bits: int

    def __post_init__(self):
        if self.message_bits < 1 or self.carry_bits < 1:
            raise ValueError("message_bits and carry_bits must be >= 1")
        if self.message_bits + self.carry_bits > 8:
            raise ValueError("Total plaintext bits must be <= 8 for Torus32 prototype")

    @property
    def total_bits(self) -> int:
        return self.message_bits + self.carry_bits

    @property
    def message_modulus(self) -> int:
        return 1 << self.message_bits

    @property
    def carry_modulus(self) -> int:
        return 1 << self.carry_bits

    @property
    def plaintext_modulus(self) -> int:
        return 1 << self.total_bits

    @property
    def delta_t32(self) -> int:
        return 1 << (31 - self.total_bits)

    @property
    def half_delta_t32(self) -> int:
        return 1 << (30 - self.total_bits)

    @property
    def margin_torus(self) -> float:
        return 2.0 ** (-(self.total_bits + 2))

    @property
    def max_bivariate_l1(self) -> int:
        # Bivariate packing 2^m * x + y has L1 norm 2^m + 1.
        return self.message_modulus + 1


LAYOUT_1_1 = BlockLayout('1_1', 1, 1)
LAYOUT_2_2 = BlockLayout('2_2', 2, 2)
LAYOUT_3_3 = BlockLayout('3_3', 3, 3)

LAYOUTS = {
    '1_1': LAYOUT_1_1,
    '2_2': LAYOUT_2_2,
    '3_3': LAYOUT_3_3,
}


def get_layout(layout: BlockLayout | str) -> BlockLayout:
    if isinstance(layout, BlockLayout):
        return layout
    if isinstance(layout, str) and layout in LAYOUTS:
        return LAYOUTS[layout]
    raise ValueError(f"Unknown block layout {layout!r}; expected one of {tuple(LAYOUTS)}")


def _total_bits(layout_or_bits: BlockLayout | str | int) -> int:
    if isinstance(layout_or_bits, (BlockLayout, str)):
        return get_layout(layout_or_bits).total_bits
    bits = int(layout_or_bits)
    if bits < 1 or bits > 30:
        raise ValueError(f"total_bits must be in [1, 30], got {bits}")
    return bits


# ---------------------------------------------------------------------------
# Padded p-ary encoding, decoding, phase error, and negacyclic LUTs
# ---------------------------------------------------------------------------


def encode_padded_t32(values, layout_or_bits: BlockLayout | str | int) -> numpy.ndarray:
    """Encode integer values j into padded Torus32 phases mu(j) = j / (2 * 2^b)."""
    total_bits = _total_bits(layout_or_bits)
    vals = numpy.asarray(values, dtype=numpy.int64)
    scale = numpy.int64(1 << (31 - total_bits))
    return (vals * scale).astype(numpy.uint32).view(Torus32)


def decode_padded_t32(phases, layout_or_bits: BlockLayout | str | int) -> numpy.ndarray:
    """Decode Torus32 phases into integers in [0, 2*p - 1]; values >= p indicate padding flips."""
    total_bits = _total_bits(layout_or_bits)
    shift = numpy.uint64(31 - total_bits)
    half = numpy.uint64(1 << (30 - total_bits))
    u = (numpy.asarray(phases, dtype=Torus32).view(numpy.uint32).astype(numpy.uint64) + half) & numpy.uint64(0xFFFFFFFF)
    return (u >> shift).astype(numpy.int64)


def phase_error_torus(phases, expected_values, layout_or_bits: BlockLayout | str | int) -> numpy.ndarray:
    """Signed torus phase error in [-0.5, 0.5) relative to expected_values / (2p)."""
    expected_t32 = encode_padded_t32(expected_values, layout_or_bits)
    raw = numpy.asarray(phases, dtype=Torus32).view(numpy.uint32)
    exp = numpy.asarray(expected_t32, dtype=Torus32).view(numpy.uint32)
    with numpy.errstate(over='ignore'):
        diff = (raw - exp).view(numpy.int32)
    return diff.astype(numpy.float64) / float(1 << 32)


def build_lut_polynomial(
        table: Callable[[int], int] | Sequence[int],
        polynomial_degree: int,
        layout_or_bits: BlockLayout | str | int,
        *,
        output_layout_or_bits: BlockLayout | str | int | None = None) -> numpy.ndarray:
    """Construct the negacyclic Torus32 test polynomial for a padded p-ary LUT.

    For input j in [0, p-1] (p = 2^b), its modulus-switched phase lies in
    [j*S - H, j*S + H) mod 2N where S = N / p and H = S / 2.
    Because X^{-r} * v(X) extracts +v[r] for r in [0, N) and -v[r - N] for
    r in [N, 2N), the negative half of the j=0 bin wraps onto [N - H, N) with
    a negated sign: v[N - H : N] = -encode(f(0)).
    """
    in_bits = _total_bits(layout_or_bits)
    out_bits = in_bits if output_layout_or_bits is None else _total_bits(output_layout_or_bits)
    p = 1 << in_bits
    if polynomial_degree < 2 * p or (polynomial_degree & (polynomial_degree - 1)) != 0:
        raise ValueError(
            f"polynomial_degree ({polynomial_degree}) must be a power of two >= 2*p ({2 * p})")

    if callable(table):
        outputs = numpy.asarray([int(table(j)) for j in range(p)], dtype=numpy.int64)
    else:
        outputs = numpy.asarray(table, dtype=numpy.int64)
        if outputs.shape != (p,):
            raise ValueError(f"LUT table must have length {p}, got shape {outputs.shape}")

    encoded = encode_padded_t32(outputs, out_bits)
    box = polynomial_degree // p
    half = box // 2
    poly = numpy.empty(polynomial_degree, dtype=Torus32)

    # j = 0 positive half [0, H)
    poly[:half] = encoded[0]
    # j = 1 .. p-1 full boxes [j*S - H, j*S + H)
    for j in range(1, p):
        start = j * box - half
        poly[start:start + box] = encoded[j]
    # j = 0 negative half wraps to [N - H, N) with negation
    neg_zero = numpy.uint32((0 - int(encoded[0].view(numpy.uint32))) & 0xFFFFFFFF).view(Torus32)
    poly[polynomial_degree - half:] = neg_zero
    return poly


def build_lut_table(
        tables: Sequence[Callable[[int], int] | Sequence[int]],
        polynomial_degree: int,
        layout_or_bits: BlockLayout | str | int) -> numpy.ndarray:
    """Stack multiple LUT test polynomials into a contiguous (K, N) Torus32 array."""
    rows = [build_lut_polynomial(tbl, polynomial_degree, layout_or_bits) for tbl in tables]
    return numpy.ascontiguousarray(numpy.stack(rows, axis=0), dtype=Torus32)


def init_blind_rotate_accumulator_lut_reference(
        bara,
        barb,
        test_vectors,
        output_polynomials: int,
        *,
        lut_indices=None) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Exact NumPy CPU reference matching CUDA ``init_blind_rotate_accumulator_lut``."""
    bara_arr = numpy.asarray(bara, dtype=Torus32)
    barb_arr = numpy.asarray(barb, dtype=Torus32)
    tv_arr = numpy.asarray(test_vectors, dtype=Torus32)
    batch_shape = barb_arr.shape
    batch_len = int(numpy.prod(batch_shape, dtype=numpy.int64)) if batch_shape else 1
    degree = tv_arr.shape[-1]
    power_count = bara_arr.shape[-1]
    bara_flat = bara_arr.reshape(batch_len, power_count)
    barb_flat = barb_arr.reshape(batch_len)

    if lut_indices is not None:
        idx_flat = numpy.asarray(lut_indices, dtype=numpy.int32).reshape(batch_len)
        tv_2d = tv_arr.reshape(-1, degree)
    else:
        idx_flat = None
        if tv_arr.ndim == 1 or (tv_arr.ndim == 2 and tv_arr.shape[0] == 1):
            tv_2d = tv_arr.reshape(1, degree)
        else:
            tv_2d = tv_arr.reshape(batch_len, degree)

    accum = numpy.zeros((batch_len, output_polynomials, degree), dtype=Torus32)
    mod = 2 * degree
    for b in range(batch_len):
        lut = tv_2d[int(idx_flat[b])] if idx_flat is not None else (
            tv_2d[0] if tv_2d.shape[0] == 1 else tv_2d[b])
        lut_u = lut.view(numpy.uint32)
        b_mod = int(barb_flat[b]) & (mod - 1)
        power = (mod - b_mod) & (mod - 1)
        if power < degree:
            out_u = numpy.empty(degree, dtype=numpy.uint32)
            if power > 0:
                out_u[:power] = (numpy.uint32(0) - lut_u[degree - power:degree])
            out_u[power:] = lut_u[:degree - power]
        else:
            shifted = power - degree
            out_u = numpy.empty(degree, dtype=numpy.uint32)
            if shifted > 0:
                out_u[:shifted] = lut_u[degree - shifted:degree]
            out_u[shifted:] = (numpy.uint32(0) - lut_u[:degree - shifted])
        accum[b, output_polynomials - 1, :] = out_u.view(Torus32)

    return accum.reshape(batch_shape + (output_polynomials, degree)), bara_flat.reshape(bara_arr.shape).copy()


def _validate_block_width(bit_width: int, layout: BlockLayout) -> int:
    if isinstance(bit_width, bool) or not isinstance(bit_width, (int, numpy.integer)):
        raise ValueError(f"bit_width must be a positive integer, got {bit_width!r}")
    width = int(bit_width)
    if width < 1:
        raise ValueError(f"bit_width must be >= 1, got {width}")
    if width % layout.message_bits != 0:
        raise ValueError(
            f"bit_width ({width}) must be a multiple of layout.message_bits "
            f"({layout.message_bits}) for layout {layout.name!r}")
    if width > 64:
        raise ValueError(f"bit_width must be <= 64, got {width}")
    return width // layout.message_bits


def split_uint_to_blocks(values, bit_width: int, layout: BlockLayout | str) -> numpy.ndarray:
    """Split unsigned integers into LSB-first radix-2^m blocks in [0, 2^m - 1].

    Raise ``ValueError`` for integers outside ``[0, 2**bit_width)``.
    """
    lay = get_layout(layout)
    num_blocks = _validate_block_width(bit_width, lay)
    bits = split_uint_to_bits(values, bit_width)
    blocks = bits.reshape(bits.shape[:-1] + (num_blocks, lay.message_bits))
    return blocks @ (1 << numpy.arange(lay.message_bits, dtype=numpy.int64))


def combine_blocks_to_uint(blocks, bit_width: int, layout: BlockLayout | str) -> numpy.ndarray:
    """Recombine LSB-first radix-2^m blocks into unsigned integers."""
    lay = get_layout(layout)
    num_blocks = _validate_block_width(bit_width, lay)
    m = lay.message_bits
    arr = numpy.asarray(blocks, dtype=numpy.int64)
    if arr.ndim < 1 or arr.shape[-1] != num_blocks:
        raise ValueError(
            f"Expected {num_blocks} blocks for bit_width={bit_width} and layout {lay.name!r}, "
            f"got shape {arr.shape}")
    dtype = numpy.uint64 if int(bit_width) == 64 else numpy.int64
    shifts = numpy.arange(num_blocks, dtype=dtype) * dtype(m)
    return (arr.astype(dtype) << shifts).sum(axis=-1, dtype=dtype)


# ---------------------------------------------------------------------------
# Candidate research parameter sets, noise model, and kernel dispatch report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MultibitParameterSpec:
    name: str
    layout: BlockLayout
    target_failure_bits: int
    workload: str
    params: VeylParameters
    description: str
    notes: str


def _make_spec(
        name: str,
        layout: BlockLayout,
        target_failure_bits: int,
        workload: str,
        *,
        N: int,
        n: int,
        k: int,
        s_lwe: float,
        s_ring: float,
        l_bs: int,
        r_bs: int,
        h_ks: int,
        description: str,
        notes: str) -> MultibitParameterSpec:
    params = VeylParameters(
        transform_type='NTT',
        security_profile=None,
        lwe_dimension=n,
        tlwe_mask_size=k,
        tlwe_polynomial_degree=N,
        lwe_noise_stddev=s_lwe,
        tlwe_noise_stddev=s_ring,
        bootstrap_decomp_length=l_bs,
        bootstrap_log2_base=r_bs,
        keyswitch_decomp_length=h_ks,
    )
    return MultibitParameterSpec(
        name=name,
        layout=layout,
        target_failure_bits=target_failure_bits,
        workload=workload,
        params=params,
        description=description,
        notes=notes,
    )


RESEARCH_PARAMETERS: dict[str, MultibitParameterSpec] = {
    'w32_1_1_n2048_128': _make_spec(
        'w32_1_1_n2048_128',
        LAYOUT_1_1,
        128,
        'chain_full',
        N=2048,
        n=992,
        k=1,
        s_lwe=1.0124143130077958e-05,
        s_ring=1.1075354320953796e-09,
        l_bs=3,
        r_bs=7,
        h_ks=15,
        description='w32 1_1 N=2048 2^-128 full (n=992, bs 3x7, KS 15)',
        notes='l_bs=3 disables 2048 monolithic/coop2/grouped (requires l_bs=2); uses generic CUDA-graph path.',
    ),
    'w32_1_1_n2048_64': _make_spec(
        'w32_1_1_n2048_64',
        LAYOUT_1_1,
        64,
        'chain_full',
        N=2048,
        n=1024,
        k=1,
        s_lwe=6.4155305118844185e-06,
        s_ring=9.313225746198247e-10,
        l_bs=2,
        r_bs=10,
        h_ks=14,
        description='w32 1_1 N=2048 2^-64 full (n=1024, bs 2x10, KS 14)',
        notes='l_bs=2 engages fast 2048_coop2_fused (b<=8) and 2048_grouped_fused (b>8).',
    ),
    'w32_1_1_n4096_128': _make_spec(
        'w32_1_1_n4096_128',
        LAYOUT_1_1,
        128,
        'chain_full',
        N=4096,
        n=1024,
        k=1,
        s_lwe=6.4155305118844185e-06,
        s_ring=1.1075354320953796e-09,
        l_bs=3,
        r_bs=7,
        h_ks=15,
        description='w32 1_1 N=4096 2^-128 full (n=1024, bs 3x7, KS 15)',
        notes='l_bs=3 at N=4096 engages generic_coop16_4096_fused (small batch) and generic_fused_4096.',
    ),
    'w32_2_2_n4096_64': _make_spec(
        'w32_2_2_n4096_64',
        LAYOUT_2_2,
        64,
        'chain_full',
        N=4096,
        n=1216,
        k=1,
        s_lwe=4.76837158203125e-07,
        s_ring=9.313225746198247e-10,
        l_bs=4,
        r_bs=6,
        h_ks=18,
        description='w32 2_2 N=4096 2^-64 full (n=1216, bs 4x6, KS 18)',
        notes='l_bs=4 disables coop16 (requires l_bs=3); uses generic_fused_4096 (2-kernel fused NTT, CUDA graph).',
    ),
    'w32_2_2_n4096_128_add': _make_spec(
        'w32_2_2_n4096_128_add',
        LAYOUT_2_2,
        128,
        'chain_2x+y',
        N=4096,
        n=1216,
        k=1,
        s_lwe=4.76837158203125e-07,
        s_ring=9.313225746198247e-10,
        l_bs=5,
        r_bs=5,
        h_ks=19,
        description='w32 2_2 N=4096 2^-128 add-only (n=1216, bs 5x5, KS 19)',
        notes='l_bs=5 disables coop16; uses generic_fused_4096. Certified for L1<=3 (add/lt), not L1=5 (mul).',
    ),
    'w32_2_2_n4096_128_full': _make_spec(
        'w32_2_2_n4096_128_full',
        LAYOUT_2_2,
        128,
        'chain_full',
        N=4096,
        n=1280,
        k=1,
        s_lwe=2.0048532849638808e-07,
        s_ring=1.1075354320953796e-09,
        l_bs=9,
        r_bs=3,
        h_ks=19,
        description='w32 2_2 N=4096 2^-128 full (n=1280, bs 9x3, KS 19)',
        notes=(
            'l_bs=9 disables coop16; uses generic_fused_4096. '
            'BSK is 1440 MiB (+1440 MiB prepared copy in fused mode + 381 MiB KSK ~= 3.3 GiB); '
            'set VEYL_NVIDIA_FUSED_LARGE_NTT=0 if tight on 4 GiB VRAM.'
        ),
    ),
}


def make_research_parameters(name: str) -> MultibitParameterSpec:
    if name not in RESEARCH_PARAMETERS:
        raise ValueError(
            f"Unknown multibit parameter preset {name!r}; expected one of {tuple(RESEARCH_PARAMETERS)}")
    return RESEARCH_PARAMETERS[name]


def _tail_log2(margin: float, variance: float) -> float:
    return 1.0 - (margin * margin) / (_DEN_LOG2 * variance)


def _union_log2(a: float, b: float) -> float:
    hi, lo = (a, b) if a >= b else (b, a)
    return min(0.0, hi + math.log2(1.0 + 2.0 ** (lo - hi)))


def multibit_noise_model(params: VeylParameters, layout: BlockLayout | str) -> dict[str, float]:
    """Exact repository Torus32 noise proxy generalized to padded p-ary PBS (PBS->KS)."""
    lay = get_layout(layout)
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    n = params.in_out_params.size
    k = tlwe.mask_size
    N = tlwe.polynomial_degree
    l_bs = tgsw.decomp_length
    r_bs = tgsw.bs_log2_base
    h_ks = params.ks_decomp_length

    u = 2.0 ** -33
    s_l = params.in_out_params.min_noise + u
    s_r = tlwe.min_noise + u
    D = k * N
    eps_bs = 0.0 if l_bs * r_bs == 32 else 2.0 ** (-l_bs * r_bs - 1)
    B = (
        n * (k + 1) * l_bs * N * (2.0 ** (2 * r_bs - 2)) * (s_r * s_r)
        + n * (D + 1) * (eps_bs * eps_bs)
    )
    eff_ks = (h_ks + 1) // 2
    K = D * (eff_ks * (s_l * s_l) + 2.0 ** (-2 * h_ks - 4)) + u * u
    M = (n / 4.0 + 1.0) / (16.0 * N * N)
    V_fresh = s_l * s_l
    V_out = max(V_fresh, B + K)
    return {
        'B': B,
        'K': K,
        'M': M,
        'V_fresh': V_fresh,
        'V_out': V_out,
        'margin': lay.margin_torus,
        'total_bits': float(lay.total_bits),
    }


def pattern_noise_proxy(
        model: dict[str, float],
        *,
        gain_l1: float,
        gain_l2: float,
        is_fresh: bool = False) -> dict[str, float]:
    """Return both squared-L1 and heuristic-L2 pre-PBS, post-MS, and failure proxies."""
    base = model['V_fresh'] if is_fresh else model['V_out']
    M = model['M']
    margin = model['margin']
    v_lwe_l1 = gain_l1 * base
    v_lwe_l2 = gain_l2 * base
    v_ms_l1 = v_lwe_l1 + M
    v_ms_l2 = v_lwe_l2 + M
    p_dec = _tail_log2(margin, model['V_out'])
    return {
        'v_lwe_l1': v_lwe_l1,
        'v_lwe_l2': v_lwe_l2,
        'v_ms_l1': v_ms_l1,
        'v_ms_l2': v_ms_l2,
        'log2_p_br_l1': _tail_log2(margin, v_ms_l1),
        'log2_p_br_l2': _tail_log2(margin, v_ms_l2),
        'log2_p_fail_l1': _union_log2(_tail_log2(margin, v_ms_l1), p_dec),
        'log2_p_fail_l2': _union_log2(_tail_log2(margin, v_ms_l2), p_dec),
    }


def expected_kernel_dispatch(params: VeylParameters) -> dict[str, object]:
    """Predict which NvidiaTGswNTT blind-rotate kernel engages on Turing+ (sm_75, 64 KiB opt-in)."""
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    N = tlwe.polynomial_degree
    k = tlwe.mask_size
    n = params.in_out_params.size
    l_bs = tgsw.decomp_length
    h_ks = params.ks_decomp_length
    specialized = (k + 1 == 2 and l_bs == 2)

    bsk_mib = (8 * n * (k + 1) * l_bs * (k + 1) * N) / float(1 << 20)
    ksk_mib = (k * N * h_ks * ((n + 1) * 4 + 4)) / float(1 << 20)

    if specialized and N == 1024:
        small = '1024_coop2_fused'
        large = '1024_fused'
        prepared_bsk_mib = bsk_mib
        reason = 'specialized k=1, l_bs=2 monolithic/coop2 fused 1024 kernels engage'
    elif specialized and N == 2048:
        small = '2048_coop2_fused (b<=8)'
        large = '2048_grouped_fused (b>8)'
        prepared_bsk_mib = bsk_mib
        reason = 'specialized k=1, l_bs=2 monolithic/coop2/grouped fused 2048 kernels engage'
    elif specialized and N == 4096:
        small = '4096'
        large = '4096'
        prepared_bsk_mib = 0.0
        reason = 'specialized k=1, l_bs=2 monolithic 4096 kernel engages'
    elif N in (4096, 8192):
        prepared_bsk_mib = bsk_mib
        if k + 1 == 2 and l_bs == 3:
            small = f'generic_coop16_{N}_fused (small batch)'
            large = f'generic_fused_{N}'
            reason = f'k=1, l_bs=3 engages coop16_{N}_fused for small batches and generic_fused_{N} otherwise'
        else:
            small = f'generic_fused_{N}'
            large = f'generic_fused_{N}'
            reason = (
                f'l_bs={l_bs} != 3 disables coop16_{N}_fused; uses 2-kernel generic_fused_{N} '
                '(CUDA graph captured) for all batches'
            )
    else:
        small = 'generic'
        large = 'generic'
        prepared_bsk_mib = 0.0
        reason = (
            f'l_bs={l_bs} != 2 disables specialized {N} monolithic/coop2/grouped kernels '
            'and fused large-NTT only targets N in {4096, 8192}; falls back to 4-kernel generic CUDA graph'
        )

    return {
        'N': N,
        'n': n,
        'k': k,
        'l_bs': l_bs,
        'r_bs': tgsw.bs_log2_base,
        'h_ks': h_ks,
        'specialized_accumulate': specialized,
        'small_batch_variant': small,
        'large_batch_variant': large,
        'reason': reason,
        'bsk_mib': round(bsk_mib, 1),
        'prepared_bsk_mib': round(prepared_bsk_mib, 1),
        'ksk_mib': round(ksk_mib, 1),
        'est_total_key_vram_mib': round(bsk_mib + prepared_bsk_mib + ksk_mib, 1),
    }


# ---------------------------------------------------------------------------
# GPU encrypt / decrypt / phase-error helpers
# ---------------------------------------------------------------------------


def encrypt_blocks(
        thr, rng, secret_key: VeylSecretKey, values, layout: BlockLayout | str,
        *, memory_pool=None) -> LweSampleArray:
    """Encrypt an integer array of block values in [0, p-1] under padded p-ary encoding."""
    lay = get_layout(layout)
    vals = numpy.asarray(values, dtype=numpy.int64)
    if numpy.any((vals < 0) | (vals >= lay.plaintext_modulus)):
        raise ValueError(
            f"Block values must be in [0, {lay.plaintext_modulus - 1}] for layout {lay.name}")
    with _thread_device(thr):
        mus = thr.to_device(encode_padded_t32(vals, lay))
        result = empty_ciphertext(thr, secret_key.params, vals.shape, memory_pool=memory_pool)
        lwe_encrypt(thr, rng, result, mus, secret_key.params.in_out_params.min_noise, secret_key.lwe_key)
    return result


def decrypt_phases(thr, secret_key: VeylSecretKey, ciphertext: LweSampleArray) -> numpy.ndarray:
    with _thread_device(thr):
        return lwe_decrypt(thr, ciphertext, secret_key.lwe_key)


def decrypt_blocks(
        thr, secret_key: VeylSecretKey, ciphertext: LweSampleArray,
        layout: BlockLayout | str) -> numpy.ndarray:
    phases = decrypt_phases(thr, secret_key, ciphertext)
    return decode_padded_t32(phases, layout)


def encrypt_uint(
        thr, rng, secret_key: VeylSecretKey, values, bit_width: int, layout: BlockLayout | str,
        *, memory_pool=None) -> LweSampleArray:
    blocks = split_uint_to_blocks(values, bit_width, layout)
    return encrypt_blocks(thr, rng, secret_key, blocks, layout, memory_pool=memory_pool)


def decrypt_uint(
        thr, secret_key: VeylSecretKey, ciphertext: LweSampleArray,
        bit_width: int, layout: BlockLayout | str) -> numpy.ndarray:
    blocks = decrypt_blocks(thr, secret_key, ciphertext, layout)
    return combine_blocks_to_uint(blocks, bit_width, layout)


def summarize_phase_errors(
        phases, expected_values, layout: BlockLayout | str) -> dict[str, object]:
    """Compute phase-error statistics and decryption failure count from raw Torus32 phases."""
    lay = get_layout(layout)
    expected = numpy.asarray(expected_values, dtype=numpy.int64)
    decoded = decode_padded_t32(phases, lay)
    errors = phase_error_torus(phases, expected, lay)
    failures = int(numpy.count_nonzero(decoded != expected))
    padding_flips = int(numpy.count_nonzero(decoded >= lay.plaintext_modulus))
    return {
        'count': int(errors.size),
        'mean': float(errors.mean()),
        'mean_square': float(numpy.mean(errors * errors)),
        'variance': float(numpy.var(errors)),
        'max_abs': float(numpy.max(numpy.abs(errors))) if errors.size else 0.0,
        'failures': failures,
        'padding_flips': padding_flips,
        'decoded': decoded,
        'errors': errors,
    }


def measure_phase_error(
        thr, secret_key: VeylSecretKey, ciphertext: LweSampleArray,
        expected_values, layout: BlockLayout | str) -> dict[str, object]:
    phases = decrypt_phases(thr, secret_key, ciphertext)
    return summarize_phase_errors(phases, expected_values, layout)


def measure_ms_phase_error(
        secret_key: VeylSecretKey,
        ciphertext: LweSampleArray,
        expected_values,
        layout: BlockLayout | str,
        polynomial_degree: int | None = None) -> dict[str, object]:
    """Compute exact post-modulus-switch phase error (includes M) on CPU."""
    lay = get_layout(layout)
    N = (
        secret_key.params.tgsw_params.tlwe_params.polynomial_degree
        if polynomial_degree is None else int(polynomial_degree))
    two_n = 2 * N
    a_host = ciphertext.a.get() if hasattr(ciphertext.a, 'get') else numpy.asarray(ciphertext.a)
    b_host = ciphertext.b.get() if hasattr(ciphertext.b, 'get') else numpy.asarray(ciphertext.b)
    s_host = secret_key.lwe_key.key.get() if hasattr(secret_key.lwe_key.key, 'get') else numpy.asarray(secret_key.lwe_key.key)

    bara, barb = modulus_switch_phases_reference(a_host, b_host, two_n)
    tilde_phi = (
        barb.astype(numpy.int64)
        - (bara.astype(numpy.int64) * s_host.astype(numpy.int64)).sum(axis=-1)
    ) % two_n

    expected = numpy.asarray(expected_values, dtype=numpy.int64)
    p = lay.plaintext_modulus
    box = N // p
    half = box // 2
    expected_center = (expected * box) % two_n
    diff_bins = (tilde_phi - expected_center + N) % two_n - N
    errors = diff_bins.astype(numpy.float64) / float(two_n)
    decoded = ((tilde_phi + half) % two_n) // box
    failures = int(numpy.count_nonzero(decoded != expected))
    return {
        'count': int(errors.size),
        'mean': float(errors.mean()),
        'mean_square': float(numpy.mean(errors * errors)),
        'variance': float(numpy.var(errors)),
        'max_abs': float(numpy.max(numpy.abs(errors))) if errors.size else 0.0,
        'failures': failures,
    }


# ---------------------------------------------------------------------------
# Standard LUT definitions for radix-2^m arithmetic
# ---------------------------------------------------------------------------


def standard_luts(layout: BlockLayout | str) -> dict[str, numpy.ndarray]:
    """Build standard integer LUT output arrays of length p = 2^(m+c)."""
    lay = get_layout(layout)
    M = lay.message_modulus
    p = lay.plaintext_modulus
    js = numpy.arange(p, dtype=numpy.int64)

    def combine_pg(v: int) -> int:
        hi = v // 4
        lo = v % 4
        if hi >= 2:
            return 2
        if hi == 0:
            return 0
        return min(lo, 2)

    luts = {
        'id': js.copy(),
        'msg': js % M,
        'carry': js // M,
        'pg_s1': numpy.where(js >= M, 2, numpy.where(js == M - 1, 1, 0)).astype(numpy.int64),
        'resolve2': (js >= 2).astype(numpy.int64),
        # Bivariate multiplication on packed x = M * a + b (a = x // M, b = x % M)
        'mul_lo': (((js // M) * (js % M)) % M).astype(numpy.int64),
        'mul_hi': (((js // M) * (js % M)) // M).astype(numpy.int64),
    }
    if lay.carry_bits >= 2:
        luts['pg_s4'] = (4 * luts['pg_s1']).astype(numpy.int64)
        luts['resolve3'] = (js >= 6).astype(numpy.int64)
        comb1 = numpy.asarray([combine_pg(int(v)) for v in js], dtype=numpy.int64)
        luts['combine_pg_s1'] = comb1
        luts['combine_pg_s4'] = (4 * comb1).astype(numpy.int64)
    return luts


# ---------------------------------------------------------------------------
# GPU and Plaintext/Mocked Evaluators for radix-2^m circuits
# ---------------------------------------------------------------------------


@dataclass
class PlaintextBlockArray:
    """Tracked plaintext block array for CPU circuit verification (value + L1 noise level)."""

    values: numpy.ndarray
    l1: int

    @property
    def shape(self) -> tuple[int, ...]:
        return self.values.shape


class PlaintextMultibitEvaluator:
    """CPU plaintext/mocked evaluator checking value bounds [0, p-1] and L1 noise budgets."""

    def __init__(self, layout: BlockLayout | str, *, max_l1: int | None = None):
        self.layout = get_layout(layout)
        self.max_l1 = self.layout.max_bivariate_l1 if max_l1 is None else int(max_l1)
        self.luts = standard_luts(self.layout)
        self.reset_stats()

    def reset_stats(self):
        self.stats = {'pbs_calls': 0, 'pbs_per_lane': 0, 'waves': [], 'max_l1_seen': 0}

    def stats_snapshot(self) -> dict[str, object]:
        return {
            'pbs_calls': self.stats['pbs_calls'],
            'pbs_per_lane': self.stats['pbs_per_lane'],
            'waves': list(self.stats['waves']),
            'max_l1_seen': self.stats['max_l1_seen'],
        }

    def encrypt_blocks(self, values) -> PlaintextBlockArray:
        arr = numpy.asarray(values, dtype=numpy.int64)
        if numpy.any((arr < 0) | (arr >= self.layout.plaintext_modulus)):
            raise ValueError("Plaintext block value out of range")
        return PlaintextBlockArray(arr.copy(), l1=1)

    def encrypt_uint(self, values, bit_width: int) -> PlaintextBlockArray:
        return self.encrypt_blocks(split_uint_to_blocks(values, bit_width, self.layout))

    def decrypt_uint(self, ct: PlaintextBlockArray, bit_width: int) -> numpy.ndarray:
        if numpy.any((ct.values < 0) | (ct.values >= self.layout.message_modulus)):
            raise AssertionError(
                f"Dirty output blocks detected (expected < {self.layout.message_modulus}): "
                f"max={ct.values.max()}, min={ct.values.min()}")
        return combine_blocks_to_uint(ct.values, bit_width, self.layout)

    def unpack_blocks(self, ct: PlaintextBlockArray) -> list[PlaintextBlockArray]:
        return [PlaintextBlockArray(ct.values[..., k].copy(), l1=ct.l1) for k in range(ct.values.shape[-1])]

    def pack_blocks(self, blocks: Sequence[PlaintextBlockArray]) -> PlaintextBlockArray:
        vals = numpy.stack([b.values for b in blocks], axis=-1)
        return PlaintextBlockArray(vals, l1=max(b.l1 for b in blocks))

    def trivial_zero(self, batch_shape: tuple[int, ...]) -> PlaintextBlockArray:
        return PlaintextBlockArray(numpy.zeros(batch_shape, dtype=numpy.int64), l1=0)

    def linear_comb(
            self,
            terms: Sequence[tuple[int, PlaintextBlockArray]],
            *,
            constant: int = 0) -> PlaintextBlockArray:
        acc = numpy.full(terms[0][1].shape, int(constant), dtype=numpy.int64)
        l1 = 0
        for coeff, blk in terms:
            acc = acc + int(coeff) * blk.values
            l1 += abs(int(coeff)) * blk.l1
        return PlaintextBlockArray(acc, l1=l1)

    def pbs_wave(self, items: Sequence[tuple[PlaintextBlockArray, str]]) -> list[PlaintextBlockArray]:
        if not items:
            return []
        p = self.layout.plaintext_modulus
        out = []
        for blk, lut_name in items:
            if blk.l1 > self.max_l1:
                raise AssertionError(
                    f"L1 noise budget exceeded before PBS ({lut_name}): l1={blk.l1} > max_l1={self.max_l1}")
            if numpy.any((blk.values < 0) | (blk.values >= p)):
                raise AssertionError(
                    f"Plaintext overflow before PBS ({lut_name}): "
                    f"range=[{int(blk.values.min())}, {int(blk.values.max())}], expected [0, {p - 1}]")
            self.stats['max_l1_seen'] = max(self.stats['max_l1_seen'], blk.l1)
            table = self.luts[lut_name]
            out.append(PlaintextBlockArray(table[blk.values].copy(), l1=1))
        self.stats['pbs_calls'] += 1
        self.stats['pbs_per_lane'] += len(items)
        self.stats['waves'].append(len(items))
        return out


class MultibitEvaluator(_EvaluatorLuts):
    """GPU evaluator executing bounded batches of programmable bootstraps for each LUT wave.

    Tracks per-ciphertext compositional L1 noise budgets separately from
    ``LweSampleArray.current_variances`` (which is key-switch-only
    metadata that omits PBS ring noise and shared-key covariance).
    """

    def __init__(
            self,
            thr,
            cloud_key: VeylCloudKey,
            layout: BlockLayout | str,
            *,
            max_l1: int | None = None,
            memory_pool=None):
        import cupy

        self.thr = thr
        self.cloud_key = cloud_key
        self.params = cloud_key.params
        self.layout = get_layout(layout)
        self.max_l1 = self.layout.max_bivariate_l1 if max_l1 is None else int(max_l1)
        if self.max_l1 < 1:
            raise ValueError(f"max_l1 must be >= 1, got {self.max_l1}")
        self.memory_pool = memory_pool
        self._cupy = cupy

        degree = self.params.tgsw_params.tlwe_params.polynomial_degree
        luts = standard_luts(self.layout)
        self._lut_names = tuple(luts.keys())
        self._lut_index = {name: idx for idx, name in enumerate(self._lut_names)}
        host_table = build_lut_table([luts[name] for name in self._lut_names], degree, self.layout)
        self._upload_luts(host_table)
        self.reset_stats()

    def reset_stats(self):
        self.stats = {'pbs_calls': 0, 'pbs_per_lane': 0, 'waves': [], 'max_l1_seen': 0}

    def stats_snapshot(self) -> dict[str, object]:
        return {
            'pbs_calls': self.stats['pbs_calls'],
            'pbs_per_lane': self.stats['pbs_per_lane'],
            'waves': list(self.stats['waves']),
            'max_l1_seen': self.stats['max_l1_seen'],
        }

    @staticmethod
    def _get_l1(ct: LweSampleArray) -> int:
        count = _noise_count(ct)
        return 1 if count is None else int(count)

    @staticmethod
    def _set_l1(ct: LweSampleArray, l1: int) -> LweSampleArray:
        ct._multibit_l1 = int(l1)
        return ct

    @classmethod
    def _set_written_l1(cls, dest: LweSampleArray):
        """Set the count of a bootstrap output. An owner with other elements keeps a higher count."""
        size = dest.b.size
        while dest is not None:
            cls._set_l1(dest, 1 if dest.b.size == size else max(1, cls._get_l1(dest)))
            dest = getattr(dest, '_owner', None)

    def _check_l1_budget(self, ct: LweSampleArray, label: str) -> int:
        l1 = self._get_l1(ct)
        if l1 > self.max_l1:
            raise ValueError(
                f"L1 noise budget exceeded before PBS ({label}): l1={l1} > max_l1={self.max_l1}")
        self.stats['max_l1_seen'] = max(self.stats['max_l1_seen'], l1)
        return l1

    def bootstrap_single(
            self,
            ciphertext: LweSampleArray,
            lut: str | numpy.ndarray,
            *,
            dest: LweSampleArray | None = None,
            no_keyswitch: bool = False) -> LweSampleArray:
        """Run a single batched programmable bootstrap with a named or custom LUT polynomial."""
        label = lut if isinstance(lut, str) else 'custom'
        self._check_l1_budget(ciphertext, label)
        with _thread_device(self.thr):
            if dest is None:
                out_params = (
                    self.params.tgsw_params.tlwe_params.extracted_lweparams
                    if no_keyswitch else self.params.in_out_params)
                dest = LweSampleArray.empty(self.thr, out_params, ciphertext.shape, memory_pool=self.memory_pool)
            if isinstance(lut, str):
                self._ensure_lut_ready(getattr(self, '_lut_table_entry', None))
                tv = self._device_luts[lut]
            else:
                tv = self._cupy.asarray(lut, dtype=self._cupy.int32)
            bootstrap_lut(
                self.thr, dest, self.cloud_key.bootstrap_key, self.cloud_key.keyswitch_key,
                tv, ciphertext, no_keyswitch=no_keyswitch, memory_pool=self.memory_pool)
        self._set_written_l1(dest)
        self.stats['pbs_calls'] += 1
        self.stats['pbs_per_lane'] += 1
        self.stats['waves'].append(1)
        return dest

    def unpack_blocks(self, ct: LweSampleArray) -> list[LweSampleArray]:
        # Index the batch axes only: Ellipsis would select a mask coefficient.
        l1 = self._get_l1(ct)
        lead = (slice(None),) * (len(ct.shape) - 1)
        return [self._set_l1(ct[lead + (k,)], l1) for k in range(ct.shape[-1])]

    def pack_blocks(self, blocks: Sequence[LweSampleArray]) -> LweSampleArray:
        with _thread_device(self.thr):
            out = lwe_stack(blocks, axis=-1, xp=self._cupy)
        return self._set_l1(out, max(self._get_l1(b) for b in blocks))

    def trivial_zero(self, batch_shape: tuple[int, ...]) -> LweSampleArray:
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, batch_shape, memory_pool=self.memory_pool)
            lwe_noiseless_trivial_constant(self.thr, out, Torus32(0))
        return self._set_l1(out, 0)

    def linear_comb(
            self,
            terms: Sequence[tuple[int, LweSampleArray]],
            *,
            constant: int = 0) -> LweSampleArray:
        shape = terms[0][1].shape
        with _thread_device(self.thr):
            out = empty_ciphertext(self.thr, self.params, shape, memory_pool=self.memory_pool)
            start_idx = 0
            if constant != 0:
                const_t32 = encode_padded_t32(int(constant), self.layout)
                lwe_noiseless_trivial_constant(self.thr, out, Torus32(int(const_t32)))
            else:
                coeff0, src0 = terms[0]
                if coeff0 == 1:
                    lwe_copy(self.thr, out, src0)
                    start_idx = 1
                else:
                    lwe_noiseless_trivial_constant(self.thr, out, Torus32(0))

            for coeff, src in terms[start_idx:]:
                if coeff == 1:
                    lwe_add_to(self.thr, out, src)
                elif coeff == -1:
                    lwe_sub_to(self.thr, out, src)
                elif coeff > 0:
                    lwe_add_mul_to(self.thr, out, int(coeff), src)
                elif coeff < 0:
                    lwe_sub_mul_to(self.thr, out, int(-coeff), src)
        l1 = sum(abs(int(coeff)) * self._get_l1(src) for coeff, src in terms)
        return self._set_l1(out, l1)

    def pbs_wave(self, items: Sequence[tuple[LweSampleArray, str]]) -> list[LweSampleArray]:
        if not items:
            return []
        for src, name in items:
            self._check_l1_budget(src, name)
        return [self._set_l1(out, 1) for out in self._bootstrap_wave(items)]


# ---------------------------------------------------------------------------
# Radix-2^m integer circuits: add, unsigned lt, 8x8 low/full multiply
# ---------------------------------------------------------------------------


def _add_blocks_ripple(ev, a_blocks, b_blocks):
    K = len(a_blocks)
    sums = [ev.linear_comb([(1, a_blocks[i]), (1, b_blocks[i])]) for i in range(K)]
    if K == 1:
        return ev.pbs_wave([(sums[0], 'msg')])

    r0, carry = ev.pbs_wave([(sums[0], 'msg'), (sums[0], 'carry')])
    out = [r0]
    for i in range(1, K - 1):
        t_i = ev.linear_comb([(1, sums[i]), (1, carry)])
        r_i, carry = ev.pbs_wave([(t_i, 'msg'), (t_i, 'carry')])
        out.append(r_i)
    t_last = ev.linear_comb([(1, sums[K - 1]), (1, carry)])
    (r_last,) = ev.pbs_wave([(t_last, 'msg')])
    out.append(r_last)
    return out


def _add_blocks_parallel(ev, a_blocks, b_blocks):
    K = len(a_blocks)
    if ev.layout.carry_bits < 2 or K not in (4, 8):
        return _add_blocks_ripple(ev, a_blocks, b_blocks)

    s = [ev.linear_comb([(1, a_blocks[i]), (1, b_blocks[i])]) for i in range(K)]
    if K == 4:
        # 3 waves [7, 2, 3], max L1 = 3.
        r0, c1, m1, g1, m2, g2, m3 = ev.pbs_wave([
            (s[0], 'msg'), (s[0], 'carry'),
            (s[1], 'msg'), (s[1], 'pg_s1'),
            (s[2], 'msg'), (s[2], 'pg_s4'),
            (s[3], 'msg'),
        ])
        c2, c3 = ev.pbs_wave([
            (ev.linear_comb([(1, g1), (1, c1)]), 'resolve2'),
            (ev.linear_comb([(1, g2), (1, g1), (1, c1)]), 'resolve3'),
        ])
        r1, r2, r3 = ev.pbs_wave([
            (ev.linear_comb([(1, m1), (1, c1)]), 'msg'),
            (ev.linear_comb([(1, m2), (1, c2)]), 'msg'),
            (ev.linear_comb([(1, m3), (1, c3)]), 'msg'),
        ])
        return [r0, r1, r2, r3]

    # K == 8: 4 waves [16, 4, 4, 7], max L1 = 3.
    (
        r0, c1,
        m1, m2, m3, m4, m5, m6, m7,
        g1, g2, g3, g4, g5_1, g5_4, g6,
    ) = ev.pbs_wave([
        (s[0], 'msg'), (s[0], 'carry'),
        (s[1], 'msg'), (s[2], 'msg'), (s[3], 'msg'), (s[4], 'msg'),
        (s[5], 'msg'), (s[6], 'msg'), (s[7], 'msg'),
        (s[1], 'pg_s1'), (s[2], 'pg_s4'), (s[3], 'pg_s1'), (s[4], 'pg_s4'),
        (s[5], 'pg_s1'), (s[5], 'pg_s4'), (s[6], 'pg_s4'),
    ])
    c2, c3, g43_1, g65_4 = ev.pbs_wave([
        (ev.linear_comb([(1, g1), (1, c1)]), 'resolve2'),
        (ev.linear_comb([(1, g2), (1, g1), (1, c1)]), 'resolve3'),
        (ev.linear_comb([(1, g4), (1, g3)]), 'combine_pg_s1'),
        (ev.linear_comb([(1, g6), (1, g5_1)]), 'combine_pg_s4'),
    ])
    c4, c5, c6, c7 = ev.pbs_wave([
        (ev.linear_comb([(1, g3), (1, c3)]), 'resolve2'),
        (ev.linear_comb([(1, g43_1), (1, c3)]), 'resolve2'),
        (ev.linear_comb([(1, g5_4), (1, g43_1), (1, c3)]), 'resolve3'),
        (ev.linear_comb([(1, g65_4), (1, g43_1), (1, c3)]), 'resolve3'),
    ])
    r1, r2, r3, r4, r5, r6, r7 = ev.pbs_wave([
        (ev.linear_comb([(1, m1), (1, c1)]), 'msg'),
        (ev.linear_comb([(1, m2), (1, c2)]), 'msg'),
        (ev.linear_comb([(1, m3), (1, c3)]), 'msg'),
        (ev.linear_comb([(1, m4), (1, c4)]), 'msg'),
        (ev.linear_comb([(1, m5), (1, c5)]), 'msg'),
        (ev.linear_comb([(1, m6), (1, c6)]), 'msg'),
        (ev.linear_comb([(1, m7), (1, c7)]), 'msg'),
    ])
    return [r0, r1, r2, r3, r4, r5, r6, r7]


def add_uint(ev, a, b, *, mode: str = 'auto'):
    """Modular unsigned addition on radix-2^m block ciphertexts of shape (..., K)."""
    a_blocks = ev.unpack_blocks(a)
    b_blocks = ev.unpack_blocks(b)
    if len(a_blocks) != len(b_blocks):
        raise ValueError(f"Mismatched block counts: {len(a_blocks)} vs {len(b_blocks)}")
    K = len(a_blocks)
    batch_shape = a_blocks[0].shape
    lanes = int(numpy.prod(batch_shape, dtype=numpy.int64)) if batch_shape else 1

    if mode == 'auto':
        use_parallel = (ev.layout.carry_bits >= 2 and K in (4, 8) and lanes <= 4)
    elif mode == 'parallel':
        use_parallel = True
    elif mode == 'ripple':
        use_parallel = False
    else:
        raise ValueError(f"Unknown add mode {mode!r}; expected 'auto', 'ripple', or 'parallel'")

    out_blocks = (
        _add_blocks_parallel(ev, a_blocks, b_blocks)
        if use_parallel else _add_blocks_ripple(ev, a_blocks, b_blocks))
    return ev.pack_blocks(out_blocks)


def _plan_cmp_scales(num_states: int) -> list[int]:
    """Compute required scale (1 or 4) for each state entering the parallel comparison tree."""
    if num_states <= 0:
        return []
    if num_states == 1:
        return [1]
    scales = [1, 4]  # consumed by resolve3(s1[4] + s0[1] + r)
    rem = num_states - 2
    pair_count = rem // 2
    for _ in range(pair_count):
        scales.extend([1, 4])  # consumed by combine_pg(hi[4] + lo[1])
    if rem % 2 == 1:
        # Carried unchanged to the next level; match the last slot's required scale there.
        next_scales = _plan_cmp_scales(pair_count + 1)
        scales.append(next_scales[-1])
    return scales


def lt_uint(ev, a, b):
    """Unsigned strict comparison (a < b), returning a single block in {0, 1}."""
    a_blocks = ev.unpack_blocks(a)
    b_blocks = ev.unpack_blocks(b)
    if len(a_blocks) != len(b_blocks):
        raise ValueError(f"Mismatched block counts: {len(a_blocks)} vs {len(b_blocks)}")
    K = len(a_blocks)
    M = ev.layout.message_modulus

    if ev.layout.carry_bits == 1:
        # For 1_1 (m=1, c=1): u_i = b_i - a_i + r + 1 in [0, 3], max L1 = 3, K waves of 1 PBS.
        u0 = ev.linear_comb([(1, b_blocks[0]), (-1, a_blocks[0])], constant=1)
        (r,) = ev.pbs_wave([(u0, 'resolve2')])
        for i in range(1, K):
            u_i = ev.linear_comb([(1, b_blocks[i]), (-1, a_blocks[i]), (1, r)], constant=1)
            (r,) = ev.pbs_wave([(u_i, 'resolve2')])
        return r

    # General c >= 2 (e.g. 2_2): z_i = b_i - a_i + (M - 1) in [0, 2M - 2] (L1 = 2).
    z = [ev.linear_comb([(1, b_blocks[i]), (-1, a_blocks[i])], constant=M - 1) for i in range(K)]
    if K == 1:
        (r,) = ev.pbs_wave([(z[0], 'carry')])
        return r

    scales = _plan_cmp_scales(K - 1)
    wave1 = [(z[0], 'carry')] + [
        (z[i + 1], 'pg_s4' if scales[i] == 4 else 'pg_s1') for i in range(K - 1)
    ]
    res1 = ev.pbs_wave(wave1)
    r = res1[0]
    states = list(res1[1:])

    while states:
        L = len(states)
        if L == 1:
            (r,) = ev.pbs_wave([(ev.linear_comb([(1, states[0]), (1, r)]), 'resolve2')])
            break

        rem = L - 2
        pair_count = rem // 2
        next_len = pair_count + (rem % 2)
        next_scales = _plan_cmp_scales(next_len)

        wave_items = [(ev.linear_comb([(1, states[1]), (1, states[0]), (1, r)]), 'resolve3')]
        for p_idx in range(pair_count):
            lo_s = states[2 + 2 * p_idx]
            hi_s = states[2 + 2 * p_idx + 1]
            lut_name = 'combine_pg_s4' if next_scales[p_idx] == 4 else 'combine_pg_s1'
            wave_items.append((ev.linear_comb([(1, hi_s), (1, lo_s)]), lut_name))
        wave_out = ev.pbs_wave(wave_items)
        r = wave_out[0]
        new_states = list(wave_out[1:])
        if rem % 2 == 1:
            new_states.append(states[-1])
        states = new_states

    return r


def mul_uint(ev, a, b, *, full: bool = False, add_mode: str = 'auto'):
    """Schoolbook unsigned multiplication on radix-2^m blocks (low K blocks or full 2K blocks).

    ``decrypt_uint`` decodes at most 64 bits of the result.
    """
    a_blocks = ev.unpack_blocks(a)
    b_blocks = ev.unpack_blocks(b)
    if len(a_blocks) != len(b_blocks):
        raise ValueError(f"Mismatched block counts: {len(a_blocks)} vs {len(b_blocks)}")
    K = len(a_blocks)
    M = ev.layout.message_modulus
    p = ev.layout.plaintext_modulus
    max_l1 = ev.layout.max_bivariate_l1
    batch_shape = a_blocks[0].shape
    out_blocks = 2 * K if full else K

    # Wave 1: all bivariate partial products in one batched PBS call.
    wave1_items = []
    wave1_meta = []  # (target_col, max_val)
    max_hi = ((M - 1) * (M - 1)) // M
    for i in range(K):
        for j in range(K):
            need_lo = (i + j) < out_blocks
            need_hi = (max_hi > 0) and ((i + j + 1) < out_blocks)
            if not (need_lo or need_hi):
                continue
            packed = ev.linear_comb([(M, a_blocks[i]), (1, b_blocks[j])])
            if need_lo:
                wave1_items.append((packed, 'mul_lo'))
                wave1_meta.append((i + j, M - 1))
            if need_hi:
                wave1_items.append((packed, 'mul_hi'))
                wave1_meta.append((i + j + 1, max_hi))

    wave1_out = ev.pbs_wave(wave1_items)
    cols: list[list[tuple[object, int]]] = [[] for _ in range(out_blocks)]
    for ct, (col_idx, max_val) in zip(wave1_out, wave1_meta):
        cols[col_idx].append((ct, max_val))

    # Iterative carry-save column compression until every column has height <= 2.
    while any(len(col) > 2 for col in cols):
        wave_items = []
        wave_meta = []  # (target_col, max_val)
        next_cols: list[list[tuple[object, int]]] = [[] for _ in range(out_blocks)]

        for col_idx, col in enumerate(cols):
            if len(col) <= 1:
                next_cols[col_idx].extend(col)
                continue

            pos = 0
            n_items = len(col)
            while pos < n_items:
                if n_items - pos == 1:
                    next_cols[col_idx].append(col[pos])
                    pos += 1
                    break
                # Greedily take a chunk respecting both len <= max_l1 and sum(max_val) <= p - 1.
                chunk = []
                val_sum = 0
                while pos < n_items and len(chunk) < max_l1:
                    item_ct, item_mv = col[pos]
                    if val_sum + item_mv >= p:
                        break
                    chunk.append((item_ct, item_mv))
                    val_sum += item_mv
                    pos += 1
                if len(chunk) == 1:
                    next_cols[col_idx].append(chunk[0])
                    continue

                summed = ev.linear_comb([(1, ct) for ct, _ in chunk])
                wave_items.append((summed, 'msg'))
                wave_meta.append((col_idx, min(M - 1, val_sum)))
                if val_sum >= M and col_idx + 1 < out_blocks:
                    wave_items.append((summed, 'carry'))
                    wave_meta.append((col_idx + 1, val_sum // M))

        wave_out = ev.pbs_wave(wave_items)
        for ct, (col_idx, max_val) in zip(wave_out, wave_meta):
            next_cols[col_idx].append((ct, max_val))
        cols = next_cols

    # Finalize remaining columns of height <= 2 with a single addition over the dirty suffix.
    first_dirty = next((i for i, col in enumerate(cols) if len(col) > 1), None)
    if first_dirty is None:
        return ev.pack_blocks([
            col[0][0] if col else ev.trivial_zero(batch_shape) for col in cols])

    prefix = [cols[i][0][0] for i in range(first_dirty)]
    row_a = []
    row_b = []
    zero_blk = None
    for i in range(first_dirty, out_blocks):
        if len(cols[i]) == 2:
            row_a.append(cols[i][0][0])
            row_b.append(cols[i][1][0])
        elif len(cols[i]) == 1:
            row_a.append(cols[i][0][0])
            if zero_blk is None:
                zero_blk = ev.trivial_zero(batch_shape)
            row_b.append(zero_blk)
        else:
            if zero_blk is None:
                zero_blk = ev.trivial_zero(batch_shape)
            row_a.append(zero_blk)
            row_b.append(zero_blk)

    tail = add_uint(ev, ev.pack_blocks(row_a), ev.pack_blocks(row_b), mode=add_mode)
    return ev.pack_blocks(prefix + ev.unpack_blocks(tail))


# ---------------------------------------------------------------------------
# Small-ring CPU PBS-LUT reference (pure NumPy, exact mod (X^N + 1) and 2^32)
# ---------------------------------------------------------------------------


def _negacyclic_poly_mul_mod32(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray:
    """Exact negacyclic polynomial multiplication in Z_{2^32}[X]/(X^N + 1) for small N."""
    N = a.shape[-1]
    a64 = numpy.asarray(a, dtype=numpy.int64)
    b64 = numpy.asarray(b, dtype=numpy.int64)
    out = numpy.zeros(numpy.broadcast_shapes(a64.shape, b64.shape), dtype=numpy.int64)
    for j in range(N):
        bj = b64[..., j:j + 1]
        if j == 0:
            out += a64 * bj
        else:
            out[..., j:] += a64[..., :N - j] * bj
            out[..., :j] -= a64[..., N - j:] * bj
    return out.astype(numpy.uint32).view(Torus32)


def _negacyclic_shift_poly(poly: numpy.ndarray, powers: numpy.ndarray, *, minus_one: bool = False) -> numpy.ndarray:
    """Multiply poly by X^power (or X^power - 1) mod (X^N + 1)."""
    N = poly.shape[-1]
    mod = 2 * N
    out = numpy.empty_like(poly)
    for idx in numpy.ndindex(powers.shape):
        p = int(powers[idx]) % mod
        src = poly[idx]
        if p < N:
            dst = numpy.empty_like(src)
            if p > 0:
                dst[..., :p] = (numpy.uint32(0) - src[..., N - p:].view(numpy.uint32)).view(Torus32)
            dst[..., p:] = src[..., :N - p]
        else:
            s = p - N
            dst = numpy.empty_like(src)
            if s > 0:
                dst[..., :s] = src[..., N - s:]
            dst[..., s:] = (numpy.uint32(0) - src[..., :N - s].view(numpy.uint32)).view(Torus32)
        if minus_one:
            dst = (dst.view(numpy.uint32) - src.view(numpy.uint32)).view(Torus32)
        out[idx] = dst
    return out


def cpu_pbs_lut_reference(
        params: VeylParameters,
        messages_t32: numpy.ndarray,
        test_vectors: numpy.ndarray,
        *,
        lut_indices: numpy.ndarray | None = None,
        seed: int = 12345) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Self-contained CPU reference of encrypt -> PBS-LUT -> extract -> KS -> decrypt.

    Intended for small-ring CPU verification (e.g. N=64, n=16) without a GPU.
    Returns ``(decrypted_phases_t32, raw_lwe_key)``.
    """
    rng = numpy.random.default_rng(seed)
    in_params = params.in_out_params
    tgsw_params = params.tgsw_params
    tlwe_params = tgsw_params.tlwe_params
    n = in_params.size
    k = tlwe_params.mask_size
    N = tlwe_params.polynomial_degree
    l_bs = tgsw_params.decomp_length
    r_bs = tgsw_params.bs_log2_base
    h_ks = params.ks_decomp_length

    lwe_key = rng.integers(0, 2, size=(n,), dtype=numpy.int32)
    tlwe_key = rng.integers(0, 2, size=(k, N), dtype=numpy.int32)
    extracted_key = tlwe_key.ravel()

    # Build TGSW bootstrap key encrypting lwe_key[i] under tlwe_key.
    bk = numpy.zeros((n, k + 1, l_bs, k + 1, N), dtype=Torus32)
    u32_min, u32_max = -(1 << 31), (1 << 31)
    for row in range(n):
        mask = rng.integers(u32_min, u32_max, size=(k + 1, l_bs, k, N), dtype=numpy.int64).astype(Torus32)
        err = numpy.rint(rng.normal(0.0, tlwe_params.min_noise, size=(k + 1, l_bs, N)) * (1 << 32)).astype(numpy.int64)
        body = err.copy()
        for m_idx in range(k):
            prod = _negacyclic_poly_mul_mod32(mask[:, :, m_idx, :], tlwe_key[m_idx][None, None, :])
            body += prod.astype(numpy.int64)
        bk[row, :, :, :k, :] = mask
        bk[row, :, :, k, :] = body.astype(numpy.uint32).view(Torus32)
        if lwe_key[row]:
            for m_idx in range(k + 1):
                bk[row, m_idx, :, m_idx, 0] = (
                    bk[row, m_idx, :, m_idx, 0].astype(numpy.int64)
                    + tgsw_params.base_powers.astype(numpy.int64)
                ).astype(numpy.uint32).view(Torus32)

    # Build centered-NAF keyswitch key from extracted_key -> lwe_key.
    ks_a = numpy.empty((k * N, h_ks, n), dtype=Torus32)
    ks_b = numpy.empty((k * N, h_ks), dtype=Torus32)
    ks_cv = numpy.empty((k * N, h_ks), dtype=numpy.float32)
    ks_noises_a = rng.integers(u32_min, u32_max, size=(k * N, h_ks, n), dtype=numpy.int64).astype(Torus32)
    ks_noises_b = numpy.rint(rng.normal(0.0, in_params.min_noise, size=(k * N, h_ks)) * (1 << 32)).astype(numpy.int64).astype(Torus32)
    MakeLweKeyswitchKeyReference(k * N, n, h_ks, in_params.min_noise)(
        ks_a, ks_b, ks_cv, extracted_key, lwe_key, ks_noises_a, ks_noises_b)

    # Encrypt input LWE samples.
    msgs = numpy.asarray(messages_t32, dtype=Torus32)
    batch_shape = msgs.shape
    in_a = numpy.empty(batch_shape + (n,), dtype=Torus32)
    in_b = numpy.empty(batch_shape, dtype=Torus32)
    in_cv = numpy.empty(batch_shape, dtype=numpy.float32)
    enc_noises_a = rng.integers(u32_min, u32_max, size=batch_shape + (n,), dtype=numpy.int64).astype(Torus32)
    enc_noises_b = numpy.rint(rng.normal(0.0, in_params.min_noise, size=batch_shape) * (1 << 32)).astype(numpy.int64).astype(Torus32)
    LweEncryptReference(batch_shape, n, in_params.min_noise)(
        in_a, in_b, in_cv, msgs, lwe_key, enc_noises_a, enc_noises_b)

    # Modulus switch + direct LUT accumulator init.
    bara, barb = modulus_switch_phases_reference(in_a, in_b, 2 * N)
    accum, _ = init_blind_rotate_accumulator_lut_reference(
        bara, barb, test_vectors, k + 1, lut_indices=lut_indices)

    # Blind rotation: acc += GSW_i (*) ((X^{bara_i} - 1) * acc)
    mask_mod = (1 << r_bs) - 1
    half_bg = 1 << (r_bs - 1)
    offset = int(tgsw_params.offset)
    shifts = numpy.array([32 - p_idx * r_bs for p_idx in range(1, l_bs + 1)], dtype=numpy.int64)

    for step in range(n):
        shifted_delta = _negacyclic_shift_poly(accum, bara[..., step], minus_one=True)
        # Decompose shifted_delta: shape (..., k+1, l_bs, N)
        biased = (shifted_delta.astype(numpy.int64) + offset).astype(numpy.uint32).view(numpy.int32)
        decomp = (((biased[..., None, :].astype(numpy.int64) >> shifts[None, :, None]) & mask_mod) - half_bg).astype(Torus32)
        # External product accumulate into delta_acc
        delta_acc = numpy.zeros_like(accum, dtype=numpy.int64)
        for in_poly in range(k + 1):
            for level in range(l_bs):
                digit_poly = decomp[..., in_poly, level, :]
                for out_poly in range(k + 1):
                    prod = _negacyclic_poly_mul_mod32(digit_poly, bk[step, in_poly, level, out_poly])
                    delta_acc[..., out_poly, :] += prod.astype(numpy.int64)
        accum = (accum.astype(numpy.int64) + delta_acc).astype(numpy.uint32).view(Torus32)

    # Sample extract + centered-NAF keyswitch.
    ext_a = numpy.empty(batch_shape + (k * N,), dtype=Torus32)
    ext_b = numpy.empty(batch_shape, dtype=Torus32)
    TLweExtractLweSamplesReference(tlwe_params, batch_shape)(ext_a, ext_b, accum)

    out_a = numpy.empty(batch_shape + (n,), dtype=Torus32)
    out_b = numpy.empty(batch_shape, dtype=Torus32)
    out_cv = numpy.empty(batch_shape, dtype=numpy.float32)
    LweKeyswitchReference(None, k * N, n, h_ks)(
        out_a, out_b, out_cv, ks_a, ks_b, ks_cv, ext_a, ext_b)

    out_phases = numpy.empty(batch_shape, dtype=Torus32)
    LweDecryptReference(batch_shape, n)(out_phases, out_a, out_b, lwe_key)
    return out_phases, lwe_key
