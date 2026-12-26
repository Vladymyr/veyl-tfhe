#!/usr/bin/env python3
"""Compute a conditional noise budget for the implemented Boolean gate flow."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path

import numpy

import veyl_tfhe
from veyl_tfhe import integer

try:
    from .estimate_security import export_parameters
except ImportError:
    from estimate_security import export_parameters


def _union_log2(a, b):
    hi, lo = (a, b) if a >= b else (b, a)
    return min(0.0, hi + math.log2(1.0 + 2.0**(lo - hi)))


class TraceEvaluator(integer.PlaintextSignedEvaluator):
    """Exact evaluator that records each bootstrap as ``(centers, l1_norm, radius, LUT, outputs)``.

    It also checks that the LUT gives the output of the center in every bin closer to the
    center than the decision radius. The noise model assumes this.
    """

    def __init__(self, polynomial_degree=2048):
        super().__init__(polynomial_degree)
        self.trace = []
        self._checked = set()

    def pbs_wave(self, items):
        outputs = super().pbs_wave(items)
        for (expr, lut), output in zip(items, outputs):
            radius = (min(expr.decision_radius, self.signed_radius)
                      if lut.startswith('parity') else expr.decision_radius)
            for center in numpy.unique(expr.data).tolist():
                self._check_bins(center, lut, radius)
            self.trace.append((expr.data, expr.l1_norm, radius, lut, output.data))
        return outputs

    def _check_bins(self, center, lut, radius):
        if (center, lut, radius) in self._checked:
            return
        self._checked.add((center, lut, radius))
        degree = self.polynomial_degree
        position = center / 2**32 * 2 * degree
        reach = radius * 2 * degree
        bins = numpy.arange(math.floor(position - reach) + 1, math.ceil(position + reach)) % (2 * degree)
        values = self._luts[lut][bins % degree].astype(numpy.int64) * numpy.where(bins < degree, 1, -1)
        if not (values == values[0]).all():
            raise ValueError(f'{lut} changes within {radius} of the phase {center}')

    def classes(self):
        """Count the bootstraps for each pair of L1 norm and decision radius."""
        return Counter((l1_norm, radius) for _, l1_norm, radius, _, _ in self.trace)


def mixed_forms(ev, s, b, m):
    """Three-bit signed-encoding, Boolean and Boolean MUX inputs, all unsigned."""
    zeros = numpy.zeros(s.batch_shape, dtype=numpy.int64)
    s0 = integer.constant(ev, zeros, 3)
    b0 = integer.constant(ev, zeros, 3, encoding='boolean')
    mixed = integer.add(ev, s, b, output_encoding='boolean')
    return [
        integer.add(ev, s0, s0), integer.add(ev, b0, b0), integer.add(ev, s0, b0),
        integer.add(ev, s0, b), integer.add(ev, b0, b), integer.maximum(ev, s0, b0),
        integer.eq(ev, b0, m), integer.bitwise_and(ev, b, m), integer.eq(ev, b, m),
        integer.to_encoding(ev, b, 'signed'), integer.to_encoding(ev, s, 'boolean'), mixed, integer.add(ev, mixed, s), mixed]


def batched_forms(ev, *args):
    batch = ev.batch()
    return batch.run(*mixed_forms(batch, *args))


@lru_cache(maxsize=None)
def trace_operations(degree):
    """Return the bootstraps of integer operations by L1 norm and radius, from the circuits."""
    rng = numpy.random.default_rng(2026)

    def number(ev, width, signed=False, shape=(), encoding='signed', l1_norm=1):
        half = 1 << (width - 1)
        low = -half if signed else 0
        x = ev.encrypt_integer(
            rng.integers(low, low + 2 * half, (256, *shape)), width, signed=signed, encoding=encoding)
        x.l1_norm = l1_norm
        return x

    def pair(op, width, first=None, second=None, **kwargs):
        return lambda ev: op(ev, number(ev, width, **(first or {})), number(ev, width, **(second or {})), **kwargs)

    def one(op, width, *args, signed=False, shape=(), **kwargs):
        return lambda ev: op(ev, number(ev, width, signed, shape), *args, **kwargs)

    def square(ev):
        x = number(ev, 8, signed=True)
        return integer.mul(ev, x, x, full=True)

    def lookup(width):
        table = [12, 5, 0, 200, 255, 3, 3, 77, 128, 9, 31, 64, 1, 254, 100, 17]
        return lambda ev: integer.lookup(ev, table, number(ev, width))

    signed, mux = {'signed': True}, {'encoding': 'boolean', 'l1_norm': 2}
    def forms(ev, fn):
        return fn(ev, number(ev, 3), number(ev, 3, encoding='boolean'), number(ev, 3, **mux))

    def metadata(ev):
        # Exercise additional accepted L1 counts without claiming real MUX measurements.
        s = number(ev, 2, l1_norm=2)
        b = number(ev, 2, encoding='boolean')
        zero = integer.constant(ev, numpy.zeros(s.batch_shape, dtype=numpy.int64), 2, encoding='boolean')
        return [integer.eq(ev, s, zero), integer.eq(ev, s, b),
                integer.eq(ev, number(ev, 2, l1_norm=3), zero)]

    operations = {
        'mixed_forms': lambda ev: forms(ev, mixed_forms),
        'batched_forms': lambda ev: forms(ev, batched_forms),
        'mixed_metadata_only': metadata,
        'add8_ripple': pair(integer.add, 8),
        'add16_ripple': pair(integer.add, 16),
        'lt8_ripple': pair(integer.lt, 8, mode='ripple'),
        'lt8_tree': pair(integer.lt, 8, mode='tree'),
        'lt16_ripple': pair(integer.lt, 16, mode='ripple'),
        'lt16_tree': pair(integer.lt, 16, mode='tree'),
        'eq8': pair(integer.eq, 8),
        'eq16': pair(integer.eq, 16),
        'mul8_low_dadda': pair(integer.mul, 8),
        'mul8_full_dadda': pair(integer.mul, 8, full=True),
        'mul8_full_ripple_csa': pair(integer.mul_uint, 8, full=True, mode='ripple'),
        'mul16_full_dadda': pair(integer.mul, 16, full=True),
        'negative8_signed': one(integer.negative, 8, signed=True),
        'absolute8_signed': one(integer.absolute, 8, signed=True),
        'minimum8_signed_tree': pair(integer.minimum, 8, signed, signed, mode='tree'),
        'mul8_full_signed': pair(integer.mul, 8, signed, signed, full=True),
        'square8_full_signed': square,
        'mul8_by_100_full_signed': one(integer.mul, 8, 100, signed=True, full=True),
        'eq8_mux_inputs': pair(integer.eq, 8, mux, mux),
        'eq8_mux_and_signed_inputs': pair(integer.eq, 8, mux),
        'add8_mux_inputs': pair(integer.add, 8, mux, mux),
        'mul8_full_mux_inputs': pair(integer.mul, 8, mux, mux, full=True),
        'sum_of_eight8': one(integer.sum_of, 8, 1, shape=(8,)),
        'sum_of_eight8_modular': one(integer.sum_of, 8, 1, 8, shape=(8,)),
        'min_of_eight8': one(integer.min_of, 8, 1, shape=(8,)),
        'argmin_eight8': one(integer.argmin, 8, 1, shape=(8,)),
        'weighted_sum_eight8_signed': one(
            integer.weighted_sum, 8, [12, -7, 3, 0, 25, -1, 9, -14], 1, -150, signed=True, shape=(8,)),
        'count_ones32': one(integer.count_ones, 32),
        'any_of32': one(integer.any_of, 32),
        'divide8_by_10': one(integer.divide, 8, 10),
        'divide8_by_10_signed': one(integer.divide, 8, 10, signed=True),
        'lookup16_of_8_bits': lookup(4),
        'lookup16_of_8_bits_index8': lookup(8),
    }
    result = {}
    for name, operation in operations.items():
        ev = TraceEvaluator(degree)
        operation(ev)
        result[name] = ev.classes()
    return result


def signed_integer_noise_budget(params):
    """Conditional Hoeffding + squared-L1 noise budget for signed-bit integer PBS."""
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    n, k, degree = params.in_out_params.size, tlwe.mask_size, tlwe.polynomial_degree
    if tlwe.transform_type != 'NTT':
        raise ValueError('This model excludes FFT rounding error')
    eps_bs = 0.0 if tgsw.decomp_length * tgsw.bs_log2_base == 32 else 2.0**(
        -tgsw.decomp_length * tgsw.bs_log2_base - 1)
    rounded_offset = (int(tgsw.base_powers.astype('int64').sum()) * 2**(tgsw.bs_log2_base - 1)
                      + int(eps_bs * 2**32)) & (2**32 - 1)
    if int(tgsw.offset) & (2**32 - 1) != rounded_offset:
        raise ValueError('This model requires rounded TGSW decomposition')

    u = 2.0**-33
    lwe_sigma = params.in_out_params.min_noise + u
    tlwe_sigma = tlwe.min_noise + u
    d_ring = k * degree
    bootstrap = (n * (k + 1) * tgsw.decomp_length * degree
                 * 2.0**(2 * tgsw.bs_log2_base - 2) * tlwe_sigma**2
                 + n * (d_ring + 1) * eps_bs**2)
    eps_ks = 2.0**(-params.ks_decomp_length - 1)
    effective_levels = (params.ks_decomp_length + 1) // 2
    keyswitch = d_ring * (effective_levels * lwe_sigma**2 + (eps_ks / 2.0)**2)
    pbs_output = max(lwe_sigma**2, bootstrap + keyswitch)
    # Modulus-switch body rounding (1/(4N)) and half-unit decomposition/rounding
    # means are deducted deterministically from the decision radii below.
    modulus_switch_mask = (n / 4.0) / (16 * degree**2)

    b_bias = n * (d_ring + 1) * u if eps_bs else 0.0
    k_bias = d_ring * u / 2.0 + u
    out_bias = b_bias + k_bias
    body_margin = 1.0 / (4.0 * degree)
    # A mask built from L1 = sum |c_i| copies of one ciphertext (aliased operands)
    # lies on a grid of spacing up to L1, so its rounding mean is up to L1 times larger.
    ms_mask_bias = n * u / 2.0

    radius_in = ((2 * degree) // 12) / (2.0 * degree)
    radius_out = round(2**32 / 12) / 2.0**32
    radius_mixed = (2**30 - 1) / 2.0**32

    def tail_log2(margin, variance):
        if margin <= 0.0:
            return 0.0
        return 1.0 - margin**2 / (2.0 * variance * math.log(2.0))

    def per_pbs_bound(l1_norm, input_radius):
        gain = l1_norm * l1_norm
        eff_br = input_radius - l1_norm * (out_bias + ms_mask_bias) - body_margin
        eff_dec = radius_out - out_bias
        return _union_log2(
            tail_log2(eff_br, gain * pbs_output + modulus_switch_mask),
            tail_log2(eff_dec, pbs_output),
        )

    per_pbs_gain9 = per_pbs_bound(3, radius_in)
    per_pbs = {
        'signed_gain4_2input': per_pbs_bound(2, radius_in),
        'signed_gain9_3input': per_pbs_gain9,
        'mixed_bool_signed_xor_gain25_r1s4': per_pbs_bound(5, radius_mixed),
        'mixed_bool_bool_signed_sum_gain49_r1s4': per_pbs_bound(7, radius_mixed),
        'boolean_threshold_gain16_r1s8': per_pbs_bound(4, 1 / 8),
        'boolean_xor_gain64_r1s4': per_pbs_bound(8, 1 / 4),
    }

    op_classes = trace_operations(degree)
    for l1_norm, radius in set().union(*op_classes.values()):
        if per_pbs_bound(l1_norm, radius) > per_pbs_gain9:
            raise ValueError(f'L1 {l1_norm} at radius {radius} exceeds the bound for the operations')
    op_rotations = {name: sum(classes.values()) for name, classes in op_classes.items()}
    op_bounds = {
        name: min(0.0, per_pbs_gain9 + math.log2(rotations))
        for name, rotations in op_rotations.items()
    }
    return {
        'encoding': 'signed-bit (+/-round(2^32 / 12))',
        'input_decision_radius_torus': radius_in,
        'output_decision_radius_torus': radius_out,
        'deterministic_margin_deductions_torus': {
            'per_output_bias': out_bias,
            'ms_mask_bias': ms_mask_bias,
            'ms_body_bound': body_margin,
        },
        'single_pbs_output_variance_proxy': pbs_output,
        'modulus_switch_mask_variance_proxy': modulus_switch_mask,
        'per_pbs_conditional_log2_failure_upper_bound': per_pbs,
        # The union bound with the largest bound of all circuits.
        'most_rotations_below_2^-128': math.floor(2.0**(-128 - per_pbs_gain9)),
        'operation_rotations': op_rotations,
        'operation_rotations_by_l1_norm_and_radius': {
            name: [{'l1_norm': l1_norm, 'radius': radius, 'rotations': count}
                   for (l1_norm, radius), count in sorted(classes.items())]
            for name, classes in op_classes.items()
        },
        'operation_union_log2_failure_upper_bound': op_bounds,
    }


def noise_budget(params):
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    n, k, degree = params.in_out_params.size, tlwe.mask_size, tlwe.polynomial_degree
    if tlwe.transform_type != 'NTT':
        raise ValueError('This model excludes FFT rounding error')
    eps_bs = 0.0 if tgsw.decomp_length * tgsw.bs_log2_base == 32 else 2.0**(
        -tgsw.decomp_length * tgsw.bs_log2_base - 1)
    rounded_offset = (int(tgsw.base_powers.astype('int64').sum()) * 2**(tgsw.bs_log2_base-1)
                      + int(eps_bs * 2**32)) & (2**32-1)
    if int(tgsw.offset) & (2**32-1) != rounded_offset:
        raise ValueError('This model requires rounded TGSW decomposition')

    u = 2.0**-33
    lwe_sigma = params.in_out_params.min_noise + u
    tlwe_sigma = tlwe.min_noise + u
    d_ring = k * degree
    bootstrap = (n * (k+1) * tgsw.decomp_length * degree
                 * 2.0**(2*tgsw.bs_log2_base-2) * tlwe_sigma**2
                 + n * (d_ring+1) * eps_bs**2)
    # Centered-NAF base-2 key switching has at most ceil(l/2) nonzero unit digits
    # per input coefficient. Key-switch mean compensation turns each s'_j r_j into
    # (s'_j - 1/2) r_j in [-eps_ks/2, eps_ks/2]; its half-even scalar is a bias below.
    eps_ks = 2.0**(-params.ks_decomp_length - 1)
    effective_levels = (params.ks_decomp_length + 1) // 2
    keyswitch = d_ring * (effective_levels * lwe_sigma**2 + (eps_ks / 2.0)**2)
    single = bootstrap + keyswitch
    # MUX adds two PBS outputs before one key switch. The squared L1 norm
    # bounds their covariance without assuming independent circuit inputs.
    output = max(lwe_sigma**2, 4*bootstrap + keyswitch)
    # Modulus-switch mean compensation leaves n centered mask terms in
    # [-1/(8N), 1/(8N)]; the corrected body rounding (|e| <= 1/(4N)) is deducted.
    modulus_switch = (n / 4.0) / (16 * degree**2)

    # Deterministic mean allowances: half-unit gadget residual means, the key-switch
    # mask mean plus its half-even scalar, and the MS mask mean, which grows with
    # the L1 norm when operands alias (NAND(x, x) has mask -2a). Inputs may be MUX
    # outputs, which carry two bootstrap biases.
    b_bias = n * (d_ring + 1) * u if eps_bs else 0.0
    k_bias = d_ring * u / 2.0 + u
    input_bias = 2 * b_bias + k_bias
    body = 1.0 / (4.0 * degree)
    ms_mask_bias = n * u / 2.0

    def tail_log2(margin, variance):
        if margin <= 0.0:
            return 0.0
        return 1 - margin**2 / (2*variance*math.log(2))

    nand_decision = tail_log2(1/8 - 2*(input_bias + ms_mask_bias) - body, 4*output + modulus_switch)
    xor_decision = tail_log2(1/4 - 4*(input_bias + ms_mask_bias) - body, 16*output + modulus_switch)
    single_decoding = tail_log2(1/8 - b_bias - k_bias, single)
    mux_decoding = tail_log2(1/8 - input_bias, output)
    nand = _union_log2(nand_decision, single_decoding)
    xor = _union_log2(xor_decision, single_decoding)
    # MUX has two PBS decision events and one final decoding event.
    mux = _union_log2(nand_decision + 1, mux_decoding)
    assumptions = [
        'CGGI19 Assumption 3.11: decomposition and key-noise terms behave as independent centered subgaussians.',
        'Exact NTT arithmetic and correct prior gate outputs. Circuit-input covariance uses squared L1 bounds.',
        'Ideal Gaussian sampling. Nearest-unit rounding adds a centered half-unit bounded term, combined by the squared L1 bound.',
        'Centered-NAF binary key switching uses non-adjacent digits in {-1, 0, +1} '
        'with at most ceil(l/2) nonzero unit-magnitude terms per input coefficient.',
        'Modulus-switch mean compensation uses exact single-rounding of (2*b - sum e_i)/(2*interval), '
        'reducing each mask rounding variance proxy to 1/(64*N^2).',
        'Key-switch mean compensation subtracts round_half_even(sum r_j / 2) from b, '
        'reducing each decomposition residual variance proxy to (eps_ks/2)^2.',
        'MS body rounding (1/(4N)) and half-unit decomposition/rounding mean allowances are deducted '
        'deterministically from each decision radius before applying Hoeffding; MS mask means scale '
        'with the input L1 norm to cover aliased operands.',
        'Each gate bound is the union of its rotation decision(s) and the decoding of its output.',
    ]
    return {
        'bootstrap_variance_proxy': bootstrap,
        'keyswitch_variance_proxy': keyswitch,
        'maximum_gate_output_variance_proxy': output,
        'modulus_switch_variance_proxy': modulus_switch,
        'conditional_log2_failure_upper_bound': {'nand_and_or_nor': nand,
                                               'xor_xnor': xor, 'mux': mux},
        'signed_integer_noise_budget': signed_integer_noise_budget(params),
        'assumptions': assumptions,
        'scope': 'Conditional model, not a proven implementation failure rate. A circuit with G gates uses the union bound G*p.',
        'reference': 'https://eprint.iacr.org/2018/421.pdf',
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--security-profile',
        choices=['balanced-128', 'conservative-128', 'integer-128'],
        default='balanced-128',
        help='security profile name (default: balanced-128)')
    parser.add_argument(
        '--output', type=Path, default=Path('artifacts/noise-budget.json'),
        help='output JSON report path (default: artifacts/noise-budget.json)')
    args = parser.parse_args()
    params = veyl_tfhe.VeylParameters(security_profile=args.security_profile)
    report = {'calculator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'parameters': export_parameters([params.tgsw_params.tlwe_params.polynomial_degree],
                                              args.security_profile),
              **noise_budget(params)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print('Boolean log2 failure upper bounds:', report['conditional_log2_failure_upper_bound'])
    print('Signed integer per-PBS log2 failure upper bounds:',
          report['signed_integer_noise_budget']['per_pbs_conditional_log2_failure_upper_bound'])


if __name__ == '__main__':
    main()
