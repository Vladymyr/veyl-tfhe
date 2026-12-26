import json
import math

import numpy
import pytest

from veyl_tfhe import VeylParameters
from benchmarks import check_noise
from benchmarks.estimate_noise import TraceEvaluator, noise_budget, trace_operations
from benchmarks.estimate_security import export_parameters


def test_conservative_profile_meets_the_conditional_noise_target():
    budget = noise_budget(VeylParameters(security_profile='conservative-128'))
    assert max(budget['conditional_log2_failure_upper_bound'].values()) < -128
    assert budget['maximum_gate_output_variance_proxy'] > budget['bootstrap_variance_proxy']


def test_noise_model_rejects_the_old_biased_decomposition():
    params = VeylParameters(security_profile='conservative-128')
    params.tgsw_params.offset -= 2048
    with pytest.raises(ValueError, match='rounded'):
        noise_budget(params)


@pytest.mark.parametrize('profile,expected', [
    ('balanced-128', {'mux': -194.82, 'nand_and_or_nor': -195.82, 'xor_xnor': -206.21}),
    ('conservative-128', {'mux': -185.67, 'nand_and_or_nor': -186.67, 'xor_xnor': -197.71}),
    ('integer-128', {'mux': -203.64, 'nand_and_or_nor': -204.64, 'xor_xnor': -217.17}),
])
def test_profile_conditional_failure_bounds_match_naf_mc_model(profile, expected):
    calculated = noise_budget(VeylParameters(security_profile=profile))
    bounds = calculated['conditional_log2_failure_upper_bound']
    for gate, target in expected.items():
        assert math.isclose(bounds[gate], target, abs_tol=0.01)


def test_integer_128_signed_bit_contract_clears_128_bits():
    calculated = noise_budget(VeylParameters(security_profile='integer-128'))
    signed = calculated['signed_integer_noise_budget']
    per_pbs = signed['per_pbs_conditional_log2_failure_upper_bound']
    ops = signed['operation_union_log2_failure_upper_bound']
    assert math.isclose(per_pbs['signed_gain9_3input'], -147.06, abs_tol=0.01)
    assert math.isclose(ops['mul8_full_dadda'], -139.60, abs_tol=0.01)
    assert math.isclose(ops['mul8_full_ripple_csa'], -139.37, abs_tol=0.01)
    assert max(ops.values()) < -128.0
    # Default CPU trace counts, and forms of MUX outputs from the integer review.
    rotations = signed['operation_rotations']
    assert (rotations['add8_ripple'], rotations['lt16_tree'], rotations['mul16_full_dadda']) == (15, 27, 736)
    assert (rotations['sum_of_eight8'], rotations['mul8_full_signed']) == (112, 176)
    assert (rotations['divide8_by_10'], rotations['lookup16_of_8_bits']) == (44, 39)
    assert math.isclose(per_pbs['boolean_threshold_gain16_r1s8'], -198.02, abs_tol=0.01)
    assert math.isclose(per_pbs['boolean_xor_gain64_r1s4'], -209.74, abs_tol=0.01)
    assert signed['most_rotations_below_2^-128'] == 546708
    assert per_pbs['mixed_bool_signed_xor_gain25_r1s4'] < per_pbs['signed_gain9_3input']
    assert per_pbs['mixed_bool_bool_signed_sum_gain49_r1s4'] < per_pbs['signed_gain9_3input']


def test_balanced_model_preserves_each_conditional_failure_bound():
    baseline = noise_budget(VeylParameters(security_profile='conservative-128'))
    balanced = noise_budget(VeylParameters())
    for gate, bound in balanced['conditional_log2_failure_upper_bound'].items():
        assert bound <= baseline['conditional_log2_failure_upper_bound'][gate]


@pytest.mark.parametrize('profile', [None, 'balanced-128', 'conservative-128', 'integer-128'])
def test_noise_cli_defaults_to_balanced_and_accepts_all_profiles(monkeypatch, tmp_path, profile):
    from benchmarks import estimate_noise
    output = tmp_path / 'budget.json'
    argv = ['estimate_noise.py', '--output', str(output)]
    if profile is not None:
        argv.extend(['--security-profile', profile])
    import sys
    monkeypatch.setattr(sys, 'argv', argv)
    estimate_noise.main()
    report = json.loads(output.read_text())
    selected = profile or 'balanced-128'
    assert report['parameters']['security_profile'] == selected
    assert report['parameters']['instances'] == export_parameters([2048], selected)['instances']


def test_trace_rejects_a_radius_that_reaches_another_output():
    ev = TraceEvaluator()
    expr = ev.linear_comb([(1, ev.encrypt_bits([True]))])
    for lut in ('sign_s', 'parity_s'):
        ev.pbs_wave([(expr, lut)])
    expr.decision_radius = ev.signed_radius = 344 / 4096
    for lut in ('sign_s', 'parity_s'):
        with pytest.raises(ValueError, match='changes within'):
            ev.pbs_wave([(expr, lut)])


@pytest.mark.parametrize('samples', [1, 16])
def test_integer_noise_cases_are_correct_and_cover_the_forms(samples):
    classes = set()
    for operands, circuit, expected in check_noise._integer_cases(
            numpy.random.default_rng(1), samples).values():
        ev, _, results = check_noise._run_exact(operands, circuit, 2048)
        for result, want in zip(results, expected, strict=True):
            decrypt = ev.decrypt_bits if result.bit_width is None else ev.decrypt_integer
            numpy.testing.assert_array_equal(decrypt(result), want)
        classes.update((l1_norm, round(radius, 2)) for l1_norm, radius in ev.classes())
    assert {(1, 0.08), (2, 0.08), (3, 0.08), (2, 0.12), (4, 0.12), (7, 0.25), (8, 0.25)} <= classes


def test_noise_parts_combine_to_the_statistics_of_all_samples():
    errors, wrong = numpy.random.default_rng(2).normal(size=100), numpy.arange(100) % 7 == 0
    parts = [slice(0, 64), slice(64, 100)]
    records = [{'x': check_noise._bit_statistics(errors[part], wrong[part]),
                **check_noise._statistics(errors[part], 'lwe_')} for part in parts]
    merged = check_noise._merge(records, [64, 36])
    whole = {'x': check_noise._bit_statistics(errors, wrong), **check_noise._statistics(errors, 'lwe_')}
    assert merged.keys() == whole.keys() and merged['x'].keys() == whole['x'].keys()
    for name, value in whole['x'].items():
        assert math.isclose(merged['x'][name], value)
        assert name in ('count', 'variance', 'failures') or math.isclose(
            merged[f'lwe_{name}'], whole[f'lwe_{name}'])


def test_noise_state_of_other_settings_is_rejected(tmp_path):
    folder = tmp_path / 'noise.parts'
    folder.mkdir()
    (folder / 'settings.json').write_text('{"seed": 1}')
    args = check_noise._parse_args(['--integer', '--max-seconds', '45', '--output', str(tmp_path / 'noise.json')])
    with pytest.raises(SystemExit, match='other code or settings'):
        check_noise.check_integer(args)


def test_noise_report_combines_all_circuits():
    parts = []
    for name, (operands, circuit, _) in check_noise._integer_cases(numpy.random.default_rng(3), 16).items():
        ev = check_noise._run_exact(operands, circuit, 2048)[0]
        record = {'bootstraps': check_noise._bit_statistics(numpy.zeros(5), numpy.zeros(5)),
                  'before_bootstrap': {f'l1={l1_norm} radius={radius!r}': {
                      'count': 4, **check_noise._statistics(numpy.zeros(4), 'lwe_'),
                      **check_noise._statistics(numpy.zeros(4), 'ms_')} for l1_norm, radius in ev.classes()}}
        bits = sum(values.size * width for kind, values, width, _ in operands if kind == 'mux')
        if bits:
            record['mux_outputs'] = check_noise._bit_statistics(numpy.zeros(bits), numpy.zeros(bits))
        parts.append((name, {name: record}))
    parts.append(('primitives', {name: {'mean_square': 0.0, 'lwe_mean_square': 0.0} for name in (
        'coeff0_pre_ks', 'fresh_pbs_post_ks', 'fa_3in_indep', 'fa_3in_corr')}))
    report = check_noise._integer_report(VeylParameters(security_profile='integer-128'), {'keys': 2}, [
        (key, name, {'variant': 'v', 'device': 'd', 'seconds': 1.0, 'samples': 16, 'patterns': patterns})
        for key in range(2) for name, patterns in parts])
    mux = [patterns[name]['mux_outputs']['count'] for name, patterns in parts if 'mux_outputs' in patterns.get(name, {})]
    assert len(mux) > 1 and report['empirical_vs_model']['mux_outputs']['count'] == 2 * sum(mux)
    json.dumps(report)


def test_noise_cases_cover_the_linear_forms_of_a_mixed_carry_chain():
    """The L1 norm and the radius alone do not identify a form, such as B + B + S."""
    def forms(ev):
        found, linear_comb = set(), ev.linear_comb

        def record(terms, **kwargs):
            found.add(tuple(sorted((abs(c), x.encoding.value) for c, x in terms)))
            return linear_comb(terms, **kwargs)
        ev.linear_comb = record
        return found

    wanted = {((1, 'boolean'), (1, 'boolean'), (1, 'signed')), ((1, 'boolean'), (1, 'signed')),
              ((2, 'boolean'), (2, 'boolean'), (3, 'signed'))}
    operands, circuit, _ = check_noise._integer_cases(numpy.random.default_rng(4), 8)['mixed_forms']
    ev = TraceEvaluator(2048)
    found = forms(ev)
    circuit(ev, *(check_noise._encode_operand(x, lambda bits, kind: ev.encrypt_bits(
        bits, encoding='signed' if kind == 'signed' else 'boolean')) for x in operands))
    assert wanted <= found


def test_combined_090_program_stays_within_traced_classes():
    from veyl_tfhe import integer

    known = set().union(*trace_operations(2048).values())

    class DeviceTrace(TraceEvaluator):
        def _rotation_widths(self):
            return (16, 8)

    def make_val(ev, style, raw, width=4):
        if style == 'c':
            return integer.constant(ev, raw, width)
        arr = ev.encrypt_integer(raw, width, encoding='signed' if style == 's' else 'boolean')
        if style == 'm':
            arr.l1_norm = 2
        return arr

    expected = ([13, 3], [0, 13], [15, 1], [13, 0], [0, 3], [13, 0], [0, 13], [13, 8], [13, -15], [13, 13], [13, 13])
    for batched in (False, True):
        for f, g in (('s', 'b'), ('m', 'c'), ('b', 'm'), ('s', 's')):
            ev = DeviceTrace(2048)
            x, y, idx = make_val(ev, f, [13, 0]), make_val(ev, g, [0, 3]), make_val(ev, g, [1, 0], 1)
            t = ev.batch() if batched else ev
            m = integer.add(t, x, y, output_encoding='boolean')
            a = integer.lookup(t, x, idx, output_encoding='boolean')
            d, r = integer.divide(t, m, y)
            j = integer.argmax(t, [x, y, m, a])
            q = integer.lookup(t, x, j)
            k = integer.rotate_right(t, a, r)
            o = integer.shift_left(t, m, j)
            s = integer.weighted_sum(t, [x, y, a, m], [3, -1, 2, -2], bit_width=5)
            b = integer.max_of(t, [a, x, y, m])
            l = integer.select(t, integer.gt(t, x, y), m, a, output_encoding='boolean')
            outs = [m, a, d, r, j, q, k, o, s, b, l]
            if batched:
                outs = t.run(*outs)
            for out, ref in zip(outs, expected, strict=True):
                assert ev.decrypt_integer(out).tolist() == ref
            assert set(ev.classes()) <= known
