import json
import math

import pytest

from veyl_tfhe import VeylParameters
from benchmarks.estimate_noise import noise_budget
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
