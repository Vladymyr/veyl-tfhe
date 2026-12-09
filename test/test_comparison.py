import copy

import pytest

from veyl_tfhe import VeylParameters
from benchmarks.compare_tfhe_rs import matched_parameters


def test_comparison_rejects_a_parameter_mismatch():
    params = VeylParameters(security_profile='conservative-128')
    cpu = {
        'lwe_dimension': 1152, 'glwe_dimension': 1, 'polynomial_size': 2048,
        'pbs_base_log': 10, 'pbs_level': 2, 'ks_base_log': 3, 'ks_level': 5,
        'encryption_key_choice': 'Small',
        'lwe_noise_distribution': {'Gaussian': {'mean': 0.0, 'std': 3.374714376692653e-6}},
        'glwe_noise_distribution': {'Gaussian': {'mean': 0.0, 'std': 9.313225746198247e-10}},
    }
    matched_parameters(cpu, params)
    mismatch = copy.deepcopy(cpu)
    mismatch['lwe_noise_distribution']['Gaussian']['std'] *= 2
    with pytest.raises(ValueError, match='differ'):
        matched_parameters(mismatch, params)
