import copy
import json
import subprocess
import sys

import pytest
from pathlib import Path

from benchmarks.estimate_security import cached_estimates, export_parameters, instance_key

_ROOT = Path(__file__).resolve().parents[1]


def _evidence(name):
    return json.loads((_ROOT / 'docs/evidence' / name).read_text())


def test_parameter_evidence_matches_current_defaults():
    assert export_parameters([1024, 2048])['instances'] == _evidence('security-estimates.json')['instances']


def test_reused_estimates_match_both_dimension_and_noise():
    cache = cached_estimates(_evidence('balanced-128-security.json'))
    instance = export_parameters([2048], 'conservative-128')['instances'][0]
    assert instance_key(instance, 'tlwe', 'quantum') in cache
    assert instance_key(instance, 'lwe', 'quantum') not in cache
    changed_noise = copy.deepcopy(instance)
    changed_noise['tlwe_noise_stddev_torus'] *= 2
    assert instance_key(changed_noise, 'tlwe', 'quantum') not in cache


@pytest.mark.parametrize('change, message', [
    (lambda report: report.update(sample_count='bounded'), 'audit method'),
    (lambda report: report['results'][0]['attacks'].pop('dual_hybrid'), 'full finite'),
], ids=['different-audit-method', 'missing-lattice-attack'])
def test_reused_estimates_reject_a_changed_report(change, message):
    report = _evidence('balanced-128-security.json')
    change(report)
    with pytest.raises(ValueError, match=message):
        cached_estimates(report)


@pytest.mark.parametrize('profile,prefix,target', [('balanced-128', 'balanced-128', 132),
                                                 ('conservative-128', 'conservative', 128),
                                                 ('integer-128', 'integer-128', 132)])
def test_recorded_profile_security_matches_current_parameters(profile, prefix, target):
    report = _evidence(f'{prefix}-security.json')
    assert report['security_profile'] == profile
    assert report['instances'] == export_parameters([2048], profile)['instances']
    assert len(cached_estimates(report)) == 4
    assert {(r['key'], r['model']) for r in report['results']} == {
        (key, model) for key in ('lwe', 'tlwe') for model in ('classical', 'quantum')}
    for result in report['results']:
        assert result['minimum_log2_rop'] == min(v['log2_rop'] for v in result['attacks'].values())
        assert result['minimum_log2_rop'] >= target


@pytest.mark.parametrize('profile,filename', [
    ('balanced-128', 'balanced-128-noise.json'),
    ('conservative-128', 'conservative-noise.json'),
    ('integer-128', 'integer-128-boolean-noise.json'),
])
def test_recorded_boolean_noise_evidence_matches_named_parameters(profile, filename):
    instance = export_parameters([2048], profile)['instances'][0]
    noise = _evidence(filename)
    assert noise['security_profile'] == profile
    assert noise['source_dirty'] is False
    assert noise['parameters']['instances'] == [instance]
    assert [result['parameters'] for result in noise['results']] == [instance]
    records = [r for result in noise['results'] for r in result['records']]
    assert len(records) == 288
    assert sum(r['samples'] for r in records) == 9216
    assert all(r['failures'] == 0 for r in records)


def test_recorded_integer_noise_evidence_matches_integer_profile():
    report = _evidence('integer-128-noise.json')
    instance = export_parameters([2048], 'integer-128')['instances'][0]
    assert report['security_profile'] == 'integer-128'
    assert report['source_dirty'] is False
    assert report['parameters'] == instance
    assert (report['keys'], report['samples_per_key'], len(report['per_key'])) == (16, 256, 16)
    assert report['total_bit_failures'] == 0
    for key_entry in report['per_key']:
        for name in ('add8_e2e', 'mul8_full_dadda_e2e'):
            assert key_entry['patterns'][name]['int_failures'] == 0


@pytest.mark.parametrize('profile', ['balanced-128', 'conservative-128', 'integer-128'])
def test_named_profile_cli_export_uses_degree_2048(tmp_path, profile):
    output = tmp_path / 'parameters.json'
    subprocess.run([sys.executable, str(_ROOT / 'benchmarks/estimate_security.py'), '--export',
                    '--security-profile', profile, '--output', str(output)], cwd=_ROOT, check=True)
    report = json.loads(output.read_text())
    assert report['security_profile'] == profile
    assert report['instances'] == export_parameters([2048], profile)['instances']
