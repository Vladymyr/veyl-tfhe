"""Smoke tests for the benchmark and noise-check CLI helpers."""

from types import SimpleNamespace

import numpy
import pytest

from benchmarks import benchmark_cuda_gates as bench
from benchmarks import benchmark_integer as bench_int
from benchmarks import check_noise as noise
from benchmarks import measure_memory as mem


CANDIDATE = ['--lwe-dimension', '992', '--lwe-noise-stddev', '1.0124143130077958e-05']


def test_security_profile_and_research_args_round_trip():
    args = bench._parse_args([
        '--security-profile', 'balanced-128', '--batches', '1', '4', '32',
        '--ab-env', 'VEYL_NVIDIA_GROUPED_2048', '--keysets', '2',
        '--warmup-seconds', '5', '--iterations', '40',
    ])
    assert args.degrees == [2048]
    params = bench.veyl_tfhe.VeylParameters(**bench._parameter_kwargs(args, 2048))
    assert params.in_out_params.size == 992
    assert params.tgsw_params.tlwe_params.polynomial_degree == 2048
    child = bench._parse_args(bench._child_command(args, 2048, 'report.json')[2:])
    for name in ('security_profile', 'batches', 'keysets', 'warmup_seconds', 'iterations', 'ab_env'):
        assert getattr(child, name) == getattr(args, name)

    research = bench._parse_args([])
    assert research.degrees == [1024, 2048]
    assert bench._parameter_kwargs(research, 1024) == {
        'tlwe_polynomial_degree': 1024, 'security_profile': None,
    }


@pytest.mark.parametrize('argv', [
    ['--security-profile', 'conservative-128', '--degrees', '1024'],
    ['--ab-env', 'CONTROL', '--batches', '0'],
    ['--security-profile', 'balanced-128', '--ab-env', 'VEYL_NVIDIA_NTT2048_FIELD'],
    [*CANDIDATE, '--security-profile', 'conservative-128'],
])
def test_invalid_benchmark_arguments_fail_before_gpu_access(argv):
    with pytest.raises(SystemExit):
        bench._parse_args(argv)


def test_acceptance_thresholds():
    result = {'host_ms': {'baseline': {'median': 100}, 'candidate': {'median': 90}}}
    assert bench._acceptance(1, result)['passed'] is True
    assert bench._acceptance(1, result, cooperative=True)['passed'] is False
    assert bench._acceptance(32, {'host_ms': {'baseline': {'median': 100},
                                              'candidate': {'median': 105.1}}})['passed'] is False
    assert bench._acceptance(1, {'host_ms': {'baseline': {'median': 100},
                                             'candidate': {'median': 95}}},
                             parameter_comparison=True)['passed'] is True


def test_dispatch_check_accepts_and_rejects_mismatch():
    args = bench._parse_args(['--ab-env', 'VEYL_NVIDIA_GROUPED_2048'])
    diagnostic = {
        'last_blind_rotate_variant': '2048_grouped',
        'last_blind_rotate_mode': 'graph',
        'last_blind_rotate_fallback': False,
        'grouped_2048_failures': 0,
    }
    backend = SimpleNamespace(diagnostics=lambda: diagnostic)
    bench._check_dispatch(args, backend, 1)
    diagnostic['last_blind_rotate_fallback'] = True
    with pytest.raises(RuntimeError, match='dispatch mismatch'):
        bench._check_dispatch(args, backend, 1)


def test_noise_and_stage_profiler_cli_smoke(monkeypatch, tmp_path):
    from benchmarks import profile_gate_stages

    args = noise._parse_args(CANDIDATE)
    assert args.degrees == [2048]
    values = noise.parameter_kwargs(2048, args.security_profile, args.lwe_dimension, args.lwe_noise_stddev)
    assert values['lwe_dimension'] == 992 and values['security_profile'] is None

    monkeypatch.setattr(
        bench.sys, 'argv',
        ['profile_gate_stages.py', '--security-profile', 'balanced-128',
         '--output', str(tmp_path / 'profile.json')],
    )
    pargs = profile_gate_stages.parse_args()
    assert pargs.security_profile == 'balanced-128'
    assert pargs.degree is None


def test_mux_gate_cli_and_reference():
    args = bench._parse_args([
        '--security-profile', 'balanced-128', '--gate', 'mux',
        '--batch-size', '32', '--warmups', '2', '--warmup-seconds', '5',
        '--iterations', '20',
    ])
    assert args.gate == 'mux'
    assert args.degrees == [2048]
    assert bench._gate_lane_multiplier('mux') == 2
    assert bench._gate_lane_multiplier('nand') == 1
    assert 'pair_order' not in bench._report(args)['method']

    cond = numpy.array([False, False, False, False, True, True, True, True])
    lhs = numpy.array([False, False, True, True, False, False, True, True])
    rhs = numpy.array([False, True, False, True, False, True, False, True])
    numpy.testing.assert_array_equal(
        bench._reference('mux', cond, lhs, rhs),
        numpy.where(cond, lhs, rhs),
    )


def test_integer_noise_cli_defaults_and_validation():
    args = noise._parse_args(['--integer'])
    assert args.integer is True
    assert args.security_profile == 'integer-128'
    assert args.degrees == [2048]
    assert args.keys == 16
    assert args.samples == 256
    assert args.seed == 2026

    for argv in (
        ['--integer', '--security-profile', 'balanced-128'],
        ['--integer', '--degrees', '1024'],
        ['--integer', *CANDIDATE],
        ['--samples', '32'],
    ):
        with pytest.raises(SystemExit):
            noise._parse_args(argv)


def test_benchmark_integer_cli_and_case_matrix():
    args = bench_int._parse_args(['--batches', '1', '32', '--warmup-seconds', '5', '--iterations', '5'])
    assert args.security_profile == 'integer-128'
    assert args.batches == [1, 32]
    assert args.warmups == 2

    for argv in (
        ['--batches', '0'],
        ['--iterations', '0'],
        ['--security-profile', 'balanced-128'],
    ):
        with pytest.raises(SystemExit):
            bench_int._parse_args(argv)

    x = numpy.array([200, 17], dtype=numpy.int64)
    y = numpy.array([100, 17], dtype=numpy.int64)
    cases8 = bench_int._case_definitions(8, x, y)
    assert [name for name, *_ in cases8] == ['add', 'lt', 'sub', 'eq', 'mul-low', 'mul-full']
    expected8 = {name: exp for name, _, exp, _ in cases8}
    numpy.testing.assert_array_equal(expected8['add'], [44, 34])
    numpy.testing.assert_array_equal(expected8['lt'], [False, False])
    numpy.testing.assert_array_equal(expected8['sub'], [100, 0])
    numpy.testing.assert_array_equal(expected8['eq'], [False, True])
    numpy.testing.assert_array_equal(expected8['mul-low'], [(200 * 100) & 0xFF, (17 * 17) & 0xFF])
    numpy.testing.assert_array_equal(expected8['mul-full'], [20000, 289])

    cases16 = bench_int._case_definitions(16, x, y)
    assert [name for name, *_ in cases16] == ['add', 'lt']


def test_measure_memory_cli_and_helpers():
    args = mem._parse_args([
        '--security-profile', 'balanced-128', '--batches', '1', '32', '256',
        '--keyswitch', 'both',
    ])
    assert args.security_profile == 'balanced-128'
    assert args.batches == [1, 32, 256]
    assert args.keyswitch == 'both'
    assert mem._bytes_to_mib(1 << 20) == 1.0
    assert mem._expected_keyswitch_class(False) == 'LweKeyswitchKey'
    assert mem._expected_keyswitch_class(True) == 'SeededLweKeyswitchKey'
    assert mem._resolve_seeded('env', '1') is True
    assert mem._resolve_seeded('env', '0') is False
    assert mem._resolve_seeded('env', None) is False
    assert mem._resolve_seeded('expanded', '1') is False
    assert mem._resolve_seeded('seeded', '0') is True

    for argv in (
        ['--batches', '0'],
        ['--child-mode'],
        ['--child-mode', '--keyswitch', 'both', '--output', 'out.json'],
    ):
        with pytest.raises(SystemExit):
            mem._parse_args(argv)
