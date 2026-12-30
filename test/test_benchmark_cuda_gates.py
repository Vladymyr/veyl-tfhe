"""Checks of the benchmark, noise-check, comparison and report tools."""

import copy
from types import SimpleNamespace

import numpy
import pytest

from benchmarks import benchmark_cuda_gates as bench
from benchmarks import benchmark_integer as bench_int
from benchmarks import check_noise as noise
from benchmarks import measure_memory as mem
from benchmarks.collect_cuda_report import _report_status, _timing_metrics
from benchmarks.compare_tfhe_rs import matched_parameters
from veyl_tfhe import VeylParameters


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
    ['--ab-env', 'VEYL_NVIDIA_COOP_2048_MAX_BATCH'],
    ['--sweep-cooperative'],
    ['--security-profile', 'balanced-128', '--sweep-cooperative', '--batch-size', '8'],
    ['--security-profile', 'integer-128', '--sweep-cooperative', '--batches', '3'],
    ['--security-profile', 'integer-128', '--sweep-cooperative', '--ab-env', 'CONTROL'],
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
        ['--operations', 'unknown'],
        ['--security-profile', 'balanced-128'],
    ):
        with pytest.raises(SystemExit):
            bench_int._parse_args(argv)

    x = numpy.array([200, 17], dtype=numpy.int64)
    y = numpy.array([100, 17], dtype=numpy.int64)
    cases8 = bench_int._case_definitions(8, x, y)
    assert [name for name, *_ in cases8] == [
        'add', 'lt', 'sub', 'eq', 'mul-low', 'mul-full',
        'lt-public', 'eq-public', 'min-public', 'mul-public', 'square']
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


def test_even_sample_median_and_throughput():
    metrics = _timing_metrics([4.0, 1.0, 3.0, 2.0], batch_size=5)
    assert metrics['median_ms'] == 2.5
    assert metrics['samples_per_second'] == 2000
    assert metrics['p90_ms'] == 4.0


@pytest.mark.parametrize('code, errors, benchmarks, expected', [
    (0, [], [{'correctness': 'passed'}], 'complete'),
    (0, [], [{'skipped': 'memory'}], 'partial'),
    (0, [{'kind': 'environment'}], [], 'failed'),
    (1, [], [], 'failed'),
])
def test_report_status_distinguishes_failure_and_memory_skip(code, errors, benchmarks, expected):
    report = {'stable': {'subprocess': {'returncode': code},
                         'report': {'errors': errors, 'gate_benchmarks': benchmarks}}}
    assert _report_status(report) == expected


def test_invalid_child_json_is_a_failure():
    assert _report_status({'stable': {'subprocess': {'returncode': 0}}}) == 'failed'


@pytest.mark.parametrize('variant, mode, batch, extracted, kernel', [
    ('2048_coop2_fused_crt28', 'cooperative', 1, True, 'blind_rotate_2048_2x2_coop2_fused_crt28'),
    ('2048_grouped256_fused_crt28', 'graph', 32, True, 'blind_rotate_chunk_2048_2x2_grouped256_fused_crt28'),
    ('1024_coop2_fused', 'cooperative', 1, False, 'blind_rotate_1024_2x2_coop2_fused'),
    ('1024_fused', 'graph', 32, False, 'blind_rotate_chunk_1024_2x2_fused'),
])
def test_stage_profiler_accepts_the_default_paths(variant, mode, batch, extracted, kernel):
    from benchmarks import profile_gate_stages as stages

    params = VeylParameters(tlwe_polynomial_degree=int(variant[:4]), security_profile=None)
    backend = SimpleNamespace(
        _last_blind_rotate_variant=variant, _last_blind_rotate_mode=mode, _last_blind_rotate_fallback=False,
        _last_blind_rotate_extracted=extracted, _monolithic_chunk_size=8)
    path = stages.rotation_path(backend, params, batch)
    assert path['kernel'] == kernel

    names = ['fused_gate_phases_init_accum', 'blind_rotation_compute', 'key_switch']
    if not extracted:
        names.append('tlwe_to_lwe_extraction')
    raw = [{'stage': name, 'milliseconds': 1.0, 'launches': 1} for name in names]
    split = stages.group_sample(raw, 5.0, path)
    assert split['valid'], split['issues']
    assert split['stage_sum_ms'] == len(names)
    assert split['groups_ms']['extraction'] == (0.0 if extracted else 1.0)
    assert not stages.group_sample(raw[1:], 5.0, path)['valid']


@pytest.mark.parametrize('degree', [1024, 2048])
def test_static_attributes_skip_kernels_of_other_degrees(monkeypatch, degree):
    pytest.importorskip('cupy')
    driver = pytest.importorskip('cuda.bindings.driver')
    from benchmarks import profile_gate_stages as stages
    from veyl_tfhe.nvidia import primitives

    class DegreeBundle:
        def __getattr__(self, name):
            return object() if f'_{degree}_' in name else None

    class PrimitiveBundle:
        def __getattr__(self, name):
            return object()

    monkeypatch.setattr(primitives, '_primitives_for_device',
                        lambda device_id: SimpleNamespace(_kernels=PrimitiveBundle()))
    monkeypatch.setattr(driver, 'cuFuncGetAttribute', lambda *args: (0, 1))
    monkeypatch.setattr(driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', lambda *args: (0, 1))
    params = VeylParameters(tlwe_polynomial_degree=degree, security_profile=None)
    records = stages.static_attributes(SimpleNamespace(_external_product_kernel=DegreeBundle()), params, 0)
    rotation = {name for name in records if not name.startswith('lwe_')}
    assert rotation and all(f'_{degree}_' in name for name in rotation)
    assert not any(record['errors'] for record in records.values())


def test_ab_benchmark_runs_without_a_security_profile_argument(monkeypatch):
    # benchmark_cooperative.py calls this with only the arguments it defines.
    event = SimpleNamespace(record=lambda: None)
    monkeypatch.setattr(bench, 'cupy', SimpleNamespace(cuda=SimpleNamespace(
        Event=lambda: event, get_elapsed_time=lambda start, end: 1.0)))
    monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '1')
    args = SimpleNamespace(ab_env='VEYL_NVIDIA_COOP_BLIND_ROTATE', ab_baseline_value='0',
                           ab_candidate_value='1', warmups=1, iterations=2)
    expected = numpy.array([True, False])
    ctx = SimpleNamespace(thread=SimpleNamespace(synchronize=lambda: None), decrypt=lambda key, value: expected)
    vm = SimpleNamespace(empty_ciphertext=lambda shape: None)
    source = SimpleNamespace(shape=(2,))
    result = bench._benchmark_ab(
        args, ctx, vm, None, lambda *inputs, dest: None, source, source, expected, emit=False)
    assert result['forced_controls'] == {} and len(result['pairs']) == 2


@pytest.mark.parametrize('ntt_us, optimal', [(5.0, 'ntt'), (float('inf'), 'fft')])
def test_transform_benchmark_marks_the_measured_winner(monkeypatch, tmp_path, capsys, ntt_us, optimal):
    import csv
    from benchmarks import benchmark_transforms

    monkeypatch.setattr(benchmark_transforms, 'benchmark_fft_ntt',
                        lambda size, backend, runs: {'fft': (10.0, 1.0), 'ntt': (ntt_us, 0.5)})
    output = tmp_path / 'transforms.csv'
    benchmark_transforms.benchmark_and_print(1024, 'cuda', 2, str(output))
    with output.open(newline='') as stream:
        rows = {row['transform']: row['optimal'] for row in csv.DictReader(stream)}
    assert rows == {name: str(name == optimal) for name in ('fft', 'ntt')}
    assert f'Optimal transform: {optimal.upper()}' in capsys.readouterr().out


def test_phase_split_attributes_inlined_crt28_arithmetic(tmp_path):
    from benchmarks import ncu_phase_split
    from veyl_tfhe.nvidia import ntt2048_crt

    source = next(value for value in vars(ntt2048_crt).values()
                  if isinstance(value, str) and 'crt28_recon_u32(' in value)
    helpers = set(ncu_phase_split.function_owners(source).values())
    phases = {'crt28_dual_fwd_1bar_shfl_mont', 'crt28_dual_inv_1bar_shfl_mont', 'crt28_recon_u32'}
    assert helpers - ncu_phase_split.ARITHMETIC == phases

    source_path, csv_path = tmp_path / 'kernel.cu', tmp_path / 'kernel.csv'
    source_path.write_text(source)
    owners = ncu_phase_split.function_owners(source)
    line = {name: next(number for number, owner in owners.items() if owner == name) for name in helpers}
    rows = ['Function Name,kernel',
            'Line No,Address,Source,Warp Stall Sampling (All Samples),Instructions Executed',
            f'{line["crt28_dual_fwd_1bar_shfl_mont"]},0x10,,3,4',
            f'{line["crt28_mont_mul_lazy"]},0x10,,3,4',
            f'{line["crt28_bfly2"]},0x20,,1,2']
    csv_path.write_text('\n'.join(rows) + '\n')
    result = ncu_phase_split.analyze(csv_path, source_path, 'kernel')
    assert set(result['helpers']) == {'crt28_dual_fwd_1bar_shfl_mont'}
    assert result['samples'] == 4


def test_cooperative_sweep_uses_device_width_and_restores_settings(monkeypatch):
    from veyl_tfhe.nvidia import NvidiaRuntime

    monkeypatch.setattr(NvidiaRuntime, 'get_device_info', lambda: SimpleNamespace(multiprocessors=132))
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048_MAX_BATCH', '17')
    monkeypatch.setenv(bench.NTT2048_FIELD_ENV, 'goldilocks')

    def check(args):
        assert args.batches == [1, 4, 8, 9, 16, 24, 32, 33, 40, 48, 56, 64, 66]
        assert args.ab_env == 'VEYL_NVIDIA_COOP_2048'
        assert bench.os.environ[bench.NTT2048_FIELD_ENV] == 'crt28'
        assert bench.os.environ['VEYL_NVIDIA_COOP_2048_MAX_BATCH'] == 'auto'
        diagnostic = dict(
            last_blind_rotate_variant='2048_grouped_fused_crt28', last_blind_rotate_mode='graph',
            last_blind_rotate_fallback=False, grouped_2048_failures=0, coop_2048_failures=0,
            coop_2048_crt28_tile_batch=64)
        backend = SimpleNamespace(diagnostics=lambda: diagnostic)
        bench._check_dispatch(args, backend, 0, batch_size=64)
        # Both runs would use grouped dispatch above the live cooperative limit.
        bench._check_dispatch(args, backend, 1, batch_size=66)

    monkeypatch.setattr(bench, '_main', check)
    with pytest.raises(RuntimeError, match='Cannot compare'):
        bench.main(['--security-profile', 'integer-128', '--sweep-cooperative'])
    assert bench.os.environ[bench.NTT2048_FIELD_ENV] == 'goldilocks'
    assert bench.os.environ['VEYL_NVIDIA_COOP_2048_MAX_BATCH'] == '17'


def test_cooperative_sweep_counts_two_rotation_lanes_per_mux_output():
    assert bench._cooperative_batches(16, 'mux') == [1, 4]
    assert bench._cooperative_batches(132, 'mux') == [1, 4, 5, 8, 12, 16, 17, 20, 24, 28, 32, 33]
