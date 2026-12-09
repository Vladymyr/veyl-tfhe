import pytest

from benchmarks.collect_cuda_report import _report_status, _timing_metrics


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
