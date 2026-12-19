from types import SimpleNamespace

import pytest

from veyl_tfhe import VeylParameters
from veyl_tfhe.parameter_tuning import TFHE_RS_165

from veyl_tfhe.nvidia import estimate_cuda_fullstack_memory


def test_multiple_masks_include_the_full_extracted_keyswitch_key():
    params = VeylParameters(security_profile=None, **TFHE_RS_165)
    estimate = estimate_cuda_fullstack_memory(
        1024, lwe_dimension=params.in_out_params.size, tlwe_mask_size=2,
        keyswitch_decomp_length=14)
    assert estimate.keyswitch_key_bytes == 2048 * 14 * (837 * 4 + 8)
    chunk_rows = (16 * 1024**2) // (14 * 837 * 12)
    assert estimate.keyswitch_temp_bytes == 2048 * 14 * 12 + 837 * 8 + chunk_rows * 14 * 837 * 12
    rows = 837 * 3 * 2
    assert estimate.bootstrap_temp_bytes == (
        rows * (3 * 1024 * 8 + 4) + (682 * 6 + 1) * 2 * 1024 * 8)
    assert estimate.keygen_peak_bytes < 1024**3


def test_default_keygen_peak_counts_only_one_stage_and_no_prepared_key(mocked_planner, monkeypatch):
    monkeypatch.delenv('VEYL_NVIDIA_NTT2048_FIELD', raising=False)
    estimate = mocked_planner.plan_cuda_fullstack().estimate
    bootstrap = 992 * 2 * 2 * 2 * 2048 * 8
    keyswitch = 2048 * 14 * (992 * 4 + 8)
    chunk_rows = (16 * 1024**2) // (14 * 992 * 12)
    keyswitch_chunk = chunk_rows * 14 * 992 * (4 + 8)
    keyswitch_temp = keyswitch_chunk + 2048 * 14 * (4 + 8) + 992 * 8
    secrets = (992 + 2048) * 4
    tables = 2048 * (4 + 4 * 8) + 2 * 2040 * 8 + 2 * 1984 * 8 + 2 * 56 * 16

    assert estimate.bootstrap_key_bytes == bootstrap
    assert estimate.keyswitch_key_bytes == keyswitch
    assert estimate.keyswitch_temp_bytes == keyswitch_temp
    assert estimate.cloud_key_resident_bytes == bootstrap + keyswitch  # CRT28: one key layout
    monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', 'goldilocks')
    assert mocked_planner.plan_cuda_fullstack().estimate.cloud_key_resident_bytes == (
        bootstrap + keyswitch)
    monkeypatch.delenv('VEYL_NVIDIA_NTT2048_FIELD')
    assert estimate.keygen_peak_bytes == bootstrap + keyswitch + keyswitch_temp + secrets + tables + 1024**2

    generic = estimate_cuda_fullstack_memory(
        2048, lwe_dimension=992, keyswitch_decomp_length=14,
        use_monolithic_blind_rotate=False)
    assert generic.keygen_peak_bytes == estimate.keygen_peak_bytes
    assert generic.cloud_key_resident_bytes == bootstrap + keyswitch


@pytest.mark.parametrize('degree, bootstrap_length, peak_stage', [
    (1024, 2, 'encryption'),
    (8192, 3, 'transform'),
])
def test_bootstrap_can_set_the_keygen_peak(degree, bootstrap_length, peak_stage):
    estimate = estimate_cuda_fullstack_memory(
        degree, bootstrap_decomp_length=bootstrap_length,
        keyswitch_decomp_length=1)
    bootstrap_rows = 500 * 2 * bootstrap_length
    raw = bootstrap_rows * (2 * degree + 1) * 4
    if peak_stage == 'encryption':
        chunk = 1638 * degree * 5 * 8
        stage_peak = raw + bootstrap_rows * 2 * degree * 4 + degree * 8 + chunk
    else:
        stage_peak = raw + estimate.bootstrap_key_bytes

    assert stage_peak > (
        estimate.bootstrap_key_bytes + estimate.keyswitch_key_bytes + estimate.keyswitch_temp_bytes)
    assert estimate.keygen_peak_bytes == (
        stage_peak + (500 + degree) * 4 + estimate.ntt_table_bytes + 1024**2)


def test_estimate_cuda_fullstack_memory_scales_with_ring_degree():
    estimate_1024 = estimate_cuda_fullstack_memory(1024)
    estimate_2048 = estimate_cuda_fullstack_memory(2048)
    estimate_4096 = estimate_cuda_fullstack_memory(4096)
    generic_1024 = estimate_cuda_fullstack_memory(
        1024,
        use_monolithic_blind_rotate=False)

    assert estimate_1024.bootstrap_decomp_length == 2
    assert estimate_2048.bootstrap_decomp_length == 2
    assert estimate_4096.bootstrap_decomp_length == 3
    assert estimate_1024.bootstrap_key_bytes < estimate_2048.bootstrap_key_bytes < estimate_4096.bootstrap_key_bytes
    assert estimate_1024.keyswitch_key_bytes < estimate_2048.keyswitch_key_bytes < estimate_4096.keyswitch_key_bytes
    assert estimate_1024.keygen_peak_bytes < estimate_2048.keygen_peak_bytes < estimate_4096.keygen_peak_bytes
    assert (
        estimate_1024.gate_workspace_per_sample_bytes
        < estimate_2048.gate_workspace_per_sample_bytes
        < estimate_4096.gate_workspace_per_sample_bytes)
    assert estimate_1024.gate_workspace_fixed_bytes < generic_1024.gate_workspace_fixed_bytes
    assert estimate_1024.gate_workspace_per_sample_bytes < generic_1024.gate_workspace_per_sample_bytes
    assert (
        estimate_1024.cloud_key_resident_bytes == generic_1024.cloud_key_resident_bytes)
    assert estimate_1024.ntt_table_bytes > 0
    assert estimate_1024.expected_graph_runtime_overhead_bytes == 8 * 1024 * 1024
    from veyl_tfhe.nvidia.planner import workspace_cache_budget_bytes
    assert estimate_1024.workspace_cache_budget_bytes == workspace_cache_budget_bytes()
    assert estimate_1024.total_resident_bytes(1) > (
        estimate_1024.cloud_key_resident_bytes + estimate_1024.gate_workspace_bytes(1))


def test_estimate_cuda_fullstack_memory_keeps_generic_model_for_default_4096():
    estimate_4096 = estimate_cuda_fullstack_memory(4096)
    generic_4096 = estimate_cuda_fullstack_memory(
        4096,
        use_monolithic_blind_rotate=False)
    custom_two_level_4096 = estimate_cuda_fullstack_memory(
        4096,
        bootstrap_decomp_length=2)

    assert estimate_4096.gate_workspace_fixed_bytes == generic_4096.gate_workspace_fixed_bytes
    assert (
        estimate_4096.gate_workspace_per_sample_bytes
        == generic_4096.gate_workspace_per_sample_bytes)
    assert custom_two_level_4096.gate_workspace_fixed_bytes < generic_4096.gate_workspace_fixed_bytes
    assert (
        custom_two_level_4096.gate_workspace_per_sample_bytes
        < generic_4096.gate_workspace_per_sample_bytes)


@pytest.mark.parametrize('degree, fused_table_elems', [(4096, 4088), (8192, 8184)])
def test_large_generic_estimate_counts_single_key_and_fused_tables(degree, fused_table_elems):
    estimate = estimate_cuda_fullstack_memory(degree)
    assert estimate.cloud_key_resident_bytes == (
        estimate.bootstrap_key_bytes + estimate.keyswitch_key_bytes)
    assert estimate.ntt_table_bytes == (
        degree * (4 + 4 * 8) + fused_table_elems * 2 * 8)
    if degree == 4096:
        monolithic = estimate_cuda_fullstack_memory(
            4096, bootstrap_decomp_length=2, use_monolithic_blind_rotate=True)
        assert monolithic.cloud_key_resident_bytes == (
            monolithic.bootstrap_key_bytes + monolithic.keyswitch_key_bytes)


@pytest.mark.parametrize('degree', [4096, 8192])
def test_large_generic_estimate_counts_coop_barrier_workspace(degree):
    estimate = estimate_cuda_fullstack_memory(degree)
    base_per_sample = 2 * (
        2 * degree * 4
        + 2 * 3 * degree * 4
        + 2 * 3 * degree * 8
        + 2 * degree * 8
        + 2 * degree * 8
        + 2 * degree * 8
        + 500 * 4)
    coop_barrier_bytes = 10 * 32 * 4
    extracted = (degree + 1) * 4
    assert estimate.gate_workspace_per_sample_bytes == base_per_sample + coop_barrier_bytes + extracted

    # Non-3x2 large rings do not allocate cooperative barrier counters.
    two_level = estimate_cuda_fullstack_memory(
        degree, bootstrap_decomp_length=2, use_monolithic_blind_rotate=False)
    base_two_level = 2 * (
        2 * degree * 4
        + 2 * 2 * degree * 4
        + 2 * 2 * degree * 8
        + 2 * degree * 8
        + 2 * degree * 8
        + 2 * degree * 8
        + 500 * 4)
    assert two_level.gate_workspace_per_sample_bytes == base_two_level + extracted


@pytest.fixture
def mocked_planner(monkeypatch):
    from veyl_tfhe.nvidia import planner

    device = SimpleNamespace(device_id=0, total_global_mem=4 * 1024**3)
    memory = SimpleNamespace(free_bytes=4 * 1024**3)
    monkeypatch.setattr(planner.NvidiaRuntime, 'get_device_info', lambda device_id: device)
    monkeypatch.setattr(planner.NvidiaRuntime, 'get_memory_info', lambda device_id: memory)
    monkeypatch.setattr(planner, 'workspace_cache_budget_bytes', lambda device_id: 64 * 1024**2)
    monkeypatch.setattr(planner, '_device_supports_default_monolithic_blind_rotate',
                        lambda *args, **kwargs: True)
    return planner


def test_planner_inherits_default_profile(mocked_planner):
    default = mocked_planner.plan_cuda_fullstack().estimate
    explicit = mocked_planner.plan_cuda_fullstack(parameters=VeylParameters()).estimate
    assert default == explicit
    assert (default.lwe_dimension, default.tlwe_polynomial_degree) == (992, 2048)
    assert default.keyswitch_decomp_length == 14
    assert mocked_planner.plan_cuda_fullstack(2048).estimate == default
    with pytest.raises(ValueError, match='tlwe_polynomial_degree=1024 conflicts'):
        mocked_planner.plan_cuda_fullstack(1024)


def test_research_parameters_and_sweep_keep_research_estimates(mocked_planner):
    sweep = mocked_planner.supported_fullstack_ring_degrees(
        candidate_degrees=(1024, 2048, 4096, 8192, 16384))
    assert tuple(plan.estimate.tlwe_polynomial_degree for plan in sweep) == (1024, 2048, 4096, 8192, 16384)
    expected_ks_l = {1024: 12, 2048: 12, 4096: 14, 8192: 14, 16384: 14}
    for plan in sweep:
        estimate = plan.estimate
        assert estimate.lwe_dimension == 500
        assert estimate.keyswitch_decomp_length == expected_ks_l[estimate.tlwe_polynomial_degree]
        assert estimate == mocked_planner.plan_cuda_fullstack(parameters=VeylParameters(
            security_profile=None, tlwe_polynomial_degree=estimate.tlwe_polynomial_degree)).estimate
    with pytest.raises(ValueError, match='ring degree conflicts'):
        mocked_planner.plan_cuda_fullstack(1024, parameters=VeylParameters())



def test_seeded_keyswitch_planner_counts_only_seed_and_bodies(monkeypatch):
    monkeypatch.setenv('VEYL_SEEDED_KEYSWITCH', '1')
    estimate = estimate_cuda_fullstack_memory(2048, lwe_dimension=992, keyswitch_decomp_length=14)
    assert estimate.keyswitch_key_bytes == 2048 * 14 * 4 + 32
    assert estimate.keyswitch_temp_bytes == 0
    assert estimate.cloud_key_resident_bytes == estimate.bootstrap_key_bytes + estimate.keyswitch_key_bytes


@pytest.mark.parametrize('missing_name', ['cuda', 'cuda.bindings', 'cuda.bindings.runtime'])
def test_offline_estimate_uses_fallback_and_preserves_overrides(monkeypatch, missing_name):
    from veyl_tfhe.nvidia import _workspace

    def raise_missing(device_id=0):
        raise ModuleNotFoundError(f"No module named '{missing_name}'", name=missing_name)

    monkeypatch.setattr(_workspace.NvidiaRuntime, 'get_device_info', staticmethod(raise_missing))
    monkeypatch.delenv('VEYL_WORKSPACE_CACHE_MB', raising=False)
    _workspace.device_info.cache_clear()
    _workspace._cache_budget.cache_clear()
    try:
        offline = estimate_cuda_fullstack_memory(2048)
        assert offline.workspace_cache_budget_bytes == 64 * 1024**2

        explicit = estimate_cuda_fullstack_memory(2048, workspace_cache_budget_bytes=128 * 1024**2)
        assert explicit.workspace_cache_budget_bytes == 128 * 1024**2

        monkeypatch.setenv('VEYL_WORKSPACE_CACHE_MB', '96')
        env_override = estimate_cuda_fullstack_memory(2048)
        assert env_override.workspace_cache_budget_bytes == 96 * 1024**2
    finally:
        _workspace.device_info.cache_clear()
        _workspace._cache_budget.cache_clear()


@pytest.mark.parametrize('exc', [
    ImportError('libcudart.so.12: cannot open shared object file'),
    ModuleNotFoundError("No module named 'broken_cuda_dep'", name='broken_cuda_dep'),
])
def test_offline_estimate_reraises_broken_cuda_import(monkeypatch, exc):
    from veyl_tfhe.nvidia import _workspace

    def raise_broken(device_id=0):
        raise exc

    monkeypatch.setattr(_workspace.NvidiaRuntime, 'get_device_info', staticmethod(raise_broken))
    monkeypatch.delenv('VEYL_WORKSPACE_CACHE_MB', raising=False)
    _workspace.device_info.cache_clear()
    _workspace._cache_budget.cache_clear()
    try:
        with pytest.raises(type(exc)):
            estimate_cuda_fullstack_memory(2048)
    finally:
        _workspace.device_info.cache_clear()
        _workspace._cache_budget.cache_clear()


@pytest.mark.parametrize('error_type', [RuntimeError, ValueError])
def test_device_info_recovers_after_runtime_or_value_error(monkeypatch, error_type):
    from veyl_tfhe import clear_nvidia_caches
    from veyl_tfhe.nvidia import _workspace

    real_device = SimpleNamespace(device_id=0, multiprocessors=16, total_global_mem=16 * 1024**3)
    state = {'fail': True}

    def get_info(device_id=0):
        if state['fail']:
            raise error_type('temporary cuda failure')
        return real_device

    monkeypatch.setattr(_workspace.NvidiaRuntime, 'get_device_info', staticmethod(get_info))
    monkeypatch.delenv('VEYL_WORKSPACE_CACHE_MB', raising=False)
    monkeypatch.delenv('CUDA_PATH', raising=False)
    monkeypatch.delenv('CUDA_HOME', raising=False)
    _workspace.device_info.cache_clear()
    _workspace._cache_budget.cache_clear()
    try:
        assert _workspace.device_info(0) is None
        assert _workspace.workspace_cache_budget_bytes(0) == 64 * 1024**2

        state['fail'] = False
        monkeypatch.setenv('CUDA_PATH', '/custom/cuda')
        assert _workspace.device_info(0) is real_device
        assert _workspace.workspace_cache_budget_bytes(0) == 256 * 1024**2

        state['fail'] = True
        _workspace.device_info.cache_clear()
        _workspace._cache_budget.cache_clear()
        assert _workspace.device_info(0) is None
        state['fail'] = False
        clear_nvidia_caches(free_cupy_pool=False)
        assert _workspace.device_info(0) is real_device
    finally:
        _workspace.device_info.cache_clear()
        _workspace._cache_budget.cache_clear()


def test_plan_cuda_fullstack_propagates_missing_cuda_bindings(monkeypatch):
    import sys
    from pathlib import Path
    from veyl_tfhe.nvidia import NvidiaRuntime, plan_cuda_fullstack

    for name in ('cuda', 'cuda.bindings', 'cuda.bindings.runtime'):
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.delenv('CUDA_PATH', raising=False)
    monkeypatch.delenv('CUDA_HOME', raising=False)
    orig_exists = Path.exists
    monkeypatch.setattr(
        Path, 'exists',
        lambda self: False if str(self) in ('/usr/local/cuda', '/usr') else orig_exists(self),
    )

    with pytest.raises(ModuleNotFoundError):
        plan_cuda_fullstack()
    with pytest.raises(ModuleNotFoundError):
        NvidiaRuntime.device_count()
    with pytest.raises(ModuleNotFoundError):
        NvidiaRuntime(0)


@pytest.mark.parametrize('lanes, delta, expected_max', [
    (1, -1, 0),
    (1, 0, 1),
    (1, 1, 1),
    (2, -1, 1),
    (2, 0, 2),
    (2, 1, 2),
])
def test_planner_capacity_boundaries(mocked_planner, monkeypatch, lanes, delta, expected_max):
    estimate = mocked_planner.plan_cuda_fullstack().estimate
    usable = estimate.total_resident_bytes(lanes) + delta
    monkeypatch.setattr(
        mocked_planner.NvidiaRuntime, 'get_memory_info',
        lambda device_id: SimpleNamespace(free_bytes=usable),
    )

    plan = mocked_planner.plan_cuda_fullstack(
        batch_size=max(1, expected_max), memory_fraction=1.0, reserved_bytes=0)
    assert plan.usable_bytes == usable
    assert plan.can_build_keys is True
    assert plan.recommended_max_batch_size == expected_max
    if expected_max > 0:
        assert plan.fits_requested_batch is True
    else:
        assert plan.fits_requested_batch is False

    next_plan = mocked_planner.plan_cuda_fullstack(
        batch_size=expected_max + 1, memory_fraction=1.0, reserved_bytes=0)
    assert next_plan.recommended_max_batch_size == expected_max
    assert next_plan.fits_requested_batch is False


def test_planner_reports_zero_when_keys_cannot_fit_despite_execution_headroom(
        mocked_planner, monkeypatch):
    monkeypatch.setattr(mocked_planner, 'workspace_cache_budget_bytes', lambda device_id: 0)
    estimate = mocked_planner.plan_cuda_fullstack().estimate
    usable = estimate.keygen_peak_bytes - 1
    assert usable > estimate.total_resident_bytes(1)

    monkeypatch.setattr(
        mocked_planner.NvidiaRuntime, 'get_memory_info',
        lambda device_id: SimpleNamespace(free_bytes=usable),
    )
    plan = mocked_planner.plan_cuda_fullstack(
        batch_size=1, memory_fraction=1.0, reserved_bytes=0)
    assert plan.can_build_keys is False
    assert plan.recommended_max_batch_size == 0
    assert plan.fits_requested_batch is False


@pytest.mark.parametrize('degree', [1024, 2048])
def test_monolithic_cooperative_workspace(degree):
    estimate = estimate_cuda_fullstack_memory(degree, lwe_dimension=500,
                                             use_monolithic_blind_rotate=True)
    slots = 2 * (2 * degree + 500) * 4
    extracted = (degree + 1) * 4
    exchange = 2 * 2 * degree * 8
    barrier = 32 * 4
    assert estimate.gate_workspace_bytes(8) == 2 * 500 * 4 + 8 * (
        slots + extracted + exchange + barrier)


@pytest.mark.parametrize('blank', ['', '   '])
def test_blank_lane_override(monkeypatch, blank):
    from veyl_tfhe.nvidia import planner

    monkeypatch.setattr(planner, 'workspace_cache_budget_bytes', lambda device_id: 1024)
    monkeypatch.setenv('VEYL_MAX_GATE_LANES', blank)
    assert planner._lane_settings(0) == (1024, None)


@pytest.mark.parametrize('field', ['tlwe_mask_size', 'lwe_dimension', 'bootstrap_decomp_length'])
@pytest.mark.parametrize('value', [0, -1])
def test_invalid_planner_dimensions(field, value):
    with pytest.raises(ValueError, match=field):
        estimate_cuda_fullstack_memory(1024, **{field: value})


def test_2048_workspace_excludes_exchange_above_cooperative_cap():
    estimate = estimate_cuda_fullstack_memory(2048, lwe_dimension=500,
                                             use_monolithic_blind_rotate=True)
    slots = 2 * (2 * 2048 + 500) * 4
    extracted = (2048 + 1) * 4
    assert estimate.gate_workspace_bytes(16) == 2 * 500 * 4 + 16 * (slots + extracted)
