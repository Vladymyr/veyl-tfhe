"""CPU-only checks of blind-rotation variant dispatch, fallbacks, and occupancy probes."""

from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from veyl_tfhe.nvidia import _driver
from utils import mock_cuda_graphs


@pytest.fixture
def make_rotation_backend(monkeypatch):
    from veyl_tfhe.nvidia import tgsw
    from veyl_tfhe.nvidia.profiling import set_enabled

    def _make(degree=2048):
        backend = tgsw.NvidiaTGswNTT.__new__(tgsw.NvidiaTGswNTT)
        backend._workspace_lock = RLock()
        backend._destroy_graph_state = Mock()
        backend.ring = SimpleNamespace(degree=degree)

        if degree == 2048:
            backend._monolithic_blind_rotate_variant = '2048'
            backend._use_monolithic_blind_rotate = True
            backend._monolithic_chunk_size = 1
            backend._grouped_2048_available = True
            backend._grouped_2048_failures = 0
            backend._coop_2048_tile_batch = 0
            backend._coop_2048_sample_capacity = 0
            backend._coop_2048_failures = 0
            backend.params = SimpleNamespace(tlwe_params=SimpleNamespace(polynomial_degree=2048))
            workspaces = [SimpleNamespace(
                blind_rotate_graph_states={}, blind_rotate_graph_failed=set(),
                step_views=list(range(4)), chunk_size_values={1: 1},
            ) for _ in range(2)]
            key = SimpleNamespace(data=SimpleNamespace(ptr=123))
        elif degree == 1024:
            backend._monolithic_blind_rotate_variant = '1024'
            backend._use_monolithic_blind_rotate = True
            backend._monolithic_chunk_size = 4
            backend._chunk_1024_fused_available = True
            backend._coop_1024_tile_batch = 8
            backend._coop_1024_fused_tile_batch = 24
            backend._coop_1024_sm_count = 16
            backend._shared_ntt_tables = SimpleNamespace(cdata_fw='fw', cdata_inv='inv', shift_powers='sp')
            backend._shared_ntt_1024_fused_tables = SimpleNamespace(
                forward_twiddles='fwd1024', inverse_twiddles='inv1024')
            backend.params = SimpleNamespace(tlwe_params=SimpleNamespace(polynomial_degree=1024))
            workspaces = [SimpleNamespace(
                blind_rotate_graph_states={}, blind_rotate_graph_failed=set(),
                step_views=list(range(8)), chunk_size_values={i: i for i in range(9)},
                coop_exchange_u64=object(), coop_barrier_counter=SimpleNamespace(fill=Mock()),
                power_count_arg=3, batch_len_arg=1, key_row_stride_arg=8192,
                log2_base_arg=10, mask_arg=1023, half_base_arg=512, offset_arg=0,
                powers=object(), accum_view=object(),
            ) for _ in range(2)]
            key = SimpleNamespace(data=SimpleNamespace(ptr=456))
        else:
            backend._monolithic_blind_rotate_variant = None
            backend._use_monolithic_blind_rotate = False
            backend._monolithic_chunk_size = 1
            backend._fused_large_ntt_available = True
            backend._fused_large_ntt_failures = 0
            backend._coop_large_tile_batch = 0
            backend._coop_large_sample_capacity = 0
            backend._coop_large_failures = 0
            backend._shared_ntt_4096_fused_tables = SimpleNamespace(
                forward_twiddles='fwd4096', inverse_twiddles='inv4096')
            backend._shared_ntt_8192_fused_tables = SimpleNamespace(
                forward_twiddles='fwd8192', inverse_twiddles='inv8192')
            backend.params = SimpleNamespace(
                decomp_length=3,
                tlwe_params=SimpleNamespace(polynomial_degree=degree, mask_size=1))
            workspaces = [SimpleNamespace(
                blind_rotate_graph_states={}, blind_rotate_graph_failed=set(),
                step_views=list(range(4)), chunk_size_values={1: 1},
                batch_len_arg=2, output_polynomials_arg=2, decomp_length_arg=3,
                power_count_arg=3, log2_base_arg=8, mask_arg=255, half_base_arg=128,
                offset_arg=0, key_row_stride_arg=12 * degree,
                accum_view=object(), tr_sample=object(),
                transformed_result=object(), inverse_work=object(), powers=object(),
                coop_barrier_counter=SimpleNamespace(fill=Mock()),
                power_step=SimpleNamespace(fill=Mock()),
                key_step=SimpleNamespace(fill=Mock()),
            ) for _ in range(2)]
            key = SimpleNamespace(data=SimpleNamespace(ptr=777))

        monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(cuda=SimpleNamespace(
            get_current_stream=lambda: SimpleNamespace(ptr=17),
            Stream=lambda **kwargs: SimpleNamespace(ptr=19))))
        mock_cuda_graphs(monkeypatch, tgsw.driver)
        monkeypatch.setenv('VEYL_NVIDIA_PROFILE', '0')
        set_enabled(False)
        return tgsw, backend, workspaces, key

    return _make


def _enable_coop_2048(backend, workspaces):
    backend._coop_2048_tile_batch = 8
    for workspace in workspaces:
        workspace.coop_exchange_u64 = object()
        workspace.coop_barrier_counter = SimpleNamespace(fill=Mock())
        workspace.power_count_arg = 3
    backend._launch_coop_2048 = Mock()


def _resident_stub(key):
    stub = SimpleNamespace(fused=False, layouts=[])

    def set_layout(fused):
        stub.fused = bool(fused)
        stub.layouts.append(stub.fused)
        return key

    stub.set_layout = set_layout
    return stub


@pytest.mark.parametrize('batch,control', [(8, '1'), (9, '1'), (1, '0')])
def test_coop_2048_dispatch_boundary_and_graph_reuse(make_rotation_backend, monkeypatch, batch, control):
    module, backend, workspaces, key = make_rotation_backend(2048)
    _enable_coop_2048(backend, workspaces)
    backend._launch_monolithic_blind_rotate_chunk = Mock()
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', control)
    result = backend._run_blind_rotate_workspaces(workspaces, key, 3, batch)
    cooperative = control == '1' and batch <= 8
    assert result is workspaces[1]
    assert backend._last_blind_rotate_variant == ('2048_coop2' if cooperative else '2048_grouped')
    assert backend._last_blind_rotate_mode == ('cooperative' if cooperative else 'graph')
    assert not backend._last_blind_rotate_fallback
    assert backend._launch_coop_2048.call_count == int(cooperative)
    assert module.driver.cuGraphLaunch.call_count == int(not cooperative)
    assert len(workspaces[0].blind_rotate_graph_states) == int(not cooperative)


def test_coop_control_is_frozen_and_counters_reset(make_rotation_backend, monkeypatch):
    _, backend, workspaces, key = make_rotation_backend(2048)
    _enable_coop_2048(backend, workspaces)
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')

    def clear(_value):
        monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '0')

    workspaces[0].coop_barrier_counter.fill.side_effect = clear
    for _ in range(2):
        monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
        backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
    assert backend._launch_coop_2048.call_count == 2
    workspaces[0].coop_barrier_counter.fill.assert_called_with(0)


@pytest.mark.parametrize('status', [701, 700])
def test_coop_2048_launch_rejection_is_sticky_and_faults_propagate(make_rotation_backend, monkeypatch, status):
    _, backend, workspaces, key = make_rotation_backend(2048)
    _enable_coop_2048(backend, workspaces)
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    backend._launch_coop_2048.side_effect = _driver.CudaDriverError(status, 'cuLaunchCooperativeKernel')
    backend._launch_monolithic_blind_rotate_chunk = Mock()
    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
        assert backend._coop_2048_tile_batch == 8
        assert not backend._launch_monolithic_blind_rotate_chunk.called
    else:
        backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
        assert backend._coop_2048_tile_batch == 0 and backend._coop_2048_failures == 1
        assert backend._last_blind_rotate_variant == '2048_grouped'
        assert backend._last_blind_rotate_fallback
        assert set(workspaces[0].blind_rotate_graph_states) == {(123, '2048_grouped')}
        backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
        assert backend._launch_coop_2048.call_count == 1
        assert not backend._last_blind_rotate_fallback


@pytest.mark.parametrize('blocks,expected_capacity,expected_cap', [(1, 8, 8), (2, 16, 8), (0, 0, 0)])
def test_coop_2048_capacity_and_occupancy_errors(make_rotation_backend, monkeypatch, blocks, expected_capacity, expected_cap):
    module, backend, _, _ = make_rotation_backend(2048)
    backend._external_product_kernel = SimpleNamespace(blind_rotate_2048_2x2_coop2='coop2048')
    query = Mock(return_value=(0, blocks))
    monkeypatch.setattr(module.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', query)
    backend._enable_coop_2048({'MultiProcessorCount': 16})
    query.assert_called_once_with('coop2048', 256, 0)
    assert backend._coop_2048_sample_capacity == expected_capacity
    assert backend._coop_2048_tile_batch == expected_cap


@pytest.mark.parametrize('status', [1, 700])
def test_coop_2048_occupancy_error_preserves_grouped_or_propagates_fault(make_rotation_backend, monkeypatch, status):
    module, backend, _, _ = make_rotation_backend(2048)
    backend._external_product_kernel = SimpleNamespace(blind_rotate_2048_2x2_coop2=object())
    monkeypatch.setattr(module.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor',
                        Mock(return_value=(status,)))
    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._enable_coop_2048({'MultiProcessorCount': 16})
    else:
        backend._enable_coop_2048({'MultiProcessorCount': 16})
        assert backend._coop_2048_failures == 1
        assert backend._grouped_2048_available


def test_rotation_variant_is_frozen_and_graphs_are_separate(make_rotation_backend, monkeypatch):
    module, backend, workspaces, key = make_rotation_backend(2048)
    calls = []

    def launch(*args, variant, **kwargs):
        calls.append(variant)
        monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '0')

    backend._launch_monolithic_blind_rotate_chunk = launch
    for value in ('1', '0', '1', '0'):
        monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', value)
        backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
        assert backend._last_blind_rotate_variant == ('2048_grouped' if value == '1' else '2048')
    assert set(workspaces[0].blind_rotate_graph_states) == {(123, '2048'), (123, '2048_grouped')}
    assert module.driver.cuGraphLaunch.call_count == 4


@pytest.mark.parametrize('where', ['capture', 'graph', 'explicit'])
@pytest.mark.parametrize('status', [701, 700])
def test_rotation_fallback_only_on_pre_enqueue_rejection(
        make_rotation_backend, monkeypatch, where, status):
    module, backend, workspaces, key = make_rotation_backend(2048)
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    calls = []

    def launch(source, dest, key, *, step_idx, variant, **kwargs):
        calls.append((step_idx, variant, source))
        if variant == '2048_grouped' and (where == 'capture' or step_idx == 1):
            raise _driver.CudaDriverError(status, 'cuLaunchKernel')

    backend._launch_monolithic_blind_rotate_chunk = launch
    if where == 'graph':
        backend._ensure_blind_rotate_graph = Mock(return_value=SimpleNamespace(graph_exec=1))
        monkeypatch.setattr(module.driver, 'cuGraphLaunch', Mock(side_effect=[(status,), (0,)]))
    elif where == 'explicit':
        backend._ensure_blind_rotate_graph = Mock(return_value=None)
    if status != 701:
        with pytest.raises(_driver.CudaDriverError) as caught:
            backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
        assert caught.value.code == status
        assert backend._grouped_2048_available
        assert not any(variant == '2048' for _, variant, _ in calls)
        return
    backend._run_blind_rotate_workspaces(workspaces, key, 3, 1)
    assert not backend._grouped_2048_available
    assert backend._last_blind_rotate_variant == '2048'
    assert backend._last_blind_rotate_fallback
    if where == 'explicit':
        assert [(step, variant) for step, variant, _ in calls] == [
            (0, '2048_grouped'), (1, '2048_grouped'), (1, '2048'), (2, '2048')]
        assert calls[1][2] is calls[2][2] is workspaces[1]


def test_rotation_capture_and_cleanup_error_handling(make_rotation_backend, monkeypatch):
    module, backend, workspaces, key = make_rotation_backend(2048)
    backend._launch_monolithic_blind_rotate_chunk = Mock()
    monkeypatch.setattr(module.driver, 'cuGraphInstantiate', Mock(side_effect=[(801,), (0, 21)]))
    assert backend._ensure_blind_rotate_graph(workspaces, key, 3, '2048_grouped') is None
    assert backend._ensure_blind_rotate_graph(workspaces, key, 3, '2048') is not None
    assert workspaces[0].blind_rotate_graph_failed == {(123, '2048_grouped')}
    backend._workspace_cache = {}
    backend._blind_rotate_workspace_cache = {0: workspaces[0]}
    backend.drop_key_graphs(123)
    assert not workspaces[0].blind_rotate_graph_states
    assert not workspaces[0].blind_rotate_graph_failed

    backend._launch_monolithic_blind_rotate_chunk = Mock(
        side_effect=_driver.CudaDriverError(701, 'cuLaunchKernel'))
    monkeypatch.setattr(module.driver, 'cuStreamEndCapture', Mock(return_value=(700,)))
    with pytest.raises(_driver.CudaDriverError) as caught:
        backend._ensure_blind_rotate_graph(workspaces, key, 3, '2048_grouped')
    assert caught.value.code == 700

    monkeypatch.setattr(module.driver, 'cuGraphExecDestroy', Mock(return_value=(700,)))
    with pytest.raises(_driver.CudaDriverError) as caught:
        module.NvidiaTGswNTT._destroy_graph_state(
            backend, SimpleNamespace(graph_exec=1, graph=2), strict=True)
    assert caught.value.code == 700


@pytest.mark.parametrize('status', [1, 700])
def test_grouped_attribute_setup_errors(make_rotation_backend, status):
    _, backend, _, _ = make_rotation_backend(2048)
    backend._external_product_kernel = SimpleNamespace(blind_rotate_chunk_2048_2x2_grouped=object())
    backend._configure_2048_function = Mock(side_effect=_driver.CudaDriverError(status, 'cuFuncSetAttribute'))
    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._enable_grouped_2048()
    else:
        backend._enable_grouped_2048()
        assert not backend._grouped_2048_available
        assert backend._grouped_2048_failures == 1
        assert backend._monolithic_blind_rotate_variant == '2048'


def test_2048_diagnostic_switches_and_ineligible_paths(make_rotation_backend, monkeypatch):
    _, backend, workspaces, _ = make_rotation_backend(2048)
    _enable_coop_2048(backend, workspaces)
    backend._grouped_2048_fused_available = True
    backend._coop_2048_fused_tile_batch = 8

    for env in ('VEYL_NVIDIA_FUSED_2048', 'VEYL_NVIDIA_FUSED_COOP_2048', 'VEYL_NVIDIA_FUSED_GROUPED_2048'):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')

    assert backend._blind_rotate_variant(1) == '2048_coop2_fused'
    assert backend._blind_rotate_variant(9) == '2048_grouped_fused'

    with monkeypatch.context() as m:
        m.setenv('VEYL_NVIDIA_GROUPED_2048', '0')
        assert backend._blind_rotate_variant(1) == '2048'
    with monkeypatch.context() as m:
        m.setenv('VEYL_NVIDIA_FUSED_2048', '0')
        assert backend._blind_rotate_variant(1) == '2048_coop2'
        assert backend._blind_rotate_variant(9) == '2048_grouped'
    with monkeypatch.context() as m:
        m.setenv('VEYL_NVIDIA_FUSED_COOP_2048', '0')
        assert backend._blind_rotate_variant(4) == '2048_coop2'
        assert backend._blind_rotate_variant(9) == '2048_grouped_fused'
    with monkeypatch.context() as m:
        m.setenv('VEYL_NVIDIA_FUSED_GROUPED_2048', '0')
        assert backend._blind_rotate_variant(4) == '2048_coop2_fused'
        assert backend._blind_rotate_variant(9) == '2048_grouped'

    for variant, available, expected in [('2048_48k', True, '2048_48k'), (None, True, 'generic'), ('2048', False, '2048')]:
        backend._monolithic_blind_rotate_variant = variant
        backend._grouped_2048_available = available
        assert backend._blind_rotate_variant() == expected


def test_pair_barrier_parity_slot_lifetime():
    seen = set()

    def visit(p0, p1):
        if (p0, p1) in seen:
            return
        seen.add((p0, p1))
        for g, position in enumerate((p0, p1)):
            if position == 12:
                continue
            step, phase = divmod(position, 3)
            other = (p1, p0)[g]
            if phase == 0 and step >= 2:
                assert other // 3 >= step - 1, 'overwriting an unread parity slot'
            if phase == 2:
                arrivals = sum(p // 3 + (p % 3 == 2) for p in (p0, p1))
                if arrivals < 2 * (step + 1):
                    continue
                latest_write = other // 3 - (other % 3 == 0)
                assert latest_write - ((latest_write - step) & 1) == step
            visit(p0 + (g == 0), p1 + (g == 1))

    visit(0, 0)
    assert (12, 12) in seen


def test_fused_1024_dispatch_boundaries_and_switches(make_rotation_backend, monkeypatch):
    _, backend, _, _ = make_rotation_backend(1024)
    for env in ('VEYL_NVIDIA_FUSED_1024', 'VEYL_NVIDIA_FUSED_COOP_1024', 'VEYL_NVIDIA_FUSED_CHUNK_1024'):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '1')

    # Boundary transitions across coop2/chunk wave thresholds
    for batch, expected in [(1, '1024_coop2_fused'), (8, '1024_coop2_fused'),
                            (9, '1024_fused'), (16, '1024_fused'),
                            (17, '1024_coop2_fused'), (24, '1024_coop2_fused'),
                            (25, '1024_fused')]:
        assert backend._blind_rotate_variant(batch) == expected

    # Documented diagnostic fallback switches
    for env, batch, expected in [
        ('VEYL_NVIDIA_FUSED_1024', 1, '1024_coop2'),
        ('VEYL_NVIDIA_FUSED_1024', 17, '1024'),
        ('VEYL_NVIDIA_FUSED_COOP_1024', 4, '1024_coop2'),
        ('VEYL_NVIDIA_FUSED_CHUNK_1024', 9, '1024'),
        ('VEYL_NVIDIA_COOP_BLIND_ROTATE', 1, '1024_fused'),
    ]:
        with monkeypatch.context() as m:
            m.setenv(env, '0')
            assert backend._blind_rotate_variant(batch) == expected


def test_fused_1024_coop_and_chunk_fallback(make_rotation_backend, monkeypatch):
    _, backend, workspaces, key = make_rotation_backend(1024)
    resident = _resident_stub(key)
    backend._launch_coop_1024_fused = Mock(
        side_effect=_driver.CudaDriverError(701, 'cuLaunchCooperativeKernel'))
    launched = []

    def chunk_launch(src, dst, k, *, variant, **kwargs):
        launched.append((variant, int(k.data.ptr), resident.fused))
        if variant == '1024_fused':
            raise _driver.CudaDriverError(701, 'cuLaunchKernel')

    backend._launch_monolithic_blind_rotate_chunk = chunk_launch
    for env in ('VEYL_NVIDIA_FUSED_1024', 'VEYL_NVIDIA_FUSED_COOP_1024', 'VEYL_NVIDIA_FUSED_CHUNK_1024'):
        monkeypatch.delenv(env, raising=False)
    monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '1')

    backend._run_blind_rotate_workspaces(workspaces, key, 3, 1, resident=resident)
    assert backend._coop_1024_fused_tile_batch == 0
    assert not backend._chunk_1024_fused_available
    assert backend._last_blind_rotate_variant == '1024'
    assert backend._last_blind_rotate_fallback
    assert launched == [('1024_fused', 456, True), ('1024', 456, False)]


@pytest.mark.parametrize('degree,env_on,env_off,fused_variant,base_variant', [
    (2048, {'VEYL_NVIDIA_GROUPED_2048': '1', 'VEYL_NVIDIA_COOP_2048': '0', 'VEYL_NVIDIA_FUSED_2048': '1'},
     {'VEYL_NVIDIA_FUSED_2048': '0'}, '2048_grouped_fused', '2048_grouped'),
    (1024, {'VEYL_NVIDIA_COOP_BLIND_ROTATE': '0', 'VEYL_NVIDIA_FUSED_1024': '1'},
     {'VEYL_NVIDIA_FUSED_1024': '0'}, '1024_fused', '1024'),
    (4096, {'VEYL_NVIDIA_FUSED_LARGE_NTT': '1'}, {'VEYL_NVIDIA_FUSED_LARGE_NTT': '0'},
     'generic_fused_4096', 'generic'),
    (8192, {'VEYL_NVIDIA_FUSED_LARGE_NTT': '1'}, {'VEYL_NVIDIA_FUSED_LARGE_NTT': '0'},
     'generic_fused_8192', 'generic'),
])
def test_fused_resident_layout_and_graph_separation(
        make_rotation_backend, monkeypatch, degree, env_on, env_off, fused_variant, base_variant):
    _, backend, workspaces, key = make_rotation_backend(degree)
    if degree == 2048:
        backend._grouped_2048_fused_available = True
    resident = _resident_stub(key)
    seen = []

    if degree in (1024, 2048):
        backend._launch_monolithic_blind_rotate_chunk = lambda src, dst, k, *, variant, **kw: seen.append((variant, resident.fused))
        backend._workspace_cache = {}
        backend._blind_rotate_workspace_cache = {0: workspaces[0]}
    else:
        backend._launch_fused_large_blind_rotate_step = lambda src, dst, k, *, variant, **kw: seen.append((variant, resident.fused))
        backend._launch_shifted_external_product_accumulate_sequence_full_key = lambda src, dst, k, **kw: seen.append(('generic', resident.fused))
        backend._workspace_cache = {0: workspaces[0]}
        backend._blind_rotate_workspace_cache = {}

    for k, v in env_on.items():
        monkeypatch.setenv(k, v)
    batch = 9 if degree in (1024, 2048) else 2
    backend._run_blind_rotate_workspaces(workspaces, key, 3, batch, resident=resident)
    assert backend._last_blind_rotate_variant == fused_variant

    for k, v in env_off.items():
        monkeypatch.setenv(k, v)
    backend._run_blind_rotate_workspaces(workspaces, key, 3, batch, resident=resident)
    assert backend._last_blind_rotate_variant == base_variant
    assert resident.layouts == [True, False]
    ptr = int(key.data.ptr)
    assert set(workspaces[0].blind_rotate_graph_states) == {(ptr, fused_variant), (ptr, base_variant)}

    backend.drop_key_graphs(ptr)
    assert not workspaces[0].blind_rotate_graph_states


@pytest.mark.parametrize('degree,where,status', [
    (4096, 'capture', 701), (4096, 'graph', 701), (4096, 'explicit', 701),
    (4096, 'capture', 700), (4096, 'graph', 700), (4096, 'explicit', 700),
    (8192, 'capture', 701),
])
def test_fused_large_ntt_launch_rejection_fallback(
        make_rotation_backend, monkeypatch, degree, where, status):
    module, backend, workspaces, key = make_rotation_backend(degree)
    resident = _resident_stub(key)
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')

    def launch_fused(src, dst, k, *, step_arg, variant, **kwargs):
        if where == 'capture' or step_arg == 1:
            raise _driver.CudaDriverError(status, 'cuLaunchKernel')

    backend._launch_fused_large_blind_rotate_step = launch_fused
    backend._launch_shifted_external_product_accumulate_sequence_full_key = Mock()
    if where == 'graph':
        backend._ensure_blind_rotate_graph = Mock(return_value=SimpleNamespace(graph_exec=1))
        monkeypatch.setattr(module.driver, 'cuGraphLaunch', Mock(side_effect=[(status,), (0,)]))
    elif where == 'explicit':
        backend._ensure_blind_rotate_graph = Mock(return_value=None)

    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=resident)
        assert backend._fused_large_ntt_available
        return

    backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=resident)
    assert not backend._fused_large_ntt_available
    assert backend._fused_large_ntt_failures == 1
    assert backend._last_blind_rotate_variant == 'generic'
    assert backend._last_blind_rotate_fallback
    assert resident.fused is False


@pytest.mark.parametrize('degree,capacity,block_size,smem', [
    (4096, 4, 192, 12 * 1024),
    (8192, 2, 384, 24 * 1024),
])
def test_coop_large_dispatch_and_occupancy_probe(
        make_rotation_backend, monkeypatch, degree, capacity, block_size, smem):
    module, backend, workspaces, key = make_rotation_backend(degree)
    fn_name = f'blind_rotate_{degree}_3x2_coop16_fused'
    backend._external_product_kernel = SimpleNamespace(**{fn_name: f'coop_{degree}'})
    attrs = {
        'CooperativeLaunch': 1, 'MaxThreadsPerBlock': 1024,
        'MaxSharedMemoryPerBlock': smem, 'MultiProcessorCount': 16,
    }
    monkeypatch.setattr(module.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', Mock(return_value=(0, 0)))
    backend._enable_coop_large_ntt(attrs)
    assert backend._coop_large_tile_batch == 0

    query = Mock(return_value=(0, capacity))
    monkeypatch.setattr(module.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', query)
    backend._enable_coop_large_ntt(attrs)
    query.assert_called_once_with(f'coop_{degree}', block_size, 0)
    assert backend._coop_large_tile_batch == capacity

    monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')
    monkeypatch.delenv('VEYL_NVIDIA_COOP_LARGE', raising=False)
    assert backend._blind_rotate_variant(capacity) == f'generic_coop16_{degree}_fused'
    assert backend._blind_rotate_variant(capacity + 1) == f'generic_fused_{degree}'

    backend._launch_coop_large_fused = Mock()
    result = backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=_resident_stub(key))
    assert result is workspaces[1] and backend._last_blind_rotate_mode == 'cooperative'

    monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '0')
    assert backend._blind_rotate_variant(1) == f'generic_fused_{degree}'
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '0')
    assert backend._blind_rotate_variant(1) == 'generic'


@pytest.mark.parametrize('status', [1, 700])
def test_coop_large_occupancy_error_and_ineligible_device(make_rotation_backend, monkeypatch, status):
    module, backend, _, _ = make_rotation_backend(4096)
    backend._external_product_kernel = SimpleNamespace(blind_rotate_4096_3x2_coop16_fused=object())
    base_attrs = {
        'CooperativeLaunch': 1, 'MaxThreadsPerBlock': 1024,
        'MaxSharedMemoryPerBlock': 48 * 1024, 'MultiProcessorCount': 16,
    }
    query = Mock(return_value=(status,))
    monkeypatch.setattr(module.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', query)
    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._enable_coop_large_ntt(base_attrs)
    else:
        backend._enable_coop_large_ntt(base_attrs)
        assert backend._coop_large_tile_batch == 0 and backend._coop_large_failures == 1
        assert backend._fused_large_ntt_available
        query.reset_mock()
        backend._enable_coop_large_ntt({**base_attrs, 'CooperativeLaunch': 0})
        backend.params = SimpleNamespace(
            decomp_length=2, tlwe_params=SimpleNamespace(polynomial_degree=4096, mask_size=1))
        backend._enable_coop_large_ntt(base_attrs)
        query.assert_not_called()


@pytest.mark.parametrize('degree,status', [(4096, 701), (4096, 700), (8192, 701)])
def test_coop_large_launch_rejection_sticky_fallback(make_rotation_backend, monkeypatch, degree, status):
    _, backend, workspaces, key = make_rotation_backend(degree)
    backend._coop_large_tile_batch = 2
    resident = _resident_stub(key)
    backend._launch_coop_large_fused = Mock(
        side_effect=_driver.CudaDriverError(status, 'cuLaunchCooperativeKernel'))
    backend._launch_fused_large_blind_rotate_step = Mock()
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '1')

    if status == 700:
        with pytest.raises(_driver.CudaDriverError):
            backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=resident)
        assert backend._coop_large_tile_batch == 2
        assert not backend._launch_fused_large_blind_rotate_step.called
        return

    result = backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=resident)
    assert result is workspaces[1]
    assert backend._coop_large_tile_batch == 0 and backend._coop_large_failures == 1
    assert backend._last_blind_rotate_variant == f'generic_fused_{degree}'
    assert backend._last_blind_rotate_mode == 'graph' and backend._last_blind_rotate_fallback
    backend._run_blind_rotate_workspaces(workspaces, key, 3, 2, resident=resident)
    assert backend._launch_coop_large_fused.call_count == 1
    assert not backend._last_blind_rotate_fallback


def test_launch_helpers_dispatch_properties(make_rotation_backend, monkeypatch):
    """Property check that chunk, coop, and fused-large launchers invoke the right driver entry."""
    # 2048 chunk + coop
    module, backend, workspaces, key = make_rotation_backend(2048)
    _enable_coop_2048(backend, workspaces)
    backend._external_product_kernel = SimpleNamespace(
        blind_rotate_chunk_2048_2x2='old',
        blind_rotate_chunk_2048_2x2_grouped='grouped',
        blind_rotate_2048_2x2_coop2='coop2048',
    )
    backend._shared_ntt_tables = SimpleNamespace(**{name: name for name in (
        'bitrev', 'forward_twiddles', 'inverse_twiddles', 'forward_twist', 'inverse_twist_scaled')})
    for ws in workspaces:
        for name in ('batch_len_arg', 'power_count_arg', 'key_row_stride_arg', 'log2_base_arg',
                     'mask_arg', 'half_base_arg', 'offset_arg', 'powers', 'accum_view'):
            setattr(ws, name, 1)
    bw, coop = Mock(), Mock()
    monkeypatch.setattr(module, '_launch_blockwise', bw)
    monkeypatch.setattr(module, '_launch_cooperative_blockwise', coop)
    backend._launch_monolithic_blind_rotate_chunk(
        *workspaces, key, step_arg=1, step_idx=1, chunk_size_arg=1, stream_ptr=17, variant='2048_grouped')
    assert bw.call_args.args[0] == 'grouped' and bw.call_args.kwargs == {'shared_mem_bytes': 65536}
    module.NvidiaTGswNTT._launch_coop_2048(backend, *workspaces, key, stream_ptr=17)
    assert coop.call_args.args[0] == 'coop2048'

    # 1024 fused chunk + coop
    module, b1024, ws1024, k1024 = make_rotation_backend(1024)
    b1024._external_product_kernel = SimpleNamespace(
        blind_rotate_chunk_1024_2x2_fused='chunk1024_fused',
        blind_rotate_1024_2x2_coop2_fused='coop1024_fused')
    bw.reset_mock()
    coop.reset_mock()
    b1024._launch_monolithic_blind_rotate_chunk(
        *ws1024, k1024, step_arg=0, step_idx=0, chunk_size_arg=3, stream_ptr=17, variant='1024_fused')
    module.NvidiaTGswNTT._launch_coop_1024_fused(b1024, *ws1024, k1024, stream_ptr=17)
    assert bw.call_args.args[0] == 'chunk1024_fused' and coop.call_args.args[0] == 'coop1024_fused'

    # 4096 / 8192 fused step + coop
    for degree, expected_smem in ((4096, 0), (8192, 65536)):
        module, blarge, wslarge, klarge = make_rotation_backend(degree)
        blarge._external_product_kernel = SimpleNamespace(
            fused_decompose_forward_ntt_4096='fwd4096', fused_mac_inverse_ntt_add_4096='inv4096',
            fused_decompose_forward_ntt_8192='fwd8192', fused_mac_inverse_ntt_add_8192='inv8192',
            blind_rotate_4096_3x2_coop16_fused='coop4096', blind_rotate_8192_3x2_coop16_fused='coop8192')
        bw.reset_mock()
        coop.reset_mock()
        blarge._launch_fused_large_blind_rotate_step(
            wslarge[0], wslarge[1], klarge, step_arg=0, variant=f'generic_fused_{degree}', stream_ptr=17)
        assert bw.call_count == 2
        assert all(c.kwargs == {'shared_mem_bytes': expected_smem} for c in bw.call_args_list)
        module.NvidiaTGswNTT._launch_coop_large_fused(
            blarge, wslarge[0], wslarge[1], klarge, variant=f'generic_coop16_{degree}_fused', stream_ptr=17)
        assert coop.call_args.args[0] == f'coop{degree}'


def test_empty_key_layout_skips_kernel(monkeypatch):
    from veyl_tfhe.nvidia import key_layout

    kernel = Mock()
    monkeypatch.setattr(key_layout, '_kernel', kernel)
    key_layout.convert_key_layout(SimpleNamespace(shape=(0, 2, 2, 2, 1024), size=0), fused=True)
    kernel.assert_not_called()


@pytest.mark.parametrize('degree', [4096, 8192])
@pytest.mark.parametrize('failed', ['forward', 'inverse'])
def test_fused_large_attribute_rejection(make_rotation_backend, monkeypatch, degree, failed):
    module, backend, _, _ = make_rotation_backend(degree)
    backend._fused_large_ntt_available = False
    backend.ntt = SimpleNamespace(device_id=0)
    backend._external_product_kernel = SimpleNamespace(**{
        f'fused_decompose_forward_ntt_{degree}': 'forward',
        f'fused_mac_inverse_ntt_add_{degree}': 'inverse',
    })
    monkeypatch.setattr(module, '_shared_ntt_4096_fused_device_tables', lambda device: object())
    calls = []

    def configure(fn, *args):
        calls.append(fn)
        return (701 if fn == failed else 0,)

    monkeypatch.setattr(module.driver, 'cuFuncSetAttribute', configure)
    backend._enable_fused_large_ntt({
        'MaxThreadsPerBlock': 512, 'MaxSharedMemoryPerBlock': 49152,
        'MaxSharedMemoryPerBlockOptin': 65536})
    assert failed in calls
    # Only the 8192 kernels require the dynamic shared memory opt-in.
    assert backend._fused_large_ntt_available == (degree == 4096)
    assert backend._fused_large_ntt_failures == (degree == 8192)
