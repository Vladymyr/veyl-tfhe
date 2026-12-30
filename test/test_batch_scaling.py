import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy
import pytest
from utils import assert_bit_exact

from veyl_tfhe import bootstrap, gates, integer, lwe, tgsw
from veyl_tfhe.experimental import multibit
from veyl_tfhe.lwe import LweSampleArray, SeededLweKeyswitchKey, _lwe_batch_chunks, lwe_keyswitch
from veyl_tfhe.nvidia import _workspace, planner


@pytest.mark.parametrize('shape,limit', [
    ((), 1), ((3, 0), 2), ((7,), 3), ((2, 3, 7), 3), ((2, 4, 3), 7),
])
def test_batch_slices_cover_each_lane_once(shape, limit):
    lanes = numpy.arange(numpy.prod(shape, dtype=numpy.int64)).reshape(shape)
    chunks = [lanes[index] for index in planner.batch_slices(shape, limit)]
    assert all(0 < part.size <= limit and part.flags.c_contiguous for part in chunks)
    lengths = [part.size for part in chunks]
    assert lengths == sorted(lengths, reverse=True)
    flat = [part.reshape(-1) for part in chunks]
    numpy.testing.assert_array_equal(
        numpy.sort(numpy.concatenate(flat)) if flat else [], lanes.ravel())


def _bootstrap_key(degree, levels, steps, masks=1):
    return SimpleNamespace(
        accum_params=SimpleNamespace(polynomial_degree=degree, mask_size=masks),
        in_out_params=SimpleNamespace(size=steps), bk_params=SimpleNamespace(decomp_length=levels))


def test_large_batch_limits(monkeypatch):
    maximum = 2**31 - 1
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', maximum)
    for degree, masks, levels, steps in [(2048, 1, 2, 992), (16384, 2, 3, 1000), (16, 1, 1, 90000)]:
        limit = planner.bootstrap_lane_limit(_bootstrap_key(degree, levels, steps, masks))
        stride = max((masks + 1) * levels * degree, steps)
        assert limit * stride <= maximum < (limit + 1) * stride

    ks_limit = planner.keyswitch_lane_limit(SimpleNamespace(input_size=2048, output_size=992))
    assert ks_limit * 992 <= maximum < (ks_limit + 1) * 992

    # Large seeded key-switch grid can be tighter than (k+1)*L*N and output_size.
    huge_ks = SimpleNamespace(input_size=65536, output_size=4096)
    tiles = ((65536 + 15) // 16) * ((4096 + 15) // 16)
    expected_stride = max(4096, (tiles + 127) // 128)
    bk = _bootstrap_key(2048, 2, 992)
    assert planner.keyswitch_lane_limit(huge_ks) == maximum // expected_stride
    assert planner.bootstrap_lane_limit(bk, huge_ks) == maximum // max(8192, expected_stride)

    chunks = planner.batch_slices((2**32 + 3,), 1024)
    assert next(chunks) == (slice(0, 1024),) and next(chunks) == (slice(1024, 2048),)
    for bad in (maximum + 1, 0):
        with pytest.raises(ValueError):
            planner.lane_limit(bad)
    with pytest.raises(ValueError):
        list(planner.batch_slices((4,), 0))


@pytest.fixture
def mock_devices(monkeypatch):
    devices = {1: (16, 4), 2: (132, 80), 3: (170, 32)}
    queries = []
    attrs = dict(MaxThreadsPerBlock=1024, MaxSharedMemoryPerBlock=48 * 1024,
                 MaxSharedMemoryPerBlockOptin=64 * 1024)

    def info(device_id):
        queries.append(device_id)
        if device_id not in devices:
            raise RuntimeError('No device')
        sm, gib = devices[device_id]
        return SimpleNamespace(multiprocessors=sm, total_global_mem=gib * 1024**3)

    monkeypatch.setattr(_workspace.NvidiaRuntime, 'get_device_info', info)
    cuda = SimpleNamespace(Device=lambda device_id: SimpleNamespace(attributes=attrs))
    monkeypatch.setitem(sys.modules, 'cupy', SimpleNamespace(cuda=cuda))
    monkeypatch.delenv('VEYL_WORKSPACE_CACHE_MB', raising=False)
    monkeypatch.delenv('VEYL_MAX_GATE_LANES', raising=False)
    caches = (_workspace.device_info, _workspace._cache_budget, planner._rotation_limit,
              planner._device_supports_default_monolithic_blind_rotate)
    for cache in caches:
        cache.cache_clear()
    yield queries
    for cache in caches:
        cache.cache_clear()


@pytest.mark.parametrize('device_id,sm,mib,balanced,large', [
    (1, 16, 64, 672, 16), (2, 132, 512, 5280, 132), (3, 170, 512, 5440, 170), (None, 1, 64, 74, 14),
])
def test_device_lane_limits(mock_devices, device_id, sm, mib, balanced, large):
    budget = planner.workspace_cache_budget_bytes(device_id)
    assert budget == mib * 1024**2
    for degree, levels, steps, expected in [(2048, 2, 992, balanced), (8192, 3, 500, large)]:
        key = _bootstrap_key(degree, levels, steps)
        ks = SimpleNamespace(input_size=degree, output_size=steps)
        mono = device_id is not None and degree == 2048
        wave = 2 * sm if mono else sm
        per_lane = 2 * (2 * degree * (4 if mono else 28 + 12 * levels) + steps * 4) + (degree + 1) * 4
        for _ in range(2):
            assert planner.bootstrap_lane_limit(key, ks, device_id) == expected
        assert expected % 2 == expected % wave == 0
        assert expected * per_lane <= budget // 2 or expected == sm
        ks_raw = min(max(4096, 64 * sm), budget // 2 // (4 * (degree + steps + 2)))
        assert planner.keyswitch_lane_limit(ks, device_id) == ks_raw // 32 * 32
        assert expected <= planner.keyswitch_lane_limit(ks, device_id)
    assert planner.linear_lane_limit(992, device_id) == max(4096, 64 * sm)
    assert mock_devices == [device_id or 0]


def test_live_backend_dispatch_key_inference_and_overrides(mock_devices, monkeypatch):
    bk = _bootstrap_key(2048, 2, 992)
    bk.tgsw = SimpleNamespace(params=bk.bk_params, ntt_field='crt28', storage=SimpleNamespace(device=SimpleNamespace(id=1)))
    backend = SimpleNamespace(_use_monolithic_blind_rotate=False, _workspace_byte_budget=64 * 1024**2,
                              _monolithic_blind_rotate_variant='2048', _grouped_2048_crt28_available=True,
                              _sm_count=16, _coop_2048_crt28_tile_batch=8)
    monkeypatch.setattr(tgsw, '_nvidia_tgsw_backend', lambda params, device_id: backend)
    assert planner.bootstrap_lane_limit(bk) == 64
    assert planner.rotation_widths(bk) == (1, 0)
    backend._use_monolithic_blind_rotate = True
    assert planner.bootstrap_lane_limit(bk) == 672
    assert planner.rotation_widths(bk) == (16, 8)
    bk.in_out_params.size = 2**30
    assert planner.bootstrap_lane_limit(bk) == 1
    assert mock_devices == [1]

    # Device inference from both flat ('lwe') and seeded ('bodies') keyswitch keys.
    for storage_field in ('lwe', 'bodies'):
        storage = SimpleNamespace(device=SimpleNamespace(id=2))
        ks_dev = SimpleNamespace(input_size=2048, output_size=992)
        setattr(ks_dev, storage_field, SimpleNamespace(b=storage) if storage_field == 'lwe' else storage)
        assert planner.keyswitch_lane_limit(ks_dev) == planner.keyswitch_lane_limit(ks_dev, 2) == 8448

    # Env/budget overrides and keyswitch-tighter bound.
    bk2 = _bootstrap_key(2048, 2, 992)
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_MB', '0')
    assert planner.workspace_cache_budget_bytes(1) == 0
    assert planner.bootstrap_lane_limit(bk2, device_id=1) == 16
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_MB', '8')
    assert planner.workspace_cache_budget_bytes(1) == 8 * 1024**2
    assert planner.bootstrap_lane_limit(bk2, device_id=1) == 64
    ks = SimpleNamespace(input_size=24000, output_size=992)
    assert planner.keyswitch_lane_limit(ks, 1) == 32
    assert planner.bootstrap_lane_limit(bk2, ks, 1) == 32
    assert planner.linear_lane_limit(992, 1) == (4 * 1024**2) // (994 * 4)
    monkeypatch.setenv('VEYL_MAX_GATE_LANES', '987654321')
    assert planner.bootstrap_lane_limit(bk2, ks, 1) == (2**31 - 1) // 8192
    monkeypatch.setenv('VEYL_MAX_GATE_LANES', '5')
    assert planner.bootstrap_lane_limit(bk2, ks, 1) == 5
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 3)
    assert planner.bootstrap_lane_limit(bk2, ks, 1) == planner.keyswitch_lane_limit(ks, 1) == 3


@pytest.mark.parametrize('seeded,limit,overlap,source_matrix', [
    (False, 3, False, False),
    (False, 4, True, True),
    (False, 12, True, False),
    (True, 3, True, False),
    (True, 4, False, True),
    (True, 12, True, True),
])
def test_keyswitch_flat_lane_order(monkeypatch, seeded, limit, overlap, source_matrix):
    thr = SimpleNamespace(array=numpy.empty)
    params = SimpleNamespace(size=3, min_noise=0.01)
    storage = LweSampleArray.empty(thr, params, (24,))
    src = storage[::2]
    dst = storage[22::-2] if overlap else LweSampleArray.empty(thr, params, (24,))[::2]
    dst = LweSampleArray(params, dst.a.reshape(3, 4, 3), dst.b.reshape(3, 4),
                         dst.current_variances.reshape(3, 4))
    if source_matrix:
        src = LweSampleArray(params, src.a.reshape(3, 4, 3).transpose(1, 0, 2),
                             src.b.reshape(3, 4).T, src.current_variances.reshape(3, 4).T)
    src.a[:] = numpy.arange(36).reshape(src.a.shape)
    src.b[:] = numpy.arange(12).reshape(src.shape) * 5
    expected_a, expected_b = src.a.reshape(12, 3) + 1, src.b.ravel() + 2
    batches = []

    def launch(dst_a, dst_b, dst_cv, src_a, src_b):
        batches.append(dst_b.size)
        dst_a.fill(0)  # Seeded switching clears destination mask before reading input.
        dst_a[...] = src_a.reshape(dst_a.shape) + 1
        dst_b[...] = src_b.reshape(dst_b.shape) + 2
        dst_cv[...] = dst_b

    if seeded:
        ks = SeededLweKeyswitchKey(params, numpy.zeros(8, numpy.uint32), numpy.zeros((3, 2), numpy.int32))
        def keyswitch(out, key, src):
            launch(out.a, out.b, out.current_variances, src.a, src.b)

        monkeypatch.setitem(sys.modules, 'veyl_tfhe.nvidia.seeded_keyswitch', SimpleNamespace(keyswitch=keyswitch))
    else:
        ks = lwe.LweKeyswitchKey(LweSampleArray.empty(thr, params, (3, 2)))
        monkeypatch.setattr(lwe, '_LWE_KEYSWITCH_CUDA', lambda a, b, cv, ka, kb, kcv, sa, sb, **kw:
                            launch(a, b, cv, sa, sb))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
    lwe_keyswitch(thr, dst, ks, src)
    assert sum(batches) == 12 and max(batches) <= limit
    numpy.testing.assert_array_equal(dst.a.reshape(12, 3), expected_a)
    numpy.testing.assert_array_equal(dst.b.reshape(-1), expected_b)
    numpy.testing.assert_array_equal(dst.current_variances.reshape(-1), expected_b)


def test_lwe_chunk_views_broadcast_and_overlap():
    params = SimpleNamespace(size=2)
    thr = SimpleNamespace(array=numpy.empty)
    result = LweSampleArray.empty(thr, params, (2, 7))
    result.b[...] = numpy.arange(14).reshape(result.shape)
    original = result.b.copy()
    observed = []
    for _, dest, (src, broadcast) in _lwe_batch_chunks(result, (result[:, ::-1], result[0:1, 0:1]), 3):
        observed.append(dest.b.size)
        dest.b[...] = src.b + broadcast.b
    assert observed == [3, 3, 3, 3, 2]
    numpy.testing.assert_array_equal(result.b, original[:, ::-1] + original[:1, :1])

    assert all(numpy.shares_memory(d.b, s.b) for _, d, (s,) in _lwe_batch_chunks(result, (result,), 3, allow_inplace=True))
    assert all(not numpy.shares_memory(d.b, s.b) for _, d, (s,) in _lwe_batch_chunks(result, (result,), 3, allow_inplace=False))

    scalar = LweSampleArray.empty(thr, params, ())
    scalar_chunks = list(_lwe_batch_chunks(scalar, (scalar,), 1))
    assert len(scalar_chunks) == 1 and scalar_chunks[0][1].shape == () and scalar_chunks[0][2][0].shape == ()


def test_dense_tiles_cross_rows_only_for_compatible_layouts():
    params = SimpleNamespace(size=2)
    thr = SimpleNamespace(array=numpy.empty)
    source = LweSampleArray.empty(thr, params, (4, 5))
    result = LweSampleArray.empty(thr, params, (4, 5))
    source.b[...] = numpy.arange(20).reshape(4, 5)
    source._multibit_l1 = 3
    sizes = []
    for _, dest, (src,) in _lwe_batch_chunks(result, (source,), 4):
        sizes.append(dest.b.size)
        assert lwe._noise_count(src) == 3
        dest.b[...] = src.b
    assert sizes == [4] * 5
    numpy.testing.assert_array_equal(result.b, source.b)

    for src in (source[:, :1], source[:, ::-1]):
        assert [d.shape for _, d, _ in _lwe_batch_chunks(result, (src,), 4)] == [(1, 4)] * 4 + [(1, 1)] * 4
    result.current_variances = result.current_variances[:, ::-1]
    for _, dest, _ in _lwe_batch_chunks(result, (source,), 4):
        assert numpy.shares_memory(dest.current_variances, result.current_variances)


def test_cpu_chunked_dispatch_boundaries(monkeypatch):
    params = SimpleNamespace(size=4)
    thr = SimpleNamespace(array=numpy.empty, nvidia_backend=False)
    bk = SimpleNamespace(
        in_out_params=params,
        bk_params=SimpleNamespace(decomp_length=2),
        accum_params=SimpleNamespace(mask_size=1, polynomial_degree=8, extracted_lweparams=SimpleNamespace(size=8)),
    )
    ks = SimpleNamespace(input_size=8, output_size=4, decomp_length=2)
    cloud_key = SimpleNamespace(
        params=SimpleNamespace(in_out_params=params, tgsw_params=SimpleNamespace(tlwe_params=bk.accum_params)),
        bootstrap_key=bk, keyswitch_key=ks,
    )
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 4)

    # MUX chunks at limit // 2 = 2 BEFORE allocating (2,) + result.shape branches.
    a, b, c, dest = (LweSampleArray.empty(thr, params, s) for s in ((1,), (5,), (5,), (5,)))
    mux_branch_shapes = []
    fake_mux = lambda t, ck, branches, sa, sb, sc, pool: mux_branch_shapes.append(branches.shape)
    noop = lambda *args, **kwargs: None

    with patch.object(gates, '_bootstrap_mux_branches', fake_mux), \
            patch.object(gates, 'lwe_noiseless_trivial_constant', noop), \
            patch.object(gates, 'lwe_add_to', noop), \
            patch.object(gates, 'lwe_keyswitch', noop):
        gates.gate_mux(thr, cloud_key, dest, a, b, c)
    assert mux_branch_shapes == [(2, 2), (2, 2), (2, 1)]

    # Tighter keyswitch caps MUX outputs without halving.
    with patch.object(planner, 'bootstrap_lane_limit', return_value=16), \
            patch.object(planner, 'keyswitch_lane_limit', return_value=3), \
            patch.object(gates, '_bootstrap_mux_branches', fake_mux), \
            patch.object(gates, 'lwe_noiseless_trivial_constant', noop), \
            patch.object(gates, 'lwe_add_to', noop), \
            patch.object(gates, 'lwe_keyswitch', noop):
        mux_branch_shapes.clear()
        gates.gate_mux(thr, cloud_key, dest, a, b, c)
        assert mux_branch_shapes == [(2, 3), (2, 2)]

    with patch.object(planner, 'MAX_GATE_LANES', 1), \
            patch.object(gates, '_bootstrap_linear_gate') as single_branch, \
            patch.object(gates, 'lwe_noiseless_trivial_constant', noop), \
            patch.object(gates, 'lwe_add_to', noop), \
            patch.object(gates, 'lwe_keyswitch', noop):
        gates.gate_mux(thr, cloud_key, dest, a, b, c)
        assert [call.args[5] for call in single_branch.call_args_list] == [(1, 1), (-1, 1)] * 5
        assert all(call.args[2].b.size == 1 and call.kwargs['no_keyswitch'] for call in single_branch.call_args_list)

    # bootstrap_lut slices per-lane test vectors and lut_indices consistently.
    x, out = LweSampleArray.empty(thr, params, (2, 5)), LweSampleArray.empty(thr, params, (2, 5))
    seen_tv, seen_idx = [], []
    orig_bootstrap_lut = bootstrap.bootstrap_lut

    def spy_lut(t, res, bkey, kkey, tv, src, *, lut_indices=None, no_keyswitch=False, memory_pool=None):
        if res.b.size <= 4:
            seen_tv.append(tv.shape)
            seen_idx.append(None if lut_indices is None else lut_indices.shape)
            return
        orig_bootstrap_lut(t, res, bkey, kkey, tv, src, lut_indices=lut_indices,
                           no_keyswitch=no_keyswitch, memory_pool=memory_pool)

    with patch.object(bootstrap, 'bootstrap_lut', spy_lut):
        orig_bootstrap_lut(thr, out, bk, ks, numpy.arange(80, dtype=numpy.int32).reshape(10, 8), x)
    assert seen_tv == [(1, 4, 8), (1, 4, 8), (1, 1, 8), (1, 1, 8)]

    seen_tv.clear()
    seen_idx.clear()
    with patch.object(bootstrap, 'bootstrap_lut', spy_lut):
        orig_bootstrap_lut(thr, out, bk, ks, numpy.zeros((3, 8), dtype=numpy.int32), x,
                           lut_indices=numpy.arange(10, dtype=numpy.int32) % 3)
    assert seen_tv == [(3, 8)] * 4 and seen_idx == [(1, 4), (1, 4), (1, 1), (1, 1)]

    # No pair of three-lane items fits under limit=4 -> unstacked sequential waves.
    ev = object.__new__(integer.SignedIntegerEvaluator)
    ev.params, ev.thr, ev.memory_pool, ev.cloud_key = cloud_key.params, thr, None, cloud_key
    ev._device_luts = {'sign_s': numpy.zeros(8, dtype=numpy.int32)}
    ev._lut_table_entry, ev._ensure_lut_ready = None, lambda _: None
    ev.signed_radius, ev.max_gain = 0.125, 9
    ev.reset_stats()
    expr = integer._LinearExpr(LweSampleArray.empty(thr, params, (3,)), l1_norm=1, decision_radius=0.125)
    wave_calls = []
    with patch.object(integer, 'lwe_stack', side_effect=AssertionError('should not stack')), \
            patch.object(integer, 'bootstrap_lut', lambda t, o, *a, **k: wave_calls.append(o.shape)):
        res = ev.pbs_wave([(expr, 'sign_s'), (expr, 'sign_s')])
    assert len(res) == 2 and wave_calls == [(3,), (3,)] and ev.stats['waves'] == [2]


@pytest.mark.parametrize('experimental', [False, True])
def test_pbs_subwaves_keep_order_and_luts(monkeypatch, experimental):
    ev = object.__new__(multibit.MultibitEvaluator if experimental else integer.SignedIntegerEvaluator)
    ev.thr = SimpleNamespace(array=numpy.empty, device_id=7)
    ev.params = SimpleNamespace(in_out_params=SimpleNamespace(size=2))
    ev.cloud_key = SimpleNamespace(bootstrap_key=_bootstrap_key(8, 2, 2), keyswitch_key=None)
    ev.memory_pool = None
    ev.signed_radius, ev.max_gain, ev.max_l1 = 0.125, 9, 9
    ev._cupy = numpy
    ev._device_lut_table = numpy.array([[10], [20]])
    ev._device_luts = dict(zip(('sign_s', 'sign_b'), ev._device_lut_table))
    ev._get_lut_indices = lambda names, lanes: numpy.repeat([int(n == 'sign_b') for n in names], lanes)
    ev.reset_stats()
    names = ('sign_s', 'sign_b', 'sign_s', 'sign_s', 'sign_b')
    items = []
    for i, name in enumerate(names):
        ct = LweSampleArray.empty(ev.thr, ev.params.in_out_params, (3,))
        ct.b[:] = i
        items.append((ct if experimental else integer._LinearExpr(ct, 1, 0.125), name))
    calls = []

    def submit(thr, out, bk, ks, tv, src, *, lut_indices, memory_pool):
        calls.append(out.shape)
        offsets = tv if lut_indices is None else tv[lut_indices].reshape(out.shape)
        out.b[:] = src.b + offsets

    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 7)
    monkeypatch.setattr(integer, 'bootstrap_lut', submit)
    results = ev.pbs_wave(items)
    assert calls == [(2, 3), (2, 3), (3,)]
    for i, (result, name) in enumerate(zip(results, names)):
        if not experimental:
            assert result.encoding == (integer.Encoding.BOOLEAN if name == 'sign_b' else integer.Encoding.SIGNED)
            result = result.to_lwe()
        numpy.testing.assert_array_equal(result.b, numpy.full(3, i + ev._device_luts[name][0]))
    assert ev.stats['waves'] == [5] and ev.stats['pbs_calls'] == 1

    monkeypatch.setattr(integer, '_MAX_RECENT_WAVES', 3)
    for size in (1, 2, 3, 4):
        ev.pbs_wave(items[:size])
    snap = ev.stats_snapshot()
    assert snap['waves'] == [2, 3, 4] and snap['waves_dropped'] == 2
    assert snap['pbs_calls'] == 5 and snap['pbs_per_lane'] == 15
    ev.reset_stats()
    assert snap['waves'] == [2, 3, 4] and ev.stats['waves'] == [] and ev.stats['waves_dropped'] == 0


def assert_ciphertext(actual, expected):
    assert_bit_exact(actual, expected, variance_rtol=1e-5, variance_atol=1e-12)


@pytest.fixture(scope='module')
def integer_keys(context):
    return context.make_key_pair(security_profile='integer-128')


@pytest.mark.gpu
def test_ragged_gate_retains_two_workspace_groups(thread):
    from veyl_tfhe import Context

    tgsw.clear_nvidia_caches()
    with Context(thread=thread) as ctx:
        secret, cloud = ctx.make_key_pair(security_profile='balanced-128')
        vm = ctx.make_virtual_machine(cloud)
        limit = planner.bootstrap_lane_limit(cloud.bootstrap_key, cloud.keyswitch_key, thread.device_id)
        lanes = limit + limit // 2
        src = ctx.encrypt(secret, numpy.arange(lanes) % 2 == 0)
        dest = vm.empty_ciphertext((lanes,))
        baseline = tgsw.nvidia_cache_diagnostics()['workspace_cache_groups']
        backend = tgsw._nvidia_tgsw_backend(cloud.bootstrap_key.bk_params, thread.device_id)
        with patch.object(backend, '_evict_workspace_group', wraps=backend._evict_workspace_group) as evict:
            for _ in range(3):
                vm.gate_nand(src, src, dest=dest)
                assert tgsw.nvidia_cache_diagnostics()['workspace_cache_groups'] == baseline + 2
            evict.assert_not_called()
        thread.synchronize()


@pytest.mark.gpu
@pytest.mark.parametrize('seeded,limit', [(False, 3), (False, 12), (True, 3), (True, 4)])
def test_keyswitch_reshaped_alias_gpu(thread, monkeypatch, seeded, limit):
    import cupy

    params = lwe.LweParams(16, 0.001, 1.0)
    rng = numpy.random.default_rng(413)
    key = LweSampleArray.empty(thread, params, (16, 3))
    src = LweSampleArray.empty(thread, params, (12,))
    for field in (key.a, key.b, src.a, src.b):
        field.set(rng.integers(-2**31, 2**31, field.shape, dtype=numpy.int32))
    key.current_variances.fill(0.001)
    ks = (SeededLweKeyswitchKey(params, cupy.arange(8, dtype=cupy.uint32), key.b)
          if seeded else lwe.LweKeyswitchKey(key))
    expected = LweSampleArray.empty(thread, params, (3, 4))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 12)
    lwe_keyswitch(thread, expected, ks, src)
    alias = LweSampleArray(params, src.a.reshape(3, 4, 16), src.b.reshape(3, 4),
                           src.current_variances.reshape(3, 4))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
    lwe_keyswitch(thread, alias, ks, src)
    assert_ciphertext(alias, expected)


@pytest.mark.gpu
@pytest.mark.parametrize('gate', ['nand', 'mux', 'not', 'copy'])
def test_chunked_gate_ciphertexts(context, integer_keys, monkeypatch, gate):
    secret, cloud = integer_keys
    vm = context.make_virtual_machine(cloud)
    rng = numpy.random.default_rng(42)
    a, b, c = [context.encrypt(secret, rng.integers(2, size=s).astype(bool)) for s in ((2, 1), (2, 10), (5,))]
    b = b[:, ::2]
    args = {'nand': (a, b), 'mux': (a, b, c), 'not': (b,), 'copy': (b,)}[gate]
    fn = getattr(vm, 'gate_' + gate)
    expected = fn(*args)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 4)
    assert_ciphertext(fn(*args, dest=vm.empty_ciphertext((2, 10))[:, 1::2]), expected)


@pytest.mark.gpu
def test_chunked_fused_nand_and_mux(context, integer_keys, monkeypatch):
    secret, cloud = integer_keys
    vm = context.make_virtual_machine(cloud)
    rng = numpy.random.default_rng(29)
    a, b, c = [context.encrypt(secret, rng.integers(2, size=s).astype(bool)) for s in ((1,), (7,), (7,))]

    expected_nand = vm.gate_nand(a, b)
    expected_mux = vm.gate_mux(a, b, c)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 3)
    assert_ciphertext(vm.gate_nand(a, b, dest=vm.empty_ciphertext((14,))[1::2]), expected_nand)
    b_copy = vm.gate_copy(b)
    assert_ciphertext(vm.gate_nand(a, b_copy, dest=b_copy), expected_nand)

    for limit in (1, 6):
        monkeypatch.setattr(planner, 'MAX_GATE_LANES', limit)
        b_mux = vm.gate_copy(b)
        assert_ciphertext(vm.gate_mux(a, b_mux, c, dest=b_mux), expected_mux)


@pytest.mark.gpu
def test_chunked_bootstrap_no_keyswitch_strided(context, integer_keys, monkeypatch):
    secret, cloud = integer_keys
    rng = numpy.random.default_rng(51)
    x = context.encrypt(secret, rng.integers(2, size=(2, 10)).astype(bool))[:, ::2]
    extracted_params = cloud.params.tgsw_params.tlwe_params.extracted_lweparams
    thr, mu = context.thread, bootstrap.Torus32(1 << 29)
    expected = LweSampleArray.empty(thr, extracted_params, x.shape)
    bootstrap.bootstrap(thr, expected, cloud.bootstrap_key, cloud.keyswitch_key, mu, x, no_keyswitch=True)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 4)
    actual = LweSampleArray.empty(thr, extracted_params, (2, 10))[:, 1::2]
    bootstrap.bootstrap(thr, actual, cloud.bootstrap_key, cloud.keyswitch_key, mu, x, no_keyswitch=True)
    for name in ('a', 'b'):
        numpy.testing.assert_array_equal(getattr(actual, name).get(), getattr(expected, name).get(), err_msg=name)


@pytest.mark.gpu
@pytest.mark.parametrize('seeded', [False, True])
def test_chunked_keyswitch_only(context, integer_keys, monkeypatch, seeded):
    _, cloud = integer_keys
    ks = cloud.keyswitch_key
    if seeded:
        import cupy
        ks = SeededLweKeyswitchKey(cloud.params.in_out_params, cupy.arange(8, dtype=cupy.uint32),
                                   cupy.zeros((33, 5), dtype=cupy.int32))
    thr, shape = context.thread, (2, 10)
    source = LweSampleArray.empty(thr, SimpleNamespace(size=ks.input_size), shape)
    rng = numpy.random.default_rng(19)
    for field in (source.a, source.b):
        field.set(rng.integers(-2**31, 2**31, size=field.shape, dtype=numpy.int32))
    source = source[:, ::2]
    vm = context.make_virtual_machine(cloud)
    expected, actual = vm.empty_ciphertext(source.shape), vm.empty_ciphertext(shape)[:, ::2]
    lwe_keyswitch(thr, expected, ks, source)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 4)
    lwe_keyswitch(thr, actual, ks, source)
    assert_ciphertext(actual, expected)


@pytest.mark.gpu
def test_chunked_integer_add(context, integer_keys, monkeypatch):
    secret, cloud = integer_keys
    ev = context.make_integer_evaluator(cloud)
    values = numpy.array([0, 1, 2, 3, 2])
    a, b = [integer.encrypt_signed_uint(context.thread, context.rng, secret, v, 2)
            for v in (values, values[::-1])]
    expected = integer.add_uint(ev, a, b)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 3)
    actual = integer.add_uint(ev, a, b)
    assert_ciphertext(actual.to_lwe(), expected.to_lwe())
    numpy.testing.assert_array_equal(integer.decrypt_signed_uint(context.thread, secret, actual),
                                     (values + values[::-1]) % 4)
