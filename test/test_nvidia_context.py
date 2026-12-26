from concurrent.futures import ThreadPoolExecutor
import gc
import threading

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe.tgsw import _nvidia_tgsw_backend

try:
    import cupy
except Exception:  # pragma: no cover - optional GPU dependency at collection time
    cupy = None


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('degree,pool,direct', [
    (1024, False, '0'),
    (1024, True, '1'),
    (2048, False, '1'),
    ('default', True, '0'),
])
def test_cuda_backend_paths_and_broadcasting(monkeypatch, degree, pool, direct):
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', direct)
    with veyl_tfhe.Context(api='CUDA', enable_memory_pool=pool) as ctx:
        options = {} if degree == 'default' else {'security_profile': None, 'tlwe_polynomial_degree': degree}
        secret, cloud = ctx.make_key_pair(**options)
        vm = ctx.make_virtual_machine(cloud)
        lhs = numpy.array([False, False, True, True])
        rhs = numpy.array([[False, True, False, True], [True, False, True, False]])
        a, b = ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs)
        for name, expected in [('nand', ~(lhs & rhs)), ('xor', lhs ^ rhs)]:
            numpy.testing.assert_array_equal(ctx.decrypt(secret, getattr(vm, 'gate_' + name)(a, b)), expected)
        numpy.testing.assert_array_equal(
            ctx.decrypt(secret, vm.gate_mux(a, b, vm.gate_not(b))), numpy.where(lhs, rhs, ~rhs))


def test_cuda_balanced_profile_dispatch(monkeypatch):
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        params = veyl_tfhe.VeylParameters(security_profile='balanced-128')
        plan = ctx.plan_cuda_fullstack(parameters=params, batch_size=32, reserved_memory_mb=512)
        if not plan.can_build_keys or not plan.fits_requested_batch:
            pytest.skip('Profile does not fit this device')
        secret, cloud = ctx.make_key_pair(security_profile='balanced-128')
        vm = ctx.make_virtual_machine(cloud)
        backend = _nvidia_tgsw_backend(cloud.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
        if backend.diagnostics()['coop_2048_crt28_tile_batch'] < 4:
            pytest.skip('Device occupancy does not support cooperative batch four')
        for batch in (1, 4, 32):
            lhs = numpy.resize([False, False, True, True], batch)
            rhs = numpy.resize([False, True, False, True], batch)
            result = vm.gate_nand(ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs))
            numpy.testing.assert_array_equal(ctx.decrypt(secret, result), ~(lhs & rhs))
            diag = backend.diagnostics()
            sm_count = diag['device_attributes']['MultiProcessorCount']
            expected_grouped = (
                '2048_grouped256_fused_crt28'
                if (diag['grouped256_2048_crt28_available'] and sm_count > 0 and batch > sm_count)
                else '2048_grouped_fused_crt28')
            assert diag['last_blind_rotate_variant'] == ('2048_coop2_fused_crt28' if batch <= 4 else expected_grouped)
            assert diag['last_blind_rotate_mode'] == ('cooperative' if batch <= 4 else 'graph')
            assert not diag['last_blind_rotate_fallback'] and diag['grouped_2048_failures'] == diag['coop_2048_failures'] == 0


@pytest.mark.parametrize('profile', ['research', 'default', 'conservative-128', 'published'])
def test_cuda_profile_gates_planning_and_serialization(profile, tmp_path):
    from veyl_tfhe.parameter_tuning import TFHE_RS_165

    kwargs, dimension, masks = {
        'research': ({'security_profile': None}, 500, 1),
        'default': ({}, 992, 1),
        'conservative-128': ({'security_profile': 'conservative-128'}, 1152, 1),
        'published': (dict(TFHE_RS_165, security_profile=None), 837, 2),
    }[profile]
    veyl_tfhe.clear_nvidia_caches()
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        params = veyl_tfhe.VeylParameters(**kwargs)
        plan = ctx.plan_cuda_fullstack(parameters=params, batch_size=8, reserved_memory_mb=512)
        if not plan.can_build_keys or not plan.fits_requested_batch:
            pytest.skip('Profile does not fit this device')
        assert plan.estimate.lwe_dimension == dimension and plan.estimate.tlwe_mask_size == masks
        secret, cloud = ctx.make_key_pair(**kwargs)
        restored = ctx.load_secret_key(secret.dumps())
        cloud_path = tmp_path / 'cloud.bin'
        with cloud_path.open('wb') as stream:
            cloud.dump(stream)
        del cloud
        veyl_tfhe.clear_nvidia_caches()
        with cloud_path.open('rb') as stream:
            cloud = ctx.load_cloud_key(stream)
        assert restored.params == cloud.params == params
        vm = ctx.make_virtual_machine(cloud)
        lhs, rhs = numpy.tile([False, False, True, True], 2), numpy.tile([False, True, False, True], 2)
        a = ctx.load_ciphertext(ctx.encrypt(secret, lhs).dumps())
        cipher_path = tmp_path / 'ciphertext.bin'
        with cipher_path.open('wb') as stream:
            ctx.encrypt(secret, rhs).dump(stream)
        with cipher_path.open('rb') as stream:
            b = ctx.load_ciphertext(stream)
        assert a.params == b.params == restored.params.in_out_params
        for name, expected in (
            ('nand', ~(lhs & rhs)), ('and', lhs & rhs), ('or', lhs | rhs), ('nor', ~(lhs | rhs)),
            ('xor', lhs ^ rhs), ('xnor', ~(lhs ^ rhs)), ('andny', ~lhs & rhs),
            ('andyn', lhs & ~rhs), ('orny', ~lhs | rhs), ('oryn', lhs | ~rhs),
        ):
            numpy.testing.assert_array_equal(ctx.decrypt(restored, getattr(vm, f'gate_{name}')(a, b)), expected)
        selector = numpy.repeat([False, True], 4)
        numpy.testing.assert_array_equal(
            ctx.decrypt(restored, vm.gate_mux(ctx.encrypt(secret, selector), a, b)),
            numpy.where(selector, lhs, rhs))


def test_cuda_coop_1024_dispatch_boundary_and_fallback(monkeypatch):
    import veyl_tfhe.nvidia.tgsw as backend_module

    monkeypatch.setenv('VEYL_NVIDIA_FUSED_1024', '0')
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        secret_key, cloud_key = ctx.make_key_pair(security_profile=None)
        vm = ctx.make_virtual_machine(cloud_key)
        backend = _nvidia_tgsw_backend(cloud_key.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
        if backend._coop_1024_tile_batch < 8:
            pytest.skip('Device occupancy does not support batch eight')
        monkeypatch.setattr(backend, '_coop_1024_tile_batch', backend._coop_1024_tile_batch)
        real_launch = backend_module._launch_cooperative_blockwise

        for batch in (8, 9):
            lhs, rhs = numpy.resize([False, False, True, True], batch), numpy.resize([False, True, False, True], batch)
            ct_lhs, ct_rhs = ctx.encrypt(secret_key, lhs), ctx.encrypt(secret_key, rhs)
            launches = []
            monkeypatch.setattr(backend_module, '_launch_cooperative_blockwise',
                                lambda k, blocks, *a: (launches.append(blocks), real_launch(k, blocks, *a))[1])
            for enabled in ('0', '1'):
                monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', enabled)
                numpy.testing.assert_array_equal(ctx.decrypt(secret_key, vm.gate_nand(ct_lhs, ct_rhs)), ~(lhs & rhs))
            assert launches == ([batch * 2] if batch <= 8 else [])

        # Launch failure disables coop 1024 stickily and falls back to single-block.
        lhs, rhs = numpy.tile([False, False, True, True], 2), numpy.tile([False, True, False, True], 2)
        ct_lhs, ct_rhs = ctx.encrypt(secret_key, lhs), ctx.encrypt(secret_key, rhs)
        failed = []
        monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '1')
        monkeypatch.setattr(backend_module, '_launch_cooperative_blockwise',
                            lambda *a: (failed.append(a), (_ for _ in ()).throw(RuntimeError('sim fail'))))
        for name, expected in (('nand', ~(lhs & rhs)), ('xor', lhs ^ rhs)):
            numpy.testing.assert_array_equal(ctx.decrypt(secret_key, getattr(vm, f'gate_{name}')(ct_lhs, ct_rhs)), expected)
        assert len(failed) == 1 and backend._coop_1024_tile_batch == 0


def test_cuda_classic_2048_grouped_and_coop_fallbacks(monkeypatch):
    from veyl_tfhe.nvidia import tgsw as module
    from veyl_tfhe.nvidia._driver import CudaDriverError

    monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', 'goldilocks')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '0')
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        secret, cloud = ctx.make_key_pair(security_profile='conservative-128')
        vm = ctx.make_virtual_machine(cloud)
        backend = _nvidia_tgsw_backend(cloud.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
        backend._load_goldilocks_2048()
        if not backend._grouped_2048_available:
            pytest.skip('Grouped degree-2048 kernel is not available')
        monkeypatch.setattr(backend, '_coop_2048_tile_batch', backend._coop_2048_tile_batch)
        monkeypatch.setattr(backend, '_grouped_2048_available', backend._grouped_2048_available)

        # 1) Coop 2048 at boundary (batch 8 vs 9), materialized accumulator, and rejected coop launch -> grouped fallback
        if backend._coop_2048_tile_batch >= 8:
            monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
            monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
            for batch in (8, 9):
                cases = numpy.arange(batch) % 8
                sel, lhs, rhs = ((cases & bit).astype(bool) for bit in (4, 2, 1))
                s, a, b = (ctx.encrypt(secret, bits) for bits in (sel, lhs, rhs))
                numpy.testing.assert_array_equal(ctx.decrypt(secret, vm.gate_nand(a, b)), ~(lhs & rhs))
                assert backend._last_blind_rotate_variant == ('2048_coop2' if batch <= 8 else '2048_grouped')
                numpy.testing.assert_array_equal(ctx.decrypt(secret, vm.gate_mux(s, a, b)), numpy.where(sel, lhs, rhs))

            a = ctx.encrypt(secret, numpy.array([False, False, True, True]))
            b = ctx.encrypt(secret, numpy.array(True))
            monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '0')
            numpy.testing.assert_array_equal(ctx.decrypt(secret, vm.gate_xor(a, b)), [True, True, False, False])
            assert backend._last_blind_rotate_variant == '2048_coop2'
            monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
            rejected = []
            real_coop = module._launch_cooperative_blockwise
            monkeypatch.setattr(module, '_launch_cooperative_blockwise',
                                lambda fn, *args, **kw: (rejected.append(fn), (_ for _ in ()).throw(CudaDriverError(701, 'cuLaunchCooperativeKernel')))
                                if fn == backend._external_product_kernel.blind_rotate_2048_2x2_coop2 else real_coop(fn, *args, **kw))
            for name, exp in (('nand', [True, True, False, False]), ('xor', [True, True, False, False])):
                numpy.testing.assert_array_equal(ctx.decrypt(secret, getattr(vm, 'gate_' + name)(a, b)), exp)
                assert backend._last_blind_rotate_variant == '2048_grouped'
                assert backend._last_blind_rotate_fallback == (name == 'nand')
            assert len(rejected) == 1 and backend._coop_2048_tile_batch == 0 and backend._coop_2048_failures == 1

        # 2) Grouped 2048 graph launch rejection -> classic 2048 fallback
        monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '0')
        monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
        lhs = numpy.resize([False, False, True, True], 32)
        rhs = numpy.resize([False, True, False, True], 32)
        a32, b32, dest = ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs), vm.empty_ciphertext((32,))
        vm.gate_nand(a32, b32, dest=dest)
        assert backend._last_blind_rotate_variant == '2048_grouped' and backend._last_blind_rotate_mode == 'graph'

        real_graph = module.driver.cuGraphLaunch
        kp = int(cloud.bootstrap_key.tgsw.storage.data.ptr)
        grouped_graph = backend._blind_rotate_workspace(32, slot=0, power_count=1152).blind_rotate_graph_states[(kp, '2048_grouped')]
        monkeypatch.setattr(module.driver, 'cuGraphLaunch',
                            lambda g, s: (701,) if g == grouped_graph.graph_exec else real_graph(g, s))
        vm.gate_nand(a32, b32, dest=dest)
        numpy.testing.assert_array_equal(ctx.decrypt(secret, dest), ~(lhs & rhs))
        assert backend._last_blind_rotate_variant == '2048' and backend._last_blind_rotate_fallback
        assert not backend._grouped_2048_available


def test_cuda_context_lifecycle_shared_backend_and_vram_cleanup():
    from veyl_tfhe.nvidia import NvidiaThread

    # Caller-supplied thread is not closed by Context.close().
    thread = NvidiaThread()
    ctx = veyl_tfhe.Context(thread=thread, enable_memory_pool=False)
    ctx.close()
    assert not thread._closed
    thread.close()

    # Shared backend stays open until the last owning context closes.
    veyl_tfhe.clear_nvidia_caches()
    ctx1, ctx2 = veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False), veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False)
    secret_key, cloud_key = ctx1.make_key_pair(security_profile=None)
    vm1, vm2 = ctx1.make_virtual_machine(cloud_key), ctx2.make_virtual_machine(cloud_key)
    backend = _nvidia_tgsw_backend(cloud_key.bootstrap_key.tgsw.params, device_id=ctx1.thread.device_id)
    assert veyl_tfhe.nvidia_cache_diagnostics()['active_backend_references'] == 2
    ctx1.close()
    ctx1.close()
    assert not backend.diagnostics()['closed'] and veyl_tfhe.nvidia_cache_diagnostics()['active_backend_references'] == 1
    ct = ctx2.encrypt(secret_key, numpy.array([True], dtype=numpy.bool_))
    numpy.testing.assert_array_equal(ctx2.decrypt(secret_key, vm2.gate_nand(ct, ct)), numpy.array([False]))
    del vm1, vm2
    ctx2.close()
    assert backend.diagnostics()['closed'] and veyl_tfhe.nvidia_cache_diagnostics()['active_backend_references'] == 0

    def cycle():
        with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as c:
            sk, ck = c.make_key_pair(security_profile=None)
            vm = c.make_virtual_machine(ck)
            for bs in (1, 32):
                ct_b = c.encrypt(sk, numpy.arange(bs, dtype=numpy.int32).astype(numpy.bool_))
                vm.gate_nand(ct_b, ct_b)
            c.thread.synchronize()

    cycle()
    retained = []
    for _ in range(3):
        cycle()
        gc.collect()
        veyl_tfhe.clear_nvidia_caches()
        cupy.cuda.runtime.deviceSynchronize()
        free_b, total_b = cupy.cuda.runtime.memGetInfo()
        retained.append(total_b - free_b)
        assert veyl_tfhe.nvidia_cache_diagnostics()['backend_count'] == 0
    assert retained[-1] <= min(retained) + 16 * 1024 * 1024


@pytest.mark.parametrize('degree', [4096, 8192])
def test_cuda_context_supports_large_polynomial_degree(degree):
    cupy.get_default_memory_pool().free_all_blocks()
    cupy.get_default_pinned_memory_pool().free_all_blocks()

    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        plan = ctx.plan_cuda_fullstack(
            parameters=veyl_tfhe.VeylParameters(security_profile=None, tlwe_polynomial_degree=degree),
            memory_fraction=1.0, reserved_memory_mb=128)
        if not plan.can_build_keys:
            pytest.skip(f"Insufficient memory for degree={degree}")
        try:
            secret_key, cloud_key = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=degree)
        except cupy.cuda.memory.OutOfMemoryError as exc:
            pytest.skip(f"Insufficient memory for degree={degree}: {exc}")

        vm = ctx.make_virtual_machine(cloud_key)
        backend = _nvidia_tgsw_backend(cloud_key.bootstrap_key.tgsw.params)
        assert secret_key.params.tgsw_params.tlwe_params.polynomial_degree == degree
        assert secret_key.params.tgsw_params.decomp_length == 3 and backend._monolithic_blind_rotate_variant is None
        bits1 = numpy.array([True, False] if degree == 4096 else [True], dtype=numpy.bool_)
        bits2 = numpy.array([True, True] if degree == 4096 else [False], dtype=numpy.bool_)
        numpy.testing.assert_array_equal(
            ctx.decrypt(secret_key, vm.gate_nand(ctx.encrypt(secret_key, bits1), ctx.encrypt(secret_key, bits2))),
            ~(bits1 & bits2))


def test_cuda_4096_two_level_monolithic_and_fullstack_planner():
    attrs = cupy.cuda.Device().attributes
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        if attrs.get('MaxThreadsPerBlock', 0) >= 512 and attrs.get('MaxSharedMemoryPerBlockOptin', 0) >= 65536:
            _, cloud_key = ctx.make_key_pair(
                security_profile=None, tlwe_polynomial_degree=4096,
                bootstrap_decomp_length=2, bootstrap_log2_base=9)
            assert _nvidia_tgsw_backend(cloud_key.bootstrap_key.tgsw.params)._monolithic_blind_rotate_variant == '4096'

        plans = [ctx.plan_cuda_fullstack(parameters=veyl_tfhe.VeylParameters(
            security_profile=None, tlwe_polynomial_degree=d)) for d in (2048, 4096, 8192)]
        assert [p.estimate.bootstrap_decomp_length for p in plans] == [2, 3, 3]
        assert plans[0].estimate.cloud_key_resident_bytes < plans[1].estimate.cloud_key_resident_bytes < plans[2].estimate.cloud_key_resident_bytes
        assert plans[0].recommended_max_batch_size >= plans[1].recommended_max_batch_size >= plans[2].recommended_max_batch_size
        supported = ctx.supported_cuda_fullstack_ring_degrees(candidate_degrees=(2048, 4096, 8192))
        assert tuple(p.estimate.tlwe_polynomial_degree for p in supported) == (2048, 4096, 8192)


def test_blocking_wait_covers_only_the_current_stream():
    released, submitted = threading.Event(), threading.Event()
    busy = cupy.cuda.Stream(non_blocking=True)
    with veyl_tfhe.Context(enable_memory_pool=False) as ctx:
        cupy.arange(1 << 20).sum()  # The first use loads kernels, which waits for all streams.

        def wait_for_busy_stream():
            with busy:
                busy.launch_host_func(lambda _: released.wait(20), None)
                submitted.set()
                ctx.wait_current_stream()
                return busy.done

        with ThreadPoolExecutor(1) as pool:
            try:
                future = pool.submit(wait_for_busy_stream)
                assert submitted.wait(20)
                with cupy.cuda.Stream(non_blocking=True) as stream:
                    total = cupy.arange(1 << 20).sum()
                    ctx.wait_current_stream()
                    assert stream.done and not busy.done and not future.done()
            finally:
                released.set()
            assert future.result(20)
        assert int(total) == (1 << 19) * ((1 << 20) - 1)


def test_empty_rotations_preserve_crt28_gates(monkeypatch):
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '0')
    monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', 'crt28')
    with veyl_tfhe.Context(enable_memory_pool=False) as ctx:
        secret, cloud = ctx.make_key_pair(security_profile='balanced-128')
        vm = ctx.make_virtual_machine(cloud)
        key = cloud.bootstrap_key.tgsw
        backend = _nvidia_tgsw_backend(key.params, ctx.thread.device_id)
        bara = cupy.empty((2, 0, secret.params.in_out_params.size), cupy.int32)
        shape = (2, 0, 2, 2048)
        assert backend.blind_rotate(cupy.empty(shape, cupy.int32), key, bara).shape == shape
        empty = vm.empty_ciphertext((2, 0))
        assert vm.gate_nand(empty, empty).shape == (2, 0)
        x = ctx.encrypt(secret, numpy.array([True, False]))
        numpy.testing.assert_array_equal(ctx.decrypt(secret, vm.gate_nand(x, x)), [False, True])


def test_materialized_lut_indexes_single_vector(monkeypatch):
    from veyl_tfhe.bootstrap import bootstrap_lut

    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '0')
    with veyl_tfhe.Context(enable_memory_pool=False) as ctx:
        secret, cloud = ctx.make_key_pair(
            security_profile=None, tlwe_polynomial_degree=1024, lwe_dimension=32,
            bootstrap_decomp_length=2, bootstrap_log2_base=10, keyswitch_decomp_length=12)
        bits = numpy.array([True, False, True, False])
        x = ctx.encrypt(secret, bits)
        dest = veyl_tfhe.empty_ciphertext(ctx.thread, secret.params, x.shape)
        vector = numpy.full(1024, 1 << 29, numpy.int32)
        bootstrap_lut(ctx.thread, dest, cloud.bootstrap_key, cloud.keyswitch_key,
                      vector, x, lut_indices=numpy.zeros(bits.shape, numpy.int32))
        numpy.testing.assert_array_equal(ctx.decrypt(secret, dest), bits)


def test_cuda_unload_cloud_key_streams_and_graphs(monkeypatch):
    from veyl_tfhe import integer

    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '0')
    veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)
    pool = cupy.get_default_memory_pool()
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=True) as ctx:
        sk_res, ck_res = ctx.make_key_pair(security_profile='integer-128')
        vm_res = ctx.make_virtual_machine(ck_res)
        xr = ctx.encrypt(sk_res, numpy.array([True, False]))
        yr = ctx.encrypt(sk_res, numpy.array([True, True]))
        s1 = cupy.cuda.Stream(non_blocking=True)
        s2 = cupy.cuda.Stream(non_blocking=True)
        s2.wait_event(cupy.cuda.get_current_stream().record())
        with s2:
            out_res_warm = vm_res.gate_nand(xr, yr)
        ctx.thread.synchronize()
        numpy.testing.assert_array_equal(ctx.decrypt(sk_res, out_res_warm), [False, True])
        graphs_res = veyl_tfhe.nvidia_cache_diagnostics()['graph_count']

        sk1, ck1 = ctx.make_key_pair(security_profile='integer-128')
        vm1 = ctx.make_virtual_machine(ck1)
        ev1 = ctx.make_integer_evaluator(ck1)
        x1 = ctx.encrypt(sk1, numpy.array([True, False]))
        y1 = ctx.encrypt(sk1, numpy.array([True, True]))
        a1 = ctx.encrypt_integer(sk1, [200, 3], 8)
        b1 = ctx.encrypt_integer(sk1, [77, 9], 8)
        ctx.thread.synchronize()

        with s1:
            out1 = vm1.gate_nand(x1, y1)
            sum1 = integer.add(ev1, a1, b1)
        with s2:
            out_res = vm_res.gate_nand(xr, yr)

        diag_before = veyl_tfhe.nvidia_cache_diagnostics()
        if diag_before['graph_capture_failures'] == 0:
            assert diag_before['graph_count'] > graphs_res
        live_before = pool.used_bytes()
        total_before = pool.total_bytes()

        # Keep ck1, vm1, and ev1 alive across unload to verify memory and graph release.
        ctx.unload_cloud_key(ck1)
        ctx.unload_cloud_key(ck1)
        gc.collect()
        diag_after = veyl_tfhe.nvidia_cache_diagnostics()
        assert diag_after['graph_count'] == graphs_res
        assert live_before - pool.used_bytes() > 200 * 1024 * 1024
        assert pool.total_bytes() >= total_before
        numpy.testing.assert_array_equal(ctx.decrypt(sk1, out1), [False, True])
        numpy.testing.assert_array_equal(ctx.decrypt_integer(sk1, sum1), [21, 12])
        numpy.testing.assert_array_equal(ctx.decrypt(sk_res, out_res), [False, True])
        with pytest.raises(RuntimeError, match='Cloud key has been unloaded'):
            vm1.gate_nand(x1, y1)

        # Load a second distinct key and verify surviving + new keys work, then close backend on last unload.
        sk2, ck2 = ctx.make_key_pair(security_profile='integer-128')
        vm2 = ctx.make_virtual_machine(ck2)
        x2 = ctx.encrypt(sk2, numpy.array([False, True]))
        numpy.testing.assert_array_equal(ctx.decrypt(sk2, vm2.gate_nand(x2, x2)), [True, False])
        numpy.testing.assert_array_equal(ctx.decrypt(sk_res, vm_res.gate_nand(xr, yr)), [False, True])
        ctx.unload_cloud_key(ck2)
        ctx.unload_cloud_key(ck_res)
        assert veyl_tfhe.nvidia_cache_diagnostics()['backend_count'] == 0
