import io
import os
from types import SimpleNamespace

import cupy
import numpy
import pytest

import veyl_tfhe.bootstrap as bootstrap_module
from veyl_tfhe.api_low_level import VeylParameters
from veyl_tfhe.bootstrap import BootstrapKey
from veyl_tfhe.nvidia import NvidiaTGswNTT, decompose_tlwe_samples
from veyl_tfhe.nvidia.primitives import negacyclic_shift_cuda
from veyl_tfhe.transform import ntt_cpu
from veyl_tfhe.transform.ntt import ntt_transform_ref
from veyl_tfhe.tgsw import is_nvidia_transformed_sample_array, tgsw_transformed_external_mul
from veyl_tfhe.tgsw_cpu import tgsw_polynomial_decomp_trf_reference
from utils import random_transformed_key, rotation_inputs


pytestmark = pytest.mark.gpu


def test_nvidia_workspace_cache_budget_eviction_and_close(monkeypatch):
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_MB', '1')
    params = VeylParameters(transform_type='NTT', security_profile=None).tgsw_params
    backend = NvidiaTGswNTT(params)
    for batch_size in (1, 4, 16, 64):
        backend._blind_rotate_workspace(batch_size, slot=0, power_count=500)
        backend._blind_rotate_workspace(batch_size, slot=1, power_count=500)
    diag = backend.diagnostics()
    assert diag['workspace_cache_byte_budget'] == 1024 * 1024
    assert diag['workspace_cache_groups'] == 1 and diag['workspace_cache_bytes'] < 2 * 1024 * 1024

    backend.close()
    backend.close()
    assert backend.diagnostics()['closed'] and backend.diagnostics()['workspace_cache_groups'] == 0

    # Group limit and LRU span both workspace families.
    monkeypatch.delenv('VEYL_WORKSPACE_CACHE_MB', raising=False)
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_GROUPS', '2')
    backend2 = NvidiaTGswNTT(params)
    try:
        backend2._workspace(1)
        backend2._blind_rotate_workspace(1)
        backend2._workspace(1)
        backend2._workspace(2)
        assert backend2.diagnostics()['workspace_cache_groups'] == 2
        assert not backend2._blind_rotate_workspace_cache
        assert {key[1:] for key in backend2._workspace_cache} == {(1, 0, 0), (2, 0, 0)}
    finally:
        backend2.close()


@pytest.mark.parametrize('old_kind', ['external_product', 'blind_rotate'])
def test_nvidia_workspace_budget_evicts_other_workspace_family(monkeypatch, old_kind):
    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_MB', '1')
    backend = NvidiaTGswNTT(VeylParameters(security_profile=None).tgsw_params)
    factories = (backend._workspace, backend._blind_rotate_workspace)
    old_factory, new_factory = factories if old_kind == 'external_product' else factories[::-1]
    destroyed = []
    monkeypatch.setattr(backend, '_destroy_graph_state', destroyed.append)
    graphs = [object(), object()]
    try:
        for slot, graph in enumerate(graphs):
            old_factory(128, slot=slot).graph_state = graph
        for slot in (0, 1):
            new_factory(1, slot=slot, power_count=500)
        diag = backend.diagnostics()
        assert diag['workspace_cache_groups'] == 1
        assert diag['workspace_cache_bytes'] <= diag['workspace_cache_byte_budget']
        assert destroyed == graphs
    finally:
        backend.close()


def _reference_external_product(params, accum, transformed_bootstrap_key, bk_row_idx):
    tlwe_params = params.tlwe_params
    mask_size, decomp_length, degree = tlwe_params.mask_size, params.decomp_length, tlwe_params.polynomial_degree
    batch_shape = accum.shape[:-2]
    batch_len = int(numpy.prod(batch_shape, initial=1))

    sample = numpy.empty(batch_shape + (mask_size + 1, decomp_length, degree), dtype=numpy.int32)
    tgsw_polynomial_decomp_trf_reference(params, batch_shape)(sample, accum)
    tr_sample = ntt_transform_ref(sample, i32_conversion=True)

    tr_result = numpy.zeros(batch_shape + (mask_size + 1, degree), dtype=numpy.uint64)
    sample_view = tr_sample.reshape(batch_len, mask_size + 1, decomp_length, 1, degree)
    result_view = tr_result.reshape(batch_len, mask_size + 1, degree)
    for mask_idx in range(mask_size + 1):
        for decomp_idx in range(decomp_length):
            numpy.copyto(
                result_view,
                ntt_cpu.gnum_to_u64(
                    ntt_cpu.gnum(result_view)
                    + ntt_cpu.gnum(sample_view[:, mask_idx, decomp_idx, :, :])
                    * ntt_cpu.gnum(transformed_bootstrap_key[bk_row_idx, mask_idx, decomp_idx, :, :])))
    return ntt_transform_ref(tr_result, inverse=True, i32_conversion=True)


def test_nvidia_tgsw_decomposition_transform_and_external_product_match_reference():
    params = VeylParameters(transform_type='NTT', security_profile=None).tgsw_params
    tlwe = params.tlwe_params
    rng = numpy.random.default_rng(1)
    shape = (2, 3)

    accum = rng.integers(-2**31, 2**31 - 1, size=shape + (tlwe.mask_size + 1, tlwe.polynomial_degree), dtype=numpy.int32)
    ref_decomp = numpy.empty(shape + (tlwe.mask_size + 1, params.decomp_length, tlwe.polynomial_degree), dtype=numpy.int32)
    tgsw_polynomial_decomp_trf_reference(params, shape)(ref_decomp, accum)
    numpy.testing.assert_array_equal(decompose_tlwe_samples(params, accum), ref_decomp)

    bk_raw = rng.integers(-16, 17, size=(5, tlwe.mask_size + 1, params.decomp_length,
                                         tlwe.mask_size + 1, tlwe.polynomial_degree), dtype=numpy.int32)
    nvidia_tgsw = NvidiaTGswNTT(params)
    transformed_key = nvidia_tgsw.transform_samples(bk_raw)
    ref_tr = ntt_transform_ref(bk_raw.reshape(-1, tlwe.polynomial_degree)).reshape(bk_raw.shape)
    numpy.testing.assert_array_equal(transformed_key.coeffs, ref_tr)

    accum_ep = rng.integers(-512, 513, size=(2, 2, tlwe.mask_size + 1, tlwe.polynomial_degree), dtype=numpy.int32)
    ref_ep = _reference_external_product(params, accum_ep, transformed_key.coeffs, bk_row_idx=2)
    numpy.testing.assert_array_equal(nvidia_tgsw.external_product(accum_ep, transformed_key, bk_row_idx=2), ref_ep)

    # tgsw_transformed_external_mul dispatch with device key
    dev_key = nvidia_tgsw.transform_samples(bk_raw, return_device=True)
    result = SimpleNamespace(a=SimpleNamespace(coeffs=accum_ep.copy()), shape=(2, 2), params=tlwe)
    tgsw_transformed_external_mul(None, result, dev_key, bk_row_idx=2)
    numpy.testing.assert_array_equal(result.a.coeffs, ref_ep)


@pytest.mark.parametrize('return_device,input_kind', [
    (False, 'host'), (True, 'host'), (True, 'device'), (False, 'array_like'),
])
def test_nvidia_tgsw_transform_preserves_input_backend(monkeypatch, return_device, input_kind):
    import veyl_tfhe.tgsw as tgsw_module

    params = VeylParameters(transform_type='NTT', security_profile=None).tgsw_params
    samples = numpy.random.default_rng(23).integers(-32, 33, size=(2, 2, 2, 2, 1024), dtype=numpy.int32)
    coefficients = cupy.asarray(samples) if input_kind == 'device' else (
        SimpleNamespace(get=lambda: samples) if input_kind == 'array_like' else samples)
    source = SimpleNamespace(params=params, samples=SimpleNamespace(a=SimpleNamespace(coeffs=coefficients)))
    if input_kind == 'device':
        monkeypatch.setattr(tgsw_module, '_host_array',
                            lambda *a, **kw: pytest.fail('Device coefficients must not be copied to host'))
    actual = tgsw_module.nvidia_transform_tgsw_samples(source, device_id=0, return_device=return_device).coeffs
    reference = ntt_transform_ref(samples.reshape(-1, 1024)).reshape(samples.shape)
    if return_device:
        assert isinstance(actual, cupy.ndarray)
        actual = cupy.asnumpy(actual)
    else:
        assert isinstance(actual, numpy.ndarray)
    numpy.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize('degree,mask_size,field', [
    (64, 1, None), (1024, 1, None), (1024, 2, None), (2048, 1, 'crt28'), (2048, 1, 'goldilocks'),
    (2048, 1, None), (2048, 2, None), (4096, 1, None), (8192, 1, None),
])
def test_transform_rows_uses_one_field_and_matches_the_whole_key(monkeypatch, degree, mask_size, field):
    if field is None:
        monkeypatch.delenv('VEYL_NVIDIA_NTT2048_FIELD', raising=False)
    else:
        monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', field)
    params = VeylParameters(
        security_profile=None, tlwe_polynomial_degree=degree, tlwe_mask_size=mask_size).tgsw_params
    polynomials = mask_size + 1
    samples = numpy.random.default_rng(degree).integers(
        -2**31, 2**31, (5, polynomials, params.decomp_length, polynomials, degree), numpy.int32)
    samples[..., :2] = -2**31, 2**31 - 1
    monkeypatch.setattr('veyl_tfhe.nvidia.tgsw.BOOTSTRAP_LOAD_CHUNK_BYTES', 2 * samples[0].nbytes)
    backend = NvidiaTGswNTT(params)
    try:
        expected = backend.transform_samples(samples, return_device=True)
        rows = []

        def load_rows(start, stop):
            if rows:
                other = 'crt28' if expected.ntt_field == 'goldilocks' else 'goldilocks'
                monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', other)
            rows.append((start, stop))
            return cupy.asarray(samples[start:stop])

        actual = backend.transform_rows(5, load_rows)
        assert rows == [(0, 2), (2, 4), (4, 5)]
        assert actual == expected
        with pytest.raises(ValueError, match='Expected samples of shape'):
            backend.transform_rows(2, lambda start, stop: cupy.asarray(samples[:3]))
        one = samples[:1]
        for out in (cupy.empty(one.shape + (2,), cupy.uint64)[..., 0], cupy.empty(one.shape, cupy.int64),
                    numpy.empty(one.shape, numpy.uint64),
                    cupy.empty(one.size * 8 + 8, cupy.uint8)[1:-7].view(cupy.uint64).reshape(one.shape)):
            with pytest.raises(ValueError, match='contiguous uint64 output'):
                backend.transform_samples(one, return_device=True, out=out)
        out = cupy.empty(one.shape, cupy.uint64)
        shared = out.view(cupy.int32).ravel()[:one.size].reshape(one.shape)
        with pytest.raises(ValueError, match='separate contiguous uint64 output'):
            backend.transform_samples(shared, return_device=True, out=out)
    finally:
        backend.close()


def test_transform_rows_cleans_up_after_an_error():
    params = VeylParameters(security_profile=None).tgsw_params
    pool = cupy.get_default_memory_pool()
    allocator = cupy.cuda.get_allocator()
    backend = NvidiaTGswNTT(params)
    row = (2, params.decomp_length, 2, params.tlwe_params.polynomial_degree)
    rows = 3 * 4 * 1024**2 // (4 * numpy.prod(row))

    def load_rows(start, stop):
        if start:
            raise EOFError("no more rows")
        return cupy.ones((stop - start,) + row, numpy.int32)

    try:
        used = pool.used_bytes()
        with pytest.raises(EOFError):
            backend.transform_rows(rows, load_rows)
        assert cupy.cuda.get_allocator() == allocator and pool.used_bytes() == used
        assert backend.transform_rows(1, load_rows) == backend.transform_samples(
            numpy.ones((1,) + row, numpy.int32), return_device=True)
    finally:
        backend.close()


@pytest.mark.parametrize('own_pool', [False, True])
def test_loading_a_cpu_key_keeps_no_coefficients(monkeypatch, own_pool):
    import veyl_tfhe

    chunk_bytes = 2 * 4 * 8 * 1024
    monkeypatch.setattr(
        'veyl_tfhe.nvidia.tgsw.BOOTSTRAP_LOAD_CHUNK_BYTES', chunk_bytes, raising=False)
    with veyl_tfhe.Context(api='CPU') as ctx:
        data = ctx.make_key_pair(security_profile=None, lwe_dimension=21)[1].dumps()
    pool = cupy.cuda.MemoryPool() if own_pool else cupy.get_default_memory_pool()
    with veyl_tfhe.Context() as ctx, cupy.cuda.using_allocator(pool.malloc):
        first = ctx.load_cloud_key(data)
        pool.free_all_blocks()
        idle = pool.free_bytes()
        cloud_key = ctx.load_cloud_key(data)
        # A pool of the user also serves the chunks and keeps one of them.
        assert pool.free_bytes() <= idle + own_pool * chunk_bytes
        assert cloud_key == first


def test_nvidia_tgsw_blind_rotate_1024_matches_manual_and_coop(monkeypatch):
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_1024', '0')
    params = VeylParameters(transform_type='NTT', security_profile=None).tgsw_params
    tlwe = params.tlwe_params
    rng = numpy.random.default_rng(33)
    batch_shape, bk_len = (3,), 6

    bk_raw = rng.integers(-8, 9, size=(bk_len, 2, params.decomp_length, 2, tlwe.polynomial_degree), dtype=numpy.int32)
    accum = rng.integers(-512, 513, size=batch_shape + (2, tlwe.polynomial_degree), dtype=numpy.int32)
    bara = rng.integers(0, 2 * tlwe.polynomial_degree, size=batch_shape + (bk_len,), dtype=numpy.int32)

    nvidia_tgsw = NvidiaTGswNTT(params)
    transformed_key = nvidia_tgsw.transform_samples(bk_raw, return_device=True)

    bara_dev = cupy.asarray(bara, dtype=cupy.int32)
    manual = cupy.asarray(accum, dtype=cupy.int32)
    shifted = cupy.empty_like(manual)
    for step_idx in range(bk_len):
        negacyclic_shift_cuda(shifted, manual, bara_dev, powers_view=True, powers_idx=step_idx, minus_one=True)
        transformed = cupy.asarray(
            nvidia_tgsw.external_product(shifted, transformed_key, bk_row_idx=step_idx, return_device=True),
            dtype=cupy.int32)
        manual = transformed + manual

    coop_or_default = nvidia_tgsw.blind_rotate(accum.copy(), transformed_key, bara, return_device=True)
    numpy.testing.assert_array_equal(coop_or_default.get(), manual.get())

    if nvidia_tgsw.diagnostics()['coop_1024_tile_batch'] >= batch_shape[0]:
        monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '0')
        single_block = nvidia_tgsw.blind_rotate(accum.copy(), transformed_key, bara)
        numpy.testing.assert_array_equal(coop_or_default.get(), single_block)


def _grouped_rotation_case(monkeypatch, *, batch, steps, seed, profile=None, chunk=1, check_48k=False):
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '0')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '0')
    backend = NvidiaTGswNTT(VeylParameters(tlwe_polynomial_degree=2048, security_profile=profile).tgsw_params)
    try:
        backend._load_goldilocks_2048()
        if not backend._grouped_2048_available:
            pytest.skip('Grouped degree-2048 kernel is not available')
        backend._monolithic_chunk_size = chunk
        rng = numpy.random.default_rng(seed)
        key = random_transformed_key(rng, backend, steps)
        buf = io.BytesIO()
        key.dump(buf)
        buf.seek(0)
        restored = NvidiaTransformedTGswSampleArray.load(buf)
        assert restored == key

        accum, powers = rotation_inputs(rng, batch, steps, 2048)
        outputs = []
        for enabled in ('0', '1', '0', '1'):
            monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', enabled)
            outputs.append(backend.blind_rotate(accum, restored, powers))
            assert backend._last_blind_rotate_variant == ('2048_grouped' if enabled == '1' else '2048')
            assert not backend._last_blind_rotate_fallback
        for output in outputs[1:]:
            numpy.testing.assert_array_equal(output, outputs[0])
        workspace = backend._blind_rotate_workspace(batch, slot=0, power_count=steps)
        pointer = int(restored.storage.data.ptr)
        assert {(pointer, '2048'), (pointer, '2048_grouped')} <= set(workspace.blind_rotate_graph_states)
        if check_48k:
            backend._monolithic_blind_rotate_variant = '2048_48k'
            numpy.testing.assert_array_equal(backend.blind_rotate(accum, restored, powers), outputs[0])
            assert backend._last_blind_rotate_variant == '2048_48k'
        backend.drop_key_graphs(pointer)
        assert not workspace.blind_rotate_graph_states
    finally:
        backend.close()


@pytest.mark.parametrize('profile,batch,steps,chunk,check_48k', [
    (None, 1, 2, 1, False),
    (None, 4, 3, 2, True),
    ('conservative-128', 32, 17, 3, False),
    ('conservative-128', 1, 1152, 1, False),
])
def test_grouped_2048_exact_accumulator(monkeypatch, profile, batch, steps, chunk, check_48k):
    _grouped_rotation_case(monkeypatch, batch=batch, steps=steps, seed=72 + batch + steps,
                           profile=profile, chunk=chunk, check_48k=check_48k)


def _coop_2048_stress_source():
    from veyl_tfhe.nvidia import tgsw as module

    source = module._tgsw_module_source(2048, include_crt28=False)
    start = source.index('extern "C" __global__ void __launch_bounds__(256) blind_rotate_2048_2x2_coop2(')
    end = source.index('#endif', start)
    body = source[start:end].replace('blind_rotate_2048_2x2_coop2', 'test_coop_2048_stress')
    signature = 'int mask, int half_base, int offset)'
    body = body.replace(signature, 'int mask, int half_base, int offset, unsigned int delay)')
    barrier = 'pair_barrier_256(counters + sample * 32U, 2U * ((unsigned int)step + 1U));'
    body = body.replace(barrier, barrier + r'''
        if (tid == 0 && (((unsigned int)step + sample) & 1U) == group) {
            unsigned long long start = clock64();
            while (clock64() - start < delay) { }
        }
    ''')
    return source + body


@pytest.fixture(scope='module')
def coop_2048_stress_kernel():
    from veyl_tfhe.nvidia._driver import compile_module

    device = cupy.cuda.Device()
    compiled, load = compile_module(
        device.id, f'compute_{device.compute_capability}', _coop_2048_stress_source(), 'test_coop_2048_stress.cu')
    return compiled, load('test_coop_2048_stress')


def _coop_2048_rotation_case(monkeypatch, *, batch, steps, seed, stress_kernel=None):
    from veyl_tfhe.nvidia import tgsw as module
    from veyl_tfhe.nvidia._driver import check_cuda

    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '0')
    backend = NvidiaTGswNTT(VeylParameters(security_profile='conservative-128').tgsw_params)
    try:
        backend._load_goldilocks_2048()
        if backend._coop_2048_tile_batch < batch:
            pytest.skip('Cooperative degree-2048 capacity is below this batch')
        if stress_kernel is not None:
            occupancy = module.driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(stress_kernel[1], 256, 0)
            check_cuda(occupancy, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
            if 2 * batch > int(occupancy[1]) * cupy.cuda.Device().attributes['MultiProcessorCount']:
                pytest.skip('Stress kernel cannot co-reside at this batch')
        rng = numpy.random.default_rng(seed)
        key = random_transformed_key(rng, backend, steps)
        source = backend._blind_rotate_workspace(batch, slot=0, power_count=steps)
        real_launch = module._launch_cooperative_blockwise
        for extreme in (False, True):
            accum = rng.integers(-2**31, 2**31, size=(batch, 2, 2048), dtype=numpy.int32)
            powers = rng.integers(0, 4096, size=(batch, steps), dtype=numpy.int32)
            if extreme:
                accum[:] = numpy.where(numpy.indices(accum.shape).sum(axis=0) & 1, -2**31, 2**31 - 1)
                powers[:] = numpy.resize(numpy.array([0, 4095, 2048, 2047, 1, 4094], dtype=numpy.int32), powers.shape)
            monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '0')
            expected = backend.blind_rotate(accum.copy(), key, powers)

            def launch(function, *args, **kwargs):
                if extreme and stress_kernel is not None and function == backend._external_product_kernel.blind_rotate_2048_2x2_coop2:
                    return real_launch(stress_kernel[1], *args, numpy.uint32(32768), **kwargs)
                return real_launch(function, *args, **kwargs)

            with monkeypatch.context() as patch:
                patch.setattr(module, '_launch_cooperative_blockwise', launch)
                monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
                for _ in range(2):
                    source.coop_barrier_counter.fill(0xffffffff)
                    source.coop_exchange_u64.fill(numpy.uint64(0xfedcba9876543210))
                    actual = backend.blind_rotate(accum.copy(), key, powers)
                    numpy.testing.assert_array_equal(actual, expected)
                    numpy.testing.assert_array_equal(source.coop_barrier_counter.get()[:, 0], 2 * steps)
                    numpy.testing.assert_array_equal(source.coop_barrier_counter.get()[:, 1:], 0)
                    assert backend._last_blind_rotate_variant == '2048_coop2'
                    assert backend._last_blind_rotate_mode == 'cooperative' and not backend._last_blind_rotate_fallback
        pointer = int(key.storage.data.ptr)
        assert set(source.blind_rotate_graph_states) == {(pointer, '2048_grouped')}
        backend.drop_key_graphs(pointer)
        assert not source.blind_rotate_graph_states
    finally:
        backend.close()


def test_coop_2048_short_production_case(monkeypatch):
    _coop_2048_rotation_case(monkeypatch, batch=1, steps=2, seed=2048128)


@pytest.mark.parametrize('batch,steps', [(1, 1), (4, 3), (8, 17), (1, 1152)])
def test_coop_2048_exact_accumulator(monkeypatch, coop_2048_stress_kernel, batch, steps):
    _coop_2048_rotation_case(monkeypatch, batch=batch, steps=steps, seed=20482048 + batch * 17 + steps,
                             stress_kernel=coop_2048_stress_kernel)


@pytest.mark.parametrize('degree,batch,steps,chunk', [
    (2048, 1, 1, 1), (2048, 4, 17, 16), (2048, 9, 3, 2), (2048, 9, 992, 16),
    (1024, 1, 1, 1), (1024, 9, 3, 2), (1024, 20, 17, 4), (1024, 4, 500, 4),
])
def test_fused_monolithic_exact_accumulator(monkeypatch, degree, batch, steps, chunk):
    params = (VeylParameters(security_profile='balanced-128') if degree == 2048
              else VeylParameters(security_profile=None, tlwe_polynomial_degree=1024)).tgsw_params
    backend = NvidiaTGswNTT(params)
    try:
        backend._load_goldilocks_2048()
        avail = backend._grouped_2048_fused_available if degree == 2048 else backend._chunk_1024_fused_available
        if not avail:
            pytest.skip(f'Fused degree-{degree} kernel is not available')
        backend._monolithic_chunk_size = chunk
        rng = numpy.random.default_rng(degree * 100 + batch * 17 + steps)
        key = random_transformed_key(rng, backend, steps)
        accum, powers = rotation_inputs(rng, batch, steps, degree)

        if degree == 2048:
            monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
            monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '0')
            monkeypatch.delenv('VEYL_NVIDIA_FUSED_COOP_2048', raising=False)
            monkeypatch.delenv('VEYL_NVIDIA_FUSED_GROUPED_2048', raising=False)
            baseline = backend.blind_rotate(accum.copy(), key, powers)
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_GROUPED_2048', '1')
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_COOP_2048', '1')
        else:
            monkeypatch.setenv('VEYL_NVIDIA_COOP_BLIND_ROTATE', '1')
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_1024', '0')
            monkeypatch.delenv('VEYL_NVIDIA_FUSED_COOP_1024', raising=False)
            monkeypatch.delenv('VEYL_NVIDIA_FUSED_CHUNK_1024', raising=False)
            baseline = backend.blind_rotate(accum.copy(), key, powers)
            monkeypatch.setenv('VEYL_NVIDIA_FUSED_1024', '1')

        fused = backend.blind_rotate(accum.copy(), key, powers)
        assert backend._last_blind_rotate_variant == backend._blind_rotate_variant(batch)
        assert not backend._last_blind_rotate_fallback and key.fused
        numpy.testing.assert_array_equal(fused, baseline)
        backend.drop_key_graphs(int(key.storage.data.ptr))
    finally:
        backend.close()


def test_bootstrap_key_round_trip_and_nvidia_preference(monkeypatch):
    params = VeylParameters(transform_type='NTT', security_profile=None)
    tlwe = params.tgsw_params.tlwe_params
    bk_raw = numpy.random.default_rng(5).integers(
        -16, 17, size=(3, 2, params.tgsw_params.decomp_length, 2, tlwe.polynomial_degree), dtype=numpy.int32)
    bootstrap_key = BootstrapKey(
        params.in_out_params, NvidiaTGswNTT(params.tgsw_params).transform_samples(bk_raw, return_device=True))
    buf = io.BytesIO()
    bootstrap_key.dump(buf)
    buf.seek(0)
    loaded = BootstrapKey.load(buf, thr=None)
    assert is_nvidia_transformed_sample_array(loaded.tgsw) and loaded == bootstrap_key

    monkeypatch.setattr("veyl_tfhe.tlwe._nvidia_polynomial_multiplier", lambda *args: None)
    expected = SimpleNamespace(params=params.tgsw_params)
    monkeypatch.setattr(bootstrap_module.TGswSampleArray, 'empty', staticmethod(lambda *a: SimpleNamespace(params=params.tgsw_params)))
    monkeypatch.setattr(bootstrap_module, 'tgsw_encrypt_int', lambda *a, **kw: None)
    monkeypatch.setattr(bootstrap_module, 'nvidia_transform_tgsw_samples', lambda source, **kw: expected)
    bk = BootstrapKey.from_rng(
        thr=SimpleNamespace(nvidia_backend=True, device_id=0), rng=object(),
        lwe_key=SimpleNamespace(params=params.in_out_params, key=numpy.array([1], dtype=numpy.int32)),
        tgsw_key=SimpleNamespace(params=params.tgsw_params))
    assert bk.tgsw is expected


@pytest.mark.parametrize('degree', [1024, 2048, 4096, 8192])
def test_goldilocks_inplace_layout_and_serialization(degree):
    from veyl_tfhe.nvidia import NvidiaTransformedTGswSampleArray, RingConfig

    params = VeylParameters(security_profile=None, tlwe_polynomial_degree=degree).tgsw_params
    host = numpy.random.default_rng(degree).integers(0, 2**64 - 2**32 + 1, (1, 2, 2, 2, degree), dtype=numpy.uint64)
    host.ravel()[:4] = [0, 1, 2**63, 2**64 - 2**32]
    key = NvidiaTransformedTGswSampleArray(params, cupy.asarray(host), RingConfig(degree), owned=True)
    pointer = key.storage.data.ptr
    key.set_layout(True)
    assert key.storage.data.ptr == pointer
    numpy.testing.assert_array_equal(key.coeffs.get(), host)
    buf = io.BytesIO()
    key.dump(buf)
    buf.seek(0)
    numpy.testing.assert_array_equal(NvidiaTransformedTGswSampleArray.load(buf, to_device=False).coeffs, host)
    key.set_layout(False)
    assert key.storage.data.ptr == pointer
    numpy.testing.assert_array_equal(key.storage.get(), host)


@pytest.mark.parametrize('options,field,disabled,small,large', [
    ({'tlwe_polynomial_degree': 1024}, 'goldilocks', None, '1024_coop2_fused', '1024_fused'),
    ({'tlwe_polynomial_degree': 1024}, 'goldilocks', 'VEYL_NVIDIA_FUSED_1024', '1024_coop2', '1024'),
    ({'tlwe_polynomial_degree': 2048}, 'goldilocks', None, '2048_coop2_fused', '2048_grouped_fused'),
    ({'tlwe_polynomial_degree': 2048}, 'goldilocks', 'VEYL_NVIDIA_FUSED_2048', '2048_coop2', '2048_grouped'),
    ({'security_profile': 'balanced-128'}, 'crt28', None,
     '2048_coop2_fused_crt28', '2048_grouped256_fused_crt28'),
    ({'tlwe_polynomial_degree': 4096}, 'goldilocks', None, 'generic_coop16_4096_fused', 'generic_fused_4096'),
    ({'tlwe_polynomial_degree': 8192}, 'goldilocks', None, 'generic_coop16_8192_fused', 'generic_fused_8192'),
    ({'tlwe_polynomial_degree': 4096, 'bootstrap_decomp_length': 2, 'bootstrap_log2_base': 10},
     'goldilocks', None, '4096', '4096'),
])
def test_supported_device_uses_fast_paths(monkeypatch, options, field, disabled, small, large):
    """Other tests skip when a fast path is off, so this one must fail."""
    attrs = cupy.cuda.Device().attributes
    needed = {'MaxThreadsPerBlock': 512, 'MaxSharedMemoryPerBlock': 48 * 1024,
              'MaxSharedMemoryPerBlockOptin': 64 * 1024, 'CooperativeLaunch': 1, 'MultiProcessorCount': 8}
    if any(attrs.get(name, 0) < value for name, value in needed.items()):
        pytest.skip(f'Device is below {needed}')
    for name in [name for name in os.environ if name.startswith('VEYL_NVIDIA_')]:
        monkeypatch.delenv(name)
    if disabled:
        monkeypatch.setenv(disabled, '0')
    backend = NvidiaTGswNTT(VeylParameters(**{'security_profile': None, **options}).tgsw_params)
    try:
        if field == 'goldilocks':
            backend._load_goldilocks_2048()
        # Each multiprocessor holds at least one block of the kernels that use two blocks per sample.
        batch = min(8, attrs['MultiProcessorCount'] // 2) if 'coop2' in small else 1
        assert [backend._blind_rotate_variant(size, ntt_field=field) for size in (1, batch, 10_000)] == [
            small, small, large]
    finally:
        backend.close()


def test_blind_rotate_4096_matches_generic():
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    params = VeylParameters(
        security_profile=None, tlwe_polynomial_degree=4096,
        bootstrap_decomp_length=2, bootstrap_log2_base=10).tgsw_params
    backend = NvidiaTGswNTT(params)
    try:
        if backend._blind_rotate_variant(1) != '4096':
            pytest.skip('Degree-4096 monolithic kernel unavailable')
        backend._monolithic_chunk_size = 2
        rng = numpy.random.default_rng(4096)
        coeffs = rng.integers(0, 2**64 - 2**32 + 1, (2, 2, 2, 2, 4096), numpy.uint64)
        key = NvidiaTransformedTGswSampleArray(params, cupy.asarray(coeffs), backend.ring)
        accum = rng.integers(-2**31, 2**31, (1, 2, 4096), numpy.int32)
        powers = numpy.array([[123, 4567]], numpy.int32)
        actual = backend.blind_rotate(accum.copy(), key, powers)
        assert backend._last_blind_rotate_variant == '4096'
        backend._use_monolithic_blind_rotate = False
        backend._monolithic_blind_rotate_variant = None
        expected = backend.blind_rotate(accum.copy(), key, powers)
        assert backend._last_blind_rotate_variant == 'generic'
        numpy.testing.assert_array_equal(actual, expected)
    finally:
        backend.close()


def test_direct_backend_gc_destroys_graph(monkeypatch):
    import gc
    from veyl_tfhe.tgsw import _BACKEND_CLEANUP

    params = VeylParameters(security_profile=None, tlwe_polynomial_degree=1024).tgsw_params
    backend = NvidiaTGswNTT(params)
    key = backend.transform_samples(numpy.zeros((1, 2, 2, 2, 1024), numpy.int32), return_device=True)
    backend.external_product(numpy.zeros((1, 2, 1024), numpy.int32), key, 0)
    assert backend.diagnostics()['graph_count'] == 1
    destroyed = []
    destroy = NvidiaTGswNTT._destroy_graph_state

    def record_destroy(self, state, **kwargs):
        destroy(self, state, **kwargs)
        destroyed.append(state)

    monkeypatch.setattr(NvidiaTGswNTT, '_destroy_graph_state', record_destroy)
    backend.cycle = backend
    del backend
    gc.collect()
    _BACKEND_CLEANUP.drain()
    assert destroyed
