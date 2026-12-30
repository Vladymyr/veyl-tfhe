import io
import os
from types import SimpleNamespace
from unittest.mock import Mock

try:
    import cupy
except Exception:  # pragma: no cover - CPU-only environments
    cupy = None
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
from utils import PointerArray, mock_cuda_graphs, mock_tgsw_backend, random_transformed_key, rotation_inputs


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_coop_2048_short_production_case(monkeypatch):
    _coop_2048_rotation_case(monkeypatch, batch=1, steps=2, seed=2048128)


@pytest.mark.gpu
@pytest.mark.parametrize('batch,steps', [(1, 1), (4, 3), (8, 17), (1, 1152)])
def test_coop_2048_exact_accumulator(monkeypatch, coop_2048_stress_kernel, batch, steps):
    _coop_2048_rotation_case(monkeypatch, batch=batch, steps=steps, seed=20482048 + batch * 17 + steps,
                             stress_kernel=coop_2048_stress_kernel)


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


@pytest.mark.gpu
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


def _fake_cupy_for_tgsw(
        *,
        device_state=None,
        device_attrs=None,
        compute_capability='80',
        arange_log=None,
        event_log=None):
    if device_state is None:
        device_state = {'current': 0, 'switches': []}
    attrs = {
        'MaxThreadsPerBlock': 1024,
        'MaxSharedMemoryPerBlock': 48 * 1024,
        'MaxSharedMemoryPerBlockOptin': 64 * 1024,
        'CooperativeLaunch': 1,
        'MultiProcessorCount': 16,
    }
    if device_attrs:
        attrs.update(device_attrs)

    class _FakeDevice:
        def __init__(self, device_id=None):
            self.id = device_state['current'] if device_id is None else int(device_id)
            self.attributes = dict(attrs)
            self.compute_capability = compute_capability

        def __enter__(self):
            self._prev = device_state['current']
            if self.id != self._prev:
                device_state['current'] = self.id
                device_state['switches'].append(('enter', self.id))
            return self

        def __exit__(self, *exc):
            if device_state['current'] != self._prev:
                device_state['current'] = self._prev
                device_state['switches'].append(('exit', self._prev))
            return False

        def synchronize(self):
            if event_log is not None:
                event_log.append(('sync', self.id))

    def _empty(shape, dtype=numpy.int32):
        return numpy.zeros(shape, dtype=dtype).view(PointerArray)

    def _zeros(shape, dtype=numpy.int32):
        return numpy.zeros(shape, dtype=dtype).view(PointerArray)

    def _arange(n, dtype=numpy.int32):
        if arange_log is not None:
            arange_log.append((device_state['current'], int(n)))
        return numpy.arange(n, dtype=dtype).view(PointerArray)

    return SimpleNamespace(
        ndarray=PointerArray,
        int32=numpy.int32,
        int64=numpy.int64,
        uint32=numpy.uint32,
        uint64=numpy.uint64,
        empty=_empty,
        zeros=_zeros,
        arange=_arange,
        asarray=lambda x, dtype=None, order=None: numpy.asarray(x, dtype=dtype).view(PointerArray),
        ascontiguousarray=lambda x, dtype=None: numpy.ascontiguousarray(x, dtype=dtype).view(PointerArray),
        cuda=SimpleNamespace(
            Device=_FakeDevice,
            runtime=SimpleNamespace(getDevice=lambda: device_state['current']),
            get_current_stream=lambda: SimpleNamespace(ptr=17),
            Stream=lambda **kwargs: SimpleNamespace(ptr=19, synchronize=lambda: None),
        ),
    )


def test_lazy_step_views_and_chunk_sizes_for_graph_and_fallback(monkeypatch):
    from veyl_tfhe.nvidia import tgsw

    arange_log = []
    fake_cupy = _fake_cupy_for_tgsw(arange_log=arange_log)
    monkeypatch.setattr(tgsw, 'cupy', fake_cupy)
    mock_cuda_graphs(monkeypatch, tgsw.driver)

    events = []
    orig_begin = tgsw.driver.cuStreamBeginCapture

    def record_begin(*args):
        events.append(('begin_capture', len(arange_log)))
        return orig_begin(*args)

    monkeypatch.setattr(tgsw.driver, 'cuStreamBeginCapture', record_begin)

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    backend = mock_tgsw_backend(
        group_cap=8,
        _device_id=0,
        params=params,
        _monolithic_blind_rotate_variant='2048',
        _use_monolithic_blind_rotate=True,
        _monolithic_chunk_size=16,
        _coop_1024_tile_batch=0,
        _coop_2048_tile_batch=0,
        _coop_2048_fused_tile_batch=0,
        _coop_2048_crt28_tile_batch=0,
        _grouped_2048_crt28_available=True,
        _grouped256_2048_crt28_available=False,
        _sm_count=16,
        _current_stream_key=lambda: ('stream', 1),
        _destroy_graph_state=Mock(),
    )

    ws0 = backend._blind_rotate_workspace(16, slot=0, power_count=64)
    ws1 = backend._blind_rotate_workspace(16, slot=1, power_count=64)
    assert arange_log == []
    assert ws0.step_values is None and ws1.step_values is None
    assert len(ws0.step_views) == 64

    bytes_before = backend._cached_workspace_bytes()
    launched_steps = []

    def record_chunk(*args, step_arg, chunk_size_arg, **kwargs):
        assert type(chunk_size_arg) is int
        launched_steps.append((int(step_arg[0]), chunk_size_arg))

    backend._launch_monolithic_blind_rotate_chunk = record_chunk
    key = SimpleNamespace(data=SimpleNamespace(ptr=555))
    graph_state = backend._ensure_blind_rotate_graph(
        (ws0, ws1), key, 64, '2048_grouped_fused_crt28')

    # Step buffer is allocated once before stream capture, retained by both workspace and graph.
    assert arange_log == [(0, 64)]
    assert events == [('begin_capture', 1)]
    assert launched_steps == [(0, 16), (16, 16), (32, 16), (48, 16)]
    assert sorted(ws0.step_views._views) == [0, 16, 32, 48]
    assert ws1.step_values is None
    assert graph_state.retained_buffers == (ws0.step_values,)
    assert backend._cached_workspace_bytes() == bytes_before + ws0.step_values.nbytes

    # Explicit monolithic fallback reuses slot-0 step views and leaves slot-1 unallocated.
    launched_steps.clear()
    backend._ensure_blind_rotate_graph = Mock(return_value=None)
    monkeypatch.setattr(tgsw, 'validate_crt28_ntt2048_bounds', lambda _p: None)
    backend._run_blind_rotate_workspaces(
        (ws0, ws1), key, 64, 16, ntt_field=tgsw.NTT2048_FIELD_CRT28)
    assert launched_steps == [(0, 16), (16, 16), (32, 16), (48, 16)]
    assert ws1.step_values is None and len(arange_log) == 1


def test_workspace_cache_hits_skip_byte_scans_and_preserve_lru_and_reaping(monkeypatch):
    from veyl_tfhe.nvidia import tgsw

    fake_cupy = _fake_cupy_for_tgsw()
    monkeypatch.setattr(tgsw, 'cupy', fake_cupy)
    destroyed = []
    params = VeylParameters(security_profile='balanced-128').tgsw_params
    backend = mock_tgsw_backend(
        group_cap=3,
        byte_budget=2**30,
        _device_id=0,
        params=params,
        _monolithic_blind_rotate_variant='2048',
        _use_monolithic_blind_rotate=True,
        _coop_1024_tile_batch=0,
        _coop_2048_tile_batch=0,
        _coop_2048_fused_tile_batch=0,
        _coop_2048_crt28_tile_batch=0,
        _current_stream_key=lambda: ('stream', 1),
        _destroy_graph_state=destroyed.append,
    )

    scan_count = 0
    real_scan = tgsw.NvidiaTGswNTT._cached_workspace_bytes

    def counting_scan(self):
        nonlocal scan_count
        scan_count += 1
        return real_scan(self)

    monkeypatch.setattr(tgsw.NvidiaTGswNTT, '_cached_workspace_bytes', counting_scan)

    # First group has len(order) == 1 (no scan); second group scans once.
    ws_a = backend._blind_rotate_workspace(1, slot=0, power_count=4)
    assert scan_count == 0
    ws_b = backend._blind_rotate_workspace(2, slot=0, power_count=4)
    assert scan_count == 1
    assert backend._workspace_group_order == [
        (True, ('stream', 1), 1, 4),
        (True, ('stream', 1), 2, 4),
    ]

    # Alternating non-MRU cache hits update LRU order without scanning workspace bytes.
    scans_before_hits = scan_count
    assert backend._blind_rotate_workspace(1, slot=0, power_count=4) is ws_a
    assert backend._workspace_group_order[-1] == (True, ('stream', 1), 1, 4)
    assert backend._blind_rotate_workspace(2, slot=0, power_count=4) is ws_b
    assert backend._workspace_group_order[-1] == (True, ('stream', 1), 2, 4)
    assert backend._blind_rotate_workspace(1, slot=0, power_count=4) is ws_a
    assert scan_count == scans_before_hits

    # Retired workspaces are still reaped on cache hits without triggering a byte scan.
    retired_graph = object()
    retired_ws = SimpleNamespace(graph_state=retired_graph, blind_rotate_graph_states={})
    backend._retired_workspaces.append(((retired_ws,), SimpleNamespace(done=True)))
    assert backend._blind_rotate_workspace(1, slot=0, power_count=4) is ws_a
    assert backend._retired_workspaces == []
    assert destroyed == [retired_graph]
    assert scan_count == scans_before_hits

    # A new allocation exceeding the byte budget still scans and evicts only the LRU group (batch=2).
    backend._workspace_byte_budget = real_scan(backend)
    backend._blind_rotate_workspace(2, slot=0, power_count=3)
    assert scan_count > scans_before_hits
    assert (True, ('stream', 1), 2, 4) not in backend._workspace_group_order
    assert (True, ('stream', 1), 1, 4) in backend._workspace_group_order
    assert (True, ('stream', 1), 2, 3) in backend._workspace_group_order


def test_crt28_init_defers_goldilocks_2048_setup_and_preserves_fallback_device_and_teardown(
        monkeypatch):
    from veyl_tfhe.nvidia import tgsw

    device_state = {'current': 0, 'switches': []}
    fake_cupy = _fake_cupy_for_tgsw(device_state=device_state)
    monkeypatch.setattr(tgsw, 'cupy', fake_cupy)

    ntt_calls, gl_tables_calls, gl_fused_calls, crt_tables_calls = [], [], [], []
    compile_calls = []
    fail_fused_tables = [False]
    reject_attrs = set()

    class _FakeNTT:
        def __init__(self, ring, device_id=None):
            ntt_calls.append((device_state['current'], device_id, ring.degree))
            self.device_id = device_id
            self._arch = 'compute_80'
            self._tables = object()

    def fake_select(device_id, arch, params, attrs):
        compile_calls.append(('select', device_id, arch))
        return '2048', tgsw._ExternalProductKernelBundle(
            module='crt_mod',
            external_product_accumulate='ep',
            external_product_accumulate_2x2x2='ep2',
            decompose_tlwe='dec',
            decompose_tlwe_shifted='decs',
            blind_rotate_chunk_1024_2x2=None,
            blind_rotate_chunk_2048_2x2=None,
            blind_rotate_chunk_2048_2x2_grouped=None,
            blind_rotate_2048_2x2_coop2=None,
            blind_rotate_chunk_2048_2x2_48k=None,
            blind_rotate_chunk_4096_2x2=None,
            blind_rotate_1024_2x2_coop2=None,
            transform_tgsw_2048_crt28='crt_tx',
            blind_rotate_chunk_2048_2x2_grouped_fused_crt28='crt_g512',
            blind_rotate_chunk_2048_2x2_grouped256_fused_crt28='crt_g256',
            blind_rotate_2048_2x2_coop2_fused_crt28='crt_coop2',
        )

    def fake_compile_tgsw(device_id, arch, degree=None, field_2048=None):
        compile_calls.append(('compile', device_id, degree, field_2048))
        return tgsw._ExternalProductKernelBundle(
            module='gl_mod',
            external_product_accumulate='ep',
            external_product_accumulate_2x2x2='ep2',
            decompose_tlwe='dec',
            decompose_tlwe_shifted='decs',
            blind_rotate_chunk_1024_2x2=None,
            blind_rotate_chunk_2048_2x2='gl_chunk',
            blind_rotate_chunk_2048_2x2_grouped='gl_grouped',
            blind_rotate_2048_2x2_coop2='gl_coop2',
            blind_rotate_chunk_2048_2x2_48k=None,
            blind_rotate_chunk_4096_2x2=None,
            blind_rotate_1024_2x2_coop2=None,
            blind_rotate_chunk_2048_2x2_grouped_fused='gl_grouped_fused',
            blind_rotate_2048_2x2_coop2_fused='gl_coop2_fused',
        )

    def fake_set_attr(fn, attr, value):
        if fn in reject_attrs:
            return (701,)
        return (0,)

    def fake_fused_tables(dev_id):
        gl_fused_calls.append((device_state['current'], dev_id))
        if fail_fused_tables[0]:
            raise RuntimeError('fused table upload failed')
        return SimpleNamespace(forward_twiddles='gl_f', inverse_twiddles='gl_i')

    monkeypatch.setattr(tgsw, '_compile_primitives', lambda dev_id, arch: None)
    monkeypatch.setattr(tgsw, '_select_tgsw_kernels', fake_select)
    monkeypatch.setattr(tgsw, '_compile_tgsw_kernels', fake_compile_tgsw)
    monkeypatch.setattr(tgsw, 'NegacyclicNTT', _FakeNTT)
    monkeypatch.setattr(tgsw, '_shared_ntt_2048_device_tables', lambda dev_id: (
        gl_tables_calls.append((device_state['current'], dev_id)),
        SimpleNamespace(bitrev='br', forward_twiddles='fw', inverse_twiddles='inv',
                        forward_twist='ft', inverse_twist_scaled='its'))[1])
    monkeypatch.setattr(tgsw, '_shared_ntt_2048_fused_device_tables', fake_fused_tables)
    monkeypatch.setattr(tgsw, '_shared_ntt_2048_crt28_device_tables', lambda dev_id: (
        crt_tables_calls.append((device_state['current'], dev_id)),
        SimpleNamespace(forward_twiddles='crt_f', inverse_twiddles='crt_i'))[1])
    monkeypatch.setattr(tgsw.driver, 'cuFuncSetAttribute', fake_set_attr)
    monkeypatch.setattr(
        tgsw.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', lambda fn, bs, smem: (0, 2))
    monkeypatch.setattr(tgsw, 'workspace_cache_budget_bytes', lambda dev_id: 64 * 1024**2)

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    backend = tgsw.NvidiaTGswNTT(params, device_id=1)
    assert device_state['current'] == 0
    assert backend._device_id == 1
    assert backend.ntt is None
    assert backend._shared_ntt_tables is None
    assert backend._shared_ntt_2048_fused_tables is None
    assert backend._shared_ntt_2048_crt28_tables is not None
    assert backend._goldilocks_2048_pending is True
    assert ntt_calls == [] and gl_tables_calls == [] and gl_fused_calls == []
    assert crt_tables_calls == [(1, 1)]

    # CRT28 chunk launch succeeds without Goldilocks _shared_ntt_tables.
    launched = []
    monkeypatch.setattr(tgsw, '_launch_blockwise', lambda *a, **kw: launched.append((a[0], kw)))
    ws = SimpleNamespace(
        accum_view='acc', powers='pow', batch_len=1, power_count=4, key_row_stride=16384,
        log2_base=10, mask=1023, half_base=512, offset=0)
    backend._launch_monolithic_blind_rotate_chunk(
        ws, ws, 'key', step_arg=0, step_idx=0, chunk_size_arg=4,
        stream_ptr=17, variant='2048_grouped_fused_crt28')
    assert launched == [('crt_g512', {'shared_mem_bytes': 65536})]

    # Failed deferred Goldilocks load rolls back cleanly and restores caller device.
    fail_fused_tables[0] = True
    with pytest.raises(RuntimeError, match='fused table upload failed'):
        backend._load_goldilocks_2048()
    assert device_state['current'] == 0
    assert backend._goldilocks_2048_pending is True
    assert backend._shared_ntt_tables is None and backend._shared_ntt_2048_fused_tables is None
    assert backend._grouped_2048_available is False and backend._grouped_2048_crt28_available is True

    # Retry succeeds on device 1 and restores device 0.
    fail_fused_tables[0] = False
    backend._load_goldilocks_2048()
    assert device_state['current'] == 0
    assert backend._goldilocks_2048_pending is False
    assert backend._shared_ntt_tables is not None and backend._shared_ntt_2048_fused_tables is not None
    assert gl_tables_calls[-1] == (1, 1) and gl_fused_calls[-1] == (1, 1)

    # Deferred NegacyclicNTT loads on demand on owning device and restores caller device.
    assert backend.ntt is None
    ntt_instance = backend._ensure_ntt()
    assert device_state['current'] == 0
    assert backend.ntt is ntt_instance and ntt_calls == [(1, 1, 2048)]

    # Teardown drops tables and prevents closed backend from re-loading deferred resources.
    backend.close()
    assert backend.ntt is None and backend._shared_ntt_tables is None
    assert backend._shared_ntt_2048_fused_tables is None and backend._shared_ntt_2048_crt28_tables is None
    backend._goldilocks_2048_pending = True
    with pytest.raises(RuntimeError, match='closed'):
        backend._load_goldilocks_2048()
    with pytest.raises(RuntimeError, match='closed'):
        backend._ensure_ntt()

    # Fallback in __init__: when both CRT28 and Goldilocks 2048 reject opt-in shared memory,
    # backend falls back to generic mode with NegacyclicNTT initialized.
    ntt_calls.clear()
    reject_attrs.update({'crt_g512', 'gl_chunk'})
    fallback_backend = tgsw.NvidiaTGswNTT(params, device_id=1)
    assert device_state['current'] == 0
    assert fallback_backend._monolithic_blind_rotate_variant is None
    assert fallback_backend._use_monolithic_blind_rotate is False
    assert fallback_backend.ntt is not None and ntt_calls == [(1, 1, 2048)]
    fallback_backend.close()


@pytest.mark.parametrize('env_val,sm_count,blocks_per_sm,expected_cap', [
    (None, 64, 2, 8),
    ('auto', 16, 2, 8),
    ('auto', 64, 2, 32),
    ('auto', 40, 1, 20),
    ('16', 64, 2, 16),
    ('64', 128, 2, 64),
    ('auto', 132, 1, 66),
    ('auto', 169, 2, 84),
])
def test_coop_2048_opt_in_cap_keeps_dispatch_and_scratch_consistent(
        monkeypatch, env_val, sm_count, blocks_per_sm, expected_cap):
    from veyl_tfhe.nvidia import tgsw

    if env_val is None:
        monkeypatch.delenv('VEYL_NVIDIA_COOP_2048_MAX_BATCH', raising=False)
    else:
        monkeypatch.setenv('VEYL_NVIDIA_COOP_2048_MAX_BATCH', env_val)
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '1')
    monkeypatch.delenv('VEYL_NVIDIA_FUSED_COOP_2048', raising=False)

    fake_cupy = _fake_cupy_for_tgsw(device_attrs={'MultiProcessorCount': sm_count})
    monkeypatch.setattr(tgsw, 'cupy', fake_cupy)
    monkeypatch.setattr(tgsw.driver, 'cuFuncSetAttribute', lambda *a: (0,))
    monkeypatch.setattr(
        tgsw.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor',
        lambda fn, bs, smem: (0, blocks_per_sm))

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    attrs = {'MultiProcessorCount': sm_count, 'CooperativeLaunch': 1}
    backend = mock_tgsw_backend(
        group_cap=8,
        _device_id=0,
        _sm_count=sm_count,
        params=params,
        _monolithic_blind_rotate_variant='2048',
        _use_monolithic_blind_rotate=True,
        _grouped_2048_available=True,
        _grouped_2048_fused_available=True,
        _grouped_2048_crt28_available=False,
        _grouped256_2048_crt28_available=False,
        _coop_1024_tile_batch=0,
        _coop_2048_tile_batch=0,
        _coop_2048_fused_tile_batch=0,
        _coop_2048_crt28_tile_batch=0,
        _coop_2048_sample_capacity=0,
        _coop_2048_failures=0,
        _external_product_kernel=SimpleNamespace(
            blind_rotate_chunk_2048_2x2_grouped_fused_crt28='crt_g512',
            blind_rotate_chunk_2048_2x2_grouped256_fused_crt28='crt_g256',
            blind_rotate_2048_2x2_coop2_fused_crt28='crt_coop2',
            blind_rotate_2048_2x2_coop2='gl_coop2',
            blind_rotate_2048_2x2_coop2_fused='gl_coop2_fused',
        ),
        _current_stream_key=lambda: ('stream', 1),
    )
    backend._enable_crt28_2048(attrs)
    backend._enable_coop_2048(attrs)

    assert backend._coop_2048_crt28_tile_batch == expected_cap
    assert backend._coop_2048_tile_batch == expected_cap
    assert backend._coop_2048_fused_tile_batch == expected_cap

    # Dispatch and scratch allocation agree at expected_cap and expected_cap + 1.
    assert backend._blind_rotate_variant(expected_cap, ntt_field=tgsw.NTT2048_FIELD_CRT28) == (
        '2048_coop2_fused_crt28')
    assert backend._blind_rotate_variant(expected_cap + 1, ntt_field=tgsw.NTT2048_FIELD_CRT28) == (
        '2048_grouped_fused_crt28')

    ws_at = backend._blind_rotate_workspace(expected_cap, slot=0, power_count=4)
    assert ws_at.coop_exchange_u64 is not None
    assert ws_at.coop_exchange_u64.shape == (expected_cap, 2, 2, 2048)
    assert ws_at.coop_barrier_counter is not None
    assert ws_at.coop_barrier_counter.shape == (expected_cap, 32)

    ws_above = backend._blind_rotate_workspace(expected_cap + 1, slot=0, power_count=4)
    assert ws_above.coop_exchange_u64 is None
    assert ws_above.coop_barrier_counter is None
