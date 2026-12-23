"""CPU and GPU exactness, bound, key-transform, and dispatch tests for CRT28 NTT-2048."""

from __future__ import annotations

import io
import pickle
from threading import RLock
from types import SimpleNamespace
from unittest.mock import Mock

import numpy
import pytest

from veyl_tfhe.api_low_level import VeylParameters
from veyl_tfhe.nvidia import _driver
from veyl_tfhe.nvidia.ntt2048_crt import (
    NTT2048_CRT28_CONST_TWIDDLE_COUNT,
    NTT2048_CRT28_GLOBAL_TWIDDLE_COUNT,
    NTT2048_CRT28_HALF_PRODUCT,
    NTT2048_CRT28_P1,
    NTT2048_CRT28_P2,
    NTT2048_CRT28_PRODUCT,
    NTT2048_DEGREE,
    NTT2048_FIELD_CRT28,
    NTT2048_FIELD_ENV,
    NTT2048_FIELD_GOLDILOCKS,
    crt28_ntt2048_host_tables,
    crt28_ntt2048_max_external_product,
    crt28_shfl_freq_index,
    normalize_ntt2048_field,
    primitive_root_4096,
    requested_ntt2048_field,
    select_ntt2048_field,
    shoup_precomp,
    validate_crt28_ntt2048_bounds,
)
from veyl_tfhe.nvidia.config import RingConfig
from veyl_tfhe.parameter_tuning import TFHE_RS_165
from veyl_tfhe.tgsw_cpu import tgsw_polynomial_decomp_trf_reference
from crt28_reference import (
    _crt28_barrett_2p_cpu,
    _crt28_mont_mul_lazy_cpu,
    _crt28_shoup_lazy_cpu,
    crt28_external_product_cpu,
    crt28_recon_i32_cpu,
    crt28_transform_poly_cpu,
)
from utils import mock_cuda_graphs, streams_after_current_work


def _exact_negacyclic_mul_z(a: numpy.ndarray, b: numpy.ndarray) -> numpy.ndarray:
    conv = numpy.convolve(a.astype(numpy.int64), b.astype(numpy.int64))
    res = conv[:NTT2048_DEGREE].copy()
    res[:NTT2048_DEGREE - 1] -= conv[NTT2048_DEGREE:]
    return res


def _exact_external_product_z_mod_2p32(accum: numpy.ndarray, key_row: numpy.ndarray, params) -> numpy.ndarray:
    n_polys, decomp_len = params.tlwe_params.mask_size + 1, params.decomp_length
    decomp = numpy.empty((n_polys, decomp_len, NTT2048_DEGREE), dtype=numpy.int32)
    tgsw_polynomial_decomp_trf_reference(params, ())(decomp, accum)
    out = numpy.zeros((n_polys, NTT2048_DEGREE), dtype=numpy.int64)
    for src_poly in range(n_polys):
        for level in range(decomp_len):
            for dst_poly in range(n_polys):
                out[dst_poly] += _exact_negacyclic_mul_z(decomp[src_poly, level], key_row[src_poly, level, dst_poly])
    return out.astype(numpy.uint32).view(numpy.int32)


def _expected_crt28_variant(diag: dict, batch: int, *, coop: bool = True) -> str:
    if coop and batch <= diag['coop_2048_crt28_tile_batch']:
        return '2048_coop2_fused_crt28'
    sm_count = diag.get('device_attributes', {}).get('MultiProcessorCount', 0)
    if diag.get('grouped256_2048_crt28_available', False) and sm_count > 0 and batch > sm_count:
        return '2048_grouped256_fused_crt28'
    return '2048_grouped_fused_crt28'


# ---------------------------------------------------------------------------
# CPU tests: twiddle tables, field selection, exactness bounds, profile dispatch
# ---------------------------------------------------------------------------

def test_crt28_twiddle_tables_structure_and_inverses():
    tables = crt28_ntt2048_host_tables()
    fwd, inv = tables['forward_twiddles'], tables['inverse_twiddles']
    fwd_p2, inv_p3 = tables['forward_p2_twiddles'], tables['inverse_p3_twiddles']

    assert fwd.shape == inv.shape == (NTT2048_CRT28_GLOBAL_TWIDDLE_COUNT, 2)
    assert fwd_p2.shape == inv_p3.shape == (NTT2048_CRT28_CONST_TWIDDLE_COUNT, 4)
    assert all(t.dtype == numpy.uint32 and t.flags.c_contiguous for t in (fwd, inv, fwd_p2, inv_p3))

    assert NTT2048_CRT28_P1 < NTT2048_CRT28_P2
    for pi, p in enumerate((NTT2048_CRT28_P1, NTT2048_CRT28_P2)):
        psi = primitive_root_4096(p)
        assert pow(psi, 2048, p) == p - 1 and pow(psi, 4096, p) == 1 and 16 * p < (1 << 32)
        inv_r = pow(1 << 32, -1, p)
        p_inv_neg = (-pow(p, -1, 1 << 32)) & 0xFFFFFFFF

        for x in (0, 1, p - 1, p, 2 * p - 1, 8 * p - 1, 16 * p - 1, (1 << 32) - 1):
            y = _crt28_barrett_2p_cpu(x, p)
            assert y < 2 * p and y % p == x % p
            s = _crt28_shoup_lazy_cpu(x, p - 1, shoup_precomp(p - 1, p), p)
            assert s < 2 * p and s % p == (x * (p - 1)) % p
            m = _crt28_mont_mul_lazy_cpu(x, p - 1, p, p_inv_neg)
            assert m < 2 * p and m % p == (x * (p - 1) * inv_r) % p

        col = 2 * pi
        for idx in range(NTT2048_CRT28_CONST_TWIDDLE_COUNT):
            wf, wpf, wi, wpi = (int(fwd_p2[idx, col]), int(fwd_p2[idx, col + 1]),
                                int(inv_p3[idx, col]), int(inv_p3[idx, col + 1]))
            assert 0 < wf < p and 0 < wi < p and (wf * wi) % p == 1
            assert wpf == shoup_precomp(wf, p) and wpi == shoup_precomp(wi, p)

        for idx in range(NTT2048_CRT28_GLOBAL_TWIDDLE_COUNT):
            wf_m, wi_m = int(fwd[idx, pi]), int(inv[idx, pi])
            assert 0 < wf_m < p and 0 < wi_m < p
            assert ((wf_m * inv_r % p) * (wi_m * inv_r % p)) % p == 1


def test_ntt2048_field_selection_profiles_and_bounds(monkeypatch):
    monkeypatch.delenv(NTT2048_FIELD_ENV, raising=False)
    assert requested_ntt2048_field(2048) is None
    assert normalize_ntt2048_field(None) == normalize_ntt2048_field('  ') == NTT2048_FIELD_GOLDILOCKS
    assert normalize_ntt2048_field('CRT28') == NTT2048_FIELD_CRT28

    monkeypatch.setenv(NTT2048_FIELD_ENV, 'crt28')
    assert requested_ntt2048_field(2048) == NTT2048_FIELD_CRT28
    for other in (1024, 4096, 8192):
        assert requested_ntt2048_field(other) == NTT2048_FIELD_GOLDILOCKS

    for invalid in ('crt30', 'bogus'):
        monkeypatch.setenv(NTT2048_FIELD_ENV, invalid)
        with pytest.raises(ValueError, match=NTT2048_FIELD_ENV):
            requested_ntt2048_field(2048)
        assert requested_ntt2048_field(1024) == NTT2048_FIELD_GOLDILOCKS

    # Named profiles and fallback switches
    monkeypatch.delenv(NTT2048_FIELD_ENV, raising=False)
    for profile in ('balanced-128', 'conservative-128', 'integer-128'):
        params = VeylParameters(security_profile=profile).tgsw_params
        max_abs = crt28_ntt2048_max_external_product(params)
        assert max_abs == (1 << 53) and NTT2048_CRT28_HALF_PRODUCT > 3 * max_abs
        validate_crt28_ntt2048_bounds(params)
        assert select_ntt2048_field(params) == NTT2048_FIELD_CRT28
        assert select_ntt2048_field(params, crt28_available=False) == NTT2048_FIELD_GOLDILOCKS
        with monkeypatch.context() as m:
            m.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
            assert select_ntt2048_field(params) == NTT2048_FIELD_GOLDILOCKS
        with monkeypatch.context() as m:
            m.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
            assert select_ntt2048_field(params) == NTT2048_FIELD_CRT28
            with pytest.raises(ValueError, match='CRT28 blind-rotation support'):
                select_ntt2048_field(params, crt28_available=False)

    # Research degrees & non-2x2 / TFHE-rs shapes
    for degree, expected in ((1024, NTT2048_FIELD_GOLDILOCKS), (2048, NTT2048_FIELD_CRT28),
                             (4096, NTT2048_FIELD_GOLDILOCKS), (8192, NTT2048_FIELD_GOLDILOCKS),
                             (16384, NTT2048_FIELD_GOLDILOCKS)):
        assert select_ntt2048_field(
            VeylParameters(security_profile=None, tlwe_polynomial_degree=degree).tgsw_params) == expected
    for kw in (TFHE_RS_165,
               dict(tlwe_polynomial_degree=2048, bootstrap_decomp_length=3, bootstrap_log2_base=8),
               dict(tlwe_polynomial_degree=2048, tlwe_mask_size=2, bootstrap_decomp_length=2, bootstrap_log2_base=10)):
        assert select_ntt2048_field(VeylParameters(security_profile=None, **kw).tgsw_params) == NTT2048_FIELD_GOLDILOCKS

    # Bound boundary: 2x11 ok, 2x12..2x16 rejected; non-2048 rejected
    ok = VeylParameters(security_profile=None, tlwe_polynomial_degree=2048,
                         bootstrap_decomp_length=2, bootstrap_log2_base=11).tgsw_params
    validate_crt28_ntt2048_bounds(ok)
    assert select_ntt2048_field(ok) == NTT2048_FIELD_CRT28
    for log2_base in (12, 16):
        too_wide = VeylParameters(security_profile=None, tlwe_polynomial_degree=2048,
                                   bootstrap_decomp_length=2, bootstrap_log2_base=log2_base).tgsw_params
        assert select_ntt2048_field(too_wide) == NTT2048_FIELD_GOLDILOCKS
        with pytest.raises(ValueError, match='CRT28 exactness bound exceeded'):
            validate_crt28_ntt2048_bounds(too_wide)
        with pytest.raises(ValueError, match='CRT28 exactness bound exceeded'):
            select_ntt2048_field(too_wide, requested=NTT2048_FIELD_CRT28)
    with pytest.raises(ValueError, match='ring degree 2048'):
        validate_crt28_ntt2048_bounds(
            VeylParameters(security_profile=None, tlwe_polynomial_degree=1024).tgsw_params)


def test_crt28_garner_key_transform_and_external_product_cpu():
    p1, p2, half = NTT2048_CRT28_P1, NTT2048_CRT28_P2, NTT2048_CRT28_HALF_PRODUCT
    test_vals = [
        0, 1, -1, p1 - 1, p1, p1 + 1, -p1, p2 - 1, p2, -p2,
        (1 << 31) - 1, -(1 << 31), (1 << 32) - 1, -(1 << 32),
        1 << 53, -(1 << 53), 1 << 54, -(1 << 54), half - 1, half, -half, -half + 1,
    ]
    actual = crt28_recon_i32_cpu(
        numpy.array([x % p1 for x in test_vals], dtype=numpy.uint32),
        numpy.array([x % p2 for x in test_vals], dtype=numpy.uint32))
    expected = numpy.array([numpy.uint32(x & 0xFFFFFFFF).view(numpy.int32) for x in test_vals], dtype=numpy.int32)
    numpy.testing.assert_array_equal(actual, expected)

    over = half + 1
    wrapped = int(crt28_recon_i32_cpu(
        numpy.array([over % p1], dtype=numpy.uint32), numpy.array([over % p2], dtype=numpy.uint32))[0])
    assert wrapped == int(numpy.uint32((over - NTT2048_CRT28_PRODUCT) & 0xFFFFFFFF).view(numpy.int32))

    # Shuffle bijection + schoolbook negacyclic DFT check
    seen = {crt28_shfl_freq_index(tid, k) for tid in range(256) for k in range(8)}
    assert len(seen) == NTT2048_DEGREE and min(seen) == 0 and max(seen) == NTT2048_DEGREE - 1
    psi1, psi2 = primitive_root_4096(p1), primitive_root_4096(p2)
    scale1, scale2 = (pow(NTT2048_DEGREE, -1, p1) * (1 << 32)) % p1, (pow(NTT2048_DEGREE, -1, p2) * (1 << 32)) % p2

    rng = numpy.random.default_rng(20261202)
    poly = rng.integers(-(1 << 31), 1 << 31, size=NTT2048_DEGREE, dtype=numpy.int32)
    poly[:8] = [0, 1, -1, (1 << 31) - 1, -(1 << 31), p1, -p1, -p2]
    packed = crt28_transform_poly_cpu(poly)
    k1, k2 = (packed & numpy.uint64(0xFFFFFFFF)).astype(numpy.uint64), (packed >> numpy.uint64(32)).astype(numpy.uint64)
    assert packed.dtype == numpy.uint64 and numpy.all(k1 < p1) and numpy.all(k2 < p2)
    coeffs = [int(v) for v in poly]
    for tid in (0, 7, 68, 255):
        for k in (0, 3, 7):
            m = crt28_shfl_freq_index(tid, k)
            r1, r2 = pow(psi1, 2 * m + 1, p1), pow(psi2, 2 * m + 1, p2)
            a1 = a2 = 0
            for c in reversed(coeffs):
                a1, a2 = (a1 * r1 + c) % p1, (a2 * r2 + c) % p2
            assert int(k1[tid + 256 * k]) == (a1 * scale1) % p1
            assert int(k2[tid + 256 * k]) == (a2 * scale2) % p2

    # Random + adversarial worst-case (+2^53 and 2x11 +2^54) external product bit-exactness
    params = VeylParameters(security_profile='balanced-128').tgsw_params
    accum = rng.integers(-(1 << 31), 1 << 31, size=(2, NTT2048_DEGREE), dtype=numpy.int32)
    key_row = rng.integers(-(1 << 31), 1 << 31, size=(2, 2, 2, NTT2048_DEGREE), dtype=numpy.int32)
    numpy.testing.assert_array_equal(
        crt28_external_product_cpu(accum, crt28_transform_poly_cpu(key_row), params),
        _exact_external_product_z_mod_2p32(accum, key_row, params))

    adv_key = numpy.full((2, 2, 2, NTT2048_DEGREE), -(1 << 31), dtype=numpy.int32)
    adv_key_crt = crt28_transform_poly_cpu(adv_key)
    for p_case in (params, VeylParameters(security_profile=None, tlwe_polynomial_degree=2048,
                                           bootstrap_decomp_length=2, bootstrap_log2_base=11).tgsw_params):
        adv_accum = numpy.full((2, NTT2048_DEGREE), -int(numpy.int32(p_case.offset)), dtype=numpy.int32)
        numpy.testing.assert_array_equal(
            crt28_external_product_cpu(adv_accum, adv_key_crt, p_case),
            _exact_external_product_z_mod_2p32(adv_accum, adv_key, p_case))


def test_transformed_tgsw_field_metadata_and_serialization():
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    ring = RingConfig(2048, coeff_dtype=numpy.int64)
    coeffs = numpy.arange(16, dtype=numpy.uint64).reshape(1, 2, 2, 2, 2)

    gl_key = NvidiaTransformedTGswSampleArray(params, coeffs, ring)
    crt_key = NvidiaTransformedTGswSampleArray(params, coeffs, ring, ntt_field=NTT2048_FIELD_CRT28)
    assert gl_key.ntt_field == NTT2048_FIELD_GOLDILOCKS and crt_key.ntt_field == NTT2048_FIELD_CRT28
    assert gl_key != crt_key

    with pytest.raises(TypeError, match='uint64'):
        NvidiaTransformedTGswSampleArray(params, numpy.zeros((1, 2, 2, 2, 2048), dtype=numpy.uint32), RingConfig(2048))
    with pytest.raises(ValueError, match='degree 2048'):
        NvidiaTransformedTGswSampleArray(
            VeylParameters(security_profile=None, tlwe_polynomial_degree=1024).tgsw_params,
            coeffs, RingConfig(1024, coeff_dtype=numpy.int64), ntt_field=NTT2048_FIELD_CRT28)

    for key in (gl_key, crt_key):
        buf = io.BytesIO()
        key.dump(buf)
        buf.seek(0)
        restored = NvidiaTransformedTGswSampleArray.load(buf, to_device=False)
        assert restored == key and restored.ntt_field == key.ntt_field
        assert pickle.loads(pickle.dumps(key)) == key

    for version, field in ((2, NTT2048_FIELD_CRT28), (2, NTT2048_FIELD_GOLDILOCKS)):
        bad_buf = io.BytesIO()
        for item in (('veyl-tfhe-tgsw-field', version, field), params, coeffs):
            pickle.dump(item, bad_buf)
        bad_buf.seek(0)
        with pytest.raises(ValueError, match='format version'):
            NvidiaTransformedTGswSampleArray.load(bad_buf, to_device=False)


@pytest.fixture
def crt_dispatch_backend(monkeypatch):
    from veyl_tfhe.nvidia import tgsw
    from veyl_tfhe.nvidia.profiling import set_enabled

    backend = tgsw.NvidiaTGswNTT.__new__(tgsw.NvidiaTGswNTT)
    backend.__dict__.update(
        _closed=False, _sm_count=16, _workspace_lock=RLock(),
        _monolithic_blind_rotate_variant='2048', _use_monolithic_blind_rotate=True,
        _monolithic_chunk_size=16, _grouped_2048_available=True, _grouped_2048_fused_available=True,
        _grouped_2048_crt28_available=True, _grouped256_2048_crt28_available=True, _grouped_2048_failures=0,
        _coop_2048_tile_batch=8, _coop_2048_fused_tile_batch=8, _coop_2048_crt28_tile_batch=8,
        _coop_2048_sample_capacity=8, _coop_2048_failures=0,
        _shared_ntt_tables=SimpleNamespace(),
        _shared_ntt_2048_fused_tables=SimpleNamespace(forward_twiddles='gl_fwd', inverse_twiddles='gl_inv'),
        _shared_ntt_2048_crt28_tables=SimpleNamespace(forward_twiddles='crt_fwd', inverse_twiddles='crt_inv'),
        params=VeylParameters(security_profile='balanced-128').tgsw_params,
        _destroy_graph_state=Mock(),
    )
    workspaces = [SimpleNamespace(
        blind_rotate_graph_states={}, blind_rotate_graph_failed=set(),
        step_views=list(range(4)), chunk_size_values={i: i for i in range(5)},
        coop_exchange_u64=object(), coop_barrier_counter=SimpleNamespace(fill=Mock()),
        power_count_arg=3, batch_len_arg=1, key_row_stride_arg=16384,
        log2_base_arg=10, mask_arg=1023, half_base_arg=512, offset_arg=0,
        powers=object(), accum_view=object()) for _ in range(2)]
    key = SimpleNamespace(data=SimpleNamespace(ptr=777))
    monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(
        ndarray=type('_FakeCuPyArray', (), {}),
        cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=17),
                             Stream=lambda **kwargs: SimpleNamespace(ptr=19))))
    mock_cuda_graphs(monkeypatch, tgsw.driver)
    monkeypatch.setenv('VEYL_NVIDIA_PROFILE', '0')
    set_enabled(False)
    return tgsw, backend, workspaces, key


def test_dispatch_uses_key_field_boundaries_and_bounds(crt_dispatch_backend, monkeypatch):
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    _, backend, _, _ = crt_dispatch_backend
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '1')

    for env_field, key_field in (('goldilocks', 'crt28'), ('crt28', 'goldilocks')):
        monkeypatch.setenv(NTT2048_FIELD_ENV, env_field)
        for batch in (1, 8, 9, 16, 17):
            expected = (
                ('2048_coop2_fused_crt28' if batch <= 8
                 else '2048_grouped_fused_crt28' if batch <= 16 else '2048_grouped256_fused_crt28')
                if key_field == NTT2048_FIELD_CRT28 else
                ('2048_coop2_fused' if batch <= 8 else '2048_grouped_fused'))
            assert backend._blind_rotate_variant(batch, ntt_field=key_field) == expected

    # Out-of-bound params rejected at both key construction and dispatch.
    out_of_bound = VeylParameters(
        security_profile=None, tlwe_polynomial_degree=2048,
        bootstrap_decomp_length=2, bootstrap_log2_base=12).tgsw_params
    coeffs = numpy.zeros((1, 2, 2, 2, 2048), dtype=numpy.uint64)
    NvidiaTransformedTGswSampleArray(backend.params, coeffs, SimpleNamespace(degree=2048), NTT2048_FIELD_CRT28)
    NvidiaTransformedTGswSampleArray(out_of_bound, coeffs, SimpleNamespace(degree=2048), NTT2048_FIELD_GOLDILOCKS)
    with pytest.raises(ValueError, match='CRT28 exactness bound exceeded'):
        NvidiaTransformedTGswSampleArray(out_of_bound, coeffs, SimpleNamespace(degree=2048), NTT2048_FIELD_CRT28)
    backend.params = out_of_bound
    with pytest.raises(ValueError, match='outside the CRT28 exactness bound'):
        backend._blind_rotate_variant(1, ntt_field=NTT2048_FIELD_CRT28)


@pytest.mark.parametrize('blocks_per_sm,expected_ok', [(1, False), (2, True)])
def test_crt28_grouped256_occupancy_guard(crt_dispatch_backend, monkeypatch, blocks_per_sm, expected_ok):
    tgsw, backend, _, _ = crt_dispatch_backend
    backend._grouped_2048_available = backend._grouped_2048_fused_available = False
    backend._grouped_2048_crt28_available = backend._grouped256_2048_crt28_available = False
    backend._external_product_kernel = SimpleNamespace(
        blind_rotate_chunk_2048_2x2_grouped_fused_crt28='g512_crt28',
        blind_rotate_chunk_2048_2x2_grouped256_fused_crt28='g256_crt28',
    )
    set_attr, occ_query = Mock(return_value=(0,)), Mock(return_value=(0, blocks_per_sm))
    monkeypatch.setattr(tgsw.driver, 'cuFuncSetAttribute', set_attr)
    monkeypatch.setattr(tgsw.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', occ_query)
    backend._enable_crt28_2048({})

    assert not backend._grouped_2048_available
    assert backend._grouped_2048_crt28_available and backend._grouped256_2048_crt28_available is expected_ok
    occ_query.assert_called_once_with('g256_crt28', 256, 0)
    assert backend._blind_rotate_variant(17, ntt_field=NTT2048_FIELD_CRT28) == (
        '2048_grouped256_fused_crt28' if expected_ok else '2048_grouped_fused_crt28')
    assert backend._blind_rotate_variant(16, ntt_field=NTT2048_FIELD_CRT28) == '2048_grouped_fused_crt28'


@pytest.mark.parametrize('failure_where', ['capture', 'graph_launch', 'explicit'])
def test_crt28_grouped256_launch_rejection_falls_back_to_grouped512(crt_dispatch_backend, monkeypatch, failure_where):
    tgsw, backend, workspaces, key = crt_dispatch_backend
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    seen = []

    def fake_launch(*args, variant=None, **kwargs):
        seen.append(variant)
        if failure_where in ('capture', 'explicit') and variant == '2048_grouped256_fused_crt28':
            raise _driver.CudaDriverError(701, 'cuLaunchKernel')

    backend._launch_monolithic_blind_rotate_chunk = Mock(side_effect=fake_launch)
    if failure_where == 'explicit':
        workspaces[0].blind_rotate_graph_failed.update({
            (777, '2048_grouped256_fused_crt28'), (777, '2048_grouped_fused_crt28')})
    elif failure_where == 'graph_launch':
        calls = [0]
        monkeypatch.setattr(tgsw.driver, 'cuGraphLaunch', Mock(
            side_effect=lambda *a: (701,) if (calls.__setitem__(0, calls[0] + 1) or calls[0] == 1) else (0,)))

    backend._run_blind_rotate_workspaces(workspaces, key, 3, 17, ntt_field=NTT2048_FIELD_CRT28)
    assert not backend._grouped256_2048_crt28_available and backend._grouped_2048_crt28_available
    assert backend._last_blind_rotate_variant == '2048_grouped_fused_crt28' and backend._last_blind_rotate_fallback
    assert '2048_grouped_fused_crt28' in seen


def test_crt28_fallbacks_never_drop_to_goldilocks_and_launch_props(crt_dispatch_backend, monkeypatch):
    from veyl_tfhe.nvidia.tgsw import NvidiaTGswNTT, NvidiaTransformedTGswSampleArray

    tgsw, backend, workspaces, key = crt_dispatch_backend
    assert NvidiaTGswNTT._launch_rejected(_driver.CudaDriverError(720, 'cuLaunchCooperativeKernel'))
    assert not NvidiaTGswNTT._launch_rejected(_driver.CudaDriverError(720, 'cuLaunchKernel'))

    # Grouped 512 vs 256 shared memory properties
    backend._external_product_kernel = SimpleNamespace(
        blind_rotate_chunk_2048_2x2_grouped_fused_crt28='fn_g512',
        blind_rotate_chunk_2048_2x2_grouped256_fused_crt28='fn_g256')
    launcher = Mock()
    monkeypatch.setattr(tgsw, '_launch_blockwise', launcher)
    backend._launch_monolithic_blind_rotate_chunk(
        workspaces[0], workspaces[1], key, step_arg=0, step_idx=0, chunk_size_arg=3, stream_ptr=17,
        variant='2048_grouped_fused_crt28')
    assert launcher.call_args.args[:3] == ('fn_g512', 1, 512) and launcher.call_args.kwargs == {'shared_mem_bytes': 65536}
    backend._launch_monolithic_blind_rotate_chunk(
        workspaces[0], workspaces[1], key, step_arg=0, step_idx=0, chunk_size_arg=3, stream_ptr=17,
        variant='2048_grouped256_fused_crt28')
    assert launcher.call_args.args[:3] == ('fn_g256', 1, 256) and launcher.call_args.kwargs == {'shared_mem_bytes': 0}

    # external_product rejects CRT28 keys
    crt_key = NvidiaTransformedTGswSampleArray(
        backend.params, numpy.zeros((1, 2, 2, 2, 2048), dtype=numpy.uint64),
        RingConfig(2048, coeff_dtype=numpy.int64), ntt_field=NTT2048_FIELD_CRT28)
    with pytest.raises(ValueError, match='Goldilocks'):
        backend.external_product(numpy.zeros((2, 2048), dtype=numpy.int32), crt_key, 0)

    # Coop2 launch rejection falls back to grouped CRT28, never Goldilocks.
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    backend._launch_coop_2048_fused_crt28 = Mock(
        side_effect=_driver.CudaDriverError(701, 'cuLaunchCooperativeKernel'))
    seen = []
    backend._launch_monolithic_blind_rotate_chunk = Mock(side_effect=lambda *a, variant=None, **kw: seen.append(variant))
    backend._run_blind_rotate_workspaces(workspaces, key, 3, 1, ntt_field=NTT2048_FIELD_CRT28)
    assert backend._coop_2048_crt28_tile_batch == 0 and backend._last_blind_rotate_variant == '2048_grouped_fused_crt28'
    assert backend._last_blind_rotate_fallback and seen == ['2048_grouped_fused_crt28']

    # Double explicit rejection disables grouped512 and raises (never Goldilocks).
    backend._launch_monolithic_blind_rotate_chunk = Mock(side_effect=_driver.CudaDriverError(701, 'cuLaunchKernel'))
    workspaces[0].blind_rotate_graph_failed.update({
        (777, '2048_grouped256_fused_crt28'), (777, '2048_grouped_fused_crt28')})
    with pytest.raises(RuntimeError, match='regenerate the key'):
        backend._run_blind_rotate_workspaces(workspaces, key, 3, 17, ntt_field=NTT2048_FIELD_CRT28)
    assert not backend._grouped256_2048_crt28_available and not backend._grouped_2048_crt28_available
    with pytest.raises(RuntimeError, match='CRT28'):
        backend._blind_rotate_variant(9, ntt_field=NTT2048_FIELD_CRT28)


@pytest.fixture
def stub_tgsw_compiler(monkeypatch):
    """Compile no kernels: a kernel handle is its name. Yields the compiled sources."""
    from veyl_tfhe.nvidia import tgsw

    sources = []
    monkeypatch.setattr(tgsw, '_compile_module',
                        lambda device, arch, source, name: (sources.append(source), (object(), str))[1])
    tgsw._compile_tgsw_kernels.cache_clear()
    yield tgsw, sources
    tgsw._compile_tgsw_kernels.cache_clear()


_CRT28_KERNEL, _GOLDILOCKS_KERNEL = (
    'blind_rotate_2048_2x2_coop2_fused_crt28', 'blind_rotate_chunk_2048_2x2')


@pytest.mark.parametrize('optin_kib,crt28_builds,variant,has_crt28,has_goldilocks', [
    (64, True, '2048', True, False),
    (64, False, '2048', False, True),
    (48, True, '2048_48k', False, True),
])
def test_first_kernels_follow_device_and_crt28_build(
        stub_tgsw_compiler, monkeypatch, optin_kib, crt28_builds, variant, has_crt28, has_goldilocks):
    tgsw, _ = stub_tgsw_compiler
    if not crt28_builds:
        def compile_module(device, arch, source, name):
            if _CRT28_KERNEL in source:
                raise RuntimeError('no CRT28')
            return object(), str
        monkeypatch.setattr(tgsw, '_compile_module', compile_module)
    attrs = {'MaxThreadsPerBlock': 1024, 'MaxSharedMemoryPerBlock': 48 * 1024,
             'MaxSharedMemoryPerBlockOptin': optin_kib * 1024}
    selected, kernels = tgsw._select_tgsw_kernels(
        0, 'stub', VeylParameters(security_profile='balanced-128').tgsw_params, attrs)
    assert selected == variant and kernels.decompose_tlwe == 'decompose_tlwe'
    assert (kernels.blind_rotate_2048_2x2_coop2_fused_crt28 is not None) == has_crt28
    for name in (_GOLDILOCKS_KERNEL, _GOLDILOCKS_KERNEL + '_48k'):
        assert getattr(kernels, name) == (name if has_goldilocks else None)


def test_goldilocks_load_failure_publishes_nothing_and_retries(stub_tgsw_compiler, crt_dispatch_backend, monkeypatch):
    tgsw, sources = stub_tgsw_compiler
    _, backend, _, _ = crt_dispatch_backend
    initial = tgsw._compile_tgsw_kernels(0, 'stub', 2048, NTT2048_FIELD_CRT28)
    backend.__dict__.update(
        ntt=SimpleNamespace(device_id=0, _arch='stub'), _external_product_kernel=initial,
        _diagnostic_device_attrs={'CooperativeLaunch': 1, 'MultiProcessorCount': 4},
        _goldilocks_2048_pending=True, _grouped_2048_available=False, _grouped_2048_fused_available=False,
        _coop_2048_tile_batch=0, _coop_2048_fused_tile_batch=0, _coop_2048_sample_capacity=0,
        # A rejected launch turned these CRT28 kernels off.
        _grouped256_2048_crt28_available=False, _coop_2048_crt28_tile_batch=0)
    monkeypatch.setattr(tgsw.driver, 'cuFuncSetAttribute', Mock(return_value=(0,)))

    compile_module = tgsw._compile_module
    # One block per SM for the classic kernel, two for the fused one.
    blocks = {'blind_rotate_2048_2x2_coop2': (0, 1), 'blind_rotate_2048_2x2_coop2_fused': (0, 2)}
    occupancy = Mock(side_effect=lambda function, *args: blocks[function])
    monkeypatch.setattr(tgsw.driver, 'cuOccupancyMaxActiveBlocksPerMultiprocessor', occupancy)
    for failure in ('compile', 'occupancy'):
        if failure == 'compile':
            monkeypatch.setattr(tgsw, '_compile_module', Mock(side_effect=RuntimeError('compile')))
        else:
            monkeypatch.setattr(tgsw, '_compile_module', compile_module)
            occupancy.side_effect = _driver.CudaDriverError(999, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
        with pytest.raises(RuntimeError):
            backend._load_goldilocks_2048()
        assert backend._external_product_kernel is initial and backend._goldilocks_2048_pending
        assert not backend._grouped_2048_available and backend._coop_2048_fused_tile_batch == 0

    occupancy.side_effect = lambda function, *args: blocks[function]
    for _ in range(2):
        backend._load_goldilocks_2048()
    kernels = backend._external_product_kernel
    assert len(sources) == 2 and _CRT28_KERNEL not in sources[1]
    assert kernels.blind_rotate_chunk_2048_2x2 and kernels.decompose_tlwe is initial.decompose_tlwe
    assert kernels.blind_rotate_2048_2x2_coop2_fused_crt28 == _CRT28_KERNEL
    assert backend._grouped_2048_available and backend._grouped_2048_fused_available
    assert (backend._coop_2048_tile_batch, backend._coop_2048_fused_tile_batch) == (2, 4)
    assert not backend._grouped256_2048_crt28_available and backend._coop_2048_crt28_tile_batch == 0


# ---------------------------------------------------------------------------
# GPU tests (skipped automatically on CPU-only runs)
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_gpu_crt28_key_transform_matches_cpu(monkeypatch):
    from veyl_tfhe.nvidia import NvidiaTGswNTT

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    rng = numpy.random.default_rng(28301)
    samples = rng.integers(-(1 << 31), 1 << 31, size=(2, 2, 2, 2, 2048), dtype=numpy.int32)
    samples[0, 0, 0, 0, :6] = [0, 1, -1, -(1 << 31), (1 << 31) - 1, -NTT2048_CRT28_P1]

    monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
    backend = NvidiaTGswNTT(params)
    try:
        transformed = backend.transform_samples(samples, return_device=False)
        assert transformed.ntt_field == NTT2048_FIELD_CRT28
        numpy.testing.assert_array_equal(transformed.coeffs, crt28_transform_poly_cpu(samples))
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('batch_size,coop', [(1, True), (8, True), (1, False), (16, True), (17, True)])
def test_gpu_crt28_blind_rotate_accumulator_bit_identical_to_goldilocks(monkeypatch, batch_size, coop):
    from veyl_tfhe.nvidia import NvidiaTGswNTT

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    rng = numpy.random.default_rng(28302 + batch_size + int(coop) * 100)
    steps = 16
    raw_key = rng.integers(-(1 << 31), 1 << 31, size=(steps, 2, 2, 2, 2048), dtype=numpy.int32)
    init_accum = rng.integers(-(1 << 31), 1 << 31, size=(batch_size, 2, 2048), dtype=numpy.int32)
    bara = rng.integers(0, 4096, size=(batch_size, steps), dtype=numpy.int32)

    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1' if coop else '0')

    backend = NvidiaTGswNTT(params)
    try:
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
        key_gl = backend.transform_samples(raw_key, return_device=True)
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
        key_crt = backend.transform_samples(raw_key, return_device=True)

        out_gl = backend.blind_rotate(init_accum.copy(), key_gl, bara, return_device=False)
        diag_gl = backend.diagnostics()
        expected_gl = (
            '2048_coop2_fused' if (coop and batch_size <= diag_gl['coop_2048_fused_tile_batch'])
            else '2048_grouped_fused')
        assert diag_gl['last_blind_rotate_variant'] == expected_gl and not diag_gl['last_blind_rotate_fallback']

        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
        out_crt = backend.blind_rotate(init_accum.copy(), key_crt, bara, return_device=False)
        diag_crt = backend.diagnostics()
        assert diag_crt['last_blind_rotate_variant'] == _expected_crt28_variant(diag_crt, batch_size, coop=coop)
        assert not diag_crt['last_blind_rotate_fallback']
        numpy.testing.assert_array_equal(out_crt, out_gl)
    finally:
        backend.close()


@pytest.mark.gpu
def test_gpu_crt28_adversarial_worst_case_external_product_matches_cpu_and_goldilocks(monkeypatch):
    from veyl_tfhe.nvidia import NvidiaTGswNTT

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    raw_key = numpy.full((1, 2, 2, 2, 2048), -(1 << 31), dtype=numpy.int32)
    off = int(numpy.int32(params.offset))
    val = int(numpy.uint32((off // 2) & 0xFFFFFFFF).view(numpy.int32))
    init_accum = numpy.full((1, 2, 2048), val, dtype=numpy.int32)
    bara = numpy.array([[2048]], dtype=numpy.int32)

    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '1')
    backend = NvidiaTGswNTT(params)
    try:
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
        key_gl = backend.transform_samples(raw_key, return_device=True)
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
        key_crt = backend.transform_samples(raw_key, return_device=True)

        diff_arr = numpy.full((2, 2048), numpy.uint32(((-2 * val) & 0xFFFFFFFF)).view(numpy.int32), dtype=numpy.int32)
        delta_cpu = crt28_external_product_cpu(diff_arr, crt28_transform_poly_cpu(raw_key[0]), params)
        expected_step = (init_accum[0].astype(numpy.int64) + delta_cpu.astype(numpy.int64)).astype(
            numpy.uint32).view(numpy.int32)

        for coop in (True, False):
            monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1' if coop else '0')
            out_gl = backend.blind_rotate(init_accum.copy(), key_gl, bara, return_device=False)
            out_crt = backend.blind_rotate(init_accum.copy(), key_crt, bara, return_device=False)
            numpy.testing.assert_array_equal(out_crt, out_gl)
            numpy.testing.assert_array_equal(out_crt[0], expected_step)
    finally:
        backend.close()


@pytest.mark.gpu
def test_gpu_crt28_full_nand_and_mux_bit_identical_to_goldilocks(monkeypatch):
    import veyl_tfhe
    from veyl_tfhe.bootstrap import BootstrapKey
    from veyl_tfhe.lwe import LweKeyswitchKey
    from veyl_tfhe.tgsw import (
        TGswKey, TGswSampleArray, _nvidia_tgsw_backend,
        nvidia_transform_tgsw_samples, tgsw_encrypt_int,
    )

    params = VeylParameters(security_profile='balanced-128')
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_2048', '1')

    with veyl_tfhe.Context(api='NVIDIA', rng=veyl_tfhe.DeterministicRNG(28303), enable_memory_pool=False) as ctx:
        secret = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, params, ctx.rng)
        tgsw_key = TGswKey.from_rng(ctx.thread, params.tgsw_params, ctx.rng)
        raw_bk = TGswSampleArray.empty(ctx.thread, params.tgsw_params, (params.in_out_params.size,))
        tgsw_encrypt_int(ctx.thread, ctx.rng, raw_bk, secret.lwe_key.key,
                         params.tgsw_params.tlwe_params.min_noise, tgsw_key)

        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
        bk_gl = BootstrapKey(params.in_out_params, nvidia_transform_tgsw_samples(
            raw_bk, device_id=ctx.thread.device_id, return_device=True))
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
        bk_crt = BootstrapKey(params.in_out_params, nvidia_transform_tgsw_samples(
            raw_bk, device_id=ctx.thread.device_id, return_device=True))
        del raw_bk

        ks = LweKeyswitchKey.from_tgsw_key(ctx.thread, ctx.rng, params.ks_decomp_length, secret.lwe_key, tgsw_key)
        cloud_gl, cloud_crt = veyl_tfhe.VeylCloudKey(params, bk_gl, ks), veyl_tfhe.VeylCloudKey(params, bk_crt, ks)
        vm_gl, vm_crt = ctx.make_virtual_machine(cloud_gl), ctx.make_virtual_machine(cloud_crt)
        backend = _nvidia_tgsw_backend(params.tgsw_params, device_id=ctx.thread.device_id)

        rng = numpy.random.default_rng(28304)
        for batch, coop in ((1, True), (8, True), (9, True), (17, True)):
            monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1' if coop else '0')
            a, b, c = (rng.integers(0, 2, size=batch).astype(numpy.bool_) for _ in range(3))
            ct_a, ct_b, ct_c = ctx.encrypt(secret, a), ctx.encrypt(secret, b), ctx.encrypt(secret, c)

            nand_gl, nand_crt = vm_gl.gate_nand(ct_a, ct_b), vm_crt.gate_nand(ct_a, ct_b)
            diag_crt = backend.diagnostics()
            numpy.testing.assert_array_equal(ctx.decrypt(secret, nand_crt), ~(a & b))
            numpy.testing.assert_array_equal(nand_crt.a.get(), nand_gl.a.get())
            numpy.testing.assert_array_equal(nand_crt.b.get(), nand_gl.b.get())
            assert diag_crt['last_blind_rotate_variant'] == _expected_crt28_variant(diag_crt, batch, coop=coop)

            mux_gl, mux_crt = vm_gl.gate_mux(ct_a, ct_b, ct_c), vm_crt.gate_mux(ct_a, ct_b, ct_c)
            diag_mux = backend.diagnostics()
            numpy.testing.assert_array_equal(ctx.decrypt(secret, mux_crt), numpy.where(a, b, c))
            numpy.testing.assert_array_equal(mux_crt.a.get(), mux_gl.a.get())
            numpy.testing.assert_array_equal(mux_crt.b.get(), mux_gl.b.get())
            assert diag_mux['last_blind_rotate_variant'] == _expected_crt28_variant(diag_mux, 2 * batch, coop=coop)

        loaded_crt = ctx.load_cloud_key(cloud_crt.dumps())
        assert loaded_crt.bootstrap_key.tgsw.ntt_field == NTT2048_FIELD_CRT28
        a = numpy.array([False, True, False, True], dtype=numpy.bool_)
        b = numpy.array([False, False, True, True], dtype=numpy.bool_)
        ct_a, ct_b = ctx.encrypt(secret, a), ctx.encrypt(secret, b)
        out_loaded, out_gl = ctx.make_virtual_machine(loaded_crt).gate_nand(ct_a, ct_b), vm_gl.gate_nand(ct_a, ct_b)
        numpy.testing.assert_array_equal(out_loaded.a.get(), out_gl.a.get())
        numpy.testing.assert_array_equal(out_loaded.b.get(), out_gl.b.get())


@pytest.mark.gpu
def test_gpu_goldilocks_and_crt28_failure_isolation(monkeypatch):
    import cupy
    from veyl_tfhe.nvidia import tgsw as module
    from veyl_tfhe.tgsw import _nvidia_tgsw_backend

    params = VeylParameters(security_profile='balanced-128')
    backend = _nvidia_tgsw_backend(params.tgsw_params, device_id=0)
    backend._load_goldilocks_2048()
    if backend.diagnostics()['grouped_2048_crt28_available']:
        crt28_batch, g256_avail = backend._coop_2048_crt28_tile_batch, backend._grouped256_2048_crt28_available
        saved = {name: getattr(backend, name) for name in (
            '_grouped_2048_available', '_grouped_2048_fused_available', '_grouped_2048_failures',
            '_coop_2048_tile_batch', '_coop_2048_fused_tile_batch', '_coop_2048_failures')}
        try:
            backend._disable_grouped_2048('mocked classic rejection')
            backend._disable_coop_2048('mocked classic rejection')
            assert backend._grouped_2048_crt28_available
            assert backend._grouped256_2048_crt28_available == g256_avail
            assert backend._coop_2048_crt28_tile_batch == crt28_batch
        finally:
            for name, value in saved.items():
                setattr(backend, name, value)

    real_compile = module._compile_module
    module._compile_tgsw_kernels.cache_clear()
    monkeypatch.setattr(
        module, '_compile_module',
        lambda dev, arch, src, fn: (_ for _ in ()).throw(RuntimeError('mocked CRT28 compile failure'))
        if 'transform_tgsw_2048_crt28' in src else real_compile(dev, arch, src, fn))
    try:
        device = cupy.cuda.Device()
        bundle = module._compile_tgsw_kernels(device.id, f'compute_{device.compute_capability}')
        assert bundle.transform_tgsw_2048_crt28 is None
        assert bundle.blind_rotate_chunk_2048_2x2_grouped_fused_crt28 is None
        assert bundle.blind_rotate_chunk_2048_2x2_grouped256_fused_crt28 is None
        assert bundle.blind_rotate_2048_2x2_coop2_fused_crt28 is None
        assert bundle.blind_rotate_chunk_2048_2x2_grouped_fused is not None
    finally:
        module._compile_tgsw_kernels.cache_clear()


@pytest.mark.gpu
def test_gpu_crt28_interleaved_coop2_and_grouped256(monkeypatch):
    import cupy
    from veyl_tfhe.nvidia import NvidiaTGswNTT

    monkeypatch.setenv('VEYL_WORKSPACE_CACHE_GROUPS', '1')
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    monkeypatch.setenv('VEYL_NVIDIA_GROUPED_2048', '1')
    params = VeylParameters(security_profile='balanced-128').tgsw_params
    backend = NvidiaTGswNTT(params)
    try:
        large = backend._sm_count + 1
        if (backend._blind_rotate_variant(1, ntt_field=NTT2048_FIELD_CRT28) != '2048_coop2_fused_crt28'
                or backend._blind_rotate_variant(large, ntt_field=NTT2048_FIELD_CRT28) != '2048_grouped256_fused_crt28'):
            pytest.skip('Requires both CRT28 coop2 and grouped256')
        backend._monolithic_chunk_size = 2
        steps = 5
        rng = numpy.random.default_rng(1504)
        raw = rng.integers(-(1 << 31), 1 << 31, (steps, 2, 2, 2, 2048), dtype=numpy.int32)
        init = rng.integers(-(1 << 31), 1 << 31, (large, 2, 2048), dtype=numpy.int32)
        powers = rng.integers(0, 4096, (large, steps), dtype=numpy.int32)
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_GOLDILOCKS)
        gl = backend.transform_samples(raw, return_device=True)
        reference = backend.blind_rotate(init.copy(), gl, powers)
        monkeypatch.setenv(NTT2048_FIELD_ENV, NTT2048_FIELD_CRT28)
        crt = backend.transform_samples(raw, return_device=True)
        inputs = [(cupy.asarray(init[:b].copy()), cupy.asarray(powers[:b])) for b in (1, large, large, 1, large)]
        a, b = streams_after_current_work()
        outputs = []
        for i, (stream, (accum, bara)) in enumerate(zip((a, b, b, a, b), inputs)):
            if i == 4:
                monkeypatch.setattr(backend, '_ensure_blind_rotate_graph', lambda *a, **k: None)
                launch = backend._launch_monolithic_blind_rotate_chunk

                def reject_second(*args, step_idx, variant, **kwargs):
                    if step_idx == 2 and variant == '2048_grouped256_fused_crt28':
                        raise _driver.CudaDriverError(701, 'cuLaunchKernel')
                    return launch(*args, step_idx=step_idx, variant=variant, **kwargs)

                monkeypatch.setattr(backend, '_launch_monolithic_blind_rotate_chunk', reject_second)
            with stream:
                outputs.append(backend.blind_rotate(accum, crt, bara, return_device=True))
            if i in (1, 2):
                assert backend._last_blind_rotate_mode == 'graph'
                assert backend._last_blind_rotate_variant == '2048_grouped256_fused_crt28'
        assert backend._last_blind_rotate_fallback and backend._last_blind_rotate_variant == '2048_grouped_fused_crt28'
        a.synchronize()
        b.synchronize()
        for out in outputs:
            numpy.testing.assert_array_equal(out.get(), reference[:len(out)])
    finally:
        backend.close()


def _rotation_keys(monkeypatch, backend, raw):
    """Return the serialized Goldilocks and CRT28 transforms of ``raw``."""
    records = {}
    for field in (NTT2048_FIELD_GOLDILOCKS, NTT2048_FIELD_CRT28):
        monkeypatch.setenv(NTT2048_FIELD_ENV, field)
        buf = io.BytesIO()
        backend.transform_samples(raw).dump(buf)
        records[field] = buf.getvalue()
    monkeypatch.delenv(NTT2048_FIELD_ENV)
    return records


@pytest.mark.gpu
def test_gpu_goldilocks_kernels_load_once_on_first_use(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    import cupy
    from veyl_tfhe.nvidia import decompose_tlwe_samples, tgsw

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    rng = numpy.random.default_rng(80801)
    batch, steps, threads = 2, 3, 4
    raw = rng.integers(-(1 << 31), 1 << 31, (steps, 2, 2, 2, 2048), dtype=numpy.int32)
    accum = rng.integers(-(1 << 31), 1 << 31, (batch, 2, 2048), dtype=numpy.int32)
    powers = rng.integers(0, 4096, (batch, steps), dtype=numpy.int32)
    monkeypatch.setenv('VEYL_NVIDIA_COOP_2048', '1')
    real_compile, built, broken = tgsw._compile_module, [], [False]

    def compile_module(device, arch, source, name):
        if broken[0]:
            raise RuntimeError('mocked compile failure')
        built.append('crt28' if _CRT28_KERNEL in source else 'goldilocks')
        return real_compile(device, arch, source, name)

    monkeypatch.setattr(tgsw, '_compile_module', compile_module)
    tgsw._compile_tgsw_kernels.cache_clear()
    backend = tgsw.NvidiaTGswNTT(params)
    try:
        keys = {field: tgsw.NvidiaTransformedTGswSampleArray.load(io.BytesIO(record))
                for field, record in _rotation_keys(monkeypatch, backend, raw).items()}
        goldilocks = keys[NTT2048_FIELD_GOLDILOCKS]
        # Without a cooperative CRT28 launch, the cached workspace has no exchange buffers.
        backend._coop_2048_crt28_tile_batch = 0
        expected = backend.blind_rotate(accum.copy(), keys[NTT2048_FIELD_CRT28], powers)
        decompose_tlwe_samples(params, cupy.asarray(accum))
        assert built == ['crt28'] and backend._external_product_kernel.blind_rotate_chunk_2048_2x2 is None

        broken[0] = True
        with pytest.raises(RuntimeError, match='mocked compile failure'):
            backend.blind_rotate(accum.copy(), goldilocks, powers)
        numpy.testing.assert_array_equal(
            backend.blind_rotate(accum.copy(), keys[NTT2048_FIELD_CRT28], powers), expected)
        broken[0] = False

        # The main thread uses the stream of the cached CRT28 workspace.
        start = Barrier(threads + 1)

        def rotate():
            start.wait(10)
            return backend.blind_rotate(accum.copy(), goldilocks, powers)

        with ThreadPoolExecutor(threads) as executor:
            jobs = [executor.submit(rotate) for _ in range(threads)]
            outputs = [rotate(), *(job.result() for job in jobs)]
        for output in outputs:
            numpy.testing.assert_array_equal(output, expected)
        assert built == ['crt28', 'goldilocks'] and backend._coop_2048_crt28_tile_batch == 0
        backend.blind_rotate(accum.copy(), goldilocks, powers)
        assert backend._last_blind_rotate_variant == backend._blind_rotate_variant(batch)
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('order', [(NTT2048_FIELD_GOLDILOCKS, NTT2048_FIELD_CRT28),
                                   (NTT2048_FIELD_CRT28, NTT2048_FIELD_GOLDILOCKS)])
def test_gpu_loaded_keys_of_both_fields_rotate_in_any_order(monkeypatch, order):
    from veyl_tfhe.nvidia import tgsw

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    rng = numpy.random.default_rng(80802)
    raw = rng.integers(-(1 << 31), 1 << 31, (2, 2, 2, 2, 2048), dtype=numpy.int32)
    accum = rng.integers(-(1 << 31), 1 << 31, (1, 2, 2048), dtype=numpy.int32)
    powers = rng.integers(0, 4096, (1, 2), dtype=numpy.int32)
    diff = numpy.empty_like(accum[0])
    expected = accum[0].copy()
    for row, power in zip(raw, powers[0]):
        for poly in range(2):
            diff[poly] = numpy.roll(numpy.concatenate([expected[poly], -expected[poly]]), power)[:2048]
        expected += crt28_external_product_cpu(diff - expected, crt28_transform_poly_cpu(row), params)
    backend = tgsw.NvidiaTGswNTT(params)
    try:
        records = _rotation_keys(monkeypatch, backend, raw)
        for field in order:
            key = tgsw.NvidiaTransformedTGswSampleArray.load(io.BytesIO(records[field]))
            assert key.ntt_field == field
            numpy.testing.assert_array_equal(backend.blind_rotate(accum.copy(), key, powers)[0], expected)
            assert backend._last_blind_rotate_variant.endswith('_crt28') == (field == NTT2048_FIELD_CRT28)
    finally:
        backend.close()


@pytest.mark.gpu
def test_gpu_48k_backend_loads_goldilocks_at_start(monkeypatch):
    from veyl_tfhe.nvidia import tgsw

    params = VeylParameters(security_profile='balanced-128').tgsw_params
    rng = numpy.random.default_rng(80803)
    raw = rng.integers(-(1 << 31), 1 << 31, (3, 2, 2, 2, 2048), dtype=numpy.int32)
    accum = rng.integers(-(1 << 31), 1 << 31, (2, 2, 2048), dtype=numpy.int32)
    powers = rng.integers(0, 4096, (2, 3), dtype=numpy.int32)
    outputs = []
    for variant in ('2048', '2048_48k'):
        monkeypatch.setattr(tgsw, 'monolithic_variant', lambda *args: variant)
        backend = tgsw.NvidiaTGswNTT(params)
        try:
            if variant == '2048_48k':
                assert backend._external_product_kernel.blind_rotate_chunk_2048_2x2_48k is not None
                assert not backend._goldilocks_2048_pending
            key = backend.transform_samples(raw, return_device=True)
            assert key.ntt_field == (NTT2048_FIELD_CRT28 if variant == '2048' else NTT2048_FIELD_GOLDILOCKS)
            outputs.append(backend.blind_rotate(accum.copy(), key, powers))
            assert variant == '2048' or backend._last_blind_rotate_variant == '2048_48k'
        finally:
            backend.close()
    numpy.testing.assert_array_equal(outputs[1], outputs[0])
