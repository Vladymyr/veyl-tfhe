"""CPU-only tests for launch fusion, fast arg packing, env flags, and device scoping."""

from __future__ import annotations

import ctypes
from threading import RLock, Thread
from types import SimpleNamespace
from unittest.mock import Mock

import numpy
import pytest

from veyl_tfhe._env import env_flag_enabled, env_flag_strict_on, env_int, env_mode_with_fallback


def test_env_helpers_respect_monkeypatch(monkeypatch):
    monkeypatch.delenv('VEYL_TEST_FLAG', raising=False)
    monkeypatch.delenv('VEYL_TEST_FALLBACK', raising=False)
    assert env_flag_enabled('VEYL_TEST_FLAG') is True
    assert env_flag_strict_on('VEYL_TEST_FLAG') is True
    assert env_mode_with_fallback('VEYL_TEST_FLAG', 'VEYL_TEST_FALLBACK') == '1'

    for falsy in ('0', 'false', 'FALSE', ' no ', 'off'):
        monkeypatch.setenv('VEYL_TEST_FLAG', falsy)
        assert env_flag_enabled('VEYL_TEST_FLAG') is False
        assert env_flag_strict_on('VEYL_TEST_FLAG') is False

    monkeypatch.setenv('VEYL_TEST_FLAG', 'maybe')
    assert env_flag_enabled('VEYL_TEST_FLAG') is True
    assert env_flag_strict_on('VEYL_TEST_FLAG') is False

    monkeypatch.setenv('VEYL_TEST_FLAG', ' ')
    monkeypatch.setenv('VEYL_TEST_FALLBACK', '0')
    assert env_mode_with_fallback('VEYL_TEST_FLAG', 'VEYL_TEST_FALLBACK') == '0'

    monkeypatch.delenv('VEYL_TEST_INT', raising=False)
    assert env_int('VEYL_TEST_INT', 8, minimum=1) == 8
    assert env_int('VEYL_TEST_INT', None, minimum=1) is None
    monkeypatch.setenv('VEYL_TEST_INT', '0')
    assert env_int('VEYL_TEST_INT', 8, minimum=1) == 8
    assert env_int('VEYL_TEST_INT', 8, minimum=1, clamp=True) == 1
    assert env_int('VEYL_TEST_INT', None, minimum=1) is None
    monkeypatch.setenv('VEYL_TEST_INT', 'invalid')
    assert env_int('VEYL_TEST_INT', 8, minimum=1, clamp=True) == 8
    monkeypatch.setenv('VEYL_TEST_INT', ' 12 ')
    assert env_int('VEYL_TEST_INT', 8, minimum=1) == 12


def test_launch_arg_packer_types_growth_and_thread_isolation():
    from veyl_tfhe.nvidia import _driver

    packer = _driver._LaunchArgPacker(capacity=4)
    ll4 = (ctypes.c_int64 * 4)(10, 20, 30, 40)
    args = (
        -42, ctypes.c_uint32(0x80000001), ctypes.c_int64(-10**12),
        ctypes.c_uint64(0xDEADBEEFCAFEBABE), ctypes.c_float(1.5), ll4,
        numpy.array(0x1122334455667788, dtype=numpy.uint64),
        numpy.int32(-7), numpy.uint32(3000000000),
        numpy.int64(10**11), numpy.uint64(2**63 + 9), numpy.float32(2.25),
    )
    keepalive, ptrs_addr = packer.pack(args)
    assert keepalive is None and packer._cap >= len(args)

    ptr_array = (ctypes.c_void_p * len(args)).from_address(ptrs_addr)
    expected = [
        (ctypes.c_int32, -42), (ctypes.c_uint32, 0x80000001), (ctypes.c_int64, -10**12),
        (ctypes.c_uint64, 0xDEADBEEFCAFEBABE), (ctypes.c_float, pytest.approx(1.5)), None,
        (ctypes.c_uint64, 0x1122334455667788), (ctypes.c_int32, -7), (ctypes.c_uint32, 3000000000),
        (ctypes.c_int64, 10**11), (ctypes.c_uint64, 2**63 + 9), (ctypes.c_float, pytest.approx(2.25)),
    ]
    for i, spec in enumerate(expected):
        if spec is None:
            assert list((ctypes.c_int64 * 4).from_address(ptr_array[i])) == [10, 20, 30, 40]
        else:
            ctype, val = spec
            assert ctypes.cast(ptr_array[i], ctypes.POINTER(ctype)).contents.value == val

    packers = []
    threads = [Thread(target=lambda: packers.append(_driver._get_packer())) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(packers) == 2 and packers[0] is not packers[1]


def test_fast_device_scope_skips_redundant_set_device(monkeypatch):
    from veyl_tfhe.nvidia import streams

    state = {'dev': 0, 'sets': []}
    monkeypatch.setattr(streams.cupy.cuda.runtime, 'getDevice', lambda: state['dev'])

    def fake_set(d):
        state['sets'].append(d)
        state['dev'] = d

    monkeypatch.setattr(streams.cupy.cuda.runtime, 'setDevice', fake_set)

    with streams._FastDeviceScope(0):
        assert state['dev'] == 0
    assert state['sets'] == []

    with streams._FastDeviceScope(1):
        assert state['dev'] == 1
    assert state['sets'] == [1, 0] and state['dev'] == 0


def _make_crt28_backend(monkeypatch):
    from veyl_tfhe.nvidia import tgsw

    backend = tgsw.NvidiaTGswNTT.__new__(tgsw.NvidiaTGswNTT)
    backend._device_id = None
    backend._closed = False
    backend._workspace_lock = RLock()
    backend._workspace_cache = {}
    backend._blind_rotate_workspace_cache = {}
    backend._workspace_group_order = []
    backend._workspace_group_events = {}
    backend._retired_workspaces = []
    backend._quarantined_groups = set()
    backend._quarantined_workspaces = []
    backend._workspace_group_cap = 8
    backend._workspace_byte_budget = 2**30
    backend._monolithic_blind_rotate_variant = '2048'
    backend._use_monolithic_blind_rotate = True
    backend._monolithic_chunk_size = 2
    backend._grouped_2048_available = True
    backend._grouped_2048_fused_available = True
    backend._grouped_2048_crt28_available = True
    backend._grouped256_2048_crt28_available = True
    backend._coop_2048_crt28_tile_batch = 8
    backend._sm_count = 16
    backend.params = SimpleNamespace(
        decomp_length=2, bs_log2_base=10, offset=0,
        tlwe_params=SimpleNamespace(mask_size=1, polynomial_degree=2048),
    )
    backend._current_stream_key = lambda: ('null', 0)
    backend._destroy_graph_state = Mock()
    monkeypatch.setattr(tgsw, 'validate_crt28_ntt2048_bounds', lambda _p: None)
    monkeypatch.setattr(tgsw, 'cupy', SimpleNamespace(
        ndarray=numpy.ndarray, int32=numpy.int32, uint64=numpy.uint64,
        asarray=lambda x, dtype=None, order=None: numpy.asarray(x, dtype=dtype),
        cuda=SimpleNamespace(
            get_current_stream=lambda: SimpleNamespace(ptr=17),
            Stream=lambda **kwargs: SimpleNamespace(ptr=19),
        ),
    ))
    for fn, ret in (('cuStreamBeginCapture', (0,)), ('cuStreamEndCapture', (0, 20)),
                    ('cuGraphInstantiate', (0, 21)), ('cuGraphDestroy', (0,)), ('cuGraphLaunch', (0,))):
        monkeypatch.setattr(tgsw.driver, fn, Mock(return_value=ret))
    return tgsw, backend


def _make_workspaces(batch_len, steps, *, with_coop=True):
    return [SimpleNamespace(
        accum_view=numpy.zeros((batch_len, 2, 2048), dtype=numpy.int32),
        powers=numpy.zeros((batch_len, steps), dtype=numpy.int32),
        step_views=list(range(steps)), chunk_size_values={1: 1, 2: 2, 3: 3, 4: 4},
        batch_len_arg=batch_len, power_count_arg=steps, batch_len=batch_len, power_count=steps,
        coop_exchange_u64=object() if (with_coop and slot == 0) else None,
        coop_barrier_counter=SimpleNamespace(fill=Mock(), size=batch_len * 32) if (with_coop and slot == 0) else None,
        extracted_a=numpy.zeros((batch_len, 2048), dtype=numpy.int32) if slot == 0 else None,
        extracted_b=numpy.zeros((batch_len,), dtype=numpy.int32) if slot == 0 else None,
        blind_rotate_graph_states={}, blind_rotate_graph_failed=set(),
    ) for slot in (0, 1)]


def _invoke_fused_gate(backend, key, batch, *, result_shape=None, mux_else=None,
                       extract_target=None, consume=None):
    return backend.blind_rotate_fused_gate(
        numpy.zeros((batch, 4), dtype=numpy.int32), numpy.zeros((batch,), dtype=numpy.int32),
        numpy.zeros((batch, 4), dtype=numpy.int32), numpy.zeros((batch,), dtype=numpy.int32),
        key,
        result_shape=result_shape or (batch,),
        gate_constant=-1 if mux_else is not None else 1,
        coefficients=(1, 1) if mux_else is not None else (-1, -1),
        mu=5, mux_else=mux_else, extract_target=extract_target, _consume_extracted=consume,
    )


def test_fused_gate_direct_extract_paths_and_event_ordering(monkeypatch):
    """Documents launch reduction for CRT28 coop2, grouped256 direct-extract, and caller-target fallback."""
    tgsw, backend = _make_crt28_backend(monkeypatch)
    key = SimpleNamespace(ntt_field=tgsw.NTT2048_FIELD_CRT28, storage=SimpleNamespace(ndim=5, shape=(4, 2, 2, 2, 2048)))
    key_coeffs = SimpleNamespace(shape=(4, 2, 2, 2, 2048), data=SimpleNamespace(ptr=777))
    backend._full_key_coeffs = lambda *args: key_coeffs

    # 1) Coop2 gate: single init + coop2 direct-extract + consume + event_recorded (no counter fill / extract).
    ws = _make_workspaces(1, 4, with_coop=True)
    backend._blind_rotate_workspace_on_device = lambda b, *, slot, power_count: ws[slot]
    backend._workspace_group_order.append((True, ('null', 0), 1, 4))
    events = []
    backend._primitives = SimpleNamespace(
        fused_gate_phases_init_accum=Mock(side_effect=lambda *a, **kw: events.append(('init', kw.get('coop_counters')))),
        extract_lwe_from_tlwe=Mock(side_effect=lambda *a, **kw: events.append(('extract',))),
    )
    backend._launch_coop_2048_fused_crt28 = Mock(
        side_effect=lambda src, dst, kc, **kw: events.append(('coop2', kw.get('dest_accum_override'), kw.get('ext_b'))))
    backend._record_workspace_group_event = Mock(side_effect=lambda g: events.append(('event_recorded', g)))

    assert _invoke_fused_gate(backend, key, 1, consume=lambda a, b: events.append(('ks', a, b))) is True
    assert ws[0].coop_barrier_counter.fill.call_count == 0
    assert backend._primitives.extract_lwe_from_tlwe.call_count == 0
    assert [e[0] for e in events] == ['init', 'coop2', 'ks', 'event_recorded']
    assert events[0][1] is ws[0].coop_barrier_counter
    assert events[1][1:] == (ws[0].extracted_a, ws[0].extracted_b) == events[2][1:]

    # 2) Grouped256 gate: workspace direct-extract vs caller-owned extract_target (no baked caller pointers).
    ws_g = _make_workspaces(17, 4, with_coop=False)
    backend._blind_rotate_workspace_on_device = lambda b, *, slot, power_count: ws_g[slot]
    chunk_calls, ks_seen = [], []
    backend._launch_monolithic_blind_rotate_chunk = Mock(
        side_effect=lambda *a, **kw: chunk_calls.append((kw['step_idx'], kw.get('dest_accum_override'), kw.get('ext_b'))))
    backend._primitives = SimpleNamespace(fused_gate_phases_init_accum=Mock(), extract_lwe_from_tlwe=Mock())

    assert _invoke_fused_gate(backend, key, 17, consume=lambda a, b: ks_seen.append((a, b))) is True
    assert (777, '2048_grouped256_fused_crt28', 'extract_ws') in ws_g[0].blind_rotate_graph_states
    assert chunk_calls == [(0, None, None), (2, ws_g[0].extracted_a, ws_g[0].extracted_b)]
    assert backend._primitives.extract_lwe_from_tlwe.call_count == 0
    assert ks_seen == [(ws_g[0].extracted_a, ws_g[0].extracted_b)]

    chunk_calls.clear()
    caller = SimpleNamespace(a=numpy.zeros((17, 2048), dtype=numpy.int32), b=numpy.zeros((17,), dtype=numpy.int32))
    assert _invoke_fused_gate(backend, key, 17, extract_target=caller) is True
    assert (777, '2048_grouped256_fused_crt28') in ws_g[0].blind_rotate_graph_states
    assert chunk_calls == [(0, None, None), (2, None, None)]
    assert backend._primitives.extract_lwe_from_tlwe.call_count == 1


def test_fused_mux_direct_extract_and_goldilocks_fallback(monkeypatch):
    """Documents fused MUX launch reduction for CRT28 coop2/grouped256 and Goldilocks extract fallback."""
    tgsw, backend = _make_crt28_backend(monkeypatch)
    key = SimpleNamespace(ntt_field=tgsw.NTT2048_FIELD_CRT28, storage=SimpleNamespace(ndim=5, shape=(4, 2, 2, 2, 2048)))
    key_coeffs = SimpleNamespace(shape=(4, 2, 2, 2, 2048), data=SimpleNamespace(ptr=901))
    backend._full_key_coeffs = lambda *args: key_coeffs

    # 1) CRT28 coop2 MUX (1 -> 2 lanes)
    ws = _make_workspaces(2, 4, with_coop=True)
    backend._blind_rotate_workspace_on_device = lambda b, *, slot, power_count: ws[slot]
    backend._workspace_group_order.append((True, ('null', 0), 2, 4))
    events = []
    backend._primitives = SimpleNamespace(
        fused_gate_phases_init_accum=Mock(side_effect=lambda *a, **kw: events.append(('init', kw.get('mux_else')))),
        extract_lwe_from_tlwe=Mock(side_effect=lambda *a, **kw: events.append(('extract',))),
    )
    backend._launch_coop_2048_fused_crt28 = Mock(
        side_effect=lambda src, dst, kc, **kw: events.append(('coop2', kw.get('dest_accum_override'), kw.get('ext_b'))))
    backend._record_workspace_group_event = Mock(side_effect=lambda g: events.append(('event_recorded',)))
    mux_else = (numpy.zeros((1, 4), dtype=numpy.int32), numpy.zeros((1,), dtype=numpy.int32))

    assert _invoke_fused_gate(backend, key, 1, result_shape=(2, 1), mux_else=mux_else,
                              consume=lambda a, b: events.append(('ks', a, b))) is True
    assert [e[0] for e in events] == ['init', 'coop2', 'ks', 'event_recorded']
    assert events[0][1] == mux_else and events[1][1:] == (ws[0].extracted_a, ws[0].extracted_b)

    # 2) CRT28 grouped256 MUX (10 -> 20 lanes)
    ws_g = _make_workspaces(20, 4, with_coop=False)
    backend._blind_rotate_workspace_on_device = lambda b, *, slot, power_count: ws_g[slot]
    chunk_calls = []
    backend._launch_monolithic_blind_rotate_chunk = Mock(
        side_effect=lambda *a, **kw: chunk_calls.append((kw['step_idx'], kw.get('dest_accum_override'), kw.get('ext_b'))))
    mux_else_10 = (numpy.zeros((10, 4), dtype=numpy.int32), numpy.zeros((10,), dtype=numpy.int32))
    assert _invoke_fused_gate(backend, key, 10, result_shape=(2, 10), mux_else=mux_else_10,
                              consume=lambda a, b: None) is True
    assert (901, '2048_grouped256_fused_crt28', 'extract_ws') in ws_g[0].blind_rotate_graph_states
    assert chunk_calls[1][1:] == (ws_g[0].extracted_a, ws_g[0].extracted_b)

    # 3) Goldilocks MUX falls back to workspace extract_lwe_from_tlwe before consume.
    ws_gl = _make_workspaces(2, 4, with_coop=True)
    backend._blind_rotate_workspace_on_device = lambda b, *, slot, power_count: ws_gl[slot]
    backend._coop_2048_fused_tile_batch = backend._coop_2048_tile_batch = 8
    gl_key = SimpleNamespace(
        ntt_field=tgsw.NTT2048_FIELD_GOLDILOCKS, single_layout=True,
        storage=SimpleNamespace(ndim=5, shape=(4, 2, 2, 2, 2048)),
        _read_layout=lambda: tgsw.nullcontext(), set_layout=lambda fused: key_coeffs,
    )
    gl_events = []
    backend._primitives = SimpleNamespace(
        fused_gate_phases_init_accum=Mock(side_effect=lambda *a, **kw: gl_events.append('init')),
        extract_lwe_from_tlwe=Mock(side_effect=lambda ea, eb, *a, **kw: gl_events.append(('extract', kw['batch_len']))),
    )
    backend._launch_coop_2048_fused = Mock(side_effect=lambda *a, **kw: gl_events.append('coop2_gl'))
    assert _invoke_fused_gate(backend, gl_key, 1, result_shape=(2, 1), mux_else=mux_else,
                              consume=lambda a, b: gl_events.append('ks')) is True
    assert gl_events == ['init', 'coop2_gl', ('extract', 2), 'ks']


def test_keyswitch_launch_fusion_and_mux_plans(monkeypatch):
    """Documents single-init split-K, MUX launch plans (split-K/GEMM/flat), and odd-lane rejection."""
    from veyl_tfhe.nvidia import primitives

    class FakeArr:
        def __init__(self, shape, dtype, ptr):
            self.shape, self.dtype = shape, numpy.dtype(dtype)
            self.flags = SimpleNamespace(c_contiguous=True)
            self.data = SimpleNamespace(ptr=ptr)
            self.fill = Mock()

        def reshape(self, shape):
            return FakeArr(shape, self.dtype, self.data.ptr)

    prims = primitives.NvidiaKernelPrimitives.__new__(primitives.NvidiaKernelPrimitives)
    prims.device_id = None
    prims._kernels = SimpleNamespace(
        lwe_keyswitch_init='ks_init_fn', lwe_keyswitch_init_mux='ks_init_mux_fn',
        combine_mux_lwe='combine_mux_fn',
        lwe_keyswitch_naf_small={(1, True): 'ks_small_1_v4'},
        lwe_keyswitch_naf_gemm={(32, True): 'ks_gemm_32_v4'},
        lwe_keyswitch_naf='ks_flat_fn',
    )
    monkeypatch.setattr(primitives, 'cupy', SimpleNamespace(
        ndarray=FakeArr, asarray=lambda x, dtype=None: x, ascontiguousarray=lambda x: x,
        copyto=Mock(), cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=99)),
    ))
    launched_1d, launched_bw = [], []
    monkeypatch.setattr(primitives, '_launch_1d', lambda fn, count, stream, *a, **kw: launched_1d.append((fn, count)))
    monkeypatch.setattr(primitives, '_launch_blockwise', lambda fn, *a, **kw: launched_bw.append(fn))

    def call_ks(out_batch, in_batch, *, mux_const=None):
        launched_1d.clear()
        launched_bw.clear()
        ra = FakeArr((out_batch, 992), numpy.int32, 0x1000)
        rcv = FakeArr((out_batch,), numpy.float32, 0x3000)
        prims.lwe_keyswitch(
            ra, FakeArr((out_batch,), numpy.int32, 0x2000), rcv,
            FakeArr((2048, 14, 992), numpy.int32, 0x4000),
            FakeArr((2048, 14), numpy.int32, 0x5000),
            FakeArr((2048, 14), numpy.float32, 0x6000),
            FakeArr((in_batch, 2048), numpy.int32, 0x7000),
            FakeArr((in_batch,), numpy.int32, 0x8000),
            input_size=2048, output_size=992, decomp_length=14, mux_const=mux_const,
        )
        return ra, rcv

    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '1')
    ra, rcv = call_ks(1, 1)
    assert [fn for fn, _ in launched_1d] == ['ks_init_fn'] and launched_bw == ['ks_small_1_v4']
    assert ra.fill.call_count == 0 and rcv.fill.call_count == 0 and primitives.cupy.copyto.call_count == 0

    call_ks(1, 2, mux_const=536870912)
    assert launched_1d == [('ks_init_mux_fn', 2048)] and launched_bw == ['ks_small_1_v4']

    call_ks(256, 512, mux_const=536870912)
    assert launched_1d == [('combine_mux_fn', 256 * 2048)] and launched_bw == ['ks_gemm_32_v4']

    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '0')
    call_ks(1, 2, mux_const=536870912)
    assert launched_1d == [('combine_mux_fn', 2048), ('ks_flat_fn', 992)] and launched_bw == []

    with pytest.raises(ValueError, match="even"):
        call_ks(1, 3, mux_const=536870912)
