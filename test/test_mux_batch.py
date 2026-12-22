from types import SimpleNamespace

import numpy
import pytest

from veyl_tfhe import bootstrap, cuda_env, gates, lwe
from veyl_tfhe.lwe import LweSampleArray, SeededLweKeyswitchKey
from veyl_tfhe.memory_management import GPUMemoryPool
from veyl_tfhe.numeric_functions import phase_to_t32
from veyl_tfhe.nvidia import planner, primitives, profiling, seeded_keyswitch
from mux_reference import assert_bit_exact, sequential_mux


@pytest.mark.parametrize("shapes", [
    ((), (), ()), ((2, 1), (3,), (2, 3)), ((), (2, 1), (3,)),
])
def test_mux_materializes_one_bootstrap_batch(monkeypatch, shapes):
    thr = SimpleNamespace(array=numpy.empty)
    params = SimpleNamespace(size=4)
    cloud_key = SimpleNamespace(params=SimpleNamespace(in_out_params=params),
                                bootstrap_key=object(), keyswitch_key=object())
    shape = numpy.broadcast_shapes(*shapes)
    branches = LweSampleArray.empty(thr, params, (2,) + shape)
    rng = numpy.random.default_rng(413)
    sources = []
    for source_shape in shapes:
        source = LweSampleArray.empty(thr, params, source_shape)
        for field in (source.a, source.b):
            field[...] = rng.integers(-2**31, 2**31, size=field.shape, dtype=numpy.int32)
        source.current_variances.fill(0)
        sources.append(source)
    a, b, c = sources
    calls = []

    def check_batch(thread, result, bk, ks, mu, inputs, *, no_keyswitch, memory_pool):
        assert thread is thr and result is branches
        assert bk is cloud_key.bootstrap_key and ks is cloud_key.keyswitch_key
        assert no_keyswitch and mu == phase_to_t32(1, 8)
        for field in ('a', 'b'):
            selector, then_value, else_value = (getattr(src, field) for src in sources)
            const = phase_to_t32(-1, 8) if field == 'b' else numpy.int32(0)
            dst = getattr(inputs, field)
            numpy.testing.assert_array_equal(dst[0], numpy.broadcast_to(const + selector + then_value, dst[0].shape))
            numpy.testing.assert_array_equal(dst[1], numpy.broadcast_to(const - selector + else_value, dst[1].shape))
        calls.append(inputs.shape)

    monkeypatch.setattr(gates, 'bootstrap', check_batch)
    gates._bootstrap_mux_branches(thr, cloud_key, branches, a, b, c, None)
    assert calls == [(2,) + shape]


def _host_primitives(monkeypatch):
    prims = primitives.NvidiaKernelPrimitives.__new__(primitives.NvidiaKernelPrimitives)
    prims.device_id = None
    prims._kernels = SimpleNamespace(
        fused_gate_phases='fused_fn', fused_gate_phases_init_accum='fused_init_fn')
    monkeypatch.setattr(primitives, 'cupy', SimpleNamespace(
        ndarray=numpy.ndarray, asarray=numpy.asarray,
        cuda=SimpleNamespace(get_current_stream=lambda: SimpleNamespace(ptr=55)),
    ))
    return prims


def test_fused_gate_phases_init_accum_mux_args_and_validation(monkeypatch):
    prims = _host_primitives(monkeypatch)
    launched = []
    monkeypatch.setattr(
        primitives, '_launch_blockwise',
        lambda fn, grid, block, stream, *args, **kw: launched.append((fn, grid, block, stream, args)))

    z = lambda *s: numpy.zeros(s, dtype=numpy.int32)
    accum, p0, p1 = z(2, 2, 16), z(2, 4), z(2, 4)
    s0_a, s0_b, s1_a, s1_b, me_a, me_b = z(4), z(), z(4), z(), z(4), z()

    # Contiguous same-shape scalar MUX: result_shape=(2,), broadcast_needed=0.
    prims.fused_gate_phases_init_accum(
        accum, p0, p1, s0_a, s0_b, s1_a, s1_b,
        result_shape=(2,), gate_constant=-5, coefficients=(1, 1), mu=7, mux_else=(me_a, me_b), stream_ptr=77)
    fn, grid, block, stream, args = launched.pop()
    assert (fn, grid, block, stream) == ('fused_init_fn', 2, 256, 77)
    assert (args[9].value, args[10].value, args[21]) == (2, 1, 0)
    assert args[28] is me_a and args[29] is me_b

    # Broadcast only on mux_else: lane_shape=(2, 3), me_shape=(1, 3).
    accum_b, p0_b, a23, b23, me13_a, me13_b = z(12, 2, 16), z(12, 4), z(2, 3, 4), z(2, 3), z(1, 3, 4), z(1, 3)
    prims.fused_gate_phases_init_accum(
        accum_b, p0_b, None, a23, b23, a23, b23,
        result_shape=(2, 2, 3), gate_constant=-5, coefficients=(1, 1), mu=7, mux_else=(me13_a, me13_b), stream_ptr=77)
    _, grid, _, _, args = launched.pop()
    assert (grid, args[9].value, args[10].value, args[21]) == (12, 12, 6, 1)
    assert list(args[23]) == [1, 1, 2, 3] and list(args[31]) == [1, 1, 1, 3]

    # Empty batch validates and returns without launching.
    prims.fused_gate_phases_init_accum(
        z(0, 2, 16), z(0, 4), None, z(0, 4), z(0), z(0, 4), z(0),
        result_shape=(2, 0), gate_constant=-5, coefficients=(1, 1), mu=7, mux_else=(z(0, 4), z(0)), stream_ptr=77)
    assert launched == []

    # Invalid leading dim, strided mux_else, and >8D lane shape raise ValueError.
    with pytest.raises(ValueError, match="leading branch dimension"):
        prims.fused_gate_phases_init_accum(
            accum, p0, p1, s0_a, s0_b, s1_a, s1_b,
            result_shape=(1, 2), gate_constant=0, coefficients=(1, 1), mu=1, mux_else=(me_a, me_b))
    with pytest.raises(ValueError, match="contiguous"):
        prims.fused_gate_phases_init_accum(
            accum_b, p0_b, None, a23, b23, a23, b23,
            result_shape=(2, 2, 3), gate_constant=0, coefficients=(1, 1), mu=1,
            mux_else=(a23[:, ::-1], b23[:, ::-1]))
    with pytest.raises(ValueError, match="at most"):
        prims.fused_gate_phases_init_accum(
            accum, p0, p1, s0_a, s0_b, s1_a, s1_b,
            result_shape=(2,) + (1,) * 9, gate_constant=0, coefficients=(1, 1), mu=1, mux_else=(me_a, me_b))


@pytest.mark.parametrize('init_accum', [False, True])
def test_fused_gate_phases_reject_each_strided_array(monkeypatch, init_accum):
    prims = _host_primitives(monkeypatch)
    launches = []
    monkeypatch.setattr(primitives, '_launch_blockwise', lambda *args, **kw: launches.append(args))
    outputs = [(6, 2, 16), (6, 4), (6, 4)] if init_accum else [(2, 3, 4), (2, 3)]
    arrays = [numpy.zeros(shape, dtype=numpy.int32) for shape in outputs + [(3, 4), (3,)] * 3]

    def run(arrays):
        options = dict(result_shape=(2, 3), gate_constant=0, coefficients=(1, 1), mux_else=arrays[-2:])
        if init_accum:
            prims.fused_gate_phases_init_accum(*arrays[:-2], mu=1, **options)
        else:
            prims.fused_gate_phases(*arrays[:-2], mspace_size=32, **options)

    run(arrays)
    assert len(launches) == 1
    for index, array in enumerate(arrays):
        with pytest.raises(ValueError, match='contiguous'):
            run(arrays[:index] + [array[::-1]] + arrays[index + 1:])
            pytest.fail(f'strided array {index} was accepted')
    assert len(launches) == 1


@pytest.fixture
def mux_keys(monkeypatch):
    params = SimpleNamespace(size=4, min_noise=0.01)
    ext_params = SimpleNamespace(size=8)
    bk = SimpleNamespace(
        in_out_params=params, bk_params=SimpleNamespace(decomp_length=2),
        accum_params=SimpleNamespace(mask_size=1, polynomial_degree=8, extracted_lweparams=ext_params),
        tgsw=SimpleNamespace(params='tgsw-params'),
    )
    ks = SimpleNamespace(
        input_size=8, output_size=4, decomp_length=2,
        lwe=SimpleNamespace(a='ks-a', b='ks-b', current_variances='ks-cv'),
    )
    cloud_key = SimpleNamespace(
        params=SimpleNamespace(in_out_params=params, tgsw_params=SimpleNamespace(tlwe_params=bk.accum_params)),
        bootstrap_key=bk, keyswitch_key=ks,
    )
    thr = SimpleNamespace(array=numpy.empty, nvidia_backend=True, device_id=0)
    monkeypatch.setattr(bootstrap, 'is_nvidia_transformed_sample_array', lambda obj: obj is bk.tgsw)
    monkeypatch.setattr(bootstrap, '_thread_device', lambda _thr: cuda_env._NULL_CONTEXT)
    return thr, cloud_key


def test_gate_mux_fused_dispatch_and_fallbacks(monkeypatch, mux_keys):
    thr, cloud_key = mux_keys
    params = cloud_key.params.in_out_params
    a, b, c, dest = (LweSampleArray.empty(thr, params, (3,)) for _ in range(4))
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 16)
    rotate_calls, ks_calls = [], []

    class FakeBackend:
        def __enter__(self): return self
        def __exit__(self, *exc): return False

        def blind_rotate_fused_gate(self, *args, **kwargs):
            rotate_calls.append((args, kwargs))
            kwargs['_consume_extracted'](numpy.zeros((6, 8), dtype=numpy.int32), numpy.zeros((6,), dtype=numpy.int32))
            return True

    monkeypatch.setattr(bootstrap, '_borrow_nvidia_tgsw_backend', lambda *_a: FakeBackend())
    monkeypatch.setattr(lwe, '_LWE_KEYSWITCH_CUDA', lambda *args, **kwargs: ks_calls.append((args, kwargs)))

    # 1) Default fused MUX path skips _bootstrap_mux_branches and lwe_add_to.
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', '1')
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
    monkeypatch.setattr(gates, '_bootstrap_mux_branches', lambda *a, **k: pytest.fail("Should not allocate branches"))
    monkeypatch.setattr(gates, 'lwe_add_to', lambda *a, **k: pytest.fail("Should not call lwe_add_to"))
    gates.gate_mux(thr, cloud_key, dest, a, b, c)
    assert len(rotate_calls) == 1 and len(ks_calls) == 1
    _, rkw = rotate_calls[0]
    assert rkw['result_shape'] == (2, 3) and rkw['mux_else'] == (c.a, c.b)
    assert rkw['gate_constant'] == int(phase_to_t32(-1, 8)) and rkw['coefficients'] == (1, 1)
    assert ks_calls[0][1]['mux_const'] == int(phase_to_t32(1, 8))
    assert ks_calls[0][0][6].shape == (6, 8) and ks_calls[0][0][7].shape == (6,)

    # 2) Seeded key-switch combines branches then calls seeded_keyswitch.keyswitch.
    seeded_ks = SeededLweKeyswitchKey(params, numpy.zeros(8, dtype=numpy.uint32), numpy.zeros((8, 2), dtype=numpy.int32))
    seeded_ck = SimpleNamespace(params=cloud_key.params, bootstrap_key=cloud_key.bootstrap_key, keyswitch_key=seeded_ks)
    combined_calls, seeded_calls = [], []
    monkeypatch.setattr(lwe, '_COMBINE_MUX_LWE_CUDA', lambda ea, eb, **kw: combined_calls.append((ea.shape, eb.shape, kw)))
    monkeypatch.setattr(seeded_keyswitch, 'keyswitch',
                        lambda res, key, src: seeded_calls.append((res, key, src.a.shape, src.b.shape)))
    gates.gate_mux(thr, seeded_ck, dest, a, b, c)
    assert len(combined_calls) == 1 and combined_calls[0][:2] == ((6, 8), (6,))
    assert combined_calls[0][2]['mux_const'] == int(phase_to_t32(1, 8)) and combined_calls[0][2]['batch_len'] == 3
    assert seeded_calls == [(dest, seeded_ks, (3, 8), (3,))]

    # 3) Disabling either direct accumulator or fused gate phases falls back to linear branches.
    fallback_events = []
    for name, tag in (('_bootstrap_mux_branches', 'branches'), ('lwe_noiseless_trivial_constant', 'const'),
                      ('lwe_add_to', 'add'), ('lwe_keyswitch', 'ks')):
        monkeypatch.setattr(gates, name, lambda *_a, _tag=tag, **_kw: fallback_events.append(_tag))
    for direct, fused in (('0', '1'), ('1', '0')):
        rotate_calls.clear()
        fallback_events.clear()
        monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', direct)
        monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', fused)
        gates.gate_mux(thr, cloud_key, dest, a, b, c)
        assert rotate_calls == [] and fallback_events == ['branches', 'const', 'add', 'add', 'ks']


def test_gate_mux_strided_else_makes_single_fused_attempt(monkeypatch, mux_keys):
    thr, cloud_key = mux_keys
    params = cloud_key.params.in_out_params
    rng = numpy.random.default_rng(719)
    a, b, c_parent = (LweSampleArray.empty(thr, params, s) for s in ((2,), (2,), (4,)))
    for arr in (a, b, c_parent):
        arr.a[...] = rng.integers(-2**31, 2**31, size=arr.a.shape, dtype=numpy.int32)
        arr.b[...] = rng.integers(-2**31, 2**31, size=arr.b.shape, dtype=numpy.int32)
        arr.current_variances.fill(0)
    c, dest = c_parent[::2], LweSampleArray.empty(thr, params, (2,))
    assert not c.a.flags.c_contiguous and not c.b.flags.c_contiguous

    prims = _host_primitives(monkeypatch)
    monkeypatch.setattr(primitives, '_launch_blockwise', lambda *a, **kw: None)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 4)

    init_attempts, rotate_attempts, fused_gate_calls = [], [], []
    phases_only_calls, linear_bootstrap_calls, ks_calls = [], [], []
    logs = (init_attempts, rotate_attempts, fused_gate_calls, phases_only_calls, linear_bootstrap_calls, ks_calls)

    class ValidatingBackend:
        def __enter__(self): return self
        def __exit__(self, *exc): return False

        def blind_rotate_fused_gate(
                self, s0_a, s0_b, s1_a, s1_b, bk_tgsw, *,
                result_shape, gate_constant, coefficients, mu,
                mux_else=None, extract_target=None, _consume_extracted=None):
            rotate_attempts.append((result_shape, mux_else is not None, extract_target is not None))
            batch_len = int(numpy.prod(result_shape, dtype=numpy.int64))
            init_attempts.append(result_shape)
            try:
                prims.fused_gate_phases_init_accum(
                    numpy.zeros((batch_len, 2, 8), dtype=numpy.int32),
                    numpy.zeros((batch_len, 4), dtype=numpy.int32),
                    numpy.zeros((batch_len, 4), dtype=numpy.int32),
                    s0_a, s0_b, s1_a, s1_b,
                    result_shape=result_shape, gate_constant=gate_constant,
                    coefficients=coefficients, mu=mu, mux_else=mux_else, stream_ptr=55)
            except ValueError:
                return False
            return True

    orig_bfg = bootstrap.bootstrap_fused_gate
    monkeypatch.setattr(bootstrap, '_borrow_nvidia_tgsw_backend', lambda *_a: ValidatingBackend())
    monkeypatch.setattr(gates, 'bootstrap_fused_gate', lambda *a, **kw: (
        fused_gate_calls.append((kw.get('no_keyswitch', False), kw.get('mux_else') is not None)),
        orig_bfg(*a, **kw))[1])
    monkeypatch.setattr(primitives, 'fused_gate_phases_cuda',
                        lambda *a, **kw: (phases_only_calls.append(kw.get('result_shape')), False)[1])
    monkeypatch.setattr(gates, 'bootstrap', lambda _t, res, _bk, _ks, _mu, inp, *, no_keyswitch, memory_pool: (
        linear_bootstrap_calls.append((res.shape, inp.shape, no_keyswitch))))
    monkeypatch.setattr(gates, 'lwe_keyswitch', lambda _t, res, _ks, src: ks_calls.append((res.shape, src.shape)))

    # 1) Both flags on, strided else: one fused attempt then linear-LWE fallback.
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', '1')
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
    gates.gate_mux(thr, cloud_key, dest, a, b, c)
    assert (fused_gate_calls, rotate_attempts, init_attempts) == ([(False, True)], [((2, 2), True, False)], [(2, 2)])
    assert (phases_only_calls, linear_bootstrap_calls, ks_calls) == ([], [((2, 2), (2, 2), True)], [((2,), (2,))])

    # 2) Direct accumulator off: paired no_keyswitch uses phases-only path once.
    for log in logs:
        log.clear()
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '0')
    gates.gate_mux(thr, cloud_key, dest, a, b, c)
    assert (fused_gate_calls, rotate_attempts, init_attempts) == ([(True, True)], [], [])
    assert (phases_only_calls, linear_bootstrap_calls, ks_calls) == ([(2, 2)], [((2, 2), (2, 2), True)], [((2,), (2,))])

    # 3) Rotation limit 1 keeps fused direct init on single-branch no_keyswitch calls.
    for log in logs:
        log.clear()
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 1)
    gates.gate_mux(thr, cloud_key, dest[:1], a[:1], b[:1], c[:1])
    assert (fused_gate_calls, rotate_attempts, init_attempts) == (
        [(True, False), (True, False)], [((1,), False, True), ((1,), False, True)], [(1,), (1,)])
    assert (phases_only_calls, linear_bootstrap_calls, ks_calls) == ([], [], [((1,), (1,))])


def test_fused_mux_tracks_pooled_else_on_error(monkeypatch, mux_keys):
    thr, cloud_key = mux_keys
    params = cloud_key.params.in_out_params
    recorded = []
    pool = GPUMemoryPool(SimpleNamespace(array=numpy.empty), enable_prealloc=False)
    monkeypatch.setattr(pool, 'record_buffers_use', lambda bufs: recorded.append(tuple(bufs)))
    a, b, dest = (LweSampleArray.empty(thr, params, (2,)) for _ in range(3))
    c = LweSampleArray.empty(thr, params, (2,), memory_pool=pool)
    monkeypatch.setattr(planner, 'MAX_GATE_LANES', 16)
    monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')

    class FailingBackend:
        def __enter__(self): return self
        def __exit__(self, *exc): return False
        def blind_rotate_fused_gate(self, *args, **kwargs): raise RuntimeError('late failure')

    monkeypatch.setattr(bootstrap, '_borrow_nvidia_tgsw_backend', lambda *_a: FailingBackend())
    with pytest.raises(RuntimeError, match='late failure'):
        bootstrap.bootstrap_fused_gate(
            thr, dest, cloud_key.bootstrap_key, cloud_key.keyswitch_key,
            phase_to_t32(1, 8), (a, b), phase_to_t32(-1, 8), (1, 1),
            mux_else=c, mux_const=phase_to_t32(1, 8), memory_pool=pool)
    assert recorded and {id(buf) for buf in c._pooled_buffers}.issubset({id(buf) for buf in recorded[-1]})


@pytest.mark.gpu
@pytest.mark.parametrize("case,fusion,direct", [
    ("scalar", "1", "1"),
    ("coop_max", "1", "1"),
    ("broadcast", "1", "1"),
    ("grouped256", "1", "1"),
    ("inplace_a", "1", "1"),
    ("inplace_c", "1", "1"),
    ("strided_dest", "1", "1"),
    ("strided_input", "1", "1"),
    ("broadcast", "0", "1"),
    ("broadcast", "1", "0"),
])
def test_mux_matches_sequential_ciphertext(context_and_key_pair, monkeypatch, case, fusion, direct):
    monkeypatch.setenv("VEYL_NVIDIA_FUSED_GATE_PHASES", fusion)
    monkeypatch.setenv("VEYL_NVIDIA_DIRECT_ACCUMULATOR", direct)
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    shape_map = {
        "scalar": ((), (), ()),
        "coop_max": ((4,), (4,), (4,)),
        "broadcast": ((2, 1), (3,), (2, 3)),
        "grouped256": ((10,), (10,), (10,)),
        "inplace_a": ((2, 3), (2, 3), (2, 3)),
        "inplace_c": ((2, 3), (2, 3), (2, 3)),
        "strided_dest": ((2, 1), (3,), (2, 3)),
        "strided_input": ((2, 1), (3,), (2, 3)),
    }
    shapes = shape_map[case]
    out_shape = numpy.broadcast_shapes(*shapes)
    rng = numpy.random.default_rng(817)
    plaintexts = [rng.integers(2, size=s, dtype=numpy.int32).astype(bool) for s in shapes]
    a, b, c = (ctx.encrypt(secret_key, p) for p in plaintexts)
    if case == "strided_input":
        c = c[:, ::-1]
        plaintexts[2] = plaintexts[2][:, ::-1]
    expected = vm.empty_ciphertext(out_shape)
    sequential_mux(ctx.thread, cloud_key, expected, a, b, c, vm.memory_pool)

    dest = {
        "inplace_a": a,
        "inplace_c": c,
        "strided_input": c,
        "strided_dest": vm.empty_ciphertext(out_shape)[:, ::-1] if case == "strided_dest" else None,
    }.get(case)

    if fusion == "1" and direct == "1" and case != "strided_input":
        fail = lambda *args, **kwargs: pytest.fail("Contiguous MUX should use fused direct rotation + keyswitch")
        monkeypatch.setattr(gates, "bootstrap", fail)
        monkeypatch.setattr(gates, "_bootstrap_mux_branches", fail)
    actual = vm.gate_mux(a, b, c, dest=dest)
    assert_bit_exact(actual, expected)
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, actual), numpy.where(*plaintexts))


@pytest.mark.gpu
@pytest.mark.parametrize("max_lanes,dest_mode", [(4, "new"), (4, "inplace_c"), (1, "strided_dest")])
def test_mux_chunked_matches_sequential_ciphertext(context_and_key_pair, monkeypatch, max_lanes, dest_mode):
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    rng = numpy.random.default_rng(919 + max_lanes)
    shapes, out_shape = ((2, 3), (3,), (2, 3)), (2, 3)
    plaintexts = [rng.integers(2, size=s, dtype=numpy.int32).astype(bool) for s in shapes]
    a, b, c = (ctx.encrypt(secret_key, p) for p in plaintexts)

    expected = vm.empty_ciphertext(out_shape)
    sequential_mux(ctx.thread, cloud_key, expected, a, b, c, vm.memory_pool)

    monkeypatch.setattr(planner, "MAX_GATE_LANES", max_lanes)
    dest = c if dest_mode == "inplace_c" else (vm.empty_ciphertext(out_shape)[:, ::-1] if dest_mode == "strided_dest" else None)
    if max_lanes > 1 and gates._fused_gate_phases_enabled(ctx.thread) and bootstrap._direct_accumulator_enabled():
        monkeypatch.setattr(gates, "_bootstrap_mux_branches",
                            lambda *args, **kwargs: pytest.fail("Chunked fused MUX should not fall back"))
    actual = vm.gate_mux(a, b, c, dest=dest)
    assert_bit_exact(actual, expected, variance_rtol=1e-4)
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, actual), numpy.where(*plaintexts))


@pytest.mark.gpu
def test_mux_flat_keyswitch_and_launch_count(context_and_key_pair, monkeypatch):
    ctx, secret_key, cloud_key = context_and_key_pair
    vm = ctx.make_virtual_machine(cloud_key)
    rng = numpy.random.default_rng(1021)
    plaintexts = [rng.integers(2, size=(4,), dtype=numpy.int32).astype(bool) for _ in range(3)]
    a, b, c = (ctx.encrypt(secret_key, p) for p in plaintexts)

    expected = vm.empty_ciphertext((4,))
    sequential_mux(ctx.thread, cloud_key, expected, a, b, c, vm.memory_pool)
    with monkeypatch.context() as mp:
        mp.setenv("VEYL_NVIDIA_KEYSWITCH_BATCH_TILED", "0")
        actual = vm.gate_mux(a, b, c)
    assert_bit_exact(actual, expected, variance_rtol=1e-4)
    numpy.testing.assert_array_equal(ctx.decrypt(secret_key, actual), numpy.where(*plaintexts))

    if (gates._fused_gate_phases_enabled(ctx.thread)
            and bootstrap._direct_accumulator_enabled()
            and not isinstance(cloud_key.keyswitch_key, SeededLweKeyswitchKey)):
        a1, b1, c1 = a[0:1], b[0:1], c[0:1]
        out1 = vm.empty_ciphertext((1,))
        vm.gate_mux(a1, b1, c1, dest=out1)
        was_enabled = profiling.enabled()
        try:
            profiling.set_enabled(True)
            profiling.clear()
            vm.gate_mux(a1, b1, c1, dest=out1)
            samples = profiling.snapshot(reset=True)
        finally:
            profiling.set_enabled(was_enabled)
        expected_launches = 4 if getattr(cloud_key.bootstrap_key.tgsw, 'ntt_field', None) == 'crt28' else 5
        assert sum(entry['launches'] for entry in samples) == expected_launches, samples


@pytest.mark.gpu
def test_mux_single_tile_keyswitch_matches_manual(context_and_key_pair):
    import cupy

    ctx, _, _ = context_and_key_pair
    rng = numpy.random.default_rng(2027)
    batch_len, input_size, output_size, decomp_length = 4, 16, 128, 4
    mux_const = int(phase_to_t32(1, 8))
    ks_a = cupy.asarray(rng.integers(-2**31, 2**31, size=(input_size, decomp_length, output_size), dtype=numpy.int32))
    ks_b = cupy.asarray(rng.integers(-2**31, 2**31, size=(input_size, decomp_length), dtype=numpy.int32))
    ks_cv = cupy.asarray(rng.random((input_size, decomp_length)).astype(numpy.float32))
    ext_a = cupy.asarray(rng.integers(-2**31, 2**31, size=(2 * batch_len, input_size), dtype=numpy.int32))
    ext_b = cupy.asarray(rng.integers(-2**31, 2**31, size=(2 * batch_len,), dtype=numpy.int32))

    plan = primitives._select_keyswitch_plan(
        batch_len, input_size, output_size, decomp_length, batch_tiled_enabled=True, vec4_aligned=True)
    assert plan.mode.startswith('naf_batch_tiled_') and plan.num_tiles == 1

    comb_a = (ext_a[:batch_len].astype(cupy.uint32) + ext_a[batch_len:].astype(cupy.uint32)).view(cupy.int32)
    comb_b = (cupy.uint32(mux_const & 0xFFFFFFFF) + ext_b[:batch_len].astype(cupy.uint32)
              + ext_b[batch_len:].astype(cupy.uint32)).view(cupy.int32)

    exp_a, exp_b, exp_cv = (cupy.empty((batch_len, output_size), dtype=cupy.int32),
                            cupy.empty((batch_len,), dtype=cupy.int32), cupy.empty((batch_len,), dtype=cupy.float32))
    primitives.lwe_keyswitch_cuda(
        exp_a, exp_b, exp_cv, ks_a, ks_b, ks_cv, comb_a, comb_b,
        input_size=input_size, output_size=output_size, decomp_length=decomp_length, device_id=ctx.thread.device_id)

    act_a, act_b, act_cv = (cupy.empty((batch_len, output_size), dtype=cupy.int32),
                            cupy.empty((batch_len,), dtype=cupy.int32), cupy.empty((batch_len,), dtype=cupy.float32))
    primitives.lwe_keyswitch_cuda(
        act_a, act_b, act_cv, ks_a, ks_b, ks_cv, ext_a.copy(), ext_b.copy(),
        input_size=input_size, output_size=output_size, decomp_length=decomp_length,
        mux_const=mux_const, device_id=ctx.thread.device_id)

    numpy.testing.assert_array_equal(act_a.get(), exp_a.get())
    numpy.testing.assert_array_equal(act_b.get(), exp_b.get())
    numpy.testing.assert_allclose(act_cv.get(), exp_cv.get(), rtol=1e-6)
