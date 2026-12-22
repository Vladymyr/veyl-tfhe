"""GPU verification tests for the experimental multi-bit PBS prototype."""

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe.bootstrap import bootstrap, bootstrap_lut
from veyl_tfhe.experimental.multibit import (
    LAYOUT_1_1,
    MultibitEvaluator,
    add_uint,
    build_lut_table,
    decrypt_blocks,
    decrypt_uint,
    encrypt_blocks,
    encrypt_uint,
    init_blind_rotate_accumulator_lut_reference,
    lt_uint,
    make_research_parameters,
    mul_uint,
    )
from veyl_tfhe.numeric_functions import Torus32, phase_to_t32
from veyl_tfhe.nvidia import NvidiaThread
from veyl_tfhe.nvidia.primitives import init_blind_rotate_accumulator_lut_cuda


pytestmark = pytest.mark.gpu


def test_gpu_init_blind_rotate_accumulator_lut_matches_cpu():
    import cupy

    thr = NvidiaThread()
    rng = numpy.random.default_rng(42)
    N = 2048
    B = 13
    n = 32
    k = 1
    bara = rng.integers(0, 2 * N, size=(B, n), dtype=Torus32)
    barb = rng.integers(0, 2 * N, size=(B,), dtype=Torus32)
    barb[0] = 0
    barb[1] = 2 * N - 1

    lut_table = rng.integers(-(1 << 30), 1 << 30, size=(3, N), dtype=Torus32)
    lut_indices = rng.integers(0, 3, size=(B,), dtype=numpy.int32)

    for mode, tv, idx in (
            ('shared', lut_table[0], None),
            ('per_sample', lut_table[lut_indices], None),
            ('indexed', lut_table, lut_indices)):
        accum = cupy.empty((B, k + 1, N), dtype=cupy.int32)
        p0 = cupy.empty((B, n), dtype=cupy.int32)
        p1 = cupy.empty((B, n), dtype=cupy.int32)
        init_blind_rotate_accumulator_lut_lut_idx = None if idx is None else cupy.asarray(idx)
        init_blind_rotate_accumulator_lut_cuda(
            accum, p0, p1, cupy.asarray(bara), cupy.asarray(barb),
            cupy.asarray(tv), lut_indices=init_blind_rotate_accumulator_lut_lut_idx)
        thr.synchronize()
        want_acc, want_p = init_blind_rotate_accumulator_lut_reference(
            bara, barb, tv, k + 1, lut_indices=idx)
        numpy.testing.assert_array_equal(accum.get(), want_acc, err_msg=mode)
        numpy.testing.assert_array_equal(p0.get(), want_p, err_msg=mode)
        numpy.testing.assert_array_equal(p1.get(), want_p, err_msg=mode)


def test_gpu_bootstrap_lut_matches_direct_vs_materialized_and_boolean(monkeypatch):
    spec = make_research_parameters('w32_1_1_n2048_64')
    p = spec.params
    N = p.tgsw_params.tlwe_params.polynomial_degree
    rng = veyl_tfhe.DeterministicRNG(77)

    with veyl_tfhe.Context(api='NVIDIA', rng=rng, enable_memory_pool=False) as ctx:
        sk = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, p, ctx.rng)
        ck = veyl_tfhe.VeylCloudKey.from_rng(ctx.thread, p, ctx.rng, sk)
        ctx._retain_nvidia_backend(ck)

        # 1. Constant mu test polynomial matches boolean bootstrap() bit-for-bit.
        mu = phase_to_t32(1, 8)
        ct_in = ctx.encrypt(sk, numpy.array([False, True, True, False, True, False, False, True]))
        out_bool = veyl_tfhe.empty_ciphertext(ctx.thread, p, ct_in.shape)
        out_lut = veyl_tfhe.empty_ciphertext(ctx.thread, p, ct_in.shape)
        bootstrap(ctx.thread, out_bool, ck.bootstrap_key, ck.keyswitch_key, mu, ct_in)
        const_tv = numpy.full((N,), mu, dtype=Torus32)
        bootstrap_lut(ctx.thread, out_lut, ck.bootstrap_key, ck.keyswitch_key, const_tv, ct_in)
        ctx.thread.synchronize()
        numpy.testing.assert_array_equal(out_lut.a.get(), out_bool.a.get())
        numpy.testing.assert_array_equal(out_lut.b.get(), out_bool.b.get())

        # 2. Direct accumulator init (env=1) matches materialized blind_rotate_and_extract (env=0) bit-for-bit.
        vals = numpy.array([0, 1, 2, 3, 3, 2, 1, 0], dtype=numpy.int64)
        ct_mb = encrypt_blocks(ctx.thread, ctx.rng, sk, vals, LAYOUT_1_1)
        tbl = build_lut_table([[1, 2, 3, 0], [3, 0, 1, 2]], N, LAYOUT_1_1)
        idx = numpy.array([0, 1, 0, 1, 1, 0, 1, 0], dtype=numpy.int32)

        out_dir = veyl_tfhe.empty_ciphertext(ctx.thread, p, vals.shape)
        out_mat = veyl_tfhe.empty_ciphertext(ctx.thread, p, vals.shape)
        monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '1')
        bootstrap_lut(ctx.thread, out_dir, ck.bootstrap_key, ck.keyswitch_key, tbl, ct_mb, lut_indices=idx)
        monkeypatch.setenv('VEYL_NVIDIA_DIRECT_ACCUMULATOR', '0')
        bootstrap_lut(ctx.thread, out_mat, ck.bootstrap_key, ck.keyswitch_key, tbl, ct_mb, lut_indices=idx)
        ctx.thread.synchronize()

        numpy.testing.assert_array_equal(out_dir.a.get(), out_mat.a.get())
        numpy.testing.assert_array_equal(out_dir.b.get(), out_mat.b.get())

        got = decrypt_blocks(ctx.thread, sk, out_dir, LAYOUT_1_1)
        want = numpy.array([[1, 2, 3, 0][v] if i == 0 else [3, 0, 1, 2][v] for v, i in zip(vals, idx)])
        numpy.testing.assert_array_equal(got, want)

    veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)


@pytest.mark.parametrize('preset', ['w32_1_1_n2048_64', 'w32_2_2_n4096_64'])
def test_gpu_multibit_integer_ops_end_to_end(preset):
    spec = make_research_parameters(preset)
    p = spec.params
    layout = spec.layout
    rng = veyl_tfhe.DeterministicRNG(314 + layout.total_bits)
    np_rng = numpy.random.default_rng(314 + layout.total_bits)

    with veyl_tfhe.Context(api='NVIDIA', rng=rng, enable_memory_pool=False) as ctx:
        sk = veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, p, ctx.rng)
        ck = veyl_tfhe.VeylCloudKey.from_rng(ctx.thread, p, ctx.rng, sk)
        ctx._retain_nvidia_backend(ck)
        ev = MultibitEvaluator(ctx.thread, ck, layout)

        a_vals = numpy.array([0, 1, 15, 127, 200, 255, int(np_rng.integers(0, 256)), int(np_rng.integers(0, 256))], dtype=numpy.int64)
        b_vals = numpy.array([0, 255, 17, 129, 100, 255, int(np_rng.integers(0, 256)), int(np_rng.integers(0, 256))], dtype=numpy.int64)
        a_ct = encrypt_uint(ctx.thread, ctx.rng, sk, a_vals, 8, layout)
        b_ct = encrypt_uint(ctx.thread, ctx.rng, sk, b_vals, 8, layout)

        for mode in ('ripple', 'parallel'):
            res_add = add_uint(ev, a_ct, b_ct, mode=mode)
            numpy.testing.assert_array_equal(
                decrypt_uint(ctx.thread, sk, res_add, 8, layout), (a_vals + b_vals) & 0xFF)

        owner = ev.pack_blocks([ev.trivial_zero(a_vals.shape)] * 2)
        block = ev.unpack_blocks(a_ct)[0]
        ev.bootstrap_single(block, 'msg', dest=ev.unpack_blocks(owner)[0])
        numpy.testing.assert_array_equal(
            decrypt_blocks(ctx.thread, sk, owner[:, 0], layout), a_vals % layout.message_modulus)
        assert ev._get_l1(owner) == ev._get_l1(owner[:, 0]) == 1

        res_lt = lt_uint(ev, a_ct, b_ct)
        numpy.testing.assert_array_equal(
            decrypt_blocks(ctx.thread, sk, res_lt, layout), (a_vals < b_vals).astype(numpy.int64))

        res_mul_low = mul_uint(ev, a_ct, b_ct, full=False)
        numpy.testing.assert_array_equal(
            decrypt_uint(ctx.thread, sk, res_mul_low, 8, layout), (a_vals * b_vals) & 0xFF)

        res_mul_full = mul_uint(ev, a_ct, b_ct, full=True)
        numpy.testing.assert_array_equal(
            decrypt_uint(ctx.thread, sk, res_mul_full, 16, layout), a_vals * b_vals)

    veyl_tfhe.clear_nvidia_caches(free_cupy_pool=True)
