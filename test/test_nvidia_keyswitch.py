import numpy
import pytest

from veyl_tfhe import (
    DeterministicRNG,
    VeylCloudKey,
    decrypt,
    empty_ciphertext,
    encrypt,
    gate_and,
    gate_mux,
    gate_nand,
    gate_xor,
    make_key_pair,
)
from veyl_tfhe.lwe import LweKeyswitchKey, LweParams, LweSampleArray, lwe_keyswitch
from veyl_tfhe.lwe_cpu import LweKeyswitchReference
from veyl_tfhe.numeric_functions import ErrorFloat, Torus32
from veyl_tfhe.nvidia import NvidiaThread

from utils import errors_allclose, nvidia_available as _nvidia_available


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize(
    'batch_shape,input_size,output_size,decomp_length',
    [
        # Representative batch tiles b1/b4/b8/b16/b32 (vec4) + tail (33) + multi-block (1152, 500)
        ((1,), 257, 992, 14),
        ((4,), 193, 992, 14),
        ((8,), 193, 992, 14),
        ((16,), 137, 992, 14),
        ((32,), 133, 992, 14),
        ((33,), 133, 992, 14),
        ((4,), 137, 1152, 15),
        ((4,), 137, 500, 12),
        # Edge decomp lengths (1, 31)
        ((1,), 129, 256, 1),
        ((16,), 65, 256, 31),
        # Unaligned output_size (VEC4=0 scalar fallback) across small/GEMM tiles + 2D batch
        ((1,), 257, 131, 14),
        ((16,), 137, 129, 15),
        ((32,), 133, 257, 14),
        ((3, 5), 65, 141, 14),
    ])
@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_naf_lwe_keyswitch_matches_flat_and_reference(
        monkeypatch, batch_shape, input_size, output_size, decomp_length):
    thr = NvidiaThread()
    batch_len = int(numpy.prod(batch_shape))
    rng = numpy.random.default_rng(
        99000 + batch_len * 131 + input_size * 17 + output_size * 3 + decomp_length * 11)

    ks_a = rng.integers(-2**31, 2**31, size=(input_size, decomp_length, output_size), dtype=numpy.int32)
    ks_b = rng.integers(-2**31, 2**31, size=(input_size, decomp_length), dtype=numpy.int32)
    ks_cv = rng.uniform(0, 1, size=(input_size, decomp_length)).astype(ErrorFloat)
    sample_a = rng.integers(-2**31, 2**31, size=batch_shape + (input_size,), dtype=numpy.int32)
    sample_b = rng.integers(-2**31, 2**31, size=batch_shape, dtype=numpy.int32)

    ks = LweKeyswitchKey(LweSampleArray(
        LweParams(output_size, 0.0, 0.0), thr.to_device(ks_a), thr.to_device(ks_b), thr.to_device(ks_cv)))
    sample = LweSampleArray(
        LweParams(input_size, 0.0, 0.0), thr.to_device(sample_a), thr.to_device(sample_b),
        thr.to_device(numpy.zeros(batch_shape, dtype=ErrorFloat)))
    res_tiled = LweSampleArray.empty(thr, LweParams(output_size, 0.0, 0.0), batch_shape)
    res_flat = LweSampleArray.empty(thr, LweParams(output_size, 0.0, 0.0), batch_shape)

    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '1')
    lwe_keyswitch(thr, res_tiled, ks, sample)
    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '0')
    lwe_keyswitch(thr, res_flat, ks, sample)
    thr.synchronize()

    expected_a = numpy.empty(batch_shape + (output_size,), dtype=Torus32)
    expected_b = numpy.empty(batch_shape, dtype=Torus32)
    expected_cv = numpy.empty(batch_shape, dtype=ErrorFloat)
    LweKeyswitchReference(res_tiled.shape_info, input_size, output_size, decomp_length)(
        expected_a, expected_b, expected_cv, ks_a, ks_b, ks_cv, sample_a, sample_b)

    numpy.testing.assert_array_equal(res_tiled.a.get(), res_flat.a.get())
    numpy.testing.assert_array_equal(res_tiled.b.get(), res_flat.b.get())
    numpy.testing.assert_array_equal(res_tiled.a.get(), expected_a)
    numpy.testing.assert_array_equal(res_tiled.b.get(), expected_b)
    assert errors_allclose(res_tiled.current_variances.get(), expected_cv)
    assert errors_allclose(res_flat.current_variances.get(), expected_cv)


@pytest.mark.parametrize('batch_len', [1, 4, 32])
@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_naf_lwe_keyswitch_all_zero_and_boundary_digits(monkeypatch, batch_len):
    thr = NvidiaThread()
    decomp_length, input_size, output_size = 14, 96, 992
    round_offset = 1 << (31 - decomp_length)
    rng = numpy.random.default_rng(9500 + batch_len * 13)

    ks_a = rng.integers(-2**31, 2**31, size=(input_size, decomp_length, output_size), dtype=numpy.int32)
    ks_b = rng.integers(-2**31, 2**31, size=(input_size, decomp_length), dtype=numpy.int32)
    ks_cv = rng.uniform(0, 1, size=(input_size, decomp_length)).astype(ErrorFloat)

    boundary_vals = numpy.array(
        [0, -1, 1, round_offset - 1, round_offset, -round_offset, -round_offset - 1,
         (1 << 31) - 1, -(1 << 31), (1 << 31) - round_offset, -(1 << 31) + round_offset], dtype=numpy.int32)
    sample_a = rng.integers(-2**31, 2**31, size=(batch_len, input_size), dtype=numpy.int32)
    sample_a[0, :] = 0
    if batch_len > 1:
        sample_a[1, :] = numpy.int32(-2**31)
        sample_a[2, :] = numpy.int32((1 << 31) - 1)
        sample_a[3, :] = numpy.resize(boundary_vals, input_size)
    sample_b = rng.integers(-2**31, 2**31, size=(batch_len,), dtype=numpy.int32)

    ks = LweKeyswitchKey(LweSampleArray(
        LweParams(output_size, 0.0, 0.0), thr.to_device(ks_a), thr.to_device(ks_b), thr.to_device(ks_cv)))
    sample = LweSampleArray(
        LweParams(input_size, 0.0, 0.0), thr.to_device(sample_a), thr.to_device(sample_b),
        thr.to_device(numpy.zeros((batch_len,), dtype=ErrorFloat)))
    res = LweSampleArray.empty(thr, LweParams(output_size, 0.0, 0.0), (batch_len,))

    monkeypatch.setenv('VEYL_NVIDIA_KEYSWITCH_BATCH_TILED', '1')
    lwe_keyswitch(thr, res, ks, sample)
    thr.synchronize()

    expected_a, expected_b, expected_cv = (
        numpy.empty((batch_len, output_size), dtype=Torus32),
        numpy.empty((batch_len,), dtype=Torus32),
        numpy.empty((batch_len,), dtype=ErrorFloat))
    LweKeyswitchReference(res.shape_info, input_size, output_size, decomp_length)(
        expected_a, expected_b, expected_cv, ks_a, ks_b, ks_cv, sample_a, sample_b)
    numpy.testing.assert_array_equal(res.a.get(), expected_a)
    numpy.testing.assert_array_equal(res.b.get(), expected_b)
    assert errors_allclose(res.current_variances.get(), expected_cv)


@pytest.mark.parametrize('param_kwargs,fused_phases', [
    ({'security_profile': None}, '0'),
    ({'security_profile': 'balanced-128'}, '1'),
])
@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_gates_with_naf_ks_and_mean_compensation(monkeypatch, thread, param_kwargs, fused_phases):
    monkeypatch.setenv('VEYL_NVIDIA_FUSED_GATE_PHASES', fused_phases)
    rng = DeterministicRNG(314)
    sk, ck = make_key_pair(thread, rng, **param_kwargs)
    if fused_phases == '1':
        ck_loaded = VeylCloudKey.loads(ck.dumps(), thread)
        assert ck_loaded == ck
        ck = ck_loaded

    shape = (16,)
    p_a, p_b, p_c = (rng.uniform_bool(shape).astype(numpy.bool_) for _ in range(3))
    ct_a, ct_b, ct_c = (encrypt(thread, rng, sk, p) for p in (p_a, p_b, p_c))
    out = empty_ciphertext(thread, ck.params, shape)
    for fn, args, exp in (
        (gate_nand, (ct_a, ct_b), ~(p_a & p_b)),
        (gate_xor, (ct_a, ct_b), p_a ^ p_b),
        (gate_and, (ct_a, ct_b), p_a & p_b),
        (gate_mux, (ct_a, ct_b, ct_c), numpy.where(p_a, p_b, p_c)),
    ):
        fn(thread, ck, out, *args)
        numpy.testing.assert_array_equal(decrypt(thread, sk, out), exp)
