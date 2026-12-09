"""Independent ChaCha20 stream, seeded keyswitch arithmetic and storage checks."""

import io
import shutil
import struct
import subprocess
from types import SimpleNamespace

import numpy
import pytest

from veyl_tfhe.lwe import LweKey, LweKeyswitchKey, LweParams, LweSampleArray, lwe_keyswitch
from veyl_tfhe.lwe_cpu import LweKeyswitchReference
from veyl_tfhe.random_numbers import DeterministicRNG, _rand_gaussian_torus32
from veyl_tfhe.tgsw import TGswKey, TGswParams
from veyl_tfhe.tlwe import TLweKey, TLweParams


def openssl_mask(seed, j, level, size, counter=0):
    # OpenSSL accepts the complete little-endian ChaCha state words 12..15 as IV.
    iv = struct.pack('<I4sII', counter, b'KSK1', j, level)
    binary = shutil.which('openssl')
    if binary is None:
        pytest.skip('OpenSSL CLI required for independent ChaCha20 reference')
    return subprocess.run(
        [binary, 'enc', '-chacha20', '-K', seed.hex(), '-iv', iv.hex()],
        input=bytes(size), capture_output=True, check=True).stdout


def test_chacha20_mask_block_matches_openssl_without_device(tmp_path):
    from veyl_tfhe.nvidia.seeded_keyswitch import _CHACHA20_SOURCE

    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('C++ compiler required to execute the device block function on CPU')
    # Compile the exact arithmetic used by both kernels as ordinary C++.
    # Include high bits in all three variable state words.
    source = """
#include <cstdio>
#define __device__
#define __forceinline__ inline
""" + _CHACHA20_SOURCE + """
int main() {
    u32 seed[8], words[16], args[3];
    if (fread(seed, 4, 8, stdin) != 8) return 1;
    while (fread(args, 4, 3, stdin) == 3) {
        mask_block(words, seed, args[0], args[1], args[2]);
        if (fwrite(words, 4, 16, stdout) != 16) return 1;
    }
}
"""
    executable = tmp_path / 'chacha'
    subprocess.run([compiler, '-O2', '-x', 'c++', '-', '-o', str(executable)],
                   input=source, text=True, capture_output=True, check=True)
    cases = [(0, 0, 0), (1, 0, 0), (61, 2047, 13), (2**32 - 1, 2**31, 30)]
    for seed in (bytes(32), bytes(range(32))):
        expected = b''.join(openssl_mask(seed, j, level, 64, counter)
                            for counter, j, level in cases)
        inputs = seed + b''.join(struct.pack('<3I', *case) for case in cases)
        assert subprocess.run([executable], input=inputs,
                              check=True, capture_output=True).stdout == expected


@pytest.mark.gpu
@pytest.mark.parametrize('levels,width,batch_shape', [(1, 1, ()), (14, 35, (2, 3)), (31, 17, (2,))])
def test_seeded_gpu_bodies_and_switch_against_cpu(thread, monkeypatch, levels, width, batch_shape):
    # Cover several complete ChaCha blocks, partial final blocks, negative NAF
    # digits, multi-mask extraction, and a non-contiguous destination.
    monkeypatch.setenv('VEYL_SEEDED_KEYSWITCH', '1')
    rng = numpy.random.default_rng(2026)
    tlwe = TLweParams(8, 2, 1e-9, 0.01, 'NTT')
    n = tlwe.extracted_lweparams.size
    params = LweParams(width, 2.0**-17, 0.01)
    s_in = rng.integers(0, 2, (2, 8), dtype=numpy.int32)
    s_out = rng.integers(0, 2, width, dtype=numpy.int32)
    ring = TLweKey(tlwe, SimpleNamespace(coeffs=thread.to_device(s_in)))
    key = LweKeyswitchKey.from_tgsw_key(
        thread, DeterministicRNG(33), levels, LweKey(params, thread.to_device(s_out)),
        TGswKey(TGswParams(tlwe, 2, 10), ring))
    ref_rng = DeterministicRNG(33)
    seed = ref_rng.uniform_torus32((8,)).view(numpy.uint32)
    numpy.testing.assert_array_equal(key.seed.get(), seed)
    noise = _rand_gaussian_torus32(ref_rng, 0, params.min_noise, (n, levels))
    mask = numpy.empty((n, levels, width), dtype=numpy.int32)
    for j in range(n):
        for k in range(levels):
            mask[j, k] = numpy.frombuffer(openssl_mask(seed.tobytes(), j, k, width * 4), '<i4')
    gadget = 1 << numpy.arange(31, 31 - levels, -1, dtype=numpy.int64)
    bodies = (noise + mask.astype(numpy.int64) @ s_out + s_in.reshape(-1, 1) * gadget).astype('int32')
    numpy.testing.assert_array_equal(key.bodies.get(), bodies)

    stream = io.BytesIO()
    key.dump(stream)
    stream.seek(0)
    monkeypatch.delenv('VEYL_SEEDED_KEYSWITCH')
    restored = LweKeyswitchKey.load(stream, thread)
    assert restored == key
    sample = LweSampleArray.empty(thread, tlwe.extracted_lweparams, batch_shape)
    sample_a = rng.integers(-2**31, 2**31, batch_shape + (n,), dtype=numpy.int32)
    sample_b = rng.integers(-2**31, 2**31, batch_shape, dtype=numpy.int32)
    sample.a[...] = thread.to_device(sample_a)
    sample.b[...] = thread.to_device(sample_b)
    backing = LweSampleArray.empty(thread, params, batch_shape + (2,))
    result = backing[(slice(None),) * len(batch_shape) + (0,)]
    lwe_keyswitch(thread, result, restored, sample)
    ref_a = numpy.empty(batch_shape + (width,), numpy.int32)
    ref_b = numpy.empty(batch_shape, numpy.int32)
    ref_cv = numpy.empty(batch_shape, numpy.float32)
    cv = numpy.full(bodies.shape, params.min_noise**2, numpy.float32)
    LweKeyswitchReference(result.shape_info, n, width, levels)(
        ref_a, ref_b, ref_cv, mask, bodies, cv, sample_a, sample_b)
    numpy.testing.assert_array_equal(result.a.get(), ref_a)
    numpy.testing.assert_array_equal(result.b.get(), ref_b)
    numpy.testing.assert_array_equal(result.current_variances.get(), ref_cv)


@pytest.mark.gpu
def test_seeded_cloud_key_load_and_gate(monkeypatch):
    import veyl_tfhe
    from veyl_tfhe.lwe import SeededLweKeyswitchKey

    monkeypatch.setenv('VEYL_SEEDED_KEYSWITCH', '1')
    with veyl_tfhe.Context(api='NVIDIA', rng=DeterministicRNG(194)) as ctx:
        sk, ck = ctx.make_key_pair(security_profile='balanced-128')
        packed = ck.dumps()
        assert len(packed) < ck.bootstrap_key.tgsw.storage.nbytes + 2**20
        monkeypatch.delenv('VEYL_SEEDED_KEYSWITCH')
        loaded = ctx.load_cloud_key(packed)
        assert isinstance(loaded.keyswitch_key, SeededLweKeyswitchKey)
        assert loaded == ck
        bits = numpy.array([False, True, True, False])
        a = ctx.encrypt(sk, bits)
        result = ctx.make_virtual_machine(loaded).gate_nand(a, a)
        numpy.testing.assert_array_equal(ctx.decrypt(sk, result), ~bits)
