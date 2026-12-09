from types import SimpleNamespace

import numpy

import veyl_tfhe.lwe as lwe_module
from veyl_tfhe.lwe import LweKey, LweKeyswitchKey, LweParams
from veyl_tfhe.random_numbers import DeterministicRNG, _rand_gaussian_torus32
from veyl_tfhe.tgsw import TGswKey, TGswParams
from veyl_tfhe.tlwe import TLweKey, TLweParams


class HostThread:
    array = staticmethod(numpy.empty)
    to_device = staticmethod(numpy.asarray)


def test_keyswitch_encryption_preserves_sampled_noise(monkeypatch):
    class FixedRNG:
        def gauss(self, shape, std_dev):
            return numpy.full(shape, 123 / 2**32)

        def uniform_torus32(self, shape):
            return numpy.zeros(shape, dtype=numpy.int32)

    monkeypatch.setattr(lwe_module, 'cupy', numpy)
    out_params = LweParams(4, 1e-5, 0.01)
    out_key = LweKey(out_params, numpy.zeros(4, dtype=numpy.int32))
    tlwe = TLweParams(16, 1, 1e-9, 0.01, 'NTT')
    tlwe_key = TLweKey(tlwe, SimpleNamespace(coeffs=numpy.zeros((1, 16), dtype=numpy.int32)))
    key = LweKeyswitchKey.from_tgsw_key(
        HostThread(), FixedRNG(), 4, out_key, TGswKey(TGswParams(tlwe, 2, 10), tlwe_key))
    assert key.lwe.shape == (16, 4)
    assert numpy.all(key.lwe.b == 123)


def test_chunked_keyswitch_matches_full_draw_and_dot_product(monkeypatch):
    monkeypatch.setattr(lwe_module, 'cupy', numpy)
    monkeypatch.setattr(lwe_module, 'KEYSWITCH_CHUNK_BYTES', 1500)
    out_params = LweParams(7, 1e-5, 0.01)
    out_coeffs = numpy.array([1, 0, 1, 1, 0, 1, 1], dtype=numpy.int32)
    out_key = LweKey(out_params, out_coeffs)
    tlwe = TLweParams(8, 2, 1e-9, 0.01, 'NTT')
    in_coeffs = (numpy.arange(16, dtype=numpy.int32) % 2).reshape(2, 8)
    in_key = TLweKey(tlwe, SimpleNamespace(coeffs=in_coeffs))
    rng = DeterministicRNG(17)
    key = LweKeyswitchKey.from_tgsw_key(
        HostThread(), rng, 6, out_key, TGswKey(TGswParams(tlwe, 2, 10), in_key))

    reference_rng = DeterministicRNG(17)
    noise = _rand_gaussian_torus32(reference_rng, 0, out_params.min_noise, (16, 6))
    masks = reference_rng.uniform_torus32((16, 6, 7))
    gadget = numpy.array([1 << (31 - j) for j in range(6)], dtype=numpy.int64)
    messages = in_coeffs.reshape(16, 1) * gadget[None, :]
    dot_product = (masks.astype(numpy.int64) * out_coeffs).sum(axis=-1)

    numpy.testing.assert_array_equal(key.lwe.a, masks)
    numpy.testing.assert_array_equal(key.lwe.b, (messages + noise + dot_product).astype(numpy.int32))
    numpy.testing.assert_array_equal(key.lwe.current_variances, numpy.float32(out_params.min_noise**2))
    numpy.testing.assert_array_equal(rng.uniform_torus32((3,)), reference_rng.uniform_torus32((3,)))
