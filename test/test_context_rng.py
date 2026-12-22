import pytest
from types import SimpleNamespace

import numpy

import veyl_tfhe
from veyl_tfhe import random_numbers


def test_context_defaults_to_secure_rng():
    with veyl_tfhe.Context(thread=SimpleNamespace(nvidia_backend=True), enable_memory_pool=False) as ctx:
        assert isinstance(ctx.rng, veyl_tfhe.SecureRNG)
        bits = ctx.rng.uniform_bool((32,))
        assert bits.shape == (32,)
        assert numpy.isin(bits, (0, 1)).all()


def test_context_preserves_explicit_seeded_rng():
    rng = veyl_tfhe.DeterministicRNG(42)
    with veyl_tfhe.Context(rng=rng, thread=SimpleNamespace(nvidia_backend=True), enable_memory_pool=False) as ctx:
        assert ctx.rng is rng
        numpy.testing.assert_array_equal(
            ctx.rng.uniform_torus32((32,)),
            veyl_tfhe.DeterministicRNG(42).uniform_torus32((32,)))


@pytest.mark.parametrize('shape', [(), (0,), (1,), (7,), (8,), (9,), (3, 2)])
def test_secure_rng_accepts_scalar_and_array_shapes(shape):
    rng = veyl_tfhe.SecureRNG()
    assert rng.uniform_bool(shape).shape == shape
    assert rng.uniform_torus32(shape).shape == shape
    assert rng.gauss(shape, 1.0).shape == shape


@pytest.mark.parametrize('size', [0, 7, 8, 9, 25])
def test_random_chunks(monkeypatch, size):
    monkeypatch.setattr(random_numbers, '_RANDOM_CHUNK_BYTES', 8)
    monkeypatch.setattr(random_numbers, 'urandom', lambda count: bytes([count]) * count)
    chunks = [bytes([n]) * n for n in [8] * (size // 8) + [size % 8]]
    assert random_numbers._random_bytes(size).tobytes() == b''.join(chunks)


def test_random_chunk_failure(monkeypatch):
    def fail(count):
        if count < 8:
            raise OSError('no entropy')
        return bytes(count)

    monkeypatch.setattr(random_numbers, '_RANDOM_CHUNK_BYTES', 8)
    monkeypatch.setattr(random_numbers, 'urandom', fail)
    with pytest.raises(OSError, match='no entropy'):
        random_numbers._random_bytes(20)


def test_gaussian_noise_rounds_symmetrically_and_wraps_modulo_the_torus():
    units = numpy.array([-2**33, -2**31, -1.75, -0.5, 0, 0.5, 1.75, 2**31, 2**33])

    class FixedRNG:
        def gauss(self, shape, std_dev):
            return units / 2**32

    actual = random_numbers._rand_gaussian_torus32(FixedRNG(), 123, 1, units.shape)
    expected = (numpy.rint(units).astype(numpy.int64) + 123).astype(numpy.int32)
    numpy.testing.assert_array_equal(actual, expected)


def test_four_unit_gaussian_noise_keeps_its_configured_scale():
    samples = random_numbers._rand_gaussian_torus32(veyl_tfhe.DeterministicRNG(19), 0, 4/2**32, (100_000,))
    assert 3.9 < samples.std() < 4.1
    assert abs(samples.mean()) < 0.05
