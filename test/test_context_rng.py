import pytest
from types import SimpleNamespace

import numpy

import veyl_tfhe
from veyl_tfhe import random_numbers
from veyl_tfhe.lwe import lwe_decrypt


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


@pytest.mark.parametrize('method,args', [
    ('uniform_bool', ()), ('uniform_torus32', ()), ('gauss', (1.0,))])
def test_secure_rng_propagates_entropy_failure(monkeypatch, method, args):
    def fail(count):
        raise OSError('no entropy')

    monkeypatch.setattr(random_numbers, 'urandom', fail)
    with pytest.raises(OSError, match='no entropy'):
        getattr(veyl_tfhe.SecureRNG(), method)((8,), *args)


def test_secure_rng_distributions(monkeypatch):
    # Repeat the same byte stream so tail checks cannot fail by chance.
    monkeypatch.setattr(random_numbers, 'urandom', numpy.random.RandomState(19).bytes)
    rng, size = veyl_tfhe.SecureRNG(), 1 << 16
    bits = rng.uniform_bool((size,))
    words = rng.uniform_torus32((size,))
    normal = rng.gauss((size,), 2.0) / 2
    for draw, first in [(rng.uniform_bool, bits), (rng.uniform_torus32, words)]:
        assert not numpy.array_equal(draw((size,)), first)
    word_bits = words.view(numpy.uint32)[:, None] >> numpy.arange(32, dtype=numpy.uint32) & 1
    limit = 6 * 0.5 / size**0.5
    assert abs(bits.mean() - 0.5) < limit
    assert (abs(word_bits.mean(axis=0) - 0.5) < limit).all()
    for pairs in (bits[1:] ^ bits[:-1], word_bits[:, 1:] ^ word_bits[:, :-1],
                  word_bits[1:] ^ word_bits[:-1]):
        assert numpy.all(abs(pairs.mean(axis=0) - 0.5) < limit)

    assert abs(normal.mean()) < 6 / size**0.5
    for bound, probability in ((1, 0.317311), (2, 0.045500), (3, 0.002700)):
        deviation = (probability * (1 - probability) / size)**0.5
        assert abs((abs(normal) > bound).mean() - probability) < 6 * deviation


def test_secret_key_and_encryption_use_secure_random_values():
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key()
        params = secret_key.params.in_out_params
        message = numpy.arange(2048) % 2 == 0
        first, second = (ctx.encrypt(secret_key, message) for _ in range(2))
        phases = lwe_decrypt(ctx.thread, first, secret_key.lwe_key)
        other_key = ctx.make_secret_key().lwe_key.key
    key = secret_key.lwe_key.key
    assert abs(key.mean() - 0.5) < 6 * 0.5 / params.size**0.5
    assert abs((key ^ other_key).mean() - 0.5) < 6 * 0.5 / params.size**0.5
    # Masks are uniform and new, and the noise has the standard deviation of the profile.
    masks = first.a.view(numpy.uint32)
    assert abs((masks >> 31).mean() - 0.5) < 6 * 0.5 / masks.size**0.5
    assert (first.a != second.a).mean() > 0.999
    noise = (phases - numpy.where(message, 2**29, -2**29)) / 2**32
    assert noise.std() == pytest.approx(params.min_noise, rel=0.15)
