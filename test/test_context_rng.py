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


@pytest.mark.parametrize('size', [0, 1, 3, 4, 5, 7, 8, 9, 13])
def test_gaussian_chunks(monkeypatch, size):
    # The bytes depend only on the requested amount, so the threads can run in any order.
    monkeypatch.setattr(random_numbers, 'urandom', lambda count: numpy.random.RandomState(count).bytes(count))
    monkeypatch.setattr(random_numbers, '_GAUSS_CHUNK', 4)
    rng = veyl_tfhe.SecureRNG()
    samples = [rng.gauss((n,), 0.1) for n in [4] * (size // 4) + [size % 4]]
    expected = numpy.rint(numpy.concatenate(samples) * 2**32).astype(numpy.int64) + 5
    actual = random_numbers._rand_gaussian_torus32(rng, 5, 0.1, (size, 1))
    assert actual.dtype == numpy.int32
    numpy.testing.assert_array_equal(actual[:, 0], expected)


def test_random_chunk_failure(monkeypatch):
    def fail(count):
        if count < 8:
            raise OSError('no entropy')
        return bytes(count)

    monkeypatch.setattr(random_numbers, '_RANDOM_CHUNK_BYTES', 8)
    monkeypatch.setattr(random_numbers, 'urandom', fail)
    with pytest.raises(OSError, match='no entropy'):
        random_numbers._random_bytes(20)
    monkeypatch.setattr(random_numbers, '_GAUSS_CHUNK', 2)
    monkeypatch.setattr(random_numbers, 'urandom', lambda count: fail(7))
    with pytest.raises(OSError, match='no entropy'):
        random_numbers._rand_gaussian_torus32(veyl_tfhe.SecureRNG(), 0, 1.0, (5,))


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


@pytest.mark.parametrize('extra', [0, 1])
def test_secure_noise_distribution(extra):
    chunk, sigma = random_numbers._GAUSS_CHUNK, 2.0**-20
    size = 4 * chunk + extra
    samples = random_numbers._rand_gaussian_torus32(veyl_tfhe.SecureRNG(), 0, sigma, (size,))
    normal = samples / 2**32 / sigma
    # Seven standard deviations, because the random bytes differ in each run.
    assert abs(normal.mean()) < 7 / size**0.5
    assert abs(normal.std() - 1) < 7 / (2 * size)**0.5
    for bound, probability in ((1, 0.3173105), (2, 0.0455003), (3, 0.0026998), (4, 6.334e-5)):
        limit = 7 * (probability * (1 - probability) / size)**0.5
        assert abs((normal > bound).mean() - probability / 2) < limit
        assert abs((normal < -bound).mean() - probability / 2) < limit
    assert 4 < abs(normal).max() < 9
    # Chunks and the two halves of a chunk are independent.
    parts = normal[:4 * chunk].reshape(8, -1)
    correlation = numpy.corrcoef(parts) - numpy.eye(8)
    assert abs(correlation).max() < 7 / parts.shape[1]**0.5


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


@pytest.mark.parametrize('rng', [veyl_tfhe.DeterministicRNG(9), type('Custom', (veyl_tfhe.SecureRNG,), {})()])
def test_compact_rejects_nonstandard_rng(rng):
    with veyl_tfhe.Context(api='CPU', rng=rng) as ctx:
        key = ctx.make_secret_key(security_profile='integer-128')
        for func, args in [(ctx.make_key_pair, ()), (ctx.make_cloud_key, (key,)),
                           (ctx.encrypt, (key, 1)), (ctx.encrypt_integer, (key, 1, 4))]:
            with pytest.raises(ValueError, match='SecureRNG'):
                func(*args, compact=True)


def test_compact_independent_draws_retry_and_process_change(monkeypatch):
    from veyl_tfhe import _compact

    calls = []

    def source(size):
        calls.append(size)
        return bytes([len(calls)]) * size

    monkeypatch.setattr(random_numbers, 'urandom', source)
    with veyl_tfhe.Context(api='CPU') as ctx:
        key, cloud = ctx.make_key_pair(
            security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
            keyswitch_decomp_length=6, compact=True)
        assert calls.count(32) == 2
        for index, size in enumerate(calls, 1):
            if size == 32:
                assert bytes([index]) * size in cloud.dumps()
        calls.clear()
        bits = ctx.encrypt(key, [1, 0], compact=True)
        numbers = ctx.encrypt_integer(key, 1, 3, allow_unaudited_params=True, compact=True)
        assert calls == [32, 8, 8, 32, 16, 16]
        assert bytes([1]) * 32 in bits.dumps() and bytes([4]) * 32 in numbers.dumps()
        assert bits.expand(ctx) == bits.expand(ctx)
        assert len(calls) == 6

        def fail(size):
            if size != 32:
                raise OSError("no entropy")
            return source(size)

        monkeypatch.setattr(random_numbers, 'urandom', fail)
        with pytest.raises(OSError, match='entropy'):
            ctx.encrypt(key, [1, 0], compact=True)
        monkeypatch.setattr(random_numbers, 'urandom', source)
        monkeypatch.setattr(_compact, 'getpid', iter([1, 2, 2, 2]).__next__)
        with pytest.raises(RuntimeError, match='Process changed'):
            ctx.encrypt(key, [1, 0], compact=True)
        retry = ctx.encrypt(key, [1, 0], compact=True)
        assert calls[6:] == [32, 32, 8, 8, 32, 8, 8]
        assert bytes([11]) * 32 in retry.dumps()
        assert not any(bytes([i]) * 32 in retry.dumps() for i in (7, 8))
