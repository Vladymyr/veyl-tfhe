import io
import json
import os
import pickle
import stat
import warnings
from types import SimpleNamespace

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import api_low_level, integer, random_numbers
from veyl_tfhe.lwe import LweKey, lwe_decrypt
from veyl_tfhe.parameter_tuning import SECURITY_PROFILES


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


def test_save_private_creates_exclusive_0600_file_and_round_trips(tmp_path, monkeypatch):
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key(
            security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
            keyswitch_decomp_length=6)
        calls = []
        real_open = os.open

        def spy_open(path, flags, mode=0o777, *args, **kwargs):
            calls.append((path, flags, mode))
            return real_open(path, flags, mode, *args, **kwargs)

        monkeypatch.setattr(os, 'open', spy_open)
        path_obj = tmp_path / 'secret-path.bin'
        path_str = str(tmp_path / 'secret-str.bin')
        old_umask = os.umask(0) if os.name == 'posix' else None
        try:
            secret_key.save_private(path_obj)
            secret_key.save_private(path_str)
        finally:
            if old_umask is not None:
                os.umask(old_umask)

        assert len(calls) == 2
        expected_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, 'O_NOFOLLOW'):
            expected_flags |= os.O_NOFOLLOW
        for _, flags, mode in calls:
            assert flags & expected_flags == expected_flags
            assert mode == 0o600
        for saved in (path_obj, tmp_path / 'secret-str.bin'):
            if os.name == 'posix':
                assert stat.S_IMODE(saved.stat().st_mode) == 0o600
            with saved.open('rb') as stream:
                assert ctx.load_secret_key(stream) == secret_key


def test_save_private_refuses_overwrite_and_symlinks(tmp_path):
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key(
            security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
            keyswitch_decomp_length=6)
    existing = tmp_path / 'existing.bin'
    existing.write_bytes(b'keep')
    with pytest.raises(FileExistsError):
        secret_key.save_private(existing)
    assert existing.read_bytes() == b'keep'

    target_link = tmp_path / 'to-existing.bin'
    dangling_link = tmp_path / 'dangling.bin'
    missing_target = tmp_path / 'never-created.bin'
    try:
        os.symlink(existing, target_link)
        os.symlink(missing_target, dangling_link)
    except (AttributeError, NotImplementedError, OSError):
        pytest.skip('symlinks unavailable')

    with pytest.raises(OSError):
        secret_key.save_private(target_link)
    assert existing.read_bytes() == b'keep'
    with pytest.raises(OSError):
        secret_key.save_private(dangling_link)
    assert not missing_target.exists()


def test_save_private_cleans_up_partial_file_on_failure(tmp_path, monkeypatch):
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key(
            security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
            keyswitch_decomp_length=6)

    def broken_dump(stream):
        stream.write(b'partial')
        stream.flush()
        raise OSError('disk full')

    monkeypatch.setattr(secret_key, 'dump', broken_dump)
    failed = tmp_path / 'partial.bin'
    with pytest.raises(OSError, match='disk full'):
        secret_key.save_private(failed)
    assert not failed.exists()

    closed = []
    real_close = os.close

    def spy_close(fd):
        closed.append(fd)
        return real_close(fd)

    monkeypatch.setattr(os, 'close', spy_close)
    monkeypatch.setattr(os, 'fdopen', lambda fd, mode: (_ for _ in ()).throw(OSError('fdopen failed')))
    failed_fdopen = tmp_path / 'fdopen.bin'
    with pytest.raises(OSError, match='fdopen failed'):
        secret_key.save_private(failed_fdopen)
    assert len(closed) == 1
    assert not failed_fdopen.exists()


def test_eligibility_example_saves_private_secret_and_inputs(tmp_path):
    from examples import encrypted_eligibility

    client_dir = tmp_path / 'client'
    evaluator_dir = tmp_path / 'evaluator'
    encrypted_eligibility.prepare(client_dir, evaluator_dir, degree=64, security_profile='research')

    secret_path = client_dir / 'secret.bin'
    inputs_path = client_dir / 'inputs.json'
    assert secret_path.is_file() and inputs_path.is_file()
    if os.name == 'posix':
        assert stat.S_IMODE(secret_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(inputs_path.stat().st_mode) == 0o600
    with veyl_tfhe.Context(api='CPU') as ctx:
        with secret_path.open('rb') as stream:
            loaded_key = ctx.load_secret_key(stream)
        assert loaded_key.params.tgsw_params.tlwe_params.polynomial_degree == 64
    assert len(json.loads(inputs_path.read_text(encoding='utf-8'))) == 8

    with pytest.raises(FileExistsError):
        encrypted_eligibility.prepare(client_dir, evaluator_dir, degree=64, security_profile='research')
    with pytest.raises(FileExistsError):
        encrypted_eligibility._write_private_text(inputs_path, 'overwrite')
    assert len(json.loads(inputs_path.read_text(encoding='utf-8'))) == 8


@pytest.mark.parametrize('bad_value', [-2**31, -1, 2, 2**31 - 1])
def test_lwe_key_load_rejects_nonbinary_values_before_device_transfer(bad_value):
    params = veyl_tfhe.VeylParameters(
        security_profile=None, lwe_dimension=8, tlwe_polynomial_degree=64,
        keyswitch_decomp_length=6)
    bad_key = numpy.array([0, 1, 0, bad_value, 1, 0, 1, 0], dtype=numpy.int32)
    lwe_data = pickle.dumps(params.in_out_params) + pickle.dumps(bad_key)
    secret_data = pickle.dumps(params) + lwe_data

    class RejectTransferThread:
        def to_device(self, array):
            pytest.fail('unexpected device transfer for nonbinary key')

    with pytest.raises(ValueError, match='binary') as lwe_exc:
        LweKey.load(io.BytesIO(lwe_data), RejectTransferThread())
    assert str(bad_value) not in str(lwe_exc.value)

    with pytest.raises(ValueError, match='binary') as sk_exc:
        veyl_tfhe.VeylSecretKey.loads(secret_data, RejectTransferThread())
    assert str(bad_value) not in str(sk_exc.value)


@pytest.mark.parametrize('values', [
    [0] * 8,
    [1] * 8,
    [0, 1, 1, 0, 1, 0, 0, 1],
])
def test_lwe_key_load_accepts_binary_values(values):
    params = veyl_tfhe.VeylParameters(
        security_profile=None, lwe_dimension=8, tlwe_polynomial_degree=64,
        keyswitch_decomp_length=6)
    raw = numpy.array(values, dtype=numpy.int32)
    data = pickle.dumps(params) + pickle.dumps(params.in_out_params) + pickle.dumps(raw)
    with veyl_tfhe.Context(api='CPU') as ctx:
        loaded = ctx.load_secret_key(data)
    numpy.testing.assert_array_equal(loaded.lwe_key.key, raw)


@pytest.mark.parametrize('profile', list(SECURITY_PROFILES))
def test_insecure_rng_warning_for_named_profiles_and_matching_params(profile):
    assert issubclass(veyl_tfhe.InsecureRNGWarning, UserWarning)
    det = veyl_tfhe.DeterministicRNG(7)
    with veyl_tfhe.Context(api='CPU', rng=det) as ctx:
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match=profile):
            key = ctx.make_secret_key(security_profile=profile)
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match=profile):
            ctx.encrypt(key, [True, False])

        # Equivalent parameters constructed with security_profile=None or reloaded from bytes still warn.
        explicit = veyl_tfhe.VeylParameters(security_profile=None, **SECURITY_PROFILES[profile])
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match=profile):
            veyl_tfhe.VeylSecretKey.from_rng(ctx.thread, explicit, det)
        reloaded = ctx.load_secret_key(key.dumps())
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match=profile):
            veyl_tfhe.encrypt(ctx.thread, det, reloaded, [True])


def test_insecure_rng_warning_covers_keygen_cloud_and_integer_encryption(monkeypatch):
    class SubDeterministicRNG(veyl_tfhe.DeterministicRNG):
        pass

    with veyl_tfhe.Context(api='CPU', rng=SubDeterministicRNG(11)) as ctx:
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            key = ctx.make_secret_key(security_profile='integer-128')
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            ctx.encrypt_integer(key, [3, 5], bit_width=4)
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            integer.encrypt_signed_bits(ctx.thread, ctx.rng, key, [True, False])
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            integer.encrypt_integer(ctx.thread, ctx.rng, key, [-2, 1], 4, signed=True)
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            integer.encrypt_signed_uint(ctx.thread, ctx.rng, key, [0, 7], 4)

        # Turning the warning into an error stops key generation before heavy work.
        def unexpected(*args, **kwargs):
            pytest.fail('unexpected key generation after InsecureRNGWarning error')

        monkeypatch.setattr(api_low_level.TGswKey, 'from_rng', unexpected)
        with warnings.catch_warnings():
            warnings.simplefilter('error', veyl_tfhe.InsecureRNGWarning)
            with pytest.raises(veyl_tfhe.InsecureRNGWarning):
                ctx.make_cloud_key(key)
            with pytest.raises(veyl_tfhe.InsecureRNGWarning):
                veyl_tfhe.VeylCloudKey.from_rng(ctx.thread, key.params, ctx.rng, key)
            with pytest.raises(veyl_tfhe.InsecureRNGWarning):
                veyl_tfhe.make_key_pair(ctx.thread, ctx.rng, security_profile='balanced-128')
            with pytest.raises(veyl_tfhe.InsecureRNGWarning):
                ctx.make_key_pair(security_profile='balanced-128')

        # Stubbing cloud-key internals verifies warning emission when not raised as error.
        monkeypatch.setattr(
            api_low_level.TGswKey, 'from_rng',
            lambda thr, params, rng: SimpleNamespace(
                tlwe_key=SimpleNamespace(key=SimpleNamespace(coeffs=numpy.zeros(1, numpy.int32)))))
        monkeypatch.setattr(api_low_level.BootstrapKey, 'from_rng', lambda *a, **kw: object())
        monkeypatch.setattr(api_low_level.LweKeyswitchKey, 'from_tgsw_key', lambda *a, **kw: object())
        with pytest.warns(veyl_tfhe.InsecureRNGWarning, match='integer-128'):
            veyl_tfhe.VeylCloudKey.from_rng(ctx.thread, key.params, ctx.rng, key)


def test_insecure_rng_warning_filterable_silent_for_secure_or_research_and_reproducible(monkeypatch):
    # Filterable with standard warnings filters and keeps DeterministicRNG reproducible.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('ignore', veyl_tfhe.InsecureRNGWarning)
        with veyl_tfhe.Context(api='CPU', rng=veyl_tfhe.DeterministicRNG(31)) as c1, \
                veyl_tfhe.Context(api='CPU', rng=veyl_tfhe.DeterministicRNG(31)) as c2:
            k1 = c1.make_secret_key(security_profile='integer-128')
            k2 = c2.make_secret_key(security_profile='integer-128')
            b1 = c1.encrypt(k1, [True, False, True])
            b2 = c2.encrypt(k2, [True, False, True])
            i1 = c1.encrypt_integer(k1, [4, 9], 4)
            i2 = c2.encrypt_integer(k2, [4, 9], 4)
    assert caught == []
    assert k1 == k2
    assert b1 == b2
    assert i1.data == i2.data

    # Silent for SecureRNG on named profiles and for DeterministicRNG on non-profile parameters.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with veyl_tfhe.Context(api='CPU') as secure_ctx:
            secure_key = secure_ctx.make_secret_key(security_profile='integer-128')
            secure_ctx.encrypt(secure_key, [True])
            secure_ctx.encrypt_integer(secure_key, [2], 4)
            integer.encrypt_signed_bits(secure_ctx.thread, secure_ctx.rng, secure_key, [True])
            integer.encrypt_signed_uint(secure_ctx.thread, secure_ctx.rng, secure_key, [2], 4)
        with veyl_tfhe.Context(api='CPU', rng=veyl_tfhe.DeterministicRNG(5)) as det_ctx:
            small = dict(
                security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
                keyswitch_decomp_length=6)
            small_key, _ = det_ctx.make_key_pair(**small)
            det_ctx.encrypt(small_key, [True, False])
            det_ctx.encrypt_integer(small_key, [3], 4, allow_unaudited_params=True)
            integer.encrypt_signed_bits(det_ctx.thread, det_ctx.rng, small_key, [True])
            integer.encrypt_signed_uint(det_ctx.thread, det_ctx.rng, small_key, [3], 4)
            research_key = det_ctx.make_secret_key(security_profile=None)
            det_ctx.encrypt(research_key, [False])
    assert not [w for w in caught if issubclass(w.category, veyl_tfhe.InsecureRNGWarning)]
