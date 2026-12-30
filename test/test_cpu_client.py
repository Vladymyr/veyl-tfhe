from concurrent.futures import ThreadPoolExecutor
import copy
from decimal import Decimal
from fractions import Fraction
import io
import pickle
import threading
import time
import tracemalloc

import numpy
import pytest

import veyl_tfhe
from veyl_tfhe import integer, lwe, random_numbers
from veyl_tfhe.api_high_level import _check_gate_inputs
from veyl_tfhe.api_low_level import _require_key
from veyl_tfhe.bootstrap import _BOOTSTRAP_KEY_FORMAT_MARKER, BootstrapKey
from veyl_tfhe.cpu_client import binary_key_multiplier
from veyl_tfhe.lwe import LweKey, LweKeyswitchKey
from veyl_tfhe.tgsw import TGswKey


# Small and without any security. Only for fast tests.
_SMALL = dict(
    security_profile=None, lwe_dimension=20, tlwe_polynomial_degree=64,
    bootstrap_decomp_length=2, bootstrap_log2_base=8, keyswitch_decomp_length=6)


def _exact_product(coeffs, key):
    """Multiply modulo X^N + 1 with int64, which holds every sum, and reduce to int32."""
    degree = len(key)
    full = numpy.append(numpy.convolve(coeffs.astype(numpy.int64), key.astype(numpy.int64)), 0)
    return (full[:degree] - full[degree:]).astype(numpy.uint32).view(numpy.int32)


def _torus_error(values):
    """Signed distance to zero of integers modulo 2^32, in torus units."""
    return numpy.asarray(values).astype(numpy.uint32).view(numpy.int32) / 2**32


@pytest.fixture
def context():
    with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(5), api='CPU') as ctx:
        yield ctx


@pytest.mark.parametrize('degree', [2, 64, 1024])
def test_binary_key_multiplier_is_exact(degree):
    rng = numpy.random.RandomState(degree)
    coeffs = rng.randint(-2**31, 2**31, (6, 2, degree), dtype=numpy.int32)
    for row, value in enumerate((-2**31, 2**31 - 1, 0x7fff8000, 0x8000)):
        coeffs[row] = value
    key = rng.randint(0, 2, (2, degree), dtype=numpy.int32)
    key[1] = 1
    products = binary_key_multiplier(key)(coeffs).astype(numpy.uint32).view(numpy.int32)
    expected = [[_exact_product(poly, key[i]) for i, poly in enumerate(row)] for row in coeffs]
    numpy.testing.assert_array_equal(products, expected)


@pytest.mark.parametrize('shape', [
    (64,), (1, 64), (2, 64), (0, 2, 64), (8, 2, 64), (9, 2, 64), (17, 1, 64), (33, 3, 2, 64), (17, 3, 1, 64)])
def test_binary_key_multiplier_broadcasts(shape):
    rng = numpy.random.RandomState(5)
    coeffs = rng.randint(-2**31, 2**31, shape, dtype=numpy.int32)
    key = rng.randint(0, 2, (2, 64), dtype=numpy.int32)
    products = binary_key_multiplier(key)(coeffs)
    left, right = numpy.broadcast_arrays(coeffs, key)
    assert products.shape == left.shape
    for index in numpy.ndindex(left.shape[:-1]):
        numpy.testing.assert_array_equal(
            products[index].astype(numpy.uint32).view(numpy.int32), _exact_product(left[index], right[index]))


def test_key_generation_memory():
    with veyl_tfhe.Context(api='CPU') as ctx:
        ctx.make_key_pair(**_SMALL)  # imports
        tracemalloc.start()
        try:
            keys = ctx.make_key_pair(security_profile=None)  # held for the size
            size, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    del keys
    assert peak < 2 * size


@pytest.mark.parametrize('mask_size', [1, 2])
def test_cloud_key_encrypts_the_secret_key(mask_size):
    params = veyl_tfhe.VeylParameters(tlwe_mask_size=mask_size, **_SMALL)
    tgsw_params = params.tgsw_params
    rng = veyl_tfhe.DeterministicRNG(11)
    thread = veyl_tfhe.CpuThread()
    lwe_key = LweKey.from_rng(thread, params.in_out_params, rng)
    ring_key = TGswKey.from_rng(thread, tgsw_params, rng)
    ring_bits = ring_key.tlwe_key.key.coeffs

    # Body minus mask times ring key leaves the message and the noise.
    samples = BootstrapKey.from_rng(thread, rng, lwe_key, ring_key).tgsw.storage
    messages = numpy.zeros(samples.shape, numpy.int64)
    for level, power in enumerate(tgsw_params.base_powers):
        for i in range(mask_size + 1):
            messages[:, i, level, i, 0] = lwe_key.key * int(power)
    without_message = (samples - messages).astype(numpy.uint32).view(numpy.int32)
    phases = without_message[..., mask_size, :].astype(numpy.int64)
    for index in numpy.ndindex(phases.shape[:-1]):
        for i in range(mask_size):
            phases[index] -= _exact_product(without_message[index][i], ring_bits[i])
    noise = _torus_error(phases)
    assert numpy.std(noise) == pytest.approx(tgsw_params.tlwe_params.min_noise, rel=0.1)

    switch = LweKeyswitchKey.from_tgsw_key(
        thread, rng, params.ks_decomp_length, lwe_key, ring_key).lwe
    levels = 2**(31 - numpy.arange(params.ks_decomp_length, dtype=numpy.int64))
    phases = switch.b - switch.a.astype(numpy.int64) @ lwe_key.key.astype(numpy.int64)
    noise = _torus_error(phases - ring_bits.ravel()[:, None] * levels)
    assert numpy.std(noise) == pytest.approx(params.in_out_params.min_noise, rel=0.15)


@pytest.mark.parametrize('shape', [(), (0,), (1,), (3, 5)])
def test_encrypt_save_load_decrypt(context, shape):
    message = numpy.random.RandomState(1).randint(0, 2, shape).astype(bool)
    secret_key = context.load_secret_key(context.make_secret_key(**_SMALL).dumps())
    ciphertext = context.load_ciphertext(context.encrypt(secret_key, message).dumps())
    result = context.decrypt(secret_key, ciphertext)
    assert result.shape == shape
    numpy.testing.assert_array_equal(result, message)


@pytest.mark.parametrize('shape', [(), (0,), (1,), (3,), (300,), (2, 0), (5, 60), (2, 3, 50)])
def test_mask_key_product_is_exact(shape):
    width = 33
    rng = numpy.random.RandomState(4)
    masks = rng.randint(-2**31, 2**31, shape + (width,), dtype=numpy.int32)
    masks[..., :3] = -2**31, 2**31 - 1, -1
    params = lwe.LweParams(width, 1e-5, 0.1)
    strided = numpy.repeat(masks, 2, axis=-1)[..., ::2]
    for bits in (numpy.zeros(width), numpy.ones(width), rng.randint(0, 2, width)):
        key = LweKey(params, bits.astype(numpy.int32))
        expected = (masks.astype(numpy.int64) @ key.key.astype(numpy.int64)).astype(numpy.uint32)
        for values in (masks, strided, numpy.asfortranarray(masks)):
            product = lwe._mask_key_product(values, key)
            assert isinstance(product, numpy.ndarray)
            assert product.shape == shape and product.dtype == numpy.int32
            numpy.testing.assert_array_equal(product.view(numpy.uint32), expected)


def test_large_secure_encryption_bounds_the_masks(monkeypatch):
    drawn = []

    def source(size):
        drawn.append(size)
        return numpy.random.RandomState(size).bytes(size)

    with veyl_tfhe.Context(api='CPU') as ctx:
        key = ctx.make_secret_key(**{**_SMALL, 'lwe_dimension': 500})
        bits = numpy.random.RandomState(6).randint(0, 2, (3, 1500)).astype(bool)
        monkeypatch.setattr(random_numbers, 'urandom', source)
        ciphertext = ctx.encrypt(key, bits)
        numpy.testing.assert_array_equal(ctx.decrypt(key, ciphertext), bits)
    # Two 64-bit words for each pair of noise samples, then the masks.
    noise, masks = 8 * bits.size, 4 * bits.size * 500
    assert sum(drawn) == noise + masks
    assert max(drawn) <= lwe._CPU_CRYPT_CHUNK_BYTES // 2


@pytest.mark.parametrize('custom', [False, True])
def test_large_encryption_keeps_the_draws_of_other_generators(custom):
    class Custom(veyl_tfhe.SecureRNG):
        def __init__(self):
            self.source, self.calls = veyl_tfhe.DeterministicRNG(8), []

        def uniform_bool(self, shape):
            return self.source.uniform_bool(shape)

        def uniform_torus32(self, shape):
            self.calls.append(shape)
            return self.source.uniform_torus32(shape)

        def gauss(self, shape, std_dev):
            return self.source.gauss(shape, std_dev)

    params = veyl_tfhe.VeylParameters(**{**_SMALL, 'lwe_dimension': 500}).in_out_params
    thread, reference = veyl_tfhe.CpuThread(), veyl_tfhe.DeterministicRNG(8)
    key = LweKey(params, numpy.random.RandomState(1).randint(0, 2, 500, dtype=numpy.int32))
    rng = Custom() if custom else veyl_tfhe.DeterministicRNG(8)
    result = veyl_tfhe.LweSampleArray.empty(thread, params, (4500,))
    lwe.lwe_encrypt(thread, rng, result, numpy.zeros(4500, numpy.int32), params.min_noise, key)
    reference.gauss((4500,), params.min_noise)
    numpy.testing.assert_array_equal(result.a, reference.uniform_torus32((4500, 500)))
    if custom:
        assert rng.calls == [(4500, 500)]


def test_ciphertext_views_and_assignment(context):
    message = numpy.array([[True, False, True], [False, False, True]])
    secret_key = context.make_secret_key(**_SMALL)
    ciphertext = context.encrypt(secret_key, message)

    def decrypt(sample):
        return context.decrypt(secret_key, context.load_ciphertext(sample.dumps())).tolist()

    assert decrypt(ciphertext[0, 2]) is True
    assert decrypt(ciphertext[:, 2]) == [True, True]
    assert decrypt(ciphertext[..., 0]) == [True, False]
    assert decrypt(veyl_tfhe.concatenate([ciphertext, ciphertext[:1]])) == (
        message.tolist() + message[:1].tolist())
    ciphertext[1, 0][...] = ciphertext[0, 0]
    ciphertext.roll(1)
    assert decrypt(ciphertext) == [[True, True, False], [True, True, False]]


@pytest.mark.parametrize('device', ['cpu', pytest.param('gpu', marks=pytest.mark.gpu)])
def test_overlapping_assignment_and_concatenation(context, device):
    ctx = context if device == 'cpu' else veyl_tfhe.Context()
    secret_key = ctx.make_secret_key(**_SMALL)
    bits = numpy.random.RandomState(2).randint(0, 2, 5000).astype(bool)
    for update, expected in [
            (lambda x: x.__setitem__(slice(1, None), x[:-1]), numpy.r_[bits[0], bits[:-1]]),
            (lambda x: x.__setitem__(slice(None, -1), x[1:]), numpy.r_[bits[1:], bits[-1]]),
            (lambda x: veyl_tfhe.concatenate([x[2000:], x[:2000]], out=x), numpy.roll(bits, -2000))]:
        ciphertext = ctx.encrypt(secret_key, bits)
        update(ciphertext)
        numpy.testing.assert_array_equal(ctx.decrypt(secret_key, ciphertext), expected)


@pytest.mark.parametrize('value', [
    'False', b'0', ['0'], None, {True: 1}, {True}, (x for x in [True]), numpy.array([None, True]),
    numpy.timedelta64(1, 'D'), numpy.array([numpy.timedelta64(1, 'D')], dtype=object)])
def test_encryption_rejects_other_values(context, value):
    secret_key = context.make_secret_key(**_SMALL)
    with pytest.raises(TypeError, match='plaintext booleans'):
        context.encrypt(secret_key, value)
    with pytest.raises(TypeError, match='plaintext booleans'):
        integer.encrypt_signed_bits(context.thread, context.rng, secret_key, value)


def test_encryption_rejects_ciphertexts(context):
    secret_key = context.make_secret_key(**_SMALL)
    bit = context.encrypt(secret_key, False)
    for value in (bit, [bit], integer.BitArray.from_boolean_ciphertext(bit, l1_norm=1)):
        with pytest.raises(TypeError, match='plaintext values on the host'):
            context.encrypt(secret_key, value)
        with pytest.raises(TypeError, match='plaintext values on the host'):
            integer.encrypt_signed_bits(context.thread, context.rng, secret_key, value)


@pytest.mark.parametrize('value', [
    [1, 0.0, 2], numpy.array([1, 0, 2], dtype=numpy.uint8), [1j, 0, 1],
    numpy.array([True, Decimal(0), Fraction(1, 2)], dtype=object)])
def test_encryption_accepts_numbers(context, value):
    secret_key = context.make_secret_key(**_SMALL)
    assert context.decrypt(secret_key, context.encrypt(secret_key, value)).tolist() == [True, False, True]


def test_encrypted_integers(context):
    secret_key = context.make_secret_key(**_SMALL)
    values = numpy.array([[0, 255], [17, 128]])
    encrypted = integer.encrypt_signed_uint(
        context.thread, context.rng, secret_key, values, bit_width=8)
    loaded = context.load_integer(encrypted.dumps())
    numpy.testing.assert_array_equal(
        integer.decrypt_signed_uint(context.thread, secret_key, loaded), values)


@pytest.mark.parametrize('api', ['CPU', pytest.param('NVIDIA', marks=pytest.mark.gpu)])
def test_signed_integers(api):
    with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(5), api=api) as ctx:
        secret_key = ctx.make_secret_key(security_profile='integer-128')
        for width in (1, 8, 64):
            low = -1 << (width - 1)
            values = [low, -1, 0, -low - 1]
            for encrypted in (
                    ctx.encrypt_integer(secret_key, values, width, signed=True),
                    integer.encrypt_integer(ctx.thread, ctx.rng, secret_key, values, width,
                                            signed=True, encoding='boolean')):
                loaded = ctx.load_integer(encrypted.dumps())
                assert loaded == encrypted and loaded.signed
                joined = veyl_tfhe.concatenate([loaded[2:], loaded[:2], loaded[:0]])
                for decrypted in (ctx.decrypt_integer(secret_key, joined),
                                  integer.decrypt_integer(ctx.thread, secret_key, joined)):
                    assert decrypted.dtype == numpy.int64
                    assert decrypted.tolist() == values[2:] + values[:2]
        assert 'bit_width=64, signed=True' in repr(joined)
        with pytest.raises(ValueError, match=r'\[-2\*\*7, 2\*\*7\)'):
            ctx.encrypt_integer(secret_key, [128], 8, signed=True)
        with pytest.raises(ValueError, match='signed must be'):
            ctx.encrypt_integer(secret_key, [1], 8, signed=1)


def test_cloud_key_file(context):
    _, cloud_key = context.make_key_pair(**_SMALL)
    data = cloud_key.dumps()
    assert context.load_cloud_key(data) == cloud_key

    other = veyl_tfhe.VeylParameters(**{**_SMALL, 'lwe_dimension': 21})
    params_size = len(pickle.dumps(cloud_key.params))
    with pytest.raises(ValueError, match='does not match'):
        context.load_cloud_key(pickle.dumps(other) + data[params_size:])

    for name, value in (('base_powers', 0 * cloud_key.params.tgsw_params.base_powers),
                        ('tlwe_params', None)):
        damaged = context.load_cloud_key(data)
        setattr(damaged.bootstrap_key.tgsw.params, name, value)
        with pytest.raises(ValueError, match='bootstrap key|TGswParams'):
            context.load_cloud_key(damaged.dumps())

    noisy = context.load_cloud_key(data)
    noisy.keyswitch_key.lwe.params.min_noise *= 2
    with pytest.raises(ValueError, match='key-switch key does not match'):
        context.load_cloud_key(noisy.dumps())

    gpu_key = b''.join(pickle.dumps(item) for item in (
        cloud_key.params, cloud_key.params.in_out_params, _BOOTSTRAP_KEY_FORMAT_MARKER + ('nvidia',)))
    with pytest.raises(ValueError, match='made on a GPU'):
        context.load_cloud_key(gpu_key)


def test_evaluation_needs_a_gpu(context):
    _, cloud_key = context.make_key_pair(**_SMALL)
    with pytest.raises(ValueError, match='only be evaluated on an NVIDIA GPU'):
        context.make_virtual_machine(cloud_key)
    with pytest.raises(ValueError, match='only be evaluated on an NVIDIA GPU'):
        context.make_integer_evaluator(cloud_key)


def test_wait_without_a_gpu():
    with veyl_tfhe.Context(api='CPU') as ctx:
        ctx.wait_current_stream()
    with pytest.raises(RuntimeError, match='closed'):
        ctx.wait_current_stream()


def test_context_integers(context):
    secret_key = context.make_secret_key(security_profile='integer-128')
    values = numpy.array([[0, 255], [17, 128]])
    encrypted = context.load_integer(context.encrypt_integer(secret_key, values, bit_width=8).dumps())
    numpy.testing.assert_array_equal(context.decrypt_integer(secret_key, encrypted), values)
    with pytest.raises(ValueError, match='use decrypt_integer'):
        context.decrypt(secret_key, encrypted)

    bits = integer.encrypt_signed_bits(context.thread, context.rng, secret_key, [True, False])
    assert context.decrypt(secret_key, bits).tolist() == [True, False]
    assert context.decrypt(secret_key, context.load_integer(bits.dumps())).tolist() == [True, False]
    assert bits.to_lwe() is bits.data
    with pytest.raises(ValueError, match="Boolean gates require Boolean encoding"):
        bits.to_lwe(require_boolean=True)
    raw_bool = context.encrypt(secret_key, [True, False])
    bool_bits = integer.BitArray.from_boolean_ciphertext(raw_bool, l1_norm=1)
    assert bool_bits.to_lwe(require_boolean=True) is raw_bool
    for ciphertext in (bits, bits.to_lwe()):
        with pytest.raises(ValueError, match='use decrypt for encrypted bits'):
            context.decrypt_integer(secret_key, ciphertext)

    with pytest.raises(ValueError, match='signed=True with sufficient width'):
        context.encrypt_integer(secret_key, [-1], 8)
    with pytest.raises(ValueError, match=r'^values must be in \[0, 2\*\*8\)$'):
        context.encrypt_integer(secret_key, [256], 8)

    other_key = context.make_secret_key(**_SMALL)
    with pytest.raises(ValueError, match="make_key_pair\\(security_profile='integer-128'\\)"):
        context.encrypt_integer(other_key, [1], 8)
    encrypted = context.encrypt_integer(other_key, [1], 8, allow_unaudited_params=True)
    assert context.decrypt_integer(other_key, encrypted).tolist() == [1]
    context.close()
    for call in (lambda: context.encrypt_integer(secret_key, [1], 8),
                 lambda: context.decrypt_integer(secret_key, encrypted)):
        with pytest.raises(RuntimeError, match='closed'):
            call()


def test_errors_name_the_mistake(context, tmp_path):
    secret_key, cloud_key = context.make_key_pair(**_SMALL)
    ciphertext = context.encrypt(secret_key, [True])
    integers = integer.encrypt_signed_uint(context.thread, context.rng, secret_key, [3], 4)
    for call in (lambda: context.encrypt(cloud_key, [True]), lambda: context.decrypt(cloud_key, ciphertext),
                 lambda: context.make_cloud_key(cloud_key),
                 lambda: context.encrypt_integer(cloud_key, [1], 8),
                 lambda: context.decrypt_integer(cloud_key, integers)):
        with pytest.raises(TypeError, match='Expected a VeylSecretKey, got VeylCloudKey'):
            call()
    with pytest.raises(TypeError, match='Expected a VeylSecretKey, got LweSampleArray'):
        context.decrypt(ciphertext, secret_key)
    for loader, data, message in [
            (context.load_secret_key, cloud_key, 'does not contain a valid secret key'),
            (context.load_cloud_key, secret_key, 'contains a secret key'),
            (context.load_ciphertext, secret_key, 'load_secret_key'),
            (context.load_ciphertext, integers, 'load_integer'),
            (context.load_integer, ciphertext, 'load_ciphertext')]:
        with pytest.raises(ValueError, match=message):
            loader(data.dumps())
    for loader in (context.load_secret_key, context.load_cloud_key,
                   context.load_ciphertext, context.load_integer):
        for path in ('key.bin', tmp_path / 'key.bin'):
            with pytest.raises(TypeError, match=r"open\(path, 'rb'\)"):
                loader(path)
    for source in (bytearray, memoryview, io.BytesIO):
        assert context.load_ciphertext(source(ciphertext.dumps())) == ciphertext


def test_repr_and_integer_indexing(context):
    secret_key, cloud_key = context.make_key_pair(**_SMALL)
    ciphertext = context.encrypt(secret_key, [True, False])
    assert repr(ciphertext) == "LweSampleArray(shape=(2,), lwe_dimension=20, device='CPU')"
    assert repr(secret_key) == 'VeylSecretKey(lwe_dimension=20, polynomial_degree=64)'
    assert repr(cloud_key) == 'VeylCloudKey(lwe_dimension=20, polynomial_degree=64)'
    values = numpy.arange(12).reshape(3, 4)
    encrypted = integer.encrypt_signed_uint(context.thread, context.rng, secret_key, values, 4)
    assert repr(encrypted) == "BitArray(batch_shape=(3, 4), bit_width=4, encoding='signed', l1_norm=1)"
    for index in (0, (1, 2), slice(1, None), (..., 0), (slice(None), [0, 3]), values > 5):
        numpy.testing.assert_array_equal(
            integer.decrypt_signed_uint(context.thread, secret_key, encrypted[index]), values[index])
    with pytest.raises(IndexError):
        encrypted[0, 0, 0]
    evaluator = integer.PlaintextSignedEvaluator()
    numpy.testing.assert_array_equal(
        evaluator.decrypt_uint(evaluator.encrypt_uint(values, 4)[1, 2]), values[1, 2])
    assert evaluator.decrypt_bits(evaluator.encrypt_bits([True, False])[1]).tolist() is False


def test_cpu_context_rejects_a_device():
    with pytest.raises(ValueError, match='does not use a GPU'):
        veyl_tfhe.Context(api='CPU', device_id=object())


@pytest.mark.gpu
@pytest.mark.parametrize('params', [
    dict(security_profile='balanced-128'),
    dict(security_profile='integer-128'),
    dict(security_profile=None, tlwe_mask_size=2),
], ids=['balanced-128', 'integer-128', 'two-masks'])
def test_same_keys_and_ciphertexts_as_the_gpu(params):
    lhs, rhs = numpy.array([[0, 0, 1, 1], [0, 1, 0, 1]], bool)
    files = {}
    for api in ('CPU', 'NVIDIA'):
        with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(3), api=api) as ctx:
            secret_key, cloud_key = ctx.make_key_pair(**params)
            files[api] = [secret_key.dumps(), cloud_key.dumps()] + [
                ctx.encrypt(secret_key, message).dumps() for message in (lhs, rhs)]
    cpu, gpu = files['CPU'], files['NVIDIA']
    assert cpu[0] == gpu[0] and cpu[2:] == gpu[2:]

    with veyl_tfhe.Context() as ctx:
        cloud_key = ctx.load_cloud_key(cpu[1])
        assert cloud_key == ctx.load_cloud_key(gpu[1])
        result = ctx.make_virtual_machine(cloud_key).gate_nand(
            *(ctx.load_ciphertext(data) for data in cpu[2:])).dumps()
    with veyl_tfhe.Context(api='CPU') as ctx:
        with pytest.raises(ValueError, match="cannot be loaded with api='CPU'"):
            ctx.load_cloud_key(gpu[1])
        numpy.testing.assert_array_equal(
            ctx.decrypt(ctx.load_secret_key(cpu[0]), ctx.load_ciphertext(result)), ~(lhs & rhs))


@pytest.mark.gpu
def test_cpu_objects_must_be_loaded_on_the_gpu(context):
    secret_key, cloud_key = context.make_key_pair(**_SMALL)
    with veyl_tfhe.Context() as gpu:
        with pytest.raises(ValueError, match='must be loaded on the GPU'):
            gpu.make_virtual_machine(cloud_key)
        with pytest.raises(ValueError, match='same context'):
            gpu.encrypt(secret_key, [True])


@pytest.mark.parametrize('k', [1, 2])
def test_compact_cloud_phases_and_resave(k, monkeypatch):
    from veyl_tfhe import _compact
    with veyl_tfhe.Context(api='CPU') as ctx:
        secret = ctx.make_secret_key(tlwe_mask_size=k, **_SMALL)
        secret.lwe_key.key[:] = numpy.arange(20) % 2
        ring = TGswKey.from_rng(ctx.thread, secret.params.tgsw_params, ctx.rng)
        monkeypatch.setattr(TGswKey, 'from_rng', lambda *args: ring)
        monkeypatch.setattr(_compact, '_rand_gaussian_torus32',
                            lambda rng, mu, sigma, shape: numpy.full(shape, -17, numpy.int32))
        raw = _compact.cloud_bytes(ctx.rng, secret)
        cloud = ctx.load_cloud_key(raw)
        assert cloud.params == secret.params
        rows = cloud.bootstrap_key.tgsw.storage
        key = ring.tlwe_key.key.coeffs
        for bit, row, level in numpy.ndindex(rows.shape[:3]):
            sample = rows[bit, row, level]
            phase = sample[k].copy()
            for i in range(k):
                phase -= _exact_product(sample[i], key[i])
            expected = numpy.full(64, -17, numpy.int32)
            power = ring.params.base_powers[level] * secret.lwe_key.key[bit]
            if row == k:
                expected[0:1] += power
            else:
                expected -= key[row] * power
            numpy.testing.assert_array_equal(phase, expected)
        switch = cloud.keyswitch_key.lwe
        phases = switch.b - switch.a @ secret.lwe_key.key
        powers = (1 << numpy.arange(31, 25, -1)).astype(numpy.int32)
        numpy.testing.assert_array_equal(phases, key.reshape(-1, 1) * powers - 17)
        switch.a.fill(0)
        switch.current_variances.fill(0)
        rows.fill(0)
        assert ctx.load_cloud_key(cloud.dumps()) == cloud
        assert len(raw) < len(cloud.dumps())
        assert ctx.load_cloud_key(raw) != cloud


@pytest.mark.parametrize('shape', [(), (0,), (2, 0), (2, 3)])
def test_compact_inputs(shape):
    from veyl_tfhe import _compact
    with veyl_tfhe.Context(api='CPU') as ctx:
        key = ctx.make_secret_key(**_SMALL)
        values = numpy.ones(shape, bool)
        raw = _compact.input_bytes(ctx.rng, key, integer.encode_bits_t32(values, 'boolean'))
        restored = ctx.load_ciphertext(raw)
        numpy.testing.assert_array_equal(ctx.decrypt(key, restored), values)
        assert restored.a.flags.c_contiguous
        assert restored.a.flags.writeable and restored.b.flags.writeable
        for signed in (False, True):
            numbers = values.astype(int) * (-3 if signed else 5)
            bits = integer._split_integers(numbers, 4, signed)
            raw = _compact.input_bytes(ctx.rng, key, integer.encode_bits_t32(bits), signed=signed)
            restored = ctx.load_integer(raw)
            assert restored.shape == shape + (4,)
            assert restored.signed is signed
            numpy.testing.assert_array_equal(ctx.decrypt_integer(key, restored), numbers)


def test_compact_transport_is_an_immutable_snapshot():
    from copy import copy
    with veyl_tfhe.Context(api='CPU') as ctx:
        key, cloud = ctx.make_key_pair(compact=True, **_SMALL)
        bits = ctx.encrypt(key, [1, 0], compact=True)
        numbers = ctx.encrypt_integer(key, [-2, 1], 3, signed=True, allow_unaudited_params=True, compact=True)
        assert bits.shape == (2,) and numbers.shape == (2, 3)
        for obj, loader in [(cloud, ctx.load_cloud_key), (bits, ctx.load_ciphertext),
                            (numbers, ctx.load_integer)]:
            data = obj.dumps()
            other = copy(obj)
            with pytest.raises(AttributeError):
                other._data = b''
            stream = io.BytesIO()
            other.dump(stream)
            assert stream.getvalue() == data
            with pytest.raises(ValueError, match='budget'):
                loader(data, max_bytes=1)
            with pytest.raises(ValueError, match='budget'):
                obj.expand(ctx, max_bytes=1)
            with pytest.raises(ValueError, match='payload'):
                loader(data[:-1])
            assert loader(data).dumps() == obj.expand(ctx).dumps()
        expanded = bits.expand(ctx)
        veyl_tfhe.concatenate([expanded[1:], expanded[:1]], out=expanded)
        numpy.testing.assert_array_equal(ctx.decrypt(key, expanded), [False, True])
        expanded.b.view()[:] = 0
        expanded.roll(1)
        expanded[0] = expanded[1]
        assert ctx.load_ciphertext(expanded.dumps()) == expanded
        numpy.testing.assert_array_equal(ctx.decrypt(key, bits.expand(ctx)), [True, False])
        numpy.testing.assert_array_equal(ctx.decrypt_integer(key, numbers.expand(ctx)), [-2, 1])


@pytest.mark.gpu
@pytest.mark.parametrize('field,k', [('goldilocks', 2), ('crt28', 1)])
def test_compact_gpu_chunks_match_cpu(monkeypatch, field, k):
    import cupy
    from veyl_tfhe.nvidia import tgsw

    monkeypatch.setenv('VEYL_NVIDIA_NTT2048_FIELD', field)
    with veyl_tfhe.Context(api='CPU') as cpu, veyl_tfhe.Context() as gpu:
        key, compact = cpu.make_key_pair(
            security_profile=None, lwe_dimension=5, tlwe_polynomial_degree=2048,
            tlwe_mask_size=k, bootstrap_decomp_length=2, bootstrap_log2_base=10, compact=True)
        full = compact.expand(cpu)
        row_bytes = full.bootstrap_key.tgsw.storage[0].nbytes
        monkeypatch.setattr(tgsw, 'BOOTSTRAP_LOAD_CHUNK_BYTES', 2 * row_bytes)
        pool = cupy.cuda.MemoryPool()
        with cupy.cuda.using_allocator(pool.malloc):
            loaded = compact.expand(gpu)
            assert loaded == gpu.load_cloud_key(full.dumps())
            assert loaded.bootstrap_key.tgsw.ntt_field == field
            loaded.keyswitch_key.lwe.a.fill(0)
            loaded.keyswitch_key.lwe.current_variances.fill(0)
            assert loaded == gpu.load_cloud_key(loaded.dumps())
            for values in (True, [], [[1, 0], [1, 1]]):
                bits = cpu.encrypt(key, values, compact=True)
                assert bits.expand(gpu) == gpu.load_ciphertext(bits.expand(cpu).dumps())


def test_compact_objects_name_expand():
    context = veyl_tfhe.Context(api='CPU')
    secret_key, cloud_key = context.make_key_pair(compact=True, **_SMALL)
    bits = context.encrypt(secret_key, [True], compact=True)
    numbers = context.encrypt_integer(secret_key, [-1], 8, signed=True, allow_unaudited_params=True, compact=True)
    assert numbers.signed and numbers.shape == (1, 8)
    ev = integer.PlaintextSignedEvaluator()
    u = ev.encrypt_integer([1], 8)
    flag = ev.encrypt_bits([True])
    cases = [
        ('CompactCiphertext', lambda: context.decrypt(secret_key, bits)),
        ('CompactInteger', lambda: context.decrypt_integer(secret_key, numbers)),
        ('CompactCiphertext', lambda: context.load_ciphertext(bits)),
        ('CompactCloudKey', lambda: context.load_cloud_key(cloud_key)),
        ('CompactCloudKey', lambda: _require_key(cloud_key, 'bootstrap_key', 'VeylCloudKey')),
        ('CompactCiphertext', lambda: _check_gate_inputs([bits])),
        ('CompactCiphertext', lambda: veyl_tfhe.concatenate([bits, bits])),
        ('CompactInteger', lambda: integer.add(ev, u, numbers)),
        ('CompactInteger', lambda: integer.add(ev, numbers, 1)),
        ('CompactInteger', lambda: integer.add(ev, [numbers], 1)),
        ('CompactInteger', lambda: integer.eq(ev, u, numbers)),
        ('CompactInteger', lambda: integer.eq(ev, [numbers], 1)),
        ('CompactInteger', lambda: integer.select(ev, flag, numbers, 0)),
        ('CompactInteger', lambda: integer.select(ev, flag, [numbers], 0)),
        ('CompactInteger', lambda: integer.min_of(ev, [u, numbers])),
        ('CompactInteger', lambda: integer.sum_of(ev, [u, numbers])),
        ('CompactInteger', lambda: context.encrypt_integer(secret_key, numbers, 8, allow_unaudited_params=True)),
        ('CompactCiphertext', lambda: context.encrypt(secret_key, [bits])),
    ]
    for cls_name, call in cases:
        with pytest.raises(TypeError, match=rf'^{cls_name} is only for transport, call expand\(context\) first$'):
            call()
    for item in (cloud_key, bits, numbers):
        dup = copy.deepcopy(item)
        assert dup == pickle.loads(pickle.dumps(item)) == item
        assert len({item, dup}) == 1
        assert {item: 1}[dup] == 1
        boxed = numpy.array([item], dtype=object)
        assert boxed[0] is item


def test_deferred_switch_key_is_expanded_once(monkeypatch):
    from veyl_tfhe import _compact

    context = veyl_tfhe.Context(api='CPU')
    _, compact = context.make_key_pair(compact=True, **_SMALL)
    cloud_key = compact.expand(context)
    assert len(repr(cloud_key._keyswitch_key)) < 200
    same = pickle.loads(pickle.dumps(cloud_key))
    calls, start, real = [], threading.Barrier(4), _compact.DeferredSwitch.expand

    def expand(self):
        calls.append(1)
        time.sleep(0.05)
        return real(self)

    monkeypatch.setattr(_compact.DeferredSwitch, 'expand', expand)

    def read(_):
        start.wait(10)
        return cloud_key.keyswitch_key

    with ThreadPoolExecutor(4) as pool:
        keys = list(pool.map(read, range(4)))
    assert len(calls) == 1 and all(key is keys[0] for key in keys)
    assert same == cloud_key


@pytest.mark.gpu
def test_compact_budget_counts_idle_pool_memory():
    cupy = pytest.importorskip('cupy')
    from veyl_tfhe import _compact

    with veyl_tfhe.Context(enable_memory_pool=False):
        pool = cupy.get_default_memory_pool()
        pool.free_all_blocks()
        with cupy.cuda.using_allocator(pool.malloc):
            free = cupy.cuda.runtime.memGetInfo()[0]
            block = cupy.empty(free // 2, numpy.uint8)
            with pytest.raises(ValueError, match='are free'):
                _compact.check_budget((1, 1, free * 3 // 4), free)
            del block
            assert cupy.cuda.runtime.memGetInfo()[0] < free * 3 // 4
            _compact.check_budget((1, 1, free * 3 // 4), free)
        pool.free_all_blocks()


def test_keys_do_not_share_the_buffer_of_a_generator():
    class Reusing(veyl_tfhe.DeterministicRNG):
        buffer = numpy.empty(2**16, numpy.int32)

        def reuse(self, sample):
            view = self.buffer[:sample.size].reshape(sample.shape)
            view[...] = sample
            return view

        def uniform_bool(self, shape):
            return self.reuse(super().uniform_bool(shape))

        def uniform_torus32(self, shape):
            return self.reuse(super().uniform_torus32(shape))

    with veyl_tfhe.Context(api='CPU', rng=Reusing(3)) as ctx:
        secret_key = ctx.make_secret_key(**_SMALL)
        saved = secret_key.dumps()
        bits = [True, False] * 25
        ciphertext = ctx.encrypt(secret_key, bits)
        cloud_key = ctx.make_cloud_key(secret_key)
        before = cloud_key.dumps()
        ctx.encrypt(secret_key, bits)
        assert secret_key.dumps() == saved and cloud_key.dumps() == before
        assert ctx.decrypt(secret_key, ciphertext).tolist() == bits


def test_compact_inputs_have_no_truth_value():
    context = veyl_tfhe.Context(api='CPU')
    secret_key = context.make_secret_key(**_SMALL)
    for item in (context.encrypt(secret_key, False, compact=True),
                 context.encrypt_integer(secret_key, 0, 8, allow_unaudited_params=True, compact=True)):
        for call in (bool, numpy.asarray, numpy.sum, lambda x: numpy.add(x, 1)):
            with pytest.raises(TypeError):
                call(item)
        assert numpy.shape(item) == item.shape and item == copy.copy(item)


def test_decrypt_only_rounding_ties_wrap_and_compensation():
    from veyl_tfhe import _compact

    # Cover ties-to-even (even vs odd quotient), wraparound, and signed int32 extremes.
    test_a = numpy.array([[
        0x00000000,  # exact 0 -> q=0, r=0
        0x00040000,  # tie between 0 and 1 -> even q=0, r=-2^18
        0x00040001,  # just above tie -> q=1, r=+2^18-1
        0x000C0000,  # tie between 1 and 2 -> even q=2, r=+2^18
        0x000BFFFF,  # just below tie -> q=1, r=-2^18+1
        0x80000000,  # -2^31 -> q=4096, r=0
        0xFFFBFFFF,  # just below wrap tie -> q=8191, r=-2^18+1
        0xFFFC0000,  # tie between 8191 and 0 mod 8192 -> even q=0, r=+2^18
        0xFFFFFFFF,  # -1 -> q=0, r=+1
    ]], dtype=numpy.uint32).view(numpy.int32)
    test_b = numpy.array([123456789], dtype=numpy.int32)
    expected_q = [0, 0, 1, 2, 1, 4096, 8191, 0, 0]
    expected_r = [0, -2**18, 2**18 - 1, 2**18, -(2**18 - 1), 0, -(2**18 - 1), 2**18, 1]
    expected_comp = 1  # sum(expected_r) == 2

    out_b, out_packed = _compact._round_pack_13_cpu(test_a, test_b)
    row_bytes = (len(expected_q) * 13 + 7) // 8
    packed_int = sum(q << (13 * i) for i, q in enumerate(expected_q))
    assert out_packed[0].tobytes() == packed_int.to_bytes(row_bytes, 'little')
    assert int(out_b[0]) == int(test_b[0]) + expected_comp
    # Check round-half-to-even compensation for odd positive and negative residual sums.
    for residual, want_comp in ((1, 0), (3, 2), (-1, 0), (-3, -2)):
        row_a = numpy.array([[(-residual) & 0xFFFFFFFF]], dtype=numpy.uint32).view(numpy.int32)
        comp_b, _ = _compact._round_pack_13_cpu(row_a, numpy.array([10], dtype=numpy.int32))
        assert int(comp_b[0]) == 10 + want_comp
    # Exercise the real phase decoder across binary keys.
    params = veyl_tfhe.lwe.LweParams(9, 1e-5, 0.1)
    sample = veyl_tfhe.LweSampleArray(params, test_a, test_b, numpy.zeros(1, numpy.float32))
    snap = sample.to_decrypt_only()
    for key_bits in ([0] * 9, [1] * 9, [1, 0, 1, 0, 1, 0, 1, 0, 1]):
        key = LweKey(params, numpy.array(key_bits, dtype=numpy.int32))
        orig_phase = (int(test_b[0]) - int(test_a[0].astype(numpy.int64) @ key.key)) % 2**32
        new_phase = int(_compact.decrypt_only_phases(
            snap._data, snap._payload_offset, params, snap.shape, key)[0]) % 2**32
        diff = (new_phase - orig_phase + 2**31) % 2**32 - 2**31
        assert diff == expected_comp - sum(ri * int(si) for ri, si in zip(expected_r, key_bits))


@pytest.mark.parametrize('rows,width', [(1, 1), (3, 16), (257, 17), (600, 1001)])
def test_decrypt_only_packing_and_phases_are_exact(rows, width):
    from veyl_tfhe import _compact

    rng = numpy.random.RandomState(width)
    masks = rng.randint(-2**31, 2**31, (rows, width), dtype=numpy.int32)
    masks[0] = -2**19  # The largest 13-bit value in each position.
    bodies = rng.randint(-2**31, 2**31, rows, dtype=numpy.int32)
    params = lwe.LweParams(width, 1e-5, 0.1)
    snap = veyl_tfhe.LweSampleArray(
        params, masks, bodies, numpy.zeros(rows, numpy.float32)).to_decrypt_only()

    values = masks.view(numpy.uint32).astype(numpy.int64)
    rounded = numpy.rint(values / 2**19).astype(numpy.int64)  # exact ties go to even
    residual = (rounded * 2**19 - values).sum(axis=-1)
    new_bodies = bodies + numpy.rint(residual / 2).astype(numpy.int64)
    shifts = numpy.arange(13)
    packed = numpy.packbits(
        ((rounded[..., None] >> shifts) & 1).astype(numpy.uint8).reshape(rows, -1),
        axis=-1, bitorder='little')
    payload = new_bodies.astype(numpy.uint32).astype('<u4').tobytes() + packed.tobytes()
    assert snap.dumps()[snap._payload_offset:] == payload

    for bits in (numpy.zeros(width), numpy.ones(width), rng.randint(0, 2, width)):
        key = LweKey(params, bits.astype(numpy.int32))
        expected = new_bodies - (rounded % 2**13 * 2**19) @ key.key.astype(numpy.int64)
        phases = _compact.decrypt_only_phases(
            snap._data, snap._payload_offset, params, snap.shape, key)
        assert phases.dtype == numpy.int32
        numpy.testing.assert_array_equal(phases.view(numpy.uint32), expected.astype(numpy.uint32))


def test_decrypt_only_load_reuses_only_canonical_bytes(context):
    class Bytes(bytes):
        pass

    key = context.make_secret_key(**_SMALL)
    bits = context.encrypt(key, [True, False, True]).to_decrypt_only()
    nums = context.encrypt_integer(key, [5, 6], 4, allow_unaudited_params=True).to_decrypt_only()
    empty = context.encrypt(key, numpy.zeros((2, 0), bool)).to_decrypt_only()
    for item in (bits, nums, empty):
        raw, loads = item.dumps(), type(item).loads
        assert loads(raw)._data is raw
        # A different pickle protocol gives the same header in other bytes.
        header = pickle.dumps(pickle.loads(raw), 2)
        other = header + raw[item._payload_offset:]
        assert header != raw[:item._payload_offset]
        mutable = bytearray(raw)
        for source in (mutable, memoryview(raw), Bytes(raw), other):
            loaded = loads(source)
            assert loaded == item and type(loaded._data) is bytes and loaded._data is not source
        loaded = loads(mutable)
        mutable[-1] ^= 1
        assert loaded == item
        assert type(item).load(io.BytesIO(raw)) == item
        with pytest.raises(ValueError, match='Trailing'):
            loads(other + b'x')
    with pytest.raises(ValueError, match='payload'):
        type(bits).loads(bits.dumps()[:-1])


@pytest.mark.parametrize('shape,dim', [
    ((), 17), ((0,), 20), ((2, 0), 24), ((1,), 18), ((3, 5), 23),
])
def test_decrypt_only_cpu_round_trip(shape, dim):
    with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(7), api='CPU') as ctx:
        key = ctx.make_secret_key(**{**_SMALL, 'lwe_dimension': dim})
        bits = numpy.random.RandomState(dim + len(shape)).randint(0, 2, shape).astype(bool)
        small = ctx.encrypt(key, bits).to_decrypt_only()
        assert isinstance(small, veyl_tfhe.DecryptOnlyCiphertext) and small.shape == shape
        loaded = ctx.load_decrypt_only_ciphertext(small.dumps())
        assert loaded == small and veyl_tfhe.DecryptOnlyCiphertext.loads(small.dumps()) == small
        decrypted = ctx.decrypt(key, loaded)
        assert isinstance(decrypted, numpy.ndarray) and decrypted.dtype == numpy.bool_ and decrypted.shape == shape
        numpy.testing.assert_array_equal(decrypted, bits)
        numpy.testing.assert_array_equal(veyl_tfhe.decrypt(ctx.thread, key, loaded), bits)

        for signed, width in ((False, 8), (True, 64)):
            vals = numpy.ones(shape, dtype=numpy.int64) * (-5 if signed else 11)
            small_int = ctx.encrypt_integer(
                key, vals, width, signed=signed, allow_unaudited_params=True).to_decrypt_only()
            assert (isinstance(small_int, veyl_tfhe.DecryptOnlyInteger)
                    and small_int.shape == shape + (width,) and small_int.batch_shape == shape
                    and small_int.bit_width == width and small_int.signed is signed)
            loaded_int = ctx.load_decrypt_only_integer(small_int.dumps())
            assert loaded_int == small_int
            numpy.testing.assert_array_equal(ctx.decrypt_integer(key, loaded_int), vals)
            if not signed:
                numpy.testing.assert_array_equal(
                    integer.decrypt_signed_uint(ctx.thread, key, loaded_int), vals)

        small_flag = integer.encrypt_signed_bits(ctx.thread, ctx.rng, key, bits).to_decrypt_only()
        assert small_flag.bit_width is None and small_flag.shape == shape
        numpy.testing.assert_array_equal(
            ctx.decrypt(key, ctx.load_decrypt_only_integer(small_flag.dumps())), bits)
        with pytest.raises(ValueError, match='use decrypt for encrypted bits'):
            ctx.decrypt_integer(key, small_flag)


def test_decrypt_only_restrictions_and_immutability():
    with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(9), api='CPU') as ctx:
        key, cloud = ctx.make_key_pair(**_SMALL)
        other_key = ctx.make_secret_key(**{**_SMALL, 'lwe_dimension': 24})
        bits = ctx.encrypt(key, [True, False])
        nums = ctx.encrypt_integer(key, [-2, 3], 4, signed=True, allow_unaudited_params=True)
        flag = integer.encrypt_signed_bits(ctx.thread, ctx.rng, key, [True, False])
        small_bits, small_nums, small_flag = (
            bits.to_decrypt_only(), nums.to_decrypt_only(), flag.to_decrypt_only())

        # Immutability, bool(), NumPy rejection, structural equality/copy/pickle.
        for item in (small_bits, small_nums, small_flag):
            with pytest.raises(AttributeError):
                item._data = b''
            with pytest.raises(AttributeError):
                item.shape = (1,)
            for call in (bool, numpy.asarray, numpy.sum, lambda x: numpy.add(x, 1)):
                with pytest.raises(TypeError):
                    call(item)
            assert numpy.shape(item) == item.shape
            assert numpy.array_equal(item, copy.copy(item))
            assert copy.deepcopy(item) == pickle.loads(pickle.dumps(item)) == item

        # Width > 64 is rejected at conversion (64-bit unsigned succeeds).
        ct64 = ctx.encrypt(key, numpy.zeros((1, 64), bool))
        ct65 = ctx.encrypt(key, numpy.zeros((1, 65), bool))
        assert integer.BitArray(ct64, integer.Encoding.SIGNED, bit_width=64).to_decrypt_only().bit_width == 64
        with pytest.raises(ValueError, match=r'\[1, 64\]'):
            integer.BitArray(ct65, integer.Encoding.SIGNED, bit_width=65).to_decrypt_only()

        # Refusal in gates, evaluator, integer ops, BitArray wrapping, batch, and low-level decrypt.
        plain_ev = integer.PlaintextSignedEvaluator()
        plain_x = plain_ev.encrypt_integer([1, 2], 4, signed=True)
        batch = plain_ev.batch()
        refused = [
            lambda: _check_gate_inputs([small_bits]), lambda: _check_gate_inputs([small_nums]),
            lambda: veyl_tfhe.gate_nand(ctx.thread, cloud, bits, small_bits, bits),
            lambda: veyl_tfhe.gate_not(ctx.thread, cloud, small_bits, bits),
            lambda: veyl_tfhe.gate_mux(ctx.thread, cloud, bits, small_bits, bits, bits),
            lambda: veyl_tfhe.gate_constant(ctx.thread, cloud, small_bits, [True, False]),
            lambda: veyl_tfhe.concatenate([small_bits, small_bits]),
            lambda: veyl_tfhe.concatenate([bits, bits], out=small_bits),
            lambda: veyl_tfhe.concatenate([small_nums, small_nums]),
            lambda: ctx.encrypt(key, small_bits),
            lambda: integer.BitArray(small_bits, integer.Encoding.SIGNED),
            lambda: integer.BitArray(small_nums, integer.Encoding.SIGNED),
            lambda: integer.BitArray.from_boolean_ciphertext(small_bits, l1_norm=1),
            lambda: integer.decrypt_signed_bits(ctx.thread, key, small_bits),
            lambda: integer.add(plain_ev, small_nums, plain_x), lambda: integer.add(batch, small_nums, plain_x),
            lambda: integer.bitwise_not(plain_ev, small_nums), lambda: integer.to_encoding(plain_ev, small_nums, 'boolean'),
            lambda: integer.select(plain_ev, small_bits, plain_x, plain_x),
            lambda: integer.select(plain_ev, small_flag, plain_x, plain_x),
            lambda: integer.lookup(plain_ev, small_nums, plain_ev.encrypt_integer([0], 2)),
            lambda: integer.lookup(plain_ev, plain_x, small_nums),
            lambda: integer.lookup(plain_ev, [small_nums], plain_ev.encrypt_integer([0], 2)),
            lambda: integer.shift_left(plain_ev, plain_x, small_nums),
            lambda: integer.shift_right(plain_ev, small_nums, plain_ev.encrypt_integer([1], 2)),
            lambda: integer.rotate_left(plain_ev, plain_x, small_nums),
            lambda: integer.rotate_right(plain_ev, small_nums, 1),
            lambda: integer.divide(plain_ev, plain_x, small_nums),
            lambda: integer.divide(plain_ev, small_nums, plain_x),
            lambda: integer.floor_divide(plain_ev, plain_x, small_nums),
            lambda: integer.floor_divide(plain_ev, small_nums, plain_x),
            lambda: integer.cast(plain_ev, small_nums, 8), lambda: integer.sum_of(plain_ev, small_nums),
            lambda: integer.count_ones(plain_ev, small_flag), lambda: integer.concatenate([small_nums, small_nums]),
            lambda: plain_ev.unpack_bits(small_flag), lambda: batch.unpack_bits(small_flag),
            lambda: batch.run(small_nums), lambda: plain_x.to_decrypt_only(),
            lambda: integer.add(batch, plain_x, plain_x).to_decrypt_only(),
        ]
        for call in refused:
            with pytest.raises(TypeError) as err:
                call()
            assert 'expand(' not in str(err.value)

        # Cross-loader hints, flag error on low-level decrypt, and key mismatch.
        for call, pattern in [
            (lambda: ctx.load_ciphertext(small_bits.dumps()), 'load_decrypt_only_ciphertext'),
            (lambda: ctx.load_integer(small_nums.dumps()), 'load_decrypt_only_integer'),
            (lambda: ctx.load_decrypt_only_ciphertext(small_nums.dumps()), 'load_decrypt_only_integer'),
            (lambda: ctx.load_decrypt_only_integer(small_bits.dumps()), 'load_decrypt_only_ciphertext'),
            (lambda: veyl_tfhe.decrypt(ctx.thread, key, small_flag), 'Context.decrypt'),
            (lambda: ctx.decrypt(key, small_nums), 'use decrypt_integer'),
            (lambda: ctx.decrypt_integer(key, small_bits), 'use decrypt for encrypted bits'),
            (lambda: ctx.decrypt(other_key, small_bits), 'Mismatched LWE parameters'),
            (lambda: ctx.decrypt_integer(other_key, small_nums), 'Mismatched LWE parameters'),
        ]:
            with pytest.raises(ValueError, match=pattern):
                call()


def test_decrypt_only_refused_by_comparison_and_extrema_helpers():
    with veyl_tfhe.Context(rng=veyl_tfhe.DeterministicRNG(19), api='CPU') as ctx:
        key = ctx.make_secret_key(**_SMALL)
        small_nums = ctx.encrypt_integer(key, [1, 2], 4, allow_unaudited_params=True).to_decrypt_only()
        small_bits = ctx.encrypt(key, [True, False]).to_decrypt_only()

    ev = integer.PlaintextSignedEvaluator()
    x = ev.encrypt_integer([1, 2], 4)
    batch = ev.batch()
    calls = [
        *[fn for op in (integer.gt, integer.ge, integer.ne) for fn in (
            lambda op=op: op(ev, small_nums, x),
            lambda op=op: op(ev, x, small_nums),
            lambda op=op: op(ev, small_nums, 1),
            lambda op=op: op(batch, small_nums, x),
            lambda op=op: op(ev, small_bits, x),
        )],
        *[fn for op in (integer.min_of, integer.max_of, integer.argmin, integer.argmax) for fn in (
            lambda op=op: op(ev, small_nums),
            lambda op=op: op(ev, [x, small_nums]),
            lambda op=op: op(batch, small_nums),
            lambda op=op: op(ev, small_bits),
        )],
    ]
    for call in calls:
        with pytest.raises(TypeError, match='is decrypt-only') as err:
            call()
        assert 'expand(' not in str(err.value)
