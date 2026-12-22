import io
import pickle
import sys
from contextlib import contextmanager, nullcontext
from types import ModuleType, SimpleNamespace

import numpy
import pytest

from veyl_tfhe import api_low_level
from veyl_tfhe import Context, VeylCloudKey, VeylParameters, VeylSecretKey, make_key_pair
from veyl_tfhe.parameter_tuning import BALANCED_128, CONSERVATIVE_128, SECURITY_PROFILES, TFHE_RS_165


def test_published_profile_and_cache_identity():
    params = VeylParameters(security_profile=None, **TFHE_RS_165)
    assert params.in_out_params.size == 837
    assert params.tgsw_params.tlwe_params.extracted_lweparams.size == 2048
    assert params.ks_decomp_length == 14
    assert pickle.loads(pickle.dumps(params)) == params

    original = VeylParameters(security_profile=None)
    variants = [
        original,
        VeylParameters(security_profile=None, lwe_dimension=837),
        VeylParameters(security_profile=None, lwe_noise_stddev=1e-5),
        VeylParameters(security_profile=None, tlwe_noise_stddev=1e-9),
    ]
    assert len(set(variants)) == 4


@pytest.mark.parametrize('kwargs', [
    {'security_profile': 'unknown'},
    {'security_profile': []},
    {'security_profile': 'conservative-128', 'transform_type': 'FFT'},
    {'security_profile': 'conservative-128', 'tlwe_mask_size': 2},
    {'security_profile': None, 'lwe_dimension': 0},
    {'security_profile': None, 'lwe_dimension': 1.5},
    {'security_profile': None, 'lwe_noise_stddev': numpy.nan},
    {'security_profile': None, 'tlwe_noise_stddev': 0},
    {'security_profile': None, 'bootstrap_decomp_length': 4, 'bootstrap_log2_base': 9},
    {'security_profile': None, 'keyswitch_decomp_length': 0},
    {'security_profile': None, 'keyswitch_decomp_length': 32},
])
def test_invalid_or_mixed_profiles_are_rejected(kwargs):
    with pytest.raises(ValueError):
        VeylParameters(**kwargs)


@pytest.mark.parametrize('profile,dimension,sigma,ks_len', [
    ('balanced-128', 992, 1.0124143130077958e-05, 14),
    ('conservative-128', 1152, 3.374714376692653e-6, 14),
    ('integer-128', 1088, 2.0 ** -18.5, 16),
])
def test_named_profiles_use_the_laptop_fast_path(profile, dimension, sigma, ks_len):
    params = VeylParameters(security_profile=profile, **SECURITY_PROFILES[profile])
    assert params.in_out_params.size == dimension
    assert params.in_out_params.min_noise == sigma
    assert params.tgsw_params.tlwe_params.mask_size == 1
    assert params.tgsw_params.tlwe_params.polynomial_degree == 2048
    assert params.ks_decomp_length == ks_len
    assert pickle.loads(pickle.dumps(params)) == params
    assert len({params, VeylParameters(security_profile=None)}) == 2


def test_default_profile_matching_overrides_and_research_none():
    expected = VeylParameters(security_profile=None, **BALANCED_128)
    for kwargs in ({}, {'security_profile': 'balanced-128'}, {'tlwe_polynomial_degree': 2048}, BALANCED_128):
        params = VeylParameters(**kwargs)
        assert params == expected
        assert params != VeylParameters(security_profile='conservative-128')

    for transform in ('NTT', 'FFT'):
        params = VeylParameters(security_profile=None, transform_type=transform)
        tlwe = params.tgsw_params.tlwe_params
        assert params.in_out_params.size == 500
        assert (tlwe.mask_size, tlwe.polynomial_degree, tlwe.transform_type) == (1, 1024, transform)
        assert (params.tgsw_params.decomp_length, params.tgsw_params.bs_log2_base) == (2, 10)
        assert params.ks_decomp_length == 12


def test_conflicting_overrides_and_fft_profile_errors():
    for profile in ({}, {'security_profile': 'balanced-128'},
                    {'security_profile': 'conservative-128'},
                    {'security_profile': 'integer-128'}):
        selected = profile.get('security_profile', 'balanced-128')
        for name in CONSERVATIVE_128:
            required = SECURITY_PROFILES[selected][name]
            with pytest.raises(ValueError, match=f'{name}=.*conflicts with security_profile={selected!r}'):
                VeylParameters(**profile, **{name: required * 2})

    with pytest.raises(ValueError, match="requires transform_type='NTT'"):
        VeylParameters(transform_type='FFT')
    with pytest.raises(ValueError, match="Unknown security_profile 'unknown'"):
        VeylParameters(security_profile='unknown', transform_type='FFT')


@pytest.mark.parametrize('high_level', [False, True])
@pytest.mark.parametrize('kwargs,dimension', [
    ({}, 992),
    ({'security_profile': 'conservative-128'}, 1152),
    ({'security_profile': None}, 500),
])
def test_key_pair_apis_forward_profile_selection(monkeypatch, high_level, kwargs, dimension):
    thread, rng = object(), object()
    monkeypatch.setattr(VeylSecretKey, 'from_rng', lambda thr, params, rng: SimpleNamespace(params=params))
    monkeypatch.setattr(VeylCloudKey, 'from_rng', lambda thr, params, rng, secret: SimpleNamespace(params=params))
    if high_level:
        ctx = Context.__new__(Context)
        ctx.thread, ctx.rng = thread, rng
        monkeypatch.setattr(ctx, '_retain_nvidia_backend', lambda cloud: None)
        secret, cloud = ctx.make_key_pair(**kwargs)
    else:
        secret, cloud = make_key_pair(thread, rng, **kwargs)
    assert secret.params.in_out_params.size == dimension
    assert cloud.params == secret.params


def test_eligibility_example_prepares_profile_parameters(monkeypatch, tmp_path):
    from examples import encrypted_eligibility

    calls = []

    class _StopAfterKeygen(RuntimeError):
        pass

    def make_key_pair(**opts):
        calls.append(VeylParameters(**opts))
        raise _StopAfterKeygen()

    def make_context(**kw):
        assert kw == {'api': 'CPU'}
        return nullcontext(SimpleNamespace(make_key_pair=make_key_pair))

    monkeypatch.setattr(encrypted_eligibility.veyl_tfhe, 'Context', make_context)
    for kwargs, dimension, degree in (({}, 992, 2048), ({'security_profile': 'research'}, 500, 1024)):
        calls.clear()
        with pytest.raises(_StopAfterKeygen):
            encrypted_eligibility.prepare(tmp_path / 'client', tmp_path / 'evaluator', None, **kwargs)
        assert calls[0].in_out_params.size == dimension
        assert calls[0].tgsw_params.tlwe_params.polynomial_degree == degree


class _HostArray(numpy.ndarray):
    def get(self):
        return numpy.asarray(self)


@pytest.mark.parametrize('profile,to_file', [
    (None, False),
    ('balanced-128', True),
    ('conservative-128', False),
])
def test_key_and_ciphertext_loaders_preserve_stored_parameters(monkeypatch, profile, to_file):
    import veyl_tfhe.tgsw as tgsw_module
    import veyl_tfhe.cuda_env as cuda_env
    from veyl_tfhe.bootstrap import BootstrapKey
    from veyl_tfhe.lwe import LweKey, LweKeyswitchKey, LweSampleArray

    current_device = 0

    @contextmanager
    def device(target):
        nonlocal current_device
        previous, current_device = current_device, target
        try:
            yield
        finally:
            current_device = previous

    cupy = ModuleType('cupy')
    cupy.cuda = SimpleNamespace(Device=device)
    monkeypatch.setitem(sys.modules, 'cupy', cupy)

    class HostTransformedSamples:
        def __init__(self, params, coeffs):
            self.params, self.coeffs = params, coeffs

        def dump(self, stream):
            pickle.dump(self.params, stream)
            pickle.dump(numpy.asarray(self.coeffs), stream)

        @classmethod
        def load(cls, stream):
            assert current_device == 1
            return cls(pickle.load(stream), pickle.load(stream))

        def __eq__(self, other):
            return self.params == other.params and numpy.array_equal(self.coeffs, other.coeffs)

    nvidia = ModuleType('veyl_tfhe.nvidia')
    nvidia.NvidiaTransformedTGswSampleArray = HostTransformedSamples
    monkeypatch.setitem(sys.modules, 'veyl_tfhe.nvidia', nvidia)
    monkeypatch.setattr(cuda_env, '_DEVICE_CONTEXT', device)
    monkeypatch.setattr(tgsw_module, 'NvidiaTransformedTGswSampleArray', HostTransformedSamples)

    expected = VeylParameters(security_profile=profile)
    stored = pickle.loads(pickle.dumps(expected))
    zeros = lambda shape, dtype=numpy.int32: numpy.zeros(shape, dtype).view(_HostArray)

    params, tlwe = stored.in_out_params, stored.tgsw_params.tlwe_params
    secret = VeylSecretKey(stored, LweKey(params, zeros((params.size,))))
    shape = (1, tlwe.mask_size + 1, stored.tgsw_params.decomp_length, tlwe.mask_size + 1)
    samples = HostTransformedSamples(
        stored.tgsw_params, zeros(shape + (tlwe.polynomial_degree,), numpy.uint64))
    ks_shape = (1, stored.ks_decomp_length)
    cloud = VeylCloudKey(
        stored,
        BootstrapKey(params, samples),
        LweKeyswitchKey(LweSampleArray(
            params, zeros(ks_shape + (params.size,)), zeros(ks_shape), zeros(ks_shape, numpy.float32))),
    )
    ciphertext = LweSampleArray(params, zeros((2, params.size)), zeros((2,)), zeros((2,), numpy.float32))

    def upload(array):
        assert current_device == 1
        return array.view(_HostArray)

    cloud_thread = SimpleNamespace(nvidia_backend=True, device_id=1, to_device=upload)
    host_thread = SimpleNamespace(nvidia_backend=True, to_device=lambda array: array.view(_HostArray))

    init = VeylParameters.__init__

    def explicit_init(self, *args, **kwargs):
        assert None not in args and kwargs.pop('security_profile') is None
        assert len(args) == 6 and len(kwargs) == 3 and None not in kwargs.values(), \
            'Loading stored data must not select current defaults'
        init(self, *args, security_profile=None, **kwargs)

    monkeypatch.setattr(VeylParameters, '__init__', explicit_init)
    # The host arrays keep one row of each key to stay small.
    monkeypatch.setattr(api_low_level, '_check_cloud_key', lambda *args: None)
    for obj in (secret, cloud, ciphertext):
        thread = cloud_thread if obj is cloud else host_thread
        if to_file:
            stream = io.BytesIO()
            obj.dump(stream)
            stream.seek(0)
            loaded = type(obj).load(stream, thread)
        else:
            loaded = type(obj).loads(obj.dumps(), thread)
        assert current_device == 0
        expected_params = expected.in_out_params if obj is ciphertext else expected
        assert loaded.params == expected_params and hash(loaded.params) == hash(expected_params)
        if obj is secret:
            assert loaded.lwe_key == secret.lwe_key
        elif obj is cloud:
            assert loaded.bootstrap_key == cloud.bootstrap_key and loaded.keyswitch_key == cloud.keyswitch_key
        else:
            assert loaded == ciphertext


@pytest.mark.parametrize('kwargs', [
    dict(transform_type='invalid'), dict(tlwe_mask_size=True), dict(tlwe_mask_size=1.5),
    dict(tlwe_mask_size=0), dict(tlwe_polynomial_degree=1), dict(tlwe_polynomial_degree=6),
    dict(tlwe_polynomial_degree=1024.0),
    dict(bootstrap_decomp_length=1, bootstrap_log2_base=32),
    dict(bootstrap_decomp_length=1, bootstrap_log2_base=23),
    dict(bootstrap_decomp_length=1, bootstrap_log2_base=21, tlwe_mask_size=3),
])
def test_invalid_custom_ring_or_decomposition(kwargs):
    with pytest.raises(ValueError):
        VeylParameters(security_profile=None, **kwargs)
