import pytest
from types import SimpleNamespace

import numpy

import veyl_tfhe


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
