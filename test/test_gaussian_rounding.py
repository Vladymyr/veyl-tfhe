import numpy

from veyl_tfhe.random_numbers import DeterministicRNG, _rand_gaussian_torus32


def test_gaussian_noise_rounds_symmetrically_and_wraps_modulo_the_torus():
    units = numpy.array([-2**33, -2**31, -1.75, -0.5, 0, 0.5, 1.75, 2**31, 2**33])

    class FixedRNG:
        def gauss(self, shape, std_dev):
            return units / 2**32

    actual = _rand_gaussian_torus32(FixedRNG(), 123, 1, units.shape)
    expected = (numpy.rint(units).astype(numpy.int64) + 123).astype(numpy.int32)
    numpy.testing.assert_array_equal(actual, expected)


def test_four_unit_gaussian_noise_keeps_its_configured_scale():
    samples = _rand_gaussian_torus32(DeterministicRNG(19), 0, 4/2**32, (100_000,))
    assert 3.9 < samples.std() < 4.1
    assert abs(samples.mean()) < 0.05
