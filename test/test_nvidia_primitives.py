import numpy
import pytest

from veyl_tfhe.numeric_functions import Torus32
from veyl_tfhe.numeric_functions_cpu import modulus_switch_phases_reference
from veyl_tfhe.nvidia import NvidiaThread
from veyl_tfhe.nvidia.primitives import (
    fused_gate_phases_cuda,
    init_blind_rotate_accumulator_cuda,
    modulus_switch_phases_cuda,
)
from veyl_tfhe.polynomials import (
    TorusPolynomialArray,
    shift_tp_inverted_power,
    shift_tp_minus_one_power_from_array,
)
from veyl_tfhe.polynomials_cpu import ShiftTorusPolynomialReference
from veyl_tfhe.tlwe import TLweParams, TLweSampleArray, tlwe_noiseless_trivial

from utils import nvidia_available as _nvidia_available


pytestmark = pytest.mark.gpu


@pytest.mark.parametrize('degree,result_shape,source0_shape,source1_shape,coefficients', [
    (1024, (), (), (), (-1, -1)),
    (1024, (5,), (1,), (5,), (2, 2)),
    (2048, (2, 3, 4), (4,), (2, 1, 4), (-1, 1)),
    (2048, (5,), (1,), (5,), (1, -1)),
])
@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_fused_and_direct_modulus_switch_phases_match_reference(
        degree, result_shape, source0_shape, source1_shape, coefficients):
    thr = NvidiaThread()
    rng = numpy.random.default_rng(degree + len(result_shape) * 100 + coefficients[0] * 10 + coefficients[1])
    lwe_size = 513
    gate_constant = numpy.int32(rng.integers(-2**31, 2**31, dtype=numpy.int32))

    def random_lwe(shape):
        return (
            rng.integers(-2**31, 2**31, size=shape + (lwe_size,), dtype=numpy.int32),
            rng.integers(-2**31, 2**31, size=shape, dtype=numpy.int32),
        )

    s0_a, s0_b = random_lwe(source0_shape)
    s1_a, s1_b = random_lwe(source1_shape)
    bara_fused, barb_fused = thr.array(result_shape + (lwe_size,), Torus32), thr.array(result_shape, Torus32)
    assert fused_gate_phases_cuda(
        bara_fused, barb_fused, thr.to_device(s0_a), thr.to_device(s0_b),
        thr.to_device(s1_a), thr.to_device(s1_b), result_shape=result_shape,
        gate_constant=int(gate_constant), coefficients=coefficients, mspace_size=2 * degree)

    comb_a = (
        numpy.int64(coefficients[0]) * numpy.broadcast_to(s0_a, result_shape + (lwe_size,)).astype(numpy.int64)
        + numpy.int64(coefficients[1]) * numpy.broadcast_to(s1_a, result_shape + (lwe_size,)).astype(numpy.int64)
    ).astype(numpy.uint32).view(numpy.int32)
    comb_b = (
        numpy.int64(gate_constant)
        + numpy.int64(coefficients[0]) * numpy.broadcast_to(s0_b, result_shape).astype(numpy.int64)
        + numpy.int64(coefficients[1]) * numpy.broadcast_to(s1_b, result_shape).astype(numpy.int64)
    ).astype(numpy.uint32).view(numpy.int32)

    bara_direct, barb_direct = thr.array(result_shape + (lwe_size,), Torus32), thr.array(result_shape, Torus32)
    modulus_switch_phases_cuda(bara_direct, barb_direct, thr.to_device(comb_a), thr.to_device(comb_b), mspace_size=2 * degree)
    thr.synchronize()

    expected_a, expected_b = modulus_switch_phases_reference(comb_a, comb_b, 2 * degree)
    numpy.testing.assert_array_equal(bara_fused.get(), expected_a)
    numpy.testing.assert_array_equal(barb_fused.get(), expected_b)
    numpy.testing.assert_array_equal(bara_direct.get(), expected_a)
    numpy.testing.assert_array_equal(barb_direct.get(), expected_b)


@pytest.mark.parametrize('degree,all_powers', [(16, True), (1024, False), (2048, False)])
@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_direct_accumulator_init_matches_shift_and_trivial(degree, all_powers):
    import cupy

    thr = NvidiaThread()
    rng = numpy.random.default_rng(degree)
    barb = numpy.arange(2 * degree, dtype=numpy.int32) if all_powers else rng.integers(0, 2 * degree, size=17, dtype=numpy.int32)
    barb = numpy.append(barb, numpy.array([-5, 2 * degree + 5], numpy.int32))
    batch_shape, mu = barb.shape, numpy.int32(-0x3456789)
    bara = rng.integers(0, 2 * degree, size=batch_shape + (11,), dtype=numpy.int32)
    accum = cupy.empty(batch_shape + (2, degree), dtype=cupy.int32)
    powers0 = cupy.empty_like(cupy.asarray(bara))
    powers1 = cupy.empty_like(powers0)

    init_blind_rotate_accumulator_cuda(accum, powers0, powers1, thr.to_device(bara), thr.to_device(barb), mu=int(mu))

    test_vector = TorusPolynomialArray(cupy.full(batch_shape + (degree,), mu, dtype=cupy.int32))
    shifted = TorusPolynomialArray.empty(thr, degree, batch_shape)
    shift_tp_inverted_power(thr, shifted, thr.to_device(barb), test_vector)
    expected = TLweSampleArray.empty(thr, TLweParams(degree, 1, 0.0, 0.0, 'NTT'), batch_shape)
    tlwe_noiseless_trivial(thr, expected, shifted)
    thr.synchronize()

    numpy.testing.assert_array_equal(accum.get(), expected.a.coeffs.get())
    numpy.testing.assert_array_equal(powers0.get(), bara)
    numpy.testing.assert_array_equal(powers1.get(), bara)


@pytest.mark.skipif(not _nvidia_available(), reason="NVIDIA runtime not available")
def test_nvidia_negacyclic_shift_matches_reference():
    thr = NvidiaThread()
    rng = numpy.random.default_rng(8)
    degree, shape, powers_shape = 64, (2, 2, 3), (2, 2, 5)

    source = rng.integers(-2**31, 2**31 - 1, size=shape + (degree,), dtype=numpy.int32)
    powers = rng.integers(0, 2 * degree, size=powers_shape, dtype=numpy.int32)
    inverted_powers = rng.integers(0, 2 * degree, size=shape[:2], dtype=numpy.int32)
    source_dev = TorusPolynomialArray(thr.to_device(source))

    shifted = TorusPolynomialArray.empty(thr, degree, shape)
    shift_tp_minus_one_power_from_array(thr, shifted, thr.to_device(powers), 3, source_dev)
    inverted = TorusPolynomialArray.empty(thr, degree, shape)
    shift_tp_inverted_power(thr, inverted, thr.to_device(inverted_powers), source_dev)
    thr.synchronize()

    expected_shifted, expected_inverted = numpy.empty_like(source), numpy.empty_like(source)
    ShiftTorusPolynomialReference(degree, shape, powers_shape, powers_view=True, minus_one=True)(
        expected_shifted, source.copy(), powers, 3)
    ShiftTorusPolynomialReference(degree, shape, inverted_powers.shape, invert_powers=True)(
        expected_inverted, source.copy(), inverted_powers, 0)

    numpy.testing.assert_array_equal(shifted.coeffs.get(), expected_shifted)
    numpy.testing.assert_array_equal(inverted.coeffs.get(), expected_inverted)
