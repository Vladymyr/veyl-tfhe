"""Sequential MUX used by the bit-exact regression and timing comparison."""

from veyl_tfhe.gates import _bootstrap_linear_gate, check_shape
from veyl_tfhe.lwe import LweSampleArray, lwe_add_to, lwe_keyswitch, lwe_noiseless_trivial_constant
from veyl_tfhe.numeric_functions import phase_to_t32


def sequential_mux(thr, cloud_key, result, a, b, c, memory_pool=None):
    check_shape(result, a, b, c)
    params = cloud_key.bootstrap_key.extract_params
    and_const = phase_to_t32(-1, 8)
    u1 = LweSampleArray.empty(thr, params, result.shape, memory_pool=memory_pool)
    u2 = LweSampleArray.empty(thr, params, result.shape, memory_pool=memory_pool)
    _bootstrap_linear_gate(
        thr, cloud_key, u1, (a, b), and_const, (1, 1), memory_pool, no_keyswitch=True)
    _bootstrap_linear_gate(
        thr, cloud_key, u2, (a, c), and_const, (-1, 1), memory_pool, no_keyswitch=True)
    combined = LweSampleArray.empty(thr, params, result.shape, memory_pool=memory_pool)
    lwe_noiseless_trivial_constant(thr, combined, phase_to_t32(1, 8))
    lwe_add_to(thr, combined, u1)
    lwe_add_to(thr, combined, u2)
    lwe_keyswitch(thr, result, cloud_key.keyswitch_key, combined)
