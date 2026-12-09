from __future__ import annotations

from dataclasses import dataclass


# TFHE-rs 1.8.1 PARAMETERS_ERROR_PROB_2_POW_MINUS_165 dimensions and noise
# scales with veyl-tfhe's centered-NAF base-2 key switch; see docs/security.md.
TFHE_RS_165 = {
    'lwe_dimension': 837,
    'tlwe_mask_size': 2,
    'tlwe_polynomial_degree': 1024,
    'lwe_noise_stddev': 3.374714376692653e-6,
    'tlwe_noise_stddev': 9.313225746198247e-10,
    'bootstrap_decomp_length': 2,
    'bootstrap_log2_base': 10,
    'keyswitch_decomp_length': 14,
}


CONSERVATIVE_128 = dict(TFHE_RS_165, lwe_dimension=1152, tlwe_mask_size=1,
                        tlwe_polynomial_degree=2048)

BALANCED_128 = dict(CONSERVATIVE_128, lwe_dimension=992,
                    lwe_noise_stddev=1.0124143130077958e-05)

INTEGER_128 = dict(CONSERVATIVE_128, lwe_dimension=1088,
                   lwe_noise_stddev=2.0 ** -18.5,
                   keyswitch_decomp_length=16)

SECURITY_PROFILES = {
    'balanced-128': BALANCED_128,
    'conservative-128': CONSERVATIVE_128,
    'integer-128': INTEGER_128,
}


@dataclass(frozen=True)
class DecompositionParameters:
    bootstrap_decomp_length: int
    bootstrap_log2_base: int
    keyswitch_decomp_length: int


_DEFAULT_DECOMPOSITION_PARAMETERS = DecompositionParameters(
    bootstrap_decomp_length=2,
    bootstrap_log2_base=10,
    keyswitch_decomp_length=12,
)

_LARGE_RING_DECOMPOSITION_PARAMETERS = DecompositionParameters(
    bootstrap_decomp_length=3,
    bootstrap_log2_base=8,
    keyswitch_decomp_length=14,
)


def recommended_decomposition_parameters(tlwe_polynomial_degree: int) -> DecompositionParameters:
    if tlwe_polynomial_degree < 2 or tlwe_polynomial_degree & (tlwe_polynomial_degree - 1):
        raise ValueError(
            f"tlwe_polynomial_degree must be a positive power of two, got {tlwe_polynomial_degree}")

    # The 1024/2048 defaults remain on the faster two-level bootstrap path.
    # Starting at 4096, the two-level 10-bit default is not reliable enough on
    # real gate inputs, so use three 8-bit levels.
    if tlwe_polynomial_degree >= 4096:
        return _LARGE_RING_DECOMPOSITION_PARAMETERS

    return _DEFAULT_DECOMPOSITION_PARAMETERS
