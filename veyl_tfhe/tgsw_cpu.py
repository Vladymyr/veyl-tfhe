import numpy


def tgsw_polynomial_decomp_trf_reference(params: 'TGswParams', shape):

    tlwe_params = params.tlwe_params
    decomp_length = params.decomp_length
    mask_size = tlwe_params.mask_size
    polynomial_degree = tlwe_params.polynomial_degree

    bs_log2_base = params.bs_log2_base
    offset = params.offset
    base = 2**bs_log2_base
    maskMod = base - 1
    halfBg = 2**(bs_log2_base - 1)

    def _kernel(result, sample):

        decomp_shift = lambda p: 32 - p * bs_log2_base

        ps = numpy.arange(1, decomp_length + 1).reshape((1,) * len(shape) + (1, decomp_length, 1))
        sample_coefs = sample.reshape(shape + (mask_size + 1, 1, polynomial_degree))

        # do the decomposition
        numpy.copyto(result, (((sample_coefs + offset) >> decomp_shift(ps)) & maskMod) - halfBg)

    return _kernel
