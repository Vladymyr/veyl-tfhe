import numpy

from math import prod


def TLweExtractLweSamplesReference(params: 'TLweParams', shape):

    mask_size = params.mask_size
    polynomial_degree = params.polynomial_degree
    batch_len = prod(shape)

    def _kernel(result_a, result_b, tlwe_a):

        batch = prod(tlwe_a.shape[:-2])

        a_view = result_a.reshape(batch_len, mask_size, polynomial_degree)
        b_view = result_b.reshape(batch_len)
        tlwe_a_view = tlwe_a.reshape(batch_len, mask_size + 1, polynomial_degree)

        a_view[:,:,0] = tlwe_a_view[:, :mask_size, 0]
        a_view[:,:,1:] = -tlwe_a_view[:, :mask_size, :0:-1]

        numpy.copyto(b_view, tlwe_a_view[:, mask_size, 0])

    return _kernel
