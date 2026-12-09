import numpy

from . import ntt_cpu


def ntt_transform_ref(data, inverse=False, i32_conversion=False):
    N = data.shape[-1]
    data = ntt_cpu.gnum(data)
    w = ntt_cpu.root_of_unity(2 * N)
    forward_coeffs = numpy.array([w**i for i in numpy.arange(N)])

    if inverse:
        inverse_coeffs = ntt_cpu.gnum(1) / forward_coeffs
        res = ntt_cpu.ntt(data, True) * inverse_coeffs
        if i32_conversion:
            return ntt_cpu.gnum_to_i32(res)
        else:
            return ntt_cpu.gnum_to_u64(res)
    else:
        return ntt_cpu.gnum_to_u64(ntt_cpu.ntt(data * forward_coeffs, False))
