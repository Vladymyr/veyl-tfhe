import numpy

from .transform.ntt import ntt_transform_ref
from .transform import ntt_cpu


def transformed_dtype():
    return numpy.dtype('uint64')

def transformed_length(N):
    return N

def forward_transform_ref(data):
    return ntt_transform_ref(data, i32_conversion=True)

def inverse_transform_ref(data):
    return ntt_transform_ref(data, i32_conversion=True, inverse=True)

def transformed_space_add_ref(data1, data2):
    data1 = ntt_cpu.gnum(data1)
    data2 = ntt_cpu.gnum(data2)
    return ntt_cpu.gnum_to_u64(data1 + data2)

def transformed_space_mul_ref(data1, data2):
    data1 = ntt_cpu.gnum(data1)
    data2 = ntt_cpu.gnum(data2)
    return ntt_cpu.gnum_to_u64(data1 * data2)

def transformed_space_mul_prepared_ref(data1, data2):
    coeff = ntt_cpu.gnum(0xfffffffe00000001) # Inverse of 2**64 modulo (2**64-2**32+1)
    data1 = ntt_cpu.gnum(data1)
    data2 = ntt_cpu.gnum(data2)
    return ntt_cpu.gnum_to_u64(data1 * data2 * coeff)
