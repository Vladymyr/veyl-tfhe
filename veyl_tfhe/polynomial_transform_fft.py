import numpy

from .transform.fft import fft_transform_ref


def transformed_dtype():
    return numpy.dtype('complex128')

def transformed_length(N):
    return N // 2

def forward_transform_ref(data):
    return fft_transform_ref(data, i32_conversion=True)

def inverse_transform_ref(data):
    return fft_transform_ref(data, i32_conversion=True, inverse=True)

def transformed_space_add_ref(data1, data2):
    return data1 + data2

def transformed_space_mul_ref(data1, data2):
    return data1 * data2

def transformed_space_mul_prepared_ref(data1, data2):
    return transformed_space_mul_ref(data1, data2)
