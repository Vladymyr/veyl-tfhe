import numpy


def fft_transform_ref(data, inverse=False, i32_conversion=False):
    if i32_conversion and not inverse:
        N = data.shape[-1]
    else:
        N = data.shape[-1] * 2

    batch_shape = data.shape[:-1]
    data = data.reshape(numpy.prod(batch_shape, dtype=numpy.intp), data.shape[-1])

    coeffs = numpy.exp(-2j * numpy.pi * numpy.arange(N // 2) / N / 2)

    f64_to_i32 = lambda x: numpy.round(x).astype(numpy.int64).astype(numpy.int32)

    if inverse:
        final_shape = batch_shape + ((N,) if i32_conversion else (N // 2,))
        res = numpy.fft.ifft(data).conj() * coeffs
        if i32_conversion:
            res = numpy.concatenate([
                f64_to_i32(res.real),
                f64_to_i32(res.imag)], axis=1)
        return res.reshape(final_shape)
    else:
        if i32_conversion:
            data = (data[:,:N//2] - 1j * data[:,N//2:])
        return numpy.fft.fft(data * coeffs).reshape(batch_shape + (N // 2,))
