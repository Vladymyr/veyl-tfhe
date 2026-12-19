import numpy

from .api_low_level import empty_ciphertext
from .gates import (
    gate_and,
    gate_xnor,
    gate_mux,
    )


def _uint_to_bits(x, bitsize):
    return numpy.array([((x >> i) & 1 != 0) for i in reversed(range(bitsize))])


def _bits_to_uint(bits, dtype):
    int_answer = 0
    for i in range(bits.size):
        int_answer = int_answer | (int(bool(bits[i])) << (bits.size - i - 1))
    return dtype(int_answer)


def uintarray_to_bitarray(xs, itemsize=None):
    if itemsize is None:
        itemsize = xs.itemsize * 8
    assert numpy.issubdtype(xs.dtype, numpy.unsignedinteger)
    if xs.size == 0 or itemsize == 0:
        return numpy.empty(xs.shape + (itemsize,), dtype=numpy.bool_)
    # np.vstack needs a real sequence, not a generator
    rows = [_uint_to_bits(x, itemsize) for x in xs.flatten()]
    res = numpy.vstack(rows)
    return res.reshape(xs.shape + (itemsize,))


def bitarray_to_uintarray(xs):

    itemsize = xs.shape[-1]
    dtype = {
        8: numpy.uint8,
        16: numpy.uint16,
        32: numpy.uint32,
        64: numpy.uint64}[itemsize]

    ints = []
    flat_xs = xs.reshape(-1, itemsize)
    for j in range(flat_xs.shape[0]):
        ints.append(_bits_to_uint(flat_xs[j], dtype))
    return numpy.array(ints, dtype=dtype).reshape(xs.shape[:-1])


def uint_min(thread, cloud_key, answer, a, b, memory_pool=None):

    shape = answer.shape
    width = shape[-1]
    if width == 1:
        gate_and(thread, cloud_key, answer, a, b, memory_pool=memory_pool)
        return

    # In a tie either operand is a valid minimum. The low bit of a already
    # selects the smaller operand whenever the two low bits differ.
    def bits(ct, span):
        # LWE masks have a trailing coefficient axis. Index the bit axis explicitly.
        batch_axes = (slice(None),) * (len(ct.shape) - 1)
        return ct[batch_axes + (span,)]

    selector = bits(a, slice(-1, None))
    high = slice(None, -1)
    equal = empty_ciphertext(
        thread, cloud_key.params, shape[:-1] + (width - 1,), memory_pool=memory_pool)
    gate_xnor(thread, cloud_key, equal, bits(a, high), bits(b, high), memory_pool=memory_pool)
    carry = empty_ciphertext(thread, cloud_key.params, shape[:-1] + (1,), memory_pool=memory_pool)
    for i in reversed(range(width - 1)):
        bit = slice(i, i + 1)
        gate_mux(thread, cloud_key, carry, bits(equal, bit), selector, bits(a, bit), memory_pool=memory_pool)
        selector = carry
    gate_mux(thread, cloud_key, answer, selector, b, a, memory_pool=memory_pool)
