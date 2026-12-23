"""Public masks from a 256-bit seed with the ChaCha20 block function (RFC 8439).

State words 12 to 15 are (block counter, domain, item, part). The key-switch domain and
layout equal the existing format 'veyl-tfhe-seeded-ksk-chacha20', version 1.
"""

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import sys

import numpy

KEYSWITCH = 0x314b534b  # b'KSK1'
BOOTSTRAP = 0x314b5342  # b'BSK1'
CIPHERTEXT = 0x3145574c  # b'LWE1'

_BLOCKS = 32768  # measured: smaller chunks lose to interpreter lock changes


def _fill(out, seed, domain, item, part, counter):
    """Write ChaCha20 blocks to ``out`` (blocks, 16). The nonce arrays have one value per block."""
    n = len(out)
    x = numpy.empty((16, n), numpy.uint32)
    prefix = (0x61707865, 0x3320646e, 0x79622d32, 0x6b206574, *seed)
    for w, value in enumerate(prefix):
        x[w] = value
    x[12], x[13], x[14], x[15] = counter, domain, item, part
    start = x[12:].copy()
    rows = list(x)
    t = numpy.empty(n, numpy.uint32)
    add, xor, shl, shr, or_ = (
        numpy.add, numpy.bitwise_xor, numpy.left_shift, numpy.right_shift, numpy.bitwise_or)

    def quarter(a, b, c, d):
        for p, q, r, bits in ((a, b, d, 16), (c, d, b, 12), (a, b, d, 8), (c, d, b, 7)):
            add(p, q, out=p)
            xor(r, p, out=r)
            shl(r, bits, out=t)
            shr(r, 32 - bits, out=r)
            or_(r, t, out=r)

    for _ in range(10):
        for i in range(4):
            quarter(rows[i], rows[4 + i], rows[8 + i], rows[12 + i])
        for i in range(4):
            quarter(rows[i], rows[4 + (i + 1) % 4], rows[8 + (i + 2) % 4], rows[12 + (i + 3) % 4])
    for w, value in enumerate(prefix):
        rows[w] += numpy.uint32(value)
    x[12:] += start
    out[...] = x.T


def check_layout(first, rows, parts, width):
    if (any(type(x) is not int for x in (first, rows, parts, width))
            or not 1 <= parts < 2**32 or not 1 <= width <= 2**32 - 16
            or first < 0 or rows < 0 or first + rows > parts * 2**32):
        raise ValueError("Invalid compact mask coordinates")
    blocks = (width + 15) // 16
    if rows * blocks > sys.maxsize // 64:
        raise ValueError("Compact masks exceed addressable memory")
    return blocks


def _check_seed(seed, domain):
    if (seed.shape != (8,) or seed.dtype.kind != 'u' or seed.dtype.itemsize != 4
            or type(domain) is not int or domain not in (KEYSWITCH, BOOTSTRAP, CIPHERTEXT)):
        raise ValueError("Invalid compact seed or domain")


def expand(seed, domain, first, rows, parts, width):
    """Row r uses divmod(first + r, parts). Each row starts at counter zero."""
    _check_seed(seed, domain)
    blocks = check_layout(first, rows, parts, width)
    # Split the unsigned starting coordinate before adding signed NumPy offsets.
    first_item, first_part = divmod(first, parts)
    out = numpy.empty((rows * blocks, 16), numpy.uint32)

    def work(start):
        for pos in range(start, len(out), 2 * _BLOCKS):
            chunk = out[pos:pos + _BLOCKS]
            row, counter = numpy.divmod(numpy.arange(pos, pos + len(chunk), dtype=numpy.int64), blocks)
            item, part = numpy.divmod(row + first_part, parts)
            item += first_item
            _fill(chunk, seed, domain, item, part, counter)

    if len(out) > _BLOCKS:
        with ThreadPoolExecutor(2) as executor:
            list(executor.map(work, (0, _BLOCKS)))
    else:
        work(0)
    return out.reshape(rows, blocks * 16)[:, :width].view(numpy.int32)


_CHACHA20_SOURCE = "#define KSK1 %du\n" % KEYSWITCH + r"""
typedef unsigned int u32;
__device__ __forceinline__ u32 rotl(u32 x, int bits) {
    return (x << bits) | (x >> (32 - bits));
}

__device__ __forceinline__ void qr(u32 &a, u32 &b, u32 &c, u32 &d) {
    a += b; d = rotl(d ^ a, 16);
    c += d; b = rotl(b ^ c, 12);
    a += b; d = rotl(d ^ a, 8);
    c += d; b = rotl(b ^ c, 7);
}

// RFC 8439 block. Nonce words identify the domain, item and part.
// The counter identifies a block of 16 consecutive output mask coefficients.
__device__ __forceinline__ void mask_block(
        u32 x[16], const u32 *seed, u32 counter, u32 item, u32 part, u32 domain = KSK1) {
    u32 initial[16] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
                       seed[0], seed[1], seed[2], seed[3],
                       seed[4], seed[5], seed[6], seed[7],
                       counter, domain, item, part};
    #pragma unroll
    for (int w = 0; w < 16; ++w) x[w] = initial[w];
    #pragma unroll
    for (int i = 0; i < 10; ++i) {
        qr(x[0],x[4],x[8],x[12]); qr(x[1],x[5],x[9],x[13]);
        qr(x[2],x[6],x[10],x[14]); qr(x[3],x[7],x[11],x[15]);
        qr(x[0],x[5],x[10],x[15]); qr(x[1],x[6],x[11],x[12]);
        qr(x[2],x[7],x[8],x[13]); qr(x[3],x[4],x[9],x[14]);
    }
    #pragma unroll
    for (int w = 0; w < 16; ++w) x[w] += initial[w];
}

"""

_SOURCE = r"""
// Row r starts at out + r * stride. Each thread writes one ChaCha20 block.
extern "C" __global__ void expand_masks(
        u32 *out, const u32 *seed, u32 domain, unsigned long long first,
        unsigned long long rows, u32 parts, u32 width, unsigned long long stride) {
    u32 blocks = (width + 15) / 16;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = i / blocks;
    if (row >= rows) return;
    u32 col = i % blocks, x[16];
    mask_block(x, seed, col, (first + row) / parts, (first + row) % parts, domain);
    u32 *dest = out + row * stride + 16 * col;
    #pragma unroll
    for (int w = 0; w < 16; ++w)
        if (16 * col + w < width) dest[w] = x[w];
}
"""


@lru_cache(maxsize=1)
def _kernel():
    import cupy
    return cupy.RawKernel(_CHACHA20_SOURCE + _SOURCE, 'expand_masks')


def expand_cuda(out, seed, domain, first, parts, width, stride):
    """Fill rows of the flat int32 device array ``out``, whose rows start ``stride`` words apart."""
    import cupy
    if not isinstance(out, cupy.ndarray) or not isinstance(seed, cupy.ndarray):
        raise ValueError("Expected device arrays")
    _check_seed(seed, domain)
    if (type(stride) is not int or type(width) is not int or not width <= stride <= sys.maxsize // 4
            or stride <= 0 or out.size % stride or not out.flags.c_contiguous
            or out.dtype != numpy.int32 or not seed.flags.c_contiguous or not seed.dtype.isnative
            or out.device != seed.device or out.device != cupy.cuda.Device()):
        raise ValueError("Invalid compact device storage")
    rows = out.size // stride
    workers = rows * check_layout(first, rows, parts, width)
    if workers > (2**31 - 1) * 128:
        raise ValueError("Compact mask launch exceeds grid limit")
    if workers:
        _kernel()(((workers + 127) // 128,), (128,), (
            out, seed, numpy.uint32(domain), numpy.uint64(first), numpy.uint64(rows),
            numpy.uint32(parts), numpy.uint32(width), numpy.uint64(stride)))
