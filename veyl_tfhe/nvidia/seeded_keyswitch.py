"""Experimental fused ChaCha20 mask generation for a centered-NAF key switch."""

from functools import lru_cache

from ..cuda_env import ensure_cuda_path

ensure_cuda_path()

import cupy
import numpy

from .naf import NAF_SOURCE
from .primitives import _prepare_input, _prepare_output


_CHACHA20_SOURCE = r"""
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

// RFC 8439 block. Nonce words identify the domain, input coefficient and level.
// The counter identifies a block of 16 consecutive output mask coefficients.
__device__ __forceinline__ void mask_block(
        u32 x[16], const u32 *seed, u32 counter, u32 j, u32 level) {
    u32 initial[16] = {0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
                       seed[0], seed[1], seed[2], seed[3],
                       seed[4], seed[5], seed[6], seed[7],
                       counter, 0x314b534b, j, level};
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

_SOURCE = NAF_SOURCE + _CHACHA20_SOURCE + r"""
extern "C" __global__ void build_bodies(
        u32 *body, const u32 *seed, const u32 *out_secret, const u32 *in_secret,
        int input_size, int levels, int output_size) {
    unsigned int blocks = (output_size + 15) / 16;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = i / blocks;
    if (row >= (size_t)input_size * levels) return;
    u32 col = i % blocks, level = row % levels, j = row / levels;
    u32 x[16];
    mask_block(x, seed, col, j, level);
    u32 dot = col == 0 ? in_secret[j] << (31 - level) : 0u;
    #pragma unroll
    for (int w = 0; w < 16; ++w)
        if (16 * col + w < output_size) dot += x[w] * out_secret[16 * col + w];
    atomicAdd(body + row, dot);
}

// Each thread handles 16 output words and a tile of 16 input coefficients.
extern "C" __global__ void switch_mask(
        u32 *out, const u32 *seed, const u32 *a,
        int batch, int input_size, int levels, int output_size) {
    u32 blocks = (output_size + 15) / 16, tiles = (input_size + 15) / 16;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    u32 col = i % blocks;
    size_t tile = i / blocks, b = tile / tiles;
    if (b >= batch) return;
    int first = (tile % tiles) * 16;
    u32 sum[16] = {};
    for (int j = first; j < input_size && j < first + 16; ++j) {
        u32 pos, neg;
        centered_naf_aligned(a[b * (size_t)input_size + j] + (1u << (31 - levels)), levels, pos, neg);
        for (u32 active = pos | neg; active; ) {
            u32 level = __clz(active), bit = 0x80000000u >> level;
            active ^= bit;
            u32 x[16];
            mask_block(x, seed, col, j, level);
            #pragma unroll
            for (int w = 0; w < 16; ++w) sum[w] += (pos & bit) ? -x[w] : x[w];
        }
    }
    #pragma unroll
    for (int w = 0; w < 16; ++w)
        if (16 * col + w < output_size) atomicAdd(out + b * (size_t)output_size + 16 * col + w, sum[w]);
}

// One block per ciphertext. Round once after summing the entire residual.
extern "C" __global__ void switch_body(
        u32 *out, float *cv, const u32 *body, const u32 *a, const u32 *b,
        float variance, int input_size, int levels) {
    int t = threadIdx.x;
    u32 offset = 1u << (31 - levels), sum = 0, count = 0;
    long long residual = 0;
    for (int j = t; j < input_size; j += blockDim.x) {
        u32 tmp = a[(size_t)blockIdx.x * input_size + j] + offset;
        residual += ks_residual_i64(tmp, offset, 2 * offset - 1);
        u32 pos, neg;
        centered_naf_aligned(tmp, levels, pos, neg);
        for (u32 active = pos | neg; active; ) {
            u32 level = __clz(active), bit = 0x80000000u >> level;
            active ^= bit;
            u32 v = body[(size_t)j * levels + level];
            sum += (pos & bit) ? -v : v;
            ++count;
        }
    }
    __shared__ u32 sums[128], counts[128];
    __shared__ long long residuals[128];
    sums[t] = sum; counts[t] = count; residuals[t] = residual;
    __syncthreads();
    for (int stride = 64; stride; stride >>= 1) {
        if (t < stride) {
            sums[t] += sums[t + stride]; counts[t] += counts[t + stride];
            residuals[t] += residuals[t + stride];
        }
        __syncthreads();
    }
    if (t == 0) {
        out[blockIdx.x] = b[blockIdx.x] + sums[0] - (u32)round_half_even_div2(residuals[0]);
        cv[blockIdx.x] = counts[0] * variance;
    }
}
"""


@lru_cache(maxsize=1)
def _module():
    return cupy.RawModule(code=_SOURCE)


def _launch(name, workers, args):
    if workers:
        _module().get_function(name)(((workers + 127) // 128,), (128,), args)


def build_bodies(noise, seed, out_key, in_key):
    n, levels = noise.shape
    out_key = cupy.ascontiguousarray(out_key, dtype=cupy.int32)
    in_key = cupy.ascontiguousarray(in_key, dtype=cupy.int32)
    m = out_key.size
    _launch('build_bodies', n * levels * ((m + 15) // 16), (
        noise, seed, out_key, in_key, numpy.int32(n), numpy.int32(levels), numpy.int32(m)))


def keyswitch(result, ks, sample):
    n, levels = ks.bodies.shape
    m, batch = ks.output_size, sample.b.size
    out, out_view = _prepare_output(result.a, (batch, m))
    body, body_view = _prepare_output(result.b, (batch,))
    cv, cv_view = _prepare_output(result.current_variances, (batch,))
    a = _prepare_input(sample.a, (batch, n), numpy.int32)
    b = _prepare_input(sample.b, (batch,), numpy.int32)
    from .profiling import stage
    with stage('key_switch_kernels', launches=3 if batch else 0):
        out.fill(0)
        _launch('switch_mask', batch * ((n + 15) // 16) * ((m + 15) // 16), (
            out, ks.seed, a, numpy.int32(batch), numpy.int32(n), numpy.int32(levels), numpy.int32(m)))
        if batch:
            _module().get_function('switch_body')((batch,), (128,), (
                body, cv, ks.bodies, a, b, numpy.float32(ks.params.min_noise**2),
                numpy.int32(n), numpy.int32(levels)))
    for work, view in ((out, out_view), (body, body_view), (cv, cv_view)):
        if view is not None:
            view[...] = work.reshape(view.shape)
