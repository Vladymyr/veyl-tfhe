from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from functools import lru_cache, wraps
import logging
import math
import os
import pickle
import sys
from threading import Lock, RLock
import weakref

import numpy

from .._env import env_flag_enabled, env_flag_strict_on, env_int, env_mode_with_fallback
from .._serialization import load_array, load_object
from ._workspace import monolithic_variant, workspace_cache_budget_bytes
from .config import RingConfig
from .key_layout import convert_key_layout, natural_host_coeffs
from ._driver import (
    CudaDriverError,
    NULL_PTR,
    check_cuda as _check_cuda,
    cached_kernel_compiler,
    compile_module as _compile_module,
    launch_1d as _launch_1d,
    launch_blockwise as _launch_blockwise,
    launch_cooperative_blockwise as _launch_cooperative_blockwise,
    )
from .field_arithmetic import GOLDILOCKS_PRELUDE
from .ntt1024_core import NTT1024_CORE_SOURCE, fused_ntt1024_host_tables
from .ntt2048_core import NTT2048_CORE_SOURCE, fused_ntt2048_host_tables
from .ntt2048_crt import (
    NTT2048_CRT28_CORE_SOURCE,
    NTT2048_FIELD_CRT28,
    NTT2048_FIELD_GOLDILOCKS,
    crt28_ntt2048_host_tables,
    normalize_ntt2048_field,
    requested_ntt2048_field,
    validate_crt28_ntt2048_bounds,
    )
from .ntt_large_core import (
    NTT_LARGE_CORE_SOURCE,
    fused_ntt4096_host_tables,
    fused_ntt8192_host_tables,
    )
from .ntt import NegacyclicNTT, _device_tables as _ntt_device_tables
from .primitives import _compile_kernels as _compile_primitives
from .profiling import stage as _profile_stage
from .runtime import ensure_cuda_path
from .streams import (
    current_stream_key,
    device_context,
    event_status,
    record_stream_event,
    stream_key_for,
    )

from ..tgsw import TGswParams
from ..transform import ntt_cpu


try:
    ensure_cuda_path()
    import cupy
except Exception:  # pragma: no cover - imported transitively in tests
    cupy = None

_REAL_CUPY = cupy

from cuda.bindings import driver


logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def _nvidia_log_threshold() -> int | None:
    # Read once: _log_nvidia is called per blind-rotate chunk in fallback
    # paths, and re-parsing the environment variable each time is pure
    # overhead. Cached because the setting does not change within a run.
    mode = os.getenv('VEYL_NVIDIA_LOG', '').strip().lower()
    if mode in ('', '0', 'false', 'no', 'off'):
        return None
    if mode == 'debug':
        return logging.DEBUG
    return logging.INFO


def _log_nvidia(level: int, message: str, *args, exc_info=False):
    logger.log(level, message, *args, exc_info=exc_info)

    threshold = _nvidia_log_threshold()
    if threshold is None or level < threshold:
        return

    text = message % args if args else message
    print(f"[veyl_tfhe.nvidia.tgsw] {logging.getLevelName(level)}: {text}", file=sys.stderr)


_BLOCK_SIZE = 256
_FIELD_MODULUS = 2**64 - 2**32 + 1
_MONOLITHIC_BLOCK_SIZE = 512
_MONOLITHIC_2048_BLOCK_SIZE = 512
_GROUPED256_2048_BLOCK_SIZE = 256
_MONOLITHIC_4096_BLOCK_SIZE = 512
_COOP_1024_BLOCK_SIZE = 256
_COOP_1024_BLOCKS_PER_SAMPLE = 2
# GTX 1650 Ti interleaved measurements support batches through eight.
# See docs/performance.md for timings and the occupancy limit.
_COOP_1024_MAX_BATCH = 8
_COOP_2048_BLOCK_SIZE = 256
_COOP_2048_BLOCKS_PER_SAMPLE = 2
# Cooperative dispatch cap; the occupancy query can lower this limit on other devices.
_COOP_2048_MAX_BATCH = 8
_MONOLITHIC_CHUNK_SIZE_OVERRIDE = env_int('VEYL_MONOLITHIC_CHUNK_SIZE', None, minimum=1)
_MONOLITHIC_SHARED_MEMORY_BYTES = 48 * 1024
_FUSED_LARGE_NTT_BLOCK_SIZE = 512
_FUSED_4096_SHARED_MEMORY_BYTES = 32 * 1024
_FUSED_8192_SHARED_MEMORY_BYTES = 64 * 1024
_COOP_LARGE_BLOCKS_PER_SAMPLE = 16
_COOP_4096_BLOCK_SIZE = 192
_COOP_4096_SHARED_MEMORY_BYTES = 12 * 1024
_COOP_8192_BLOCK_SIZE = 384
_COOP_8192_SHARED_MEMORY_BYTES = 24 * 1024
_COOP_LARGE_BARRIER_SLOTS_PER_SAMPLE = 10

_EXTERNAL_PRODUCT_SOURCE = r"""
extern "C" __global__ void external_product_accumulate(
        const unsigned long long *__restrict__ sample,
        const unsigned long long *__restrict__ key,
        unsigned long long *result,
        const int *__restrict__ key_step,
        int key_row_stride,
        int batch_len,
        int input_polynomials,
        int decomp_length,
        int output_polynomials,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int coeff_idx = idx % degree;
    int output_poly_idx = (idx / degree) % output_polynomials;
    int batch_idx = idx / (output_polynomials * degree);
    int key_row_offset = (*key_step) * key_row_stride;

    unsigned long long accum = 0ULL;
    for (int input_poly_idx = 0; input_poly_idx < input_polynomials; ++input_poly_idx)
    {
        for (int decomp_idx = 0; decomp_idx < decomp_length; ++decomp_idx)
        {
            int sample_index =
                (((batch_idx * input_polynomials + input_poly_idx) * decomp_length + decomp_idx)
                * degree)
                + coeff_idx;
            int key_index = key_row_offset +
                (((input_poly_idx * decomp_length + decomp_idx) * output_polynomials + output_poly_idx)
                * degree)
                + coeff_idx;

            accum = add_mod(accum, mul_mod(sample[sample_index], __ldg(key + key_index)));
        }
    }

    result[idx] = accum;
}

extern "C" __global__ void external_product_accumulate_2x2x2(
        const unsigned long long *__restrict__ sample,
        const unsigned long long *__restrict__ key,
        unsigned long long *result,
        const int *__restrict__ key_step,
        int key_row_stride,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int coeff_idx = idx % degree;
    int output_poly_idx = (idx / degree) & 1;
    int batch_idx = idx / (degree << 1);
    int sample_base = batch_idx * (degree << 2) + coeff_idx;
    int key_base = (*key_step) * key_row_stride + output_poly_idx * degree + coeff_idx;

    unsigned long long accum = 0ULL;
    accum = add_mod(accum, mul_mod(__ldg(sample + sample_base), __ldg(key + key_base)));
    accum = add_mod(accum, mul_mod(__ldg(sample + sample_base + degree), __ldg(key + key_base + (degree << 1))));
    accum = add_mod(accum, mul_mod(__ldg(sample + sample_base + (degree << 1)), __ldg(key + key_base + (degree << 2))));
    accum = add_mod(accum, mul_mod(__ldg(sample + sample_base + 3 * degree), __ldg(key + key_base + 3 * (degree << 1))));

    result[idx] = accum;
}

extern "C" __global__ void decompose_tlwe(
        const int *accum,
        int *result,
        int output_polynomials,
        int decomp_length,
        int degree,
        int log2_base,
        int mask,
        int half_base,
        int offset,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int coeff_idx = idx % degree;
    int decomp_idx = (idx / degree) % decomp_length;
    int poly_idx = (idx / (degree * decomp_length)) % output_polynomials;
    int batch_idx = idx / (output_polynomials * decomp_length * degree);

    int sample_index = ((batch_idx * output_polynomials + poly_idx) * degree) + coeff_idx;
    int shift = 32 - (decomp_idx + 1) * log2_base;
    int sample = accum[sample_index] + offset;

    result[idx] = ((sample >> shift) & mask) - half_base;
}

extern "C" __global__ void decompose_tlwe_shifted(
        const int *__restrict__ source_accum,
        int *result,
        const int *__restrict__ powers,
        const int *__restrict__ power_step,
        int power_count,
        int output_polynomials,
        int decomp_length,
        int degree,
        int log2_base,
        int mask,
        int half_base,
        int offset,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int coeff_idx = idx % degree;
    int decomp_idx = (idx / degree) % decomp_length;
    int poly_idx = (idx / (degree * decomp_length)) % output_polynomials;
    int batch_idx = idx / (output_polynomials * decomp_length * degree);
    int poly_base = ((batch_idx * output_polynomials) + poly_idx) * degree;

    int power = __ldg(powers + batch_idx * power_count + (*power_step));
    int mod = degree << 1;
    power %= mod;
    if (power < 0)
    {
        power += mod;
    }

    unsigned int shifted_value;
    if (power < degree)
    {
        if (coeff_idx < power)
        {
            int src_idx = degree - power + coeff_idx;
            shifted_value = 0u - (unsigned int)__ldg(source_accum + poly_base + src_idx);
        }
        else
        {
            int src_idx = coeff_idx - power;
            shifted_value = (unsigned int)__ldg(source_accum + poly_base + src_idx);
        }
    }
    else
    {
        int shifted = power - degree;
        if (coeff_idx < shifted)
        {
            int src_idx = degree - shifted + coeff_idx;
            shifted_value = (unsigned int)__ldg(source_accum + poly_base + src_idx);
        }
        else
        {
            int src_idx = coeff_idx - shifted;
            shifted_value = 0u - (unsigned int)__ldg(source_accum + poly_base + src_idx);
        }
    }

    shifted_value -= (unsigned int)__ldg(source_accum + poly_base + coeff_idx);

    int shift = 32 - (decomp_idx + 1) * log2_base;
    int sample = (int)shifted_value + offset;
    result[idx] = ((sample >> shift) & mask) - half_base;
}
"""

_MONOLITHIC_BLIND_ROTATE_SOURCE = r"""
__device__ inline unsigned long long lsh_mod(
        const unsigned long long *__restrict__ shift_powers,
        unsigned long long value,
        int shift)
{
    if (shift == 0)
    {
        return value;
    }
    return mul_mod(value, __ldg(shift_powers + shift));
}

__device__ inline int ff_to_i32(unsigned long long value)
{
    const unsigned long long med = MODULUS >> 1;
    return (int)value - (int)(value > med);
}

__device__ inline void ff_swap(unsigned long long *a, unsigned long long *b)
{
    unsigned long long t = *b;
    *b = *a;
    *a = t;
}

__device__ inline void ff_ntt2(unsigned long long *r0, unsigned long long *r1)
{
    unsigned long long t = sub_mod(*r0, *r1);
    *r0 = add_mod(*r0, *r1);
    *r1 = t;
}

__device__ inline void ff_ntt2_pair(unsigned long long *r)
{
    ff_ntt2(&r[0], &r[1]);
}

__device__ inline void ff_nttinv2(unsigned long long *r0, unsigned long long *r1)
{
    ff_ntt2(r0, r1);
}

__device__ inline void ff_nttinv2_pair(unsigned long long *r)
{
    ff_ntt2(&r[0], &r[1]);
}

__device__ inline void ff_ntt8(
        unsigned long long *r,
        const unsigned long long *__restrict__ shift_powers)
{
    ff_ntt2(&r[0], &r[4]);
    ff_ntt2(&r[1], &r[5]);
    ff_ntt2(&r[2], &r[6]);
    ff_ntt2(&r[3], &r[7]);
    r[5] = lsh_mod(shift_powers, r[5], 24);
    r[6] = lsh_mod(shift_powers, r[6], 48);
    r[7] = lsh_mod(shift_powers, r[7], 72);
    ff_ntt2(&r[0], &r[2]);
    ff_ntt2(&r[1], &r[3]);
    r[3] = lsh_mod(shift_powers, r[3], 48);
    ff_ntt2(&r[4], &r[6]);
    ff_ntt2(&r[5], &r[7]);
    r[7] = lsh_mod(shift_powers, r[7], 48);
    ff_ntt2_pair(&r[0]);
    ff_ntt2_pair(&r[2]);
    ff_ntt2_pair(&r[4]);
    ff_ntt2_pair(&r[6]);
    ff_swap(&r[1], &r[4]);
    ff_swap(&r[3], &r[6]);
}

__device__ inline void ff_nttinv8(
        unsigned long long *r,
        const unsigned long long *__restrict__ shift_powers)
{
    ff_nttinv2(&r[0], &r[4]);
    ff_nttinv2(&r[1], &r[5]);
    ff_nttinv2(&r[2], &r[6]);
    ff_nttinv2(&r[3], &r[7]);
    r[5] = lsh_mod(shift_powers, r[5], 168);
    r[6] = lsh_mod(shift_powers, r[6], 144);
    r[7] = lsh_mod(shift_powers, r[7], 120);
    ff_nttinv2(&r[0], &r[2]);
    ff_nttinv2(&r[1], &r[3]);
    r[3] = lsh_mod(shift_powers, r[3], 144);
    ff_nttinv2(&r[4], &r[6]);
    ff_nttinv2(&r[5], &r[7]);
    r[7] = lsh_mod(shift_powers, r[7], 144);
    ff_nttinv2_pair(&r[0]);
    ff_nttinv2_pair(&r[2]);
    ff_nttinv2_pair(&r[4]);
    ff_nttinv2_pair(&r[6]);
    ff_swap(&r[1], &r[4]);
    ff_swap(&r[3], &r[6]);
}

__device__ inline void ff_ntt8x2_lsh(
        unsigned long long *s,
        unsigned int col,
        const unsigned long long *__restrict__ shift_powers)
{
    if (col != 1)
    {
        return;
    }

    #pragma unroll
    for (int j = 1; j < 8; ++j)
    {
        s[j] = lsh_mod(shift_powers, s[j], 12 * j);
    }
}

__device__ inline void ff_nttinv8x2_lsh(
        unsigned long long *s,
        unsigned int col,
        const unsigned long long *__restrict__ shift_powers)
{
    if (col != 1)
    {
        return;
    }

    #pragma unroll
    for (int j = 1; j < 8; ++j)
    {
        s[j] = lsh_mod(shift_powers, s[j], 192 - 12 * j);
    }
}

__device__ inline void ff_ntt8x8_lsh(
        unsigned long long *s,
        unsigned int col,
        const unsigned long long *__restrict__ shift_powers)
{
    if (col == 0)
    {
        return;
    }

    #pragma unroll
    for (int j = 1; j < 8; ++j)
    {
        s[j] = lsh_mod(shift_powers, s[j], 3 * (int)col * j);
    }
}

__device__ inline void ff_nttinv8x8_lsh(
        unsigned long long *s,
        unsigned int col,
        const unsigned long long *__restrict__ shift_powers)
{
    if (col == 0)
    {
        return;
    }

    #pragma unroll
    for (int j = 1; j < 8; ++j)
    {
        s[j] = lsh_mod(shift_powers, s[j], 192 - 3 * (int)col * j);
    }
}

__device__ inline void ff_index3d_from1d(
        uint3 *t3d,
        unsigned int t1d,
        unsigned int dim_x,
        unsigned int dim_y,
        unsigned int dim_z)
{
    t3d->x = t1d % dim_x;
    t1d /= dim_x;
    t3d->y = t1d % dim_y;
    t3d->z = t1d / dim_y;
}

__device__ inline void ff_forward_core_1024(
        unsigned long long *r,
        unsigned long long *s,
        const unsigned long long *__restrict__ twd,
        const unsigned long long *__restrict__ shift_powers,
        unsigned int t1d)
{
    uint3 t3d;
    ff_index3d_from1d(&t3d, t1d, 8, 8, 2);

    unsigned long long *ptr;

    ff_ntt8(r, shift_powers);
    ff_ntt8x2_lsh(r, t3d.z, shift_powers);
    ptr = &s[(t3d.y << 7) | (t3d.z << 6) | (t3d.x << 2)];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[((i >> 2) << 5) | (i & 0x3)] = r[i];
    }
    __syncthreads();

    ptr = &s[(t3d.z << 9) | (t3d.y << 3) | t3d.x];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = ptr[i << 6];
    }
    ff_ntt2_pair(r);
    ff_ntt2_pair(r + 2);
    ff_ntt2_pair(r + 4);
    ff_ntt2_pair(r + 6);
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[i << 6] = r[i];
    }
    __syncthreads();

    ptr = &s[t1d];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = mul_mod(ptr[i << 7], __ldg(twd + (i << 7) + t1d));
    }
    ff_ntt8(r, shift_powers);
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[i << 7] = r[i];
    }
    __syncthreads();

    ptr = &s[((t1d >> 2) << 5) | (t3d.x & 0x3)];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = ptr[i << 2];
    }
    ff_ntt8x8_lsh(r, t1d >> 4, shift_powers);
    ff_ntt8(r, shift_powers);
}

__device__ inline void ff_inverse_core_1024(
        unsigned long long *r,
        unsigned long long *s,
        const unsigned long long *__restrict__ twd,
        const unsigned long long *__restrict__ shift_powers,
        unsigned int t1d)
{
    uint3 t3d;
    ff_index3d_from1d(&t3d, t1d, 8, 8, 2);

    unsigned long long *ptr;

    ff_nttinv8(r, shift_powers);
    ff_nttinv8x2_lsh(r, t3d.z, shift_powers);
    ptr = &s[(t3d.y << 7) | (t3d.z << 6) | (t3d.x << 2)];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[((i >> 2) << 5) | (i & 0x3)] = r[i];
    }
    __syncthreads();

    ptr = &s[(t3d.z << 9) | (t3d.y << 3) | t3d.x];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = ptr[i << 6];
    }
    ff_ntt2_pair(r);
    ff_ntt2_pair(r + 2);
    ff_ntt2_pair(r + 4);
    ff_ntt2_pair(r + 6);
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[i << 6] = r[i];
    }
    __syncthreads();

    ptr = &s[t1d];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = mul_mod(ptr[i << 7], __ldg(twd + (i << 7) + t1d));
    }
    ff_nttinv8(r, shift_powers);
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        ptr[i << 7] = r[i];
    }
    __syncthreads();

    ptr = &s[((t1d >> 2) << 5) | (t3d.x & 0x3)];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = ptr[i << 2];
    }
    ff_nttinv8x8_lsh(r, t1d >> 4, shift_powers);
    ff_nttinv8(r, shift_powers);
}

__device__ inline void ff_forward_i32_shared_1024(
        unsigned long long *in_out,
        unsigned long long *temp,
        const unsigned long long *__restrict__ cdata,
        const unsigned long long *__restrict__ shift_powers,
        unsigned int thread_in_xform)
{
    unsigned long long r[8];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = in_out[(i << 7) + thread_in_xform];
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = mul_mod(r[i], __ldg(cdata + 1024 + (i << 7) + thread_in_xform));
    }
    ff_forward_core_1024(r, temp, cdata, shift_powers, thread_in_xform);
    __syncthreads();
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        in_out[(i << 7) + thread_in_xform] = r[i];
    }
}

__device__ inline void ff_inverse_i32_shared_add_1024(
        int *out,
        unsigned long long *in,
        unsigned long long *temp,
        const unsigned long long *__restrict__ cdata,
        const unsigned long long *__restrict__ shift_powers,
        unsigned int thread_in_xform)
{
    unsigned long long r[8];
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = in[(i << 7) + thread_in_xform];
    }
    __syncthreads();
    ff_inverse_core_1024(r, temp, cdata, shift_powers, thread_in_xform);
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        r[i] = mul_mod(r[i], __ldg(cdata + 1024 + (i << 7) + thread_in_xform));
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int i = 0; i < 8; ++i)
    {
        out[(i << 7) + thread_in_xform] += ff_to_i32(r[i]);
    }
}

__device__ inline void ff_noop_shared_1024()
{
    __syncthreads();
    __syncthreads();
    __syncthreads();
    __syncthreads();
    __syncthreads();
}

template<bool SwizzledInput = false>
__device__ inline void shared_pack_twist_bitreverse_digit_2048(
        unsigned long long *output,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twist,
        unsigned int tid)
{
    unsigned int power_lo = (unsigned int)(power & 2047);
    unsigned int power_hi = (unsigned int)(power >> 11);

    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        unsigned int cmp = (unsigned int)(i < power_lo);
        unsigned int neg = -(cmp ^ power_hi);
        unsigned int pos = -((1U - cmp) ^ power_hi);

        int shifted = shared_accum[shared_base | ((int)(i - power) & 2047)];
        shifted = (shifted & (int)pos) + ((-shifted) & (int)neg);
        shifted -= shared_accum[shared_base | (int)i];
        shifted += offset;

        int digit = ((shifted >> decomp_shift) & mask) - half_base;
        unsigned int dst = __ldg(bitrev + i);
        if constexpr (SwizzledInput) dst = ntt2048_swizzle(dst);
        output[dst] = mul_mod(
            signed_to_field((long long)digit),
            __ldg(forward_twist + i));
    }

    __syncthreads();
}

__device__ inline void shared_ntt_inplace_2048(
        unsigned long long *data,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid)
{
    #pragma unroll
    for (int stage = 0; stage < 11; ++stage)
    {
        int half_m = 1 << stage;
        int step = half_m << 1;

        for (int pair = (int)tid; pair < 1024; pair += (int)blockDim.x)
        {
            int group = pair / half_m;
            int offset = pair - group * half_m;
            int left = group * step + offset;
            int right = left + half_m;
            int twiddle_index = offset * (2048 / step);

            unsigned long long u = data[left];
            unsigned long long v = mul_mod(data[right], __ldg(twiddles + twiddle_index));

            data[left] = add_mod(u, v);
            data[right] = sub_mod(u, v);
        }

        __syncthreads();
    }
}

__device__ inline void shared_zero_u64_2048(unsigned long long *data, unsigned int tid)
{
    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        data[i] = 0ULL;
    }

    __syncthreads();
}

__device__ inline void shared_accumulate_product_2048(
        unsigned long long *result,
        const unsigned long long *sample,
        const unsigned long long *__restrict__ key_row,
        int key_base,
        unsigned int tid)
{
    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        result[i] = add_mod(result[i], mul_mod(sample[i], __ldg(key_row + key_base + (int)i)));
    }

    __syncthreads();
}

__device__ inline void shared_bitreverse_copy_2048(
        const unsigned long long *input,
        unsigned long long *output,
        const unsigned int *__restrict__ bitrev,
        unsigned int tid)
{
    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        unsigned int dst = __ldg(bitrev + i);
        output[dst] = input[i];
    }

    __syncthreads();
}

__device__ inline void shared_inverse_add_torus32_2048(
        int *shared_accum,
        int shared_base,
        const unsigned long long *input,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        unsigned int tid)
{
    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        unsigned long long value = mul_mod(input[i], __ldg(inverse_twist_scaled + i));
        unsigned int addend_low = (unsigned int)shared_accum[shared_base | (int)i];
        unsigned int value_low = (unsigned int)ff_to_i32(value);
        shared_accum[shared_base | (int)i] = (int)(addend_low + value_low);
    }

    __syncthreads();
}

__device__ inline void shared_inverse_store_add_torus32_2048(
        int *dest_accum,
        const int *shared_accum,
        int shared_base,
        unsigned int dest_base,
        const unsigned long long *input,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        unsigned int tid)
{
    for (unsigned int i = tid; i < 2048U; i += blockDim.x)
    {
        unsigned long long value = mul_mod(input[i], __ldg(inverse_twist_scaled + i));
        unsigned int addend_low = (unsigned int)shared_accum[shared_base | (int)i];
        unsigned int value_low = (unsigned int)ff_to_i32(value);
        dest_accum[dest_base + i] = (int)(addend_low + value_low);
    }

    __syncthreads();
}

__device__ inline void shared_pack_twist_bitreverse_digit_4096(
        unsigned long long *output,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twist,
        unsigned int tid)
{
    unsigned int power_lo = (unsigned int)(power & 4095);
    unsigned int power_hi = (unsigned int)(power >> 12);

    for (unsigned int i = tid; i < 4096U; i += blockDim.x)
    {
        unsigned int cmp = (unsigned int)(i < power_lo);
        unsigned int neg = -(cmp ^ power_hi);
        unsigned int pos = -((1U - cmp) ^ power_hi);

        int shifted = shared_accum[shared_base | ((int)(i - power) & 4095)];
        shifted = (shifted & (int)pos) + ((-shifted) & (int)neg);
        shifted -= shared_accum[shared_base | (int)i];
        shifted += offset;

        int digit = ((shifted >> decomp_shift) & mask) - half_base;
        unsigned int dst = __ldg(bitrev + i);
        output[dst] = mul_mod(
            signed_to_field((long long)digit),
            __ldg(forward_twist + i));
    }

    __syncthreads();
}

__device__ inline void shared_ntt_inplace_4096(
        unsigned long long *data,
        const unsigned long long *__restrict__ twiddles,
        unsigned int tid)
{
    #pragma unroll
    for (int stage = 0; stage < 12; ++stage)
    {
        int half_m = 1 << stage;
        int step = half_m << 1;

        for (int pair = (int)tid; pair < 2048; pair += (int)blockDim.x)
        {
            int group = pair / half_m;
            int offset = pair - group * half_m;
            int left = group * step + offset;
            int right = left + half_m;
            int twiddle_index = offset * (4096 / step);

            unsigned long long u = data[left];
            unsigned long long v = mul_mod(data[right], __ldg(twiddles + twiddle_index));

            data[left] = add_mod(u, v);
            data[right] = sub_mod(u, v);
        }

        __syncthreads();
    }
}

__device__ inline void shared_accumulate_product_4096(
        unsigned long long *result,
        const unsigned long long *sample,
        const unsigned long long *__restrict__ key_row,
        int key_base,
        unsigned int tid)
{
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane)
    {
        unsigned int idx = tid + ((unsigned int)lane << 9);
        result[lane] = add_mod(result[lane], mul_mod(sample[idx], __ldg(key_row + key_base + (int)idx)));
    }

    __syncthreads();
}

__device__ inline void shared_store_bitreverse_4096(
        unsigned long long *output,
        const unsigned long long *input,
        const unsigned int *__restrict__ bitrev,
        unsigned int tid)
{
    #pragma unroll
    for (int lane = 0; lane < 8; ++lane)
    {
        unsigned int idx = tid + ((unsigned int)lane << 9);
        unsigned int dst = __ldg(bitrev + idx);
        output[dst] = input[lane];
    }

    __syncthreads();
}

__device__ inline void shared_inverse_store_add_torus32_4096(
        int *dest_accum,
        const int *shared_accum,
        int shared_base,
        const unsigned long long *input,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        unsigned int tid)
{
    for (unsigned int i = tid; i < 4096U; i += blockDim.x)
    {
        unsigned long long value = mul_mod(input[i], __ldg(inverse_twist_scaled + i));
        unsigned int addend_low = (unsigned int)shared_accum[shared_base | (int)i];
        unsigned int value_low = (unsigned int)ff_to_i32(value);
        dest_accum[shared_base | (int)i] = (int)(addend_low + value_low);
    }

    __syncthreads();
}

#if VEYL_HAS_DEGREE(1024)
extern "C" __global__ void __launch_bounds__(512) blind_rotate_chunk_1024_2x2(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned long long *__restrict__ cdata_fw,
        const unsigned long long *__restrict__ cdata_inv,
        const unsigned long long *__restrict__ shift_powers,
        int power_count,
        int key_row_stride,
        int chunk_size,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int batch_id = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int transform_id = tid >> 7;
    const unsigned int mask_id = transform_id & 1U;
    const unsigned int thread_in_transform = tid & 127U;
    const unsigned int batch_base = batch_id << 11;
    const int base_step = *loop_offset;

    __shared__ unsigned long long sh[5 * 1024];
    __shared__ int shared_accum[2 * 1024];

    if (tid < (2U * 128U))
    {
        #pragma unroll
        for (unsigned int i = 0; i < 8; ++i)
        {
            unsigned int coeff_idx = (i << 7) + thread_in_transform;
            shared_accum[(mask_id << 10) + coeff_idx] =
                __ldg(source_accum + batch_base + (mask_id << 10) + coeff_idx);
        }
    }

    __syncthreads();

    const int power_base = (int)batch_id * power_count;
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step_idx = base_step + local_step;
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx);
        power &= 2047;

        for (int i = (int)tid; i < 1024; i += 512)
        {
            unsigned int cmp = (unsigned int)(i < (power & 1023));
            unsigned int neg = -(cmp ^ (unsigned int)(power >> 10));
            unsigned int pos = -((1U - cmp) ^ (unsigned int)(power >> 10));

            #pragma unroll
            for (int local_mask = 0; local_mask < 2; ++local_mask)
            {
                int shifted = shared_accum[(local_mask << 10) | ((i - power) & 1023)];
                shifted = (shifted & (int)pos) + ((-shifted) & (int)neg);
                shifted -= shared_accum[(local_mask << 10) | i];
                shifted += offset;

                #pragma unroll
                for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
                {
                    int decomp_shift = 32 - (local_decomp + 1) * log2_base;
                    int digit = ((shifted >> decomp_shift) & mask) - half_base;
                    sh[((local_decomp << 1) | local_mask) * 1024 + i] =
                        signed_to_field((long long)digit);
                }
            }
        }

        __syncthreads();

        ff_forward_i32_shared_1024(
            sh + transform_id * 1024,
            sh + transform_id * 1024,
            cdata_fw,
            shift_powers,
            thread_in_transform);

        __syncthreads();

        // Both output masks accumulate in one pass, so each transformed digit
        // is loaded from shared memory once instead of twice and one
        // block-wide barrier disappears. Writes are race-free: a thread
        // stores only to its own idx of sh[0]/sh[4], and the j=0 stores land
        // in [0, 512) while j=1 reads [512, 1024) of the input buffers.
        {
            #pragma unroll
            for (int j = 0; j < 2; ++j)
            {
                int idx = (j << 9) + (int)tid;
                unsigned long long t0 = 0ULL;
                unsigned long long t1 = 0ULL;
                #pragma unroll
                for (int mask_in = 0; mask_in < 2; ++mask_in)
                {
                    #pragma unroll
                    for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
                    {
                        unsigned long long a =
                            sh[((local_decomp << 1) | mask_in) * 1024 + idx];
                        int key_idx =
                            (((mask_in << 2) | (local_decomp << 1)) << 10) + idx;
                        t0 = add_mod(t0, mul_mod(a, __ldg(key_row + key_idx)));
                        t1 = add_mod(t1, mul_mod(a, __ldg(key_row + key_idx + 1024)));
                    }
                }
                sh[idx] = t0;
                sh[4 * 1024 + idx] = t1;
            }
            __syncthreads();
        }

        if (tid < (2U * 128U))
        {
            int temp_id = mask_id == 0 ? 0 : 4;
            ff_inverse_i32_shared_add_1024(
                shared_accum + (mask_id << 10),
                sh + temp_id * 1024,
                sh + temp_id * 1024,
                cdata_inv,
                shift_powers,
                thread_in_transform);
        }
        else
        {
            ff_noop_shared_1024();
        }

        __syncthreads();
    }

    if (tid < (2U * 128U))
    {
        #pragma unroll
        for (unsigned int i = 0; i < 8; ++i)
        {
            unsigned int coeff_idx = (i << 7) + thread_in_transform;
            dest_accum[batch_base + (mask_id << 10) + coeff_idx] =
                shared_accum[(mask_id << 10) + coeff_idx];
        }
    }
}
#endif

#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void blind_rotate_chunk_2048_2x2(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twiddles,
        const unsigned long long *__restrict__ inverse_twiddles,
        const unsigned long long *__restrict__ forward_twist,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        int power_count,
        int key_row_stride,
        int chunk_size,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int batch_id = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int batch_base = batch_id << 12;
    const int base_step = *loop_offset;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned long long *transform_buffer = (unsigned long long *)shared_raw;
    unsigned long long *output_buffer0 = transform_buffer + 2048;
    unsigned long long *output_buffer1 = output_buffer0 + 2048;
    int *shared_accum = (int *)(output_buffer1 + 2048);

    for (unsigned int i = tid; i < 4096U; i += blockDim.x)
    {
        shared_accum[i] = __ldg(source_accum + batch_base + i);
    }

    __syncthreads();

    const int power_base = (int)batch_id * power_count;
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step_idx = base_step + local_step;
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx);
        power &= 4095;

        shared_zero_u64_2048(output_buffer0, tid);
        shared_zero_u64_2048(output_buffer1, tid);

        #pragma unroll
        for (int mask_in = 0; mask_in < 2; ++mask_in)
        {
            int shared_base = mask_in << 11;

            #pragma unroll
            for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
            {
                int decomp_shift = 32 - (local_decomp + 1) * log2_base;
                int key_base0 = (((mask_in << 2) | (local_decomp << 1) | 0) << 11);
                int key_base1 = (((mask_in << 2) | (local_decomp << 1) | 1) << 11);

                shared_pack_twist_bitreverse_digit_2048(
                    transform_buffer,
                    shared_accum,
                    power,
                    shared_base,
                    decomp_shift,
                    mask,
                    half_base,
                    offset,
                    bitrev,
                    forward_twist,
                    tid);
                shared_ntt_inplace_2048(transform_buffer, forward_twiddles, tid);
                shared_accumulate_product_2048(
                    output_buffer0,
                    transform_buffer,
                    key_row,
                    key_base0,
                    tid);
                shared_accumulate_product_2048(
                    output_buffer1,
                    transform_buffer,
                    key_row,
                    key_base1,
                    tid);
            }
        }

        shared_bitreverse_copy_2048(output_buffer0, transform_buffer, bitrev, tid);
        shared_ntt_inplace_2048(transform_buffer, inverse_twiddles, tid);
        shared_inverse_add_torus32_2048(
            shared_accum,
            0,
            transform_buffer,
            inverse_twist_scaled,
            tid);

        shared_bitreverse_copy_2048(output_buffer1, transform_buffer, bitrev, tid);
        shared_ntt_inplace_2048(transform_buffer, inverse_twiddles, tid);
        shared_inverse_add_torus32_2048(
            shared_accum,
            1 << 11,
            transform_buffer,
            inverse_twist_scaled,
            tid);
    }

    for (unsigned int i = tid; i < 4096U; i += blockDim.x)
    {
        dest_accum[batch_base + i] = shared_accum[i];
    }
}
#endif

#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void __launch_bounds__(512) blind_rotate_chunk_2048_2x2_grouped(
        const int *__restrict__ source_accum, int *dest_accum,
        const unsigned long long *__restrict__ key, const int *__restrict__ powers,
        const int *__restrict__ loop_offset, const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twiddles,
        const unsigned long long *__restrict__ inverse_twiddles,
        const unsigned long long *__restrict__ forward_twist,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        int power_count, int key_row_stride, int chunk_size, int log2_base,
        int mask, int half_base, int offset)
{
    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int group = tid >> 8;
    unsigned int local_tid = tid & 255;
    unsigned int base = blockIdx.x * 4096;
    unsigned long long *s0 = (unsigned long long *)shared_raw;
    unsigned long long *s1 = s0 + 2048;
    int *accum = (int *)(s1 + 2048);
    unsigned long long *own_scratch = s0 + group * 2048;
    unsigned long long *partner_scratch = s0 + (group ^ 1U) * 2048;
    for (unsigned int i = tid; i < 4096; i += 512) accum[i] = source_accum[base + i];
    __syncthreads();
    #pragma unroll 1
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step = *loop_offset + local_step;
        const unsigned long long *key_row = key + step * key_row_stride;
        int power = __ldg(powers + blockIdx.x * power_count + step) & 4095;
        unsigned long long own[8], cross[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            int shift = 32 - (level + 1) * log2_base;
            shared_pack_twist_bitreverse_digit_2048<true>(
                s0, accum, power, 0, shift, mask, half_base,
                offset, bitrev, forward_twist, tid);
            shared_pack_twist_bitreverse_digit_2048<true>(
                s1, accum, power, 2048, shift, mask, half_base,
                offset, bitrev, forward_twist, tid);
            unsigned long long frequencies[8];
            ntt2048_forward_core_registers<true, true>(own_scratch, forward_twiddles,
                                           local_tid, frequencies);
            int key_base = ((group * 2 + level) * 2) << 11;
            #pragma unroll
            for (unsigned int k = 0; k < 8; ++k)
            {
                unsigned int i = local_tid + 256 * k;
                unsigned long long a = mul_mod(frequencies[k],
                    __ldg(key_row + key_base + group * 2048 + i));
                unsigned long long b = mul_mod(frequencies[k],
                    __ldg(key_row + key_base + (group ^ 1U) * 2048 + i));
                if (level == 0) { own[k] = a; cross[k] = b; }
                else { own[k] = add_mod(own[k], a); cross[k] = add_mod(cross[k], b); }
            }
        }
        // Both scratches are dead after the forwards. Each becomes one
        // outgoing mailbox; the two directions never share an address.
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
            own_scratch[local_tid + 256 * k] = cross[k];
        __syncthreads(); // Publish both outgoing partials.
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
            own[k] = add_mod(own[k], partner_scratch[local_tid + 256 * k]);
        __syncthreads(); // All partner reads finish before scratch reuse.
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
            own_scratch[ntt2048_swizzle(__ldg(bitrev + local_tid + 256 * k))] = own[k];
        __syncthreads(); // Both bit-reversed inverse inputs are ready.
        ntt2048_inverse_core_unscaled<true, true>(own_scratch, inverse_twiddles, local_tid);
        shared_inverse_add_torus32_2048(accum, 0, s0, inverse_twist_scaled, tid);
        shared_inverse_add_torus32_2048(accum, 2048, s1, inverse_twist_scaled, tid);
    }
    for (unsigned int i = tid; i < 4096; i += 512) dest_accum[base + i] = accum[i];
}
#endif

__device__ inline void pair_barrier_256(unsigned int *counter, unsigned int target);

// Both blocks of each sample must be resident together throughout the rotation.
#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void __launch_bounds__(256) blind_rotate_2048_2x2_coop2(
        const int *__restrict__ source_accum, int *dest_accum,
        const unsigned long long *__restrict__ key, const int *__restrict__ powers,
        unsigned long long *exchange, unsigned int *counters,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twiddles,
        const unsigned long long *__restrict__ inverse_twiddles,
        const unsigned long long *__restrict__ forward_twist,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        int power_count, int key_row_stride, int log2_base,
        int mask, int half_base, int offset)
{
    const unsigned int sample = blockIdx.x >> 1;
    const unsigned int group = blockIdx.x & 1U;
    const unsigned int tid = threadIdx.x;
    const unsigned int base = sample * 4096U + group * 2048U;
    __shared__ int accum[2048];
    __shared__ unsigned long long scratch[2048];
    for (unsigned int i = tid; i < 2048; i += 256)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    for (int step = 0; step < power_count; ++step)
    {
        const unsigned long long *key_row = key + step * key_row_stride;
        const int power = __ldg(powers + sample * power_count + step) & 4095;
        unsigned long long own[8], cross[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            shared_pack_twist_bitreverse_digit_2048<true>(
                scratch, accum, power, 0, 32 - (level + 1) * log2_base,
                mask, half_base, offset, bitrev, forward_twist, tid);
            unsigned long long frequency[8];
            ntt2048_forward_core_registers<true>(scratch, forward_twiddles, tid, frequency);
            const int key_base = ((group * 2 + level) * 2) << 11;
            #pragma unroll
            for (unsigned int k = 0; k < 8; ++k)
            {
                unsigned int i = tid + 256 * k;
                unsigned long long a = mul_mod(frequency[k],
                    __ldg(key_row + key_base + group * 2048 + i));
                unsigned long long b = mul_mod(frequency[k],
                    __ldg(key_row + key_base + (group ^ 1U) * 2048 + i));
                if (level == 0) { own[k] = a; cross[k] = b; }
                else { own[k] = add_mod(own[k], a); cross[k] = add_mod(cross[k], b); }
            }
        }
        // A slot for step s+2 is reused only after the partner has passed
        // the barrier for s+1, which requires consuming step s.
        const unsigned int parity = (unsigned int)step & 1U;
        unsigned long long *outgoing =
            exchange + ((((sample << 1) | parity) << 1 | group) << 11);
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
            __stcg(outgoing + tid + 256 * k, cross[k]);
        // Every producer fences before thread 0 publishes the block's arrival.
        __threadfence();
        pair_barrier_256(counters + sample * 32U, 2U * ((unsigned int)step + 1U));
        const unsigned long long *incoming =
            exchange + ((((sample << 1) | parity) << 1 | (group ^ 1U)) << 11);
        #pragma unroll
        for (unsigned int k = 0; k < 8; ++k)
        {
            unsigned int i = tid + 256 * k;
            own[k] = add_mod(own[k], __ldcg(incoming + i));
            scratch[ntt2048_swizzle(__ldg(bitrev + i))] = own[k];
        }
        __syncthreads();
        ntt2048_inverse_core_unscaled<true>(scratch, inverse_twiddles, tid);
        shared_inverse_add_torus32_2048(accum, 0, scratch, inverse_twist_scaled, tid);
    }
    for (unsigned int i = tid; i < 2048; i += 256) dest_accum[base + i] = accum[i];
}
#endif

#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void blind_rotate_chunk_2048_2x2_48k(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twiddles,
        const unsigned long long *__restrict__ inverse_twiddles,
        const unsigned long long *__restrict__ forward_twist,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        int power_count,
        int key_row_stride,
        int chunk_size,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int batch_id = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int batch_base = batch_id << 12;
    const int base_step = *loop_offset;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned long long *transform_buffer = (unsigned long long *)shared_raw;
    unsigned long long *output_buffer = transform_buffer + 2048;
    int *shared_accum = (int *)(output_buffer + 2048);

    for (unsigned int i = tid; i < 4096U; i += blockDim.x)
    {
        shared_accum[i] = __ldg(source_accum + batch_base + i);
    }

    __syncthreads();

    const int power_base = (int)batch_id * power_count;
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step_idx = base_step + local_step;
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx);
        power &= 4095;

        for (int mask_out = 0; mask_out < 2; ++mask_out)
        {
            shared_zero_u64_2048(output_buffer, tid);

            #pragma unroll
            for (int mask_in = 0; mask_in < 2; ++mask_in)
            {
                int shared_base = mask_in << 11;

                #pragma unroll
                for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
                {
                    int decomp_shift = 32 - (local_decomp + 1) * log2_base;
                    int key_base = (((mask_in << 2) | (local_decomp << 1) | mask_out) << 11);

                    shared_pack_twist_bitreverse_digit_2048(
                        transform_buffer,
                        shared_accum,
                        power,
                        shared_base,
                        decomp_shift,
                        mask,
                        half_base,
                        offset,
                        bitrev,
                        forward_twist,
                        tid);
                    shared_ntt_inplace_2048(transform_buffer, forward_twiddles, tid);
                    shared_accumulate_product_2048(
                        output_buffer,
                        transform_buffer,
                        key_row,
                        key_base,
                        tid);
                }
            }

            shared_bitreverse_copy_2048(output_buffer, transform_buffer, bitrev, tid);
            shared_ntt_inplace_2048(transform_buffer, inverse_twiddles, tid);
            shared_inverse_store_add_torus32_2048(
                dest_accum,
                shared_accum,
                mask_out << 11,
                batch_base + ((unsigned int)mask_out << 11),
                transform_buffer,
                inverse_twist_scaled,
                tid);
        }

        if (local_step + 1 < chunk_size)
        {
            for (unsigned int i = tid; i < 4096U; i += blockDim.x)
            {
                shared_accum[i] = dest_accum[batch_base + i];
            }

            __syncthreads();
        }
    }
}
#endif

#if VEYL_HAS_DEGREE(4096)
extern "C" __global__ void blind_rotate_chunk_4096_2x2(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned int *__restrict__ bitrev,
        const unsigned long long *__restrict__ forward_twiddles,
        const unsigned long long *__restrict__ inverse_twiddles,
        const unsigned long long *__restrict__ forward_twist,
        const unsigned long long *__restrict__ inverse_twist_scaled,
        int power_count,
        int key_row_stride,
        int chunk_size,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int batch_id = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int batch_base = batch_id << 13;
    const int base_step = *loop_offset;

    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned long long *transform_buffer = (unsigned long long *)shared_raw;
    int *shared_accum = (int *)(transform_buffer + 4096);

    for (unsigned int i = tid; i < 8192U; i += blockDim.x)
    {
        shared_accum[i] = __ldg(source_accum + batch_base + i);
    }

    __syncthreads();

    const int power_base = (int)batch_id * power_count;
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step_idx = base_step + local_step;
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx);
        power &= 8191;

        for (int mask_out = 0; mask_out < 2; ++mask_out)
        {
            unsigned long long output_regs[8];
            #pragma unroll
            for (int lane = 0; lane < 8; ++lane)
            {
                output_regs[lane] = 0ULL;
            }

            #pragma unroll
            for (int mask_in = 0; mask_in < 2; ++mask_in)
            {
                int shared_base = mask_in << 12;

                #pragma unroll
                for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
                {
                    int decomp_shift = 32 - (local_decomp + 1) * log2_base;
                    int key_base = (((mask_in << 2) | (local_decomp << 1) | mask_out) << 12);

                    shared_pack_twist_bitreverse_digit_4096(
                        transform_buffer,
                        shared_accum,
                        power,
                        shared_base,
                        decomp_shift,
                        mask,
                        half_base,
                        offset,
                        bitrev,
                        forward_twist,
                        tid);
                    shared_ntt_inplace_4096(transform_buffer, forward_twiddles, tid);
                    shared_accumulate_product_4096(
                        output_regs,
                        transform_buffer,
                        key_row,
                        key_base,
                        tid);
                }
            }

            shared_store_bitreverse_4096(transform_buffer, output_regs, bitrev, tid);
            shared_ntt_inplace_4096(transform_buffer, inverse_twiddles, tid);
            shared_inverse_store_add_torus32_4096(
                dest_accum + batch_base,
                shared_accum,
                mask_out << 12,
                transform_buffer,
                inverse_twist_scaled,
                tid);
        }

        if (local_step + 1 < chunk_size)
        {
            for (unsigned int i = tid; i < 8192U; i += blockDim.x)
            {
                shared_accum[i] = dest_accum[batch_base + i];
            }
            __syncthreads();
        }
    }
}
#endif

__device__ inline void pair_barrier_256(
        unsigned int *counter, unsigned int target)
{
    // Two-party barrier between the blocks of one sample. The counter grows
    // monotonically (2 increments per step), so no phase flag or reset is
    // needed within a launch; the host zeroes it before each launch. Only
    // thread 0 spins, on an L2 atomic.
    __syncthreads();
    if (threadIdx.x == 0)
    {
        __threadfence();
        atomicAdd(counter, 1U);
        while (atomicAdd(counter, 0U) < target)
        {
        }
        __threadfence();
    }
    __syncthreads();
}

// Cooperative small-batch variant: two 256-thread blocks per sample, each
// owning one output mask end-to-end (decompose -> 2 forward NTTs -> partial
// MAC -> inverse NTT -> accumulator update). Only the 8KB MAC partial for
// the other block's output crosses the parity double-buffered global
// exchange, so one grid barrier per step suffices: a block can only start
// overwriting a parity slot for step s+2 after its partner passed the
// barrier of step s+1, which requires the partner to have consumed step s.
// Both blocks must be co-resident, hence cuLaunchCooperativeKernel and the
// occupancy check at backend init.
#if VEYL_HAS_DEGREE(1024)
extern "C" __global__ void __launch_bounds__(256) blind_rotate_1024_2x2_coop2(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        unsigned long long *exchange,
        unsigned int *barrier_counters,
        const unsigned long long *__restrict__ cdata_fw,
        const unsigned long long *__restrict__ cdata_inv,
        const unsigned long long *__restrict__ shift_powers,
        int power_count,
        int key_row_stride,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int sample = (unsigned int)blockIdx.x >> 1;
    const unsigned int mask_own = (unsigned int)blockIdx.x & 1U;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int transform_id = tid >> 7;
    const unsigned int thread_in_transform = tid & 127U;
    const unsigned int batch_base = sample << 11;

    __shared__ int accum_own[1024];
    __shared__ unsigned long long dig[2 * 1024];
    __shared__ unsigned long long mac[1024];

    for (unsigned int i = tid; i < 1024U; i += 256U)
    {
        accum_own[i] = __ldg(source_accum + batch_base + (mask_own << 10) + i);
    }

    __syncthreads();

    const int power_base = (int)sample * power_count;
    unsigned int *counter = barrier_counters + sample * 32U;

    for (int step_idx = 0; step_idx < power_count; ++step_idx)
    {
        const unsigned long long *__restrict__ key_row =
            key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx);
        power &= 2047;

        for (int i = (int)tid; i < 1024; i += 256)
        {
            unsigned int cmp = (unsigned int)(i < (power & 1023));
            unsigned int neg = -(cmp ^ (unsigned int)(power >> 10));
            unsigned int pos = -((1U - cmp) ^ (unsigned int)(power >> 10));

            int shifted = accum_own[(i - power) & 1023];
            shifted = (shifted & (int)pos) + ((-shifted) & (int)neg);
            shifted -= accum_own[i];
            shifted += offset;

            #pragma unroll
            for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
            {
                int decomp_shift = 32 - (local_decomp + 1) * log2_base;
                int digit = ((shifted >> decomp_shift) & mask) - half_base;
                dig[(local_decomp << 10) + i] = signed_to_field((long long)digit);
            }
        }

        __syncthreads();

        ff_forward_i32_shared_1024(
            dig + transform_id * 1024,
            dig + transform_id * 1024,
            cdata_fw,
            shift_powers,
            thread_in_transform);

        __syncthreads();

        const unsigned int parity = (unsigned int)step_idx & 1U;
        unsigned long long *slot_own =
            exchange + ((((sample << 1) | parity) << 1 | mask_own) << 10);
        for (int idx = (int)tid; idx < 1024; idx += 256)
        {
            unsigned long long t_own = 0ULL;
            unsigned long long t_other = 0ULL;
            #pragma unroll
            for (int local_decomp = 0; local_decomp < 2; ++local_decomp)
            {
                unsigned long long a = dig[(local_decomp << 10) + idx];
                int key_base =
                    ((((int)mask_own << 2) | (local_decomp << 1)) << 10) + idx;
                t_own = add_mod(t_own, mul_mod(a,
                    __ldg(key_row + key_base + ((int)mask_own << 10))));
                t_other = add_mod(t_other, mul_mod(a,
                    __ldg(key_row + key_base + (((int)mask_own ^ 1) << 10))));
            }
            mac[idx] = t_own;
            // Exchange traffic must bypass the (incoherent) per-SM L1:
            // stores stream to L2, the partner reads with __ldcg below.
            __stcg(slot_own + idx, t_other);
        }
        __threadfence();
        pair_barrier_256(counter, 2U * ((unsigned int)step_idx + 1U));

        const unsigned long long *slot_other =
            exchange + ((((sample << 1) | parity) << 1 | (mask_own ^ 1U)) << 10);
        for (int idx = (int)tid; idx < 1024; idx += 256)
        {
            mac[idx] = add_mod(mac[idx], __ldcg(slot_other + idx));
        }

        __syncthreads();

        if (tid < 128U)
        {
            ff_inverse_i32_shared_add_1024(
                accum_own,
                mac,
                mac,
                cdata_inv,
                shift_powers,
                thread_in_transform);
        }
        else
        {
            ff_noop_shared_1024();
        }

        __syncthreads();
    }

    for (unsigned int i = tid; i < 1024U; i += 256U)
    {
        dest_accum[batch_base + (mask_own << 10) + i] = accum_own[i];
    }
}
#endif

// ---------------------------------------------------------------------------
// Fused-twist degree-2048 blind-rotation kernels and one-time key preparation.
// Kept alongside the classic kernels for per-kernel A/B selection.
// ---------------------------------------------------------------------------

// One-time conversion of a natural-order, unscaled degree-2048 NTT bootstrap
// key to the coalesced bit-reversed + N^-1-scaled layout expected by the
// fused-twist 2048 kernels:
//   dst[poly, 256*k + b] = N^-1 * src[poly, 256*bitrev3(k) + bitrev8(b)]
// where N^-1 = 2^181 mod p. Uses i ^ ((i >> 4) & 15) for conflict-free shared
// transpose.
#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void __launch_bounds__(256) prepare_fused_2048_key(
        const unsigned long long *__restrict__ src,
        unsigned long long *__restrict__ dst,
        int total_polys)
{
    unsigned int poly = blockIdx.x;
    if ((int)poly >= total_polys)
    {
        return;
    }
    unsigned int tid = threadIdx.x;
    __shared__ unsigned long long buf[2048];
    const unsigned long long *in = src + (size_t)poly * 2048U;
    unsigned long long *out = dst + (size_t)poly * 2048U;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int i = tid + 256U * k;
        buf[i ^ ((i >> 4) & 15U)] = __ldg(in + i);
    }
    __syncthreads();
    unsigned int br8 = __brev(tid) >> 24;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int br3 = ((k & 1U) << 2) | (k & 2U) | (k >> 2);
        unsigned int src_i = 256U * br3 + br8;
        unsigned long long v = buf[src_i ^ ((src_i >> 4) & 15U)];
        out[tid + 256U * k] = ntt2048_mul_pow2_fixed<181>(v);
    }
}
#endif

// Rolled decomposition into each thread's own disjoint swizzled scratch slots.
// Thread tid owns S(tid) = {ntt2048_fused_swizzle(256*k + tid) : k=0..7}, so
// pack -> load -> Pass-1 store requires zero extra barriers and is race-free.
__device__ __forceinline__ void pack_digits_i32_rolled_2048(
        unsigned long long *scratch,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        unsigned int tid)
{
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    #pragma unroll 1
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int i = tid + 256U * k;
        unsigned int diff = i - (unsigned int)power;
        int shifted = shared_accum[shared_base | (int)(diff & 2047U)];
        if (diff & 2048U) shifted = (int)(0U - (unsigned int)shifted);
        shifted -= shared_accum[shared_base | (int)i];
        shifted += offset;
        int digit = ((shifted >> decomp_shift) & mask) - half_base;
        ((int *)&scratch[swiz_tid + 256U * k])[0] = digit;
    }
}

__device__ __forceinline__ void load_digits_twist_p1_2048(
        unsigned long long *r,
        const unsigned long long *scratch,
        unsigned int tid)
{
    unsigned int swiz_tid = ntt2048_fused_swizzle(tid);
    r[0] = ntt2048_digit_twist_p1<0>(((const int *)&scratch[swiz_tid])[0]);
    r[1] = ntt2048_digit_twist_p1<1>(((const int *)&scratch[swiz_tid + 256U])[0]);
    r[2] = ntt2048_digit_twist_p1<2>(((const int *)&scratch[swiz_tid + 512U])[0]);
    r[3] = ntt2048_digit_twist_p1<3>(((const int *)&scratch[swiz_tid + 768U])[0]);
    r[4] = ntt2048_digit_twist_p1<4>(((const int *)&scratch[swiz_tid + 1024U])[0]);
    r[5] = ntt2048_digit_twist_p1<5>(((const int *)&scratch[swiz_tid + 1280U])[0]);
    r[6] = ntt2048_digit_twist_p1<6>(((const int *)&scratch[swiz_tid + 1536U])[0]);
    r[7] = ntt2048_digit_twist_p1<7>(((const int *)&scratch[swiz_tid + 1792U])[0]);
}

__device__ __forceinline__ void pack_digits_regs_twist_p1_2048(
        unsigned long long *r,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        unsigned int tid)
{
    auto load_digit = [&](unsigned int i) -> int {
        unsigned int diff = i - (unsigned int)power;
        int shifted = shared_accum[shared_base | (int)(diff & 2047U)];
        if (diff & 2048U) shifted = (int)(0U - (unsigned int)shifted);
        shifted -= shared_accum[shared_base | (int)i];
        shifted += offset;
        return ((shifted >> decomp_shift) & mask) - half_base;
    };
    r[0] = ntt2048_digit_twist_p1<0>(load_digit(tid));
    r[1] = ntt2048_digit_twist_p1<1>(load_digit(tid + 256U));
    r[2] = ntt2048_digit_twist_p1<2>(load_digit(tid + 512U));
    r[3] = ntt2048_digit_twist_p1<3>(load_digit(tid + 768U));
    r[4] = ntt2048_digit_twist_p1<4>(load_digit(tid + 1024U));
    r[5] = ntt2048_digit_twist_p1<5>(load_digit(tid + 1280U));
    r[6] = ntt2048_digit_twist_p1<6>(load_digit(tid + 1536U));
    r[7] = ntt2048_digit_twist_p1<7>(load_digit(tid + 1792U));
}

#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void __launch_bounds__(512) blind_rotate_chunk_2048_2x2_grouped_fused(
        const int *__restrict__ source_accum, int *dest_accum,
        const unsigned long long *__restrict__ key, const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int chunk_size, int log2_base,
        int mask, int half_base, int offset)
{
    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int group = tid >> 8;
    unsigned int local_tid = tid & 255U;
    unsigned int base = blockIdx.x * 4096U;
    unsigned long long *s0 = (unsigned long long *)shared_raw;
    int *accum = (int *)(s0 + 4096);
    unsigned long long *own_scratch = s0 + group * 2048;
    unsigned long long *partner_scratch = s0 + (group ^ 1U) * 2048;
    int accum_base = (int)(group << 11);
    const int base_step = *loop_offset;
    for (unsigned int i = tid; i < 4096U; i += 512U)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    #pragma unroll 1
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step = base_step + local_step;
        const unsigned long long *key_row = key + step * key_row_stride;
        int power = __ldg(powers + blockIdx.x * power_count + step) & 4095;
        unsigned long long own[8], cross[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            int shift = 32 - (level + 1) * log2_base;
            pack_digits_i32_rolled_2048(
                own_scratch, accum, power, accum_base, shift, mask, half_base, offset, local_tid);
            unsigned long long frequencies[8];
            load_digits_twist_p1_2048(frequencies, own_scratch, local_tid);
            ntt2048_fused_forward_from_twisted_p1<true, true>(
                frequencies, own_scratch, fwd_twiddles, local_tid, true);
            int key_base = ((group * 2 + level) * 2) << 11;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int i = local_tid + 256U * k;
                unsigned long long a = mul_mod(frequencies[k],
                    __ldg(key_row + key_base + group * 2048U + i));
                unsigned long long b = mul_mod(frequencies[k],
                    __ldg(key_row + key_base + (group ^ 1U) * 2048U + i));
                if (level == 0) { own[k] = a; cross[k] = b; }
                else { own[k] = add_mod(own[k], a); cross[k] = add_mod(cross[k], b); }
            }
        }
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            own_scratch[local_tid + 256U * k] = cross[k];
        __syncthreads();
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            own[k] = add_mod(own[k], partner_scratch[local_tid + 256U * k]);
        __syncthreads();
        ntt2048_fused_inverse_registers<true, true, false, true>(
            own, own_scratch, inv_twiddles, local_tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = local_tid + 256U * k;
            unsigned int cur = (unsigned int)accum[accum_base | (int)i];
            unsigned int delta = (unsigned int)ff_to_i32(own[k]);
            accum[accum_base | (int)i] = (int)(k < 3U ? (cur + delta) : (cur - delta));
        }
        __syncthreads();
    }
    for (unsigned int i = tid; i < 4096U; i += 512U) dest_accum[base + i] = accum[i];
}
#endif

template<bool UnrollP2, bool DirectPack>
__device__ __forceinline__ void blind_rotate_2048_2x2_coop2_fused_body(
        const int *__restrict__ source_accum, int *dest_accum,
        const unsigned long long *__restrict__ key, const int *__restrict__ powers,
        unsigned long long *exchange, unsigned int *counters,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int log2_base,
        int mask, int half_base, int offset)
{
    const unsigned int sample = blockIdx.x >> 1;
    const unsigned int group = blockIdx.x & 1U;
    const unsigned int tid = threadIdx.x;
    const unsigned int base = sample * 4096U + group * 2048U;
    __shared__ int accum[2048];
    __shared__ unsigned long long scratch[2048];
    for (unsigned int i = tid; i < 2048U; i += 256U)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    for (int step = 0; step < power_count; ++step)
    {
        const unsigned long long *key_row = key + step * key_row_stride;
        const int power = __ldg(powers + sample * power_count + step) & 4095;
        unsigned long long own[8], cross[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            unsigned long long frequency[8];
            if constexpr (DirectPack)
            {
                pack_digits_regs_twist_p1_2048(
                    frequency, accum, power, 0, 32 - (level + 1) * log2_base,
                    mask, half_base, offset, tid);
            }
            else
            {
                pack_digits_i32_rolled_2048(
                    scratch, accum, power, 0, 32 - (level + 1) * log2_base,
                    mask, half_base, offset, tid);
                load_digits_twist_p1_2048(frequency, scratch, tid);
            }
            ntt2048_fused_forward_from_twisted_p1<false, UnrollP2>(
                frequency, scratch, fwd_twiddles, tid, level == 0);
            const int key_base = ((group * 2 + level) * 2) << 11;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int i = tid + 256U * k;
                unsigned long long a = mul_mod(frequency[k],
                    __ldg(key_row + key_base + group * 2048U + i));
                unsigned long long b = mul_mod(frequency[k],
                    __ldg(key_row + key_base + (group ^ 1U) * 2048U + i));
                if (level == 0) { own[k] = a; cross[k] = b; }
                else { own[k] = add_mod(own[k], a); cross[k] = add_mod(cross[k], b); }
            }
        }
        const unsigned int parity = (unsigned int)step & 1U;
        unsigned long long *outgoing =
            exchange + ((((sample << 1) | parity) << 1 | group) << 11);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            __stcg(outgoing + tid + 256U * k, cross[k]);
        __threadfence();
        pair_barrier_256(counters + sample * 32U, 2U * ((unsigned int)step + 1U));
        const unsigned long long *incoming =
            exchange + ((((sample << 1) | parity) << 1 | (group ^ 1U)) << 11);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            own[k] = add_mod(own[k], __ldcg(incoming + tid + 256U * k));
        ntt2048_fused_inverse_registers<false, UnrollP2, false, true>(
            own, scratch, inv_twiddles, tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = tid + 256U * k;
            unsigned int cur = (unsigned int)accum[i];
            unsigned int delta = (unsigned int)ff_to_i32(own[k]);
            accum[i] = (int)(k < 3U ? (cur + delta) : (cur - delta));
        }
        __syncthreads();
    }
    for (unsigned int i = tid; i < 2048U; i += 256U) dest_accum[base + i] = accum[i];
}

#if VEYL_HAS_DEGREE(2048)
extern "C" __global__ void __launch_bounds__(256, 1) blind_rotate_2048_2x2_coop2_fused(
        const int *__restrict__ source_accum, int *dest_accum,
        const unsigned long long *__restrict__ key, const int *__restrict__ powers,
        unsigned long long *exchange, unsigned int *counters,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int log2_base,
        int mask, int half_base, int offset)
{
    blind_rotate_2048_2x2_coop2_fused_body<true, false>(
        source_accum, dest_accum, key, powers, exchange, counters,
        fwd_twiddles, inv_twiddles, power_count, key_row_stride, log2_base,
        mask, half_base, offset);
}
#endif

// ---------------------------------------------------------------------------
// Fused-twist degree-1024 blind-rotation kernels and one-time key preparation.
// ---------------------------------------------------------------------------

// One-time conversion of a natural-order, unscaled degree-1024 NTT bootstrap
// key to the coalesced bit-reversed + N^-1-scaled layout expected by the
// fused-twist 1024 kernels:
//   dst[poly, 256*k + b] = N^-1 * src[poly, 256*bitrev2(k) + bitrev8(b)]
// where N^-1 = 2^182 mod p. Uses i ^ ((i >> 4) & 15) for conflict-free shared
// transpose.
#if VEYL_HAS_DEGREE(1024)
extern "C" __global__ void __launch_bounds__(256) prepare_fused_1024_key(
        const unsigned long long *__restrict__ src,
        unsigned long long *__restrict__ dst,
        int total_polys)
{
    unsigned int poly = blockIdx.x;
    if ((int)poly >= total_polys)
    {
        return;
    }
    unsigned int tid = threadIdx.x;
    __shared__ unsigned long long buf[1024];
    const unsigned long long *in = src + (size_t)poly * 1024U;
    unsigned long long *out = dst + (size_t)poly * 1024U;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned int i = tid + 256U * k;
        buf[i ^ ((i >> 4) & 15U)] = __ldg(in + i);
    }
    __syncthreads();
    unsigned int br8 = __brev(tid) >> 24;
    #pragma unroll
    for (unsigned int k = 0U; k < 4U; ++k)
    {
        unsigned int br2 = ((k & 1U) << 1) | (k >> 1);
        unsigned int src_i = 256U * br2 + br8;
        unsigned long long v = buf[src_i ^ ((src_i >> 4) & 15U)];
        out[tid + 256U * k] = ntt2048_mul_pow2_fixed<182>(v);
    }
}
#endif

__device__ __forceinline__ void pack_digits_regs_twist_p1_1024(
        unsigned long long *r,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        unsigned int tid)
{
    unsigned int power_lo = (unsigned int)(power & 1023);
    unsigned int power_hi = (unsigned int)(power >> 10);
    auto load_digit = [&](unsigned int i) -> int {
        unsigned int cmp = (unsigned int)(i < power_lo);
        unsigned int neg = -(cmp ^ power_hi);
        unsigned int pos = -((1U - cmp) ^ power_hi);
        int shifted = shared_accum[shared_base | (((int)i - power) & 1023)];
        shifted = (shifted & (int)pos) + ((int)(0U - (unsigned int)shifted) & (int)neg);
        shifted -= shared_accum[shared_base | (int)i];
        shifted += offset;
        return ((shifted >> decomp_shift) & mask) - half_base;
    };
    r[0] = ntt2048_digit_twist_p1<0>(load_digit(tid));
    r[1] = ntt2048_digit_twist_p1<1>(load_digit(tid + 128U));
    r[2] = ntt2048_digit_twist_p1<2>(load_digit(tid + 256U));
    r[3] = ntt2048_digit_twist_p1<3>(load_digit(tid + 384U));
    r[4] = ntt2048_digit_twist_p1<4>(load_digit(tid + 512U));
    r[5] = ntt2048_digit_twist_p1<5>(load_digit(tid + 640U));
    r[6] = ntt2048_digit_twist_p1<6>(load_digit(tid + 768U));
    r[7] = ntt2048_digit_twist_p1<7>(load_digit(tid + 896U));
}

#if VEYL_HAS_DEGREE(1024)
extern "C" __global__ void __launch_bounds__(512) blind_rotate_chunk_1024_2x2_fused(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count,
        int key_row_stride,
        int chunk_size,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int batch_id = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int fg = tid >> 7;
    const unsigned int mask_in = fg >> 1;
    const unsigned int level = fg & 1U;
    const unsigned int tid128 = tid & 127U;
    const unsigned int out_mask = tid >> 8;
    const unsigned int tid256 = tid & 255U;
    const unsigned int batch_base = batch_id << 11;
    const int base_step = *loop_offset;

    __shared__ unsigned long long sh[4 * 1024];
    __shared__ int shared_accum[2 * 1024];

    for (unsigned int i = tid; i < 2048U; i += 512U)
        shared_accum[i] = __ldg(source_accum + batch_base + i);
    __syncthreads();

    const int power_base = (int)batch_id * power_count;
    const int decomp_shift = 32 - ((int)level + 1) * log2_base;
    unsigned long long *fwd_scratch = sh + fg * 1024U;
    unsigned long long *inv_scratch = sh + out_mask * 1024U;

    #pragma unroll 1
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step_idx = base_step + local_step;
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx) & 2047;

        unsigned long long r[8];
        pack_digits_regs_twist_p1_1024(
            r, shared_accum, power, (int)(mask_in << 10),
            decomp_shift, mask, half_base, offset, tid128);
        ntt1024_fused_forward_from_twisted_p1<false>(
            r, fwd_scratch, fwd_twiddles, tid128);

        // Pass 4 read each thread's 8 disjoint swizzled slots, so writing back
        // to the same slots needs no barrier before storing.
        #pragma unroll
        for (unsigned int u = 0U; u < 2U; ++u)
        {
            unsigned int base4 = 4U * (tid128 + 128U * u);
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
                fwd_scratch[ntt1024_fwd_swizzle(base4 + k)] = r[4U * u + k];
        }
        __syncthreads();

        unsigned long long own[4];
        unsigned int base_mac = 4U * tid256;
        #pragma unroll
        for (unsigned int in_fg = 0U; in_fg < 4U; ++in_fg)
        {
            const unsigned long long *in_buf = sh + in_fg * 1024U;
            const unsigned long long *kptr =
                key_row + (((in_fg << 1) | out_mask) << 10) + tid256;
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned long long a = in_buf[ntt1024_fwd_swizzle(base_mac + k)];
                unsigned long long prod = mul_mod(a, __ldg(kptr + 256U * k));
                own[k] = (in_fg == 0U) ? prod : add_mod(own[k], prod);
            }
        }
        __syncthreads();

        ntt1024_fused_inverse_registers<false, false>(
            own, inv_scratch, inv_twiddles, tid256);

        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned int idx = tid256 + 256U * k;
            int accum_idx = (int)((out_mask << 10) | idx);
            shared_accum[accum_idx] = (int)(
                (unsigned int)shared_accum[accum_idx] + (unsigned int)ff_to_i32(own[k]));
        }
        __syncthreads();
    }

    for (unsigned int i = tid; i < 2048U; i += 512U)
        dest_accum[batch_base + i] = shared_accum[i];
}
#endif

#if VEYL_HAS_DEGREE(1024)
extern "C" __global__ void __launch_bounds__(256) blind_rotate_1024_2x2_coop2_fused(
        const int *__restrict__ source_accum,
        int *dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        unsigned long long *exchange,
        unsigned int *barrier_counters,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count,
        int key_row_stride,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    const unsigned int sample = (unsigned int)blockIdx.x >> 1;
    const unsigned int mask_own = (unsigned int)blockIdx.x & 1U;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int level = tid >> 7;
    const unsigned int tid128 = tid & 127U;
    const unsigned int batch_base = sample << 11;

    __shared__ int accum_own[1024];
    __shared__ unsigned long long sh[2 * 1024];

    for (unsigned int i = tid; i < 1024U; i += 256U)
        accum_own[i] = __ldg(source_accum + batch_base + (mask_own << 10) + i);
    __syncthreads();

    const int power_base = (int)sample * power_count;
    unsigned int *counter = barrier_counters + sample * 32U;
    const int decomp_shift = 32 - ((int)level + 1) * log2_base;
    unsigned long long *own_scratch = sh + level * 1024U;
    unsigned long long *partner_scratch = sh + (level ^ 1U) * 1024U;
    const int key_poly_own = (int)(((mask_own << 2) | (level << 1) | mask_own) << 10);
    const int key_poly_other = (int)(((mask_own << 2) | (level << 1) | (mask_own ^ 1U)) << 10);
    const unsigned int base_send_own = 4U * tid128;
    const unsigned int base_send_other = 4U * (tid128 + 128U);

    for (int step_idx = 0; step_idx < power_count; ++step_idx)
    {
        const unsigned long long *__restrict__ key_row = key + step_idx * key_row_stride;
        int power = __ldg(powers + power_base + step_idx) & 2047;

        unsigned long long r[8];
        pack_digits_regs_twist_p1_1024(
            r, accum_own, power, 0, decomp_shift, mask, half_base, offset, tid128);
        ntt1024_fused_forward_from_twisted_p1<false>(
            r, own_scratch, fwd_twiddles, tid128);

        // Warp-uniform branch keeps all indices into r[8] compile-time constant.
        // Each thread overwrites only its own 8 disjoint Pass-4 slots in own_scratch.
        unsigned long long own[4], cross[4];
        if (level == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned int ki = (tid128 + 128U) + 256U * k;
                own_scratch[ntt1024_fwd_swizzle(base_send_own + k)] =
                    mul_mod(r[4U + k], __ldg(key_row + key_poly_own + ki));
                own_scratch[ntt1024_fwd_swizzle(base_send_other + k)] =
                    mul_mod(r[4U + k], __ldg(key_row + key_poly_other + ki));
            }
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned int ki = tid128 + 256U * k;
                own[k] = mul_mod(r[k], __ldg(key_row + key_poly_own + ki));
                cross[k] = mul_mod(r[k], __ldg(key_row + key_poly_other + ki));
            }
        }
        else
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned int ki = tid128 + 256U * k;
                own_scratch[ntt1024_fwd_swizzle(base_send_own + k)] =
                    mul_mod(r[k], __ldg(key_row + key_poly_own + ki));
                own_scratch[ntt1024_fwd_swizzle(base_send_other + k)] =
                    mul_mod(r[k], __ldg(key_row + key_poly_other + ki));
            }
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned int ki = (tid128 + 128U) + 256U * k;
                own[k] = mul_mod(r[4U + k], __ldg(key_row + key_poly_own + ki));
                cross[k] = mul_mod(r[4U + k], __ldg(key_row + key_poly_other + ki));
            }
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            own[k] = add_mod(own[k], partner_scratch[ntt1024_fwd_swizzle(base_send_own + k)]);
            cross[k] = add_mod(cross[k], partner_scratch[ntt1024_fwd_swizzle(base_send_other + k)]);
        }

        const unsigned int parity = (unsigned int)step_idx & 1U;
        unsigned long long *slot_own =
            exchange + ((((sample << 1) | parity) << 1 | mask_own) << 10);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            __stcg(slot_own + tid + 256U * k, cross[k]);
        __threadfence();
        pair_barrier_256(counter, 2U * ((unsigned int)step_idx + 1U));

        const unsigned long long *slot_other =
            exchange + ((((sample << 1) | parity) << 1 | (mask_own ^ 1U)) << 10);
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            own[k] = add_mod(own[k], __ldcg(slot_other + tid + 256U * k));

        // pair_barrier_256 already synced all threads after partner_scratch reads.
        ntt1024_fused_inverse_registers<false, false>(
            own, sh, inv_twiddles, tid);

        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned int idx = tid + 256U * k;
            accum_own[idx] = (int)(
                (unsigned int)accum_own[idx] + (unsigned int)ff_to_i32(own[k]));
        }
        __syncthreads();
    }

    for (unsigned int i = tid; i < 1024U; i += 256U)
        dest_accum[batch_base + (mask_own << 10) + i] = accum_own[i];
}
#endif
"""

_CRT28_BLIND_ROTATE_SOURCE = r"""
// ---------------------------------------------------------------------------
// Dual-28-bit CRT 1-barrier shuffle Montgomery-L1 degree-2048 kernels.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void pack_digits_crt28_direct_2048(
        unsigned int *r1,
        unsigned int *r2,
        const int *shared_accum,
        int power,
        int shared_base,
        int decomp_shift,
        int mask,
        int half_base,
        int offset,
        unsigned int tid)
{
    auto cvt = [](int v, unsigned int p) -> unsigned int {
        return (unsigned int)v + ((unsigned int)(v >> 31) & p);
    };
    auto get_d = [&](unsigned int k) -> int {
        unsigned int i = tid + 256U * k;
        unsigned int diff = i - (unsigned int)power;
        // Torus32 arithmetic wraps: use unsigned ints (signed overflow is undefined).
        unsigned int shifted = (unsigned int)shared_accum[shared_base | (int)(diff & 2047U)];
        if (diff & 2048U) shifted = 0U - shifted;
        shifted -= (unsigned int)shared_accum[shared_base | (int)i];
        shifted += (unsigned int)offset;
        return (int)((shifted >> decomp_shift) & (unsigned int)mask) - half_base;
    };
    int d0 = get_d(0U);
    r1[0] = cvt(d0, Prime28A::P);
    r2[0] = cvt(d0, Prime28B::P);
    int d1 = get_d(1U);
    r1[1] = crt28_shoup_lazy<Prime28A>(cvt(d1, Prime28A::P), Prime28A::P1_FW1, Prime28A::P1_FW1_P);
    r2[1] = crt28_shoup_lazy<Prime28B>(cvt(d1, Prime28B::P), Prime28B::P1_FW1, Prime28B::P1_FW1_P);
    int d2 = get_d(2U);
    r1[2] = crt28_shoup_lazy<Prime28A>(cvt(d2, Prime28A::P), Prime28A::P1_FW2, Prime28A::P1_FW2_P);
    r2[2] = crt28_shoup_lazy<Prime28B>(cvt(d2, Prime28B::P), Prime28B::P1_FW2, Prime28B::P1_FW2_P);
    int d3 = get_d(3U);
    r1[3] = crt28_shoup_lazy<Prime28A>(cvt(d3, Prime28A::P), Prime28A::P1_FW3, Prime28A::P1_FW3_P);
    r2[3] = crt28_shoup_lazy<Prime28B>(cvt(d3, Prime28B::P), Prime28B::P1_FW3, Prime28B::P1_FW3_P);
    int d4 = get_d(4U);
    r1[4] = crt28_shoup_lazy<Prime28A>(cvt(d4, Prime28A::P), Prime28A::P1_FW4, Prime28A::P1_FW4_P);
    r2[4] = crt28_shoup_lazy<Prime28B>(cvt(d4, Prime28B::P), Prime28B::P1_FW4, Prime28B::P1_FW4_P);
    int d5 = get_d(5U);
    r1[5] = crt28_shoup_lazy<Prime28A>(cvt(d5, Prime28A::P), Prime28A::P1_FW5, Prime28A::P1_FW5_P);
    r2[5] = crt28_shoup_lazy<Prime28B>(cvt(d5, Prime28B::P), Prime28B::P1_FW5, Prime28B::P1_FW5_P);
    int d6 = get_d(6U);
    r1[6] = crt28_shoup_lazy<Prime28A>(cvt(d6, Prime28A::P), Prime28A::P1_FW6, Prime28A::P1_FW6_P);
    r2[6] = crt28_shoup_lazy<Prime28B>(cvt(d6, Prime28B::P), Prime28B::P1_FW6, Prime28B::P1_FW6_P);
    int d7 = get_d(7U);
    r1[7] = crt28_shoup_lazy<Prime28A>(cvt(d7, Prime28A::P), Prime28A::P1_FW7, Prime28A::P1_FW7_P);
    r2[7] = crt28_shoup_lazy<Prime28B>(cvt(d7, Prime28B::P), Prime28B::P1_FW7, Prime28B::P1_FW7_P);
}

// Transform signed int32 TGSW polynomials directly into 1-barrier shuffle
// Montgomery-scaled (N^-1 * 2^32 mod p) uint2 layout shared by all CRT28 kernels.
extern "C" __global__ void __launch_bounds__(256) transform_tgsw_2048_crt28(
        const int *__restrict__ src,
        uint2 *__restrict__ dst,
        const uint2 *__restrict__ fwd_twiddles,
        int total_polys)
{
    unsigned int poly = blockIdx.x;
    if ((int)poly >= total_polys)
    {
        return;
    }
    unsigned int tid = threadIdx.x;
    __shared__ uint2 scratch[2048];
    const int *in = src + (size_t)poly * 2048U;
    uint2 *out = dst + (size_t)poly * 2048U;
    unsigned int r1[8], r2[8];
    int v0 = in[tid];
    r1[0] = crt28_i32_to_mod<Prime28A>(v0);
    r2[0] = crt28_i32_to_mod<Prime28B>(v0);
    int v1 = in[tid + 256U];
    r1[1] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v1), Prime28A::P1_FW1, Prime28A::P1_FW1_P);
    r2[1] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v1), Prime28B::P1_FW1, Prime28B::P1_FW1_P);
    int v2 = in[tid + 512U];
    r1[2] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v2), Prime28A::P1_FW2, Prime28A::P1_FW2_P);
    r2[2] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v2), Prime28B::P1_FW2, Prime28B::P1_FW2_P);
    int v3 = in[tid + 768U];
    r1[3] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v3), Prime28A::P1_FW3, Prime28A::P1_FW3_P);
    r2[3] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v3), Prime28B::P1_FW3, Prime28B::P1_FW3_P);
    int v4 = in[tid + 1024U];
    r1[4] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v4), Prime28A::P1_FW4, Prime28A::P1_FW4_P);
    r2[4] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v4), Prime28B::P1_FW4, Prime28B::P1_FW4_P);
    int v5 = in[tid + 1280U];
    r1[5] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v5), Prime28A::P1_FW5, Prime28A::P1_FW5_P);
    r2[5] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v5), Prime28B::P1_FW5, Prime28B::P1_FW5_P);
    int v6 = in[tid + 1536U];
    r1[6] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v6), Prime28A::P1_FW6, Prime28A::P1_FW6_P);
    r2[6] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v6), Prime28B::P1_FW6, Prime28B::P1_FW6_P);
    int v7 = in[tid + 1792U];
    r1[7] = crt28_shoup_lazy<Prime28A>(crt28_i32_to_mod<Prime28A>(v7), Prime28A::P1_FW7, Prime28A::P1_FW7_P);
    r2[7] = crt28_shoup_lazy<Prime28B>(crt28_i32_to_mod<Prime28B>(v7), Prime28B::P1_FW7, Prime28B::P1_FW7_P);
    crt28_dual_fwd_1bar_shfl_mont(r1, r2, scratch, fwd_twiddles, tid, false);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int k1 = crt28_reduce_p<Prime28A>(
            crt28_shoup_lazy<Prime28A>(r1[k], Prime28A::MONT_NINV, Prime28A::MONT_NINV_P));
        unsigned int k2 = crt28_reduce_p<Prime28B>(
            crt28_shoup_lazy<Prime28B>(r2[k], Prime28B::MONT_NINV, Prime28B::MONT_NINV_P));
        out[tid + 256U * k] = make_uint2(k1, k2);
    }
}

extern "C" __global__ void __launch_bounds__(512) blind_rotate_chunk_2048_2x2_grouped_fused_crt28(
        const int *__restrict__ source_accum, int *dest_accum,
        const uint2 *__restrict__ key, const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const uint2 *__restrict__ fwd_twiddles,
        const uint2 *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int chunk_size, int log2_base,
        int mask, int half_base, int offset, int *ext_b)
{
    extern __shared__ __align__(16) unsigned char shared_raw[];
    unsigned int tid = threadIdx.x;
    unsigned int group = tid >> 8;
    unsigned int local_tid = tid & 255U;
    unsigned int base = blockIdx.x * 4096U;
    uint2 *s0 = (uint2 *)shared_raw;
    int *accum = (int *)(s0 + 4096);
    uint2 *own_scratch = s0 + group * 2048;
    uint2 *partner_scratch = s0 + (group ^ 1U) * 2048;
    int accum_base = (int)(group << 11);
    const int base_step = *loop_offset;
    for (unsigned int i = tid; i < 4096U; i += 512U)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    #pragma unroll 1
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step = base_step + local_step;
        const uint2 *key_row = key + (size_t)step * (size_t)key_row_stride;
        int power = __ldg(powers + blockIdx.x * power_count + step) & 4095;
        unsigned int own1[8], own2[8], cross1[8], cross2[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            unsigned int f1[8], f2[8];
            pack_digits_crt28_direct_2048(
                f1, f2, accum, power, accum_base,
                32 - (level + 1) * log2_base, mask, half_base, offset, local_tid);
            crt28_dual_fwd_1bar_shfl_mont(f1, f2, own_scratch, fwd_twiddles, local_tid, true);
            int key_base = ((group * 2 + level) * 2) << 11;
            const uint2 *k_own = key_row + key_base + group * 2048U + local_tid;
            const uint2 *k_cross = key_row + key_base + (group ^ 1U) * 2048U + local_tid;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 ka = __ldcg(k_own + 256U * k);
                unsigned int a1 = crt28_mont_mul_lazy<Prime28A>(f1[k], ka.x);
                unsigned int a2 = crt28_mont_mul_lazy<Prime28B>(f2[k], ka.y);
                own1[k] = (level == 0) ? a1 : (own1[k] + a1);
                own2[k] = (level == 0) ? a2 : (own2[k] + a2);
            }
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 kb = __ldcg(k_cross + 256U * k);
                unsigned int b1 = crt28_mont_mul_lazy<Prime28A>(f1[k], kb.x);
                unsigned int b2 = crt28_mont_mul_lazy<Prime28B>(f2[k], kb.y);
                cross1[k] = (level == 0) ? b1 : (cross1[k] + b1);
                cross2[k] = (level == 0) ? b2 : (cross2[k] + b2);
            }
        }
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            own_scratch[local_tid + 256U * k] = make_uint2(cross1[k], cross2[k]);
        __syncthreads();
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            uint2 inc = partner_scratch[local_tid + 256U * k];
            own1[k] = crt28_barrett_2p<Prime28A>(own1[k] + inc.x);
            own2[k] = crt28_barrett_2p<Prime28B>(own2[k] + inc.y);
        }
        __syncthreads();
        crt28_dual_inv_1bar_shfl_mont(own1, own2, own_scratch, inv_twiddles, local_tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = local_tid + 256U * k;
            unsigned int cur = (unsigned int)accum[accum_base | (int)i];
            unsigned int delta = crt28_recon_u32(own1[k], own2[k]);
            accum[accum_base | (int)i] = (int)(cur + delta);
        }
        __syncthreads();
    }
    if (ext_b != nullptr)
    {
        int *ext_a = dest_accum + blockIdx.x * 2048U;
        for (unsigned int i = tid; i < 2048U; i += 512U)
        {
            ext_a[i] = (i == 0U) ? accum[0] : (int)(0u - (unsigned int)accum[2048U - i]);
        }
        if (tid == 0U)
        {
            ext_b[blockIdx.x] = accum[2048U];
        }
    }
    else
    {
        for (unsigned int i = tid; i < 4096U; i += 512U) dest_accum[base + i] = accum[i];
    }
}

extern "C" __global__ void __launch_bounds__(256, 2) blind_rotate_chunk_2048_2x2_grouped256_fused_crt28(
        const int *__restrict__ source_accum, int *dest_accum,
        const uint2 *__restrict__ key, const int *__restrict__ powers,
        const int *__restrict__ loop_offset,
        const uint2 *__restrict__ fwd_twiddles,
        const uint2 *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int chunk_size, int log2_base,
        int mask, int half_base, int offset, int *ext_b)
{
    __shared__ uint2 scratch[2048];
    __shared__ int accum[4096];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 4096U;
    const int base_step = *loop_offset;
    for (unsigned int i = tid; i < 4096U; i += 256U)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    #pragma unroll 1
    for (int local_step = 0; local_step < chunk_size; ++local_step)
    {
        const int step = base_step + local_step;
        const uint2 *key_row = key + (size_t)step * (size_t)key_row_stride;
        int power = __ldg(powers + blockIdx.x * power_count + step) & 4095;
        unsigned int out0_1[8], out0_2[8], out1_1[8], out1_2[8];
        #pragma unroll 1
        for (int gl = 0; gl < 4; ++gl)
        {
            int g = gl >> 1;
            int level = gl & 1;
            unsigned int f1[8], f2[8];
            pack_digits_crt28_direct_2048(
                f1, f2, accum, power, g << 11,
                32 - (level + 1) * log2_base, mask, half_base, offset, tid);
            crt28_dual_fwd_1bar_shfl_mont(f1, f2, scratch, fwd_twiddles, tid, true);
            int key_base = (gl * 2) << 11;
            const uint2 *k0 = key_row + key_base + tid;
            const uint2 *k1 = key_row + key_base + 2048U + tid;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 ka = __ldcg(k0 + 256U * k);
                unsigned int a1 = crt28_mont_mul_lazy<Prime28A>(f1[k], ka.x);
                unsigned int a2 = crt28_mont_mul_lazy<Prime28B>(f2[k], ka.y);
                out0_1[k] = (gl == 0) ? a1 : (out0_1[k] + a1);
                out0_2[k] = (gl == 0) ? a2 : (out0_2[k] + a2);
            }
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 kb = __ldcg(k1 + 256U * k);
                unsigned int b1 = crt28_mont_mul_lazy<Prime28A>(f1[k], kb.x);
                unsigned int b2 = crt28_mont_mul_lazy<Prime28B>(f2[k], kb.y);
                out1_1[k] = (gl == 0) ? b1 : (out1_1[k] + b1);
                out1_2[k] = (gl == 0) ? b2 : (out1_2[k] + b2);
            }
        }
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            out0_1[k] = crt28_barrett_2p<Prime28A>(out0_1[k]);
            out0_2[k] = crt28_barrett_2p<Prime28B>(out0_2[k]);
        }
        crt28_dual_inv_1bar_shfl_mont(out0_1, out0_2, scratch, inv_twiddles, tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = tid + 256U * k;
            accum[i] = (int)((unsigned int)accum[i] + crt28_recon_u32(out0_1[k], out0_2[k]));
        }
        __syncthreads();
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            out1_1[k] = crt28_barrett_2p<Prime28A>(out1_1[k]);
            out1_2[k] = crt28_barrett_2p<Prime28B>(out1_2[k]);
        }
        crt28_dual_inv_1bar_shfl_mont(out1_1, out1_2, scratch, inv_twiddles, tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = tid + 256U * k;
            accum[2048U + i] = (int)((unsigned int)accum[2048U + i] + crt28_recon_u32(out1_1[k], out1_2[k]));
        }
        __syncthreads();
    }
    if (ext_b != nullptr)
    {
        int *ext_a = dest_accum + blockIdx.x * 2048U;
        for (unsigned int i = tid; i < 2048U; i += 256U)
        {
            ext_a[i] = (i == 0U) ? accum[0] : (int)(0u - (unsigned int)accum[2048U - i]);
        }
        if (tid == 0U)
        {
            ext_b[blockIdx.x] = accum[2048U];
        }
    }
    else
    {
        for (unsigned int i = tid; i < 4096U; i += 256U) dest_accum[base + i] = accum[i];
    }
}

extern "C" __global__ void __launch_bounds__(256, 1) blind_rotate_2048_2x2_coop2_fused_crt28(
        const int *__restrict__ source_accum, int *dest_accum,
        const uint2 *__restrict__ key, const int *__restrict__ powers,
        unsigned long long *exchange, unsigned int *counters,
        const uint2 *__restrict__ fwd_twiddles,
        const uint2 *__restrict__ inv_twiddles,
        int power_count, int key_row_stride, int log2_base,
        int mask, int half_base, int offset, int *ext_b)
{
    const unsigned int sample = blockIdx.x >> 1;
    const unsigned int group = blockIdx.x & 1U;
    const unsigned int tid = threadIdx.x;
    const unsigned int base = sample * 4096U + group * 2048U;
    __shared__ int accum[2048];
    __shared__ uint2 scratch[2048];
    for (unsigned int i = tid; i < 2048U; i += 256U)
        accum[i] = __ldg(source_accum + base + i);
    __syncthreads();
    for (int step = 0; step < power_count; ++step)
    {
        const uint2 *key_row = key + (size_t)step * (size_t)key_row_stride;
        const int power = __ldg(powers + sample * power_count + step) & 4095;
        unsigned int own1[8], own2[8], cross1[8], cross2[8];
        #pragma unroll 1
        for (int level = 0; level < 2; ++level)
        {
            unsigned int f1[8], f2[8];
            pack_digits_crt28_direct_2048(
                f1, f2, accum, power, 0,
                32 - (level + 1) * log2_base, mask, half_base, offset, tid);
            crt28_dual_fwd_1bar_shfl_mont(f1, f2, scratch, fwd_twiddles, tid, level == 0);
            const int key_base = ((group * 2 + level) * 2) << 11;
            const uint2 *k_own = key_row + key_base + group * 2048U + tid;
            const uint2 *k_cross = key_row + key_base + (group ^ 1U) * 2048U + tid;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 ka = __ldcg(k_own + 256U * k);
                unsigned int a1 = crt28_mont_mul_lazy<Prime28A>(f1[k], ka.x);
                unsigned int a2 = crt28_mont_mul_lazy<Prime28B>(f2[k], ka.y);
                own1[k] = (level == 0) ? a1 : (own1[k] + a1);
                own2[k] = (level == 0) ? a2 : (own2[k] + a2);
            }
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                uint2 kb = __ldcg(k_cross + 256U * k);
                unsigned int b1 = crt28_mont_mul_lazy<Prime28A>(f1[k], kb.x);
                unsigned int b2 = crt28_mont_mul_lazy<Prime28B>(f2[k], kb.y);
                cross1[k] = (level == 0) ? b1 : (cross1[k] + b1);
                cross2[k] = (level == 0) ? b2 : (cross2[k] + b2);
            }
        }
        const unsigned int parity = (unsigned int)step & 1U;
        unsigned long long *outgoing =
            exchange + ((((sample << 1) | parity) << 1 | group) << 11);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long packed = ((unsigned long long)cross2[k] << 32) | cross1[k];
            __stcg(outgoing + tid + 256U * k, packed);
        }
        __threadfence();
        pair_barrier_256(counters + sample * 32U, 2U * ((unsigned int)step + 1U));
        const unsigned long long *incoming =
            exchange + ((((sample << 1) | parity) << 1 | (group ^ 1U)) << 11);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long packed = __ldcg(incoming + tid + 256U * k);
            own1[k] = crt28_barrett_2p<Prime28A>(own1[k] + (unsigned int)packed);
            own2[k] = crt28_barrett_2p<Prime28B>(own2[k] + (unsigned int)(packed >> 32));
        }
        crt28_dual_inv_1bar_shfl_mont(own1, own2, scratch, inv_twiddles, tid);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int i = tid + 256U * k;
            unsigned int cur = (unsigned int)accum[i];
            unsigned int delta = crt28_recon_u32(own1[k], own2[k]);
            accum[i] = (int)(cur + delta);
        }
        __syncthreads();
    }
    if (ext_b != nullptr)
    {
        if (group == 0U)
        {
            int *ext_a = dest_accum + sample * 2048U;
            for (unsigned int i = tid; i < 2048U; i += 256U)
            {
                ext_a[i] = (i == 0U) ? accum[0] : (int)(0u - (unsigned int)accum[2048U - i]);
            }
        }
        else if (tid == 0U)
        {
            ext_b[sample] = accum[0];
        }
    }
    else
    {
        for (unsigned int i = tid; i < 2048U; i += 256U) dest_accum[base + i] = accum[i];
    }
}
"""

_FUSED_LARGE_NTT_SOURCE = r"""
// ---------------------------------------------------------------------------
// Fused-twist large-ring (4096 and 8192) blind-rotation kernels and one-time
// key preparation for the generic path.
// ---------------------------------------------------------------------------

template<unsigned int K, bool Narrow>
__device__ __forceinline__ unsigned long long large_digit_twist_p1(
        int digit, bool small_digits)
{
    if (small_digits)
    {
        return ntt2048_digit_twist_p1<K>(digit);
    }
    unsigned long long f = signed_to_field((long long)digit);
    if constexpr (K == 0U) return f;
    return ntt2048_mul_pow2_fixed<12U * K, Narrow>(f);
}

// One-time conversion of a natural-order, unscaled degree-4096 NTT bootstrap
// key to the coalesced bit-reversed + N^-1-scaled layout expected by the
// fused degree-4096 kernels:
//   dst[poly, 512*k + b] = N^-1 * src[poly, 512*bitrev3(k) + bitrev9(b)]
// where N^-1 = 2^180 mod p. Uses i ^ ((i >> 5) & 15) for 1-way conflict-free
// shared transpose.
#if VEYL_HAS_DEGREE(4096)
extern "C" __global__ void __launch_bounds__(512, 2) prepare_fused_4096_key(
        const unsigned long long *__restrict__ src,
        unsigned long long *__restrict__ dst,
        int total_polys)
{
    unsigned int poly = blockIdx.x;
    if ((int)poly >= total_polys)
    {
        return;
    }
    unsigned int tid = threadIdx.x;
    __shared__ unsigned long long buf[4096];
    const unsigned long long *in = src + (size_t)poly * 4096ULL;
    unsigned long long *out = dst + (size_t)poly * 4096ULL;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int i = tid + 512U * k;
        buf[i ^ ((i >> 5) & 15U)] = __ldg(in + i);
    }
    __syncthreads();
    unsigned int br9 = __brev(tid) >> 23;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int br3 = ((k & 1U) << 2) | (k & 2U) | (k >> 2);
        unsigned int src_i = 512U * br3 + br9;
        unsigned long long v = buf[src_i ^ ((src_i >> 5) & 15U)];
        out[tid + 512U * k] = ntt2048_mul_pow2_fixed<180>(v);
    }
}
#endif

// One-time conversion of a natural-order, unscaled degree-8192 NTT bootstrap
// key to the coalesced bit-reversed + N^-1-scaled layout expected by the
// fused degree-8192 kernels:
//   dst[poly, 2048*k + b] = N^-1 * src[poly, 2048*bitrev2(k) + bitrev11(b)]
// where N^-1 = 2^179 mod p. Uses 64 KiB dynamic shared memory and
// i ^ ((i >> 7) & 15) for 1-way conflict-free transpose.
#if VEYL_HAS_DEGREE(8192)
extern "C" __global__ void __launch_bounds__(512, 1) prepare_fused_8192_key(
        const unsigned long long *__restrict__ src,
        unsigned long long *__restrict__ dst,
        int total_polys)
{
    unsigned int poly = blockIdx.x;
    if ((int)poly >= total_polys)
    {
        return;
    }
    unsigned int tid = threadIdx.x;
    extern __shared__ unsigned long long buf[];
    const unsigned long long *in = src + (size_t)poly * 8192ULL;
    unsigned long long *out = dst + (size_t)poly * 8192ULL;
    #pragma unroll
    for (unsigned int k = 0U; k < 16U; ++k)
    {
        unsigned int i = tid + 512U * k;
        buf[i ^ ((i >> 7) & 15U)] = __ldg(in + i);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = tid + 512U * u;
        unsigned int br11 = __brev(b) >> 21;
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
        {
            unsigned int br2 = ((k & 1U) << 1) | (k >> 1);
            unsigned int src_i = 2048U * br2 + br11;
            unsigned long long v = buf[src_i ^ ((src_i >> 7) & 15U)];
            out[2048U * k + b] = ntt2048_mul_pow2_fixed<179>(v);
        }
    }
}
#endif

// Fused shifted TLWE decomposition + negacyclic forward NTT for degree 4096.
// Grid: batch_len * output_polynomials * decomp_length blocks of 512 threads.
// Writes coalesced bit-reversed frequencies in [0, 2^64) to tr_sample.
#if VEYL_HAS_DEGREE(4096)
extern "C" __global__ void __launch_bounds__(512, 2) fused_decompose_forward_ntt_4096(
        const int *__restrict__ source_accum,
        unsigned long long *__restrict__ tr_sample,
        const int *__restrict__ powers,
        const int *__restrict__ power_step,
        const unsigned long long *__restrict__ fwd_twiddles,
        int power_count,
        int output_polynomials,
        int decomp_length,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    __shared__ unsigned long long scratch[4096];
    const unsigned int poly_global = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int decomp_idx = poly_global % (unsigned int)decomp_length;
    const unsigned int poly_batch = poly_global / (unsigned int)decomp_length;
    const unsigned int batch_idx = poly_batch / (unsigned int)output_polynomials;
    const int *__restrict__ src_poly = source_accum + (size_t)poly_batch * 4096ULL;
    const int power = __ldg(
        powers + (size_t)batch_idx * (size_t)power_count + (*power_step)) & 8191;
    const int decomp_shift = 32 - ((int)decomp_idx + 1) * log2_base;
    const bool small_digits = (log2_base <= 16);

    auto load_digit = [&](unsigned int i) -> int {
        unsigned int diff = i - (unsigned int)power;
        int shifted = __ldg(src_poly + (diff & 4095U));
        if (diff & 4096U) shifted = (int)(0U - (unsigned int)shifted);
        unsigned int delta = (unsigned int)shifted - (unsigned int)__ldg(src_poly + i);
        int sample = (int)(delta + (unsigned int)offset);
        return ((sample >> decomp_shift) & mask) - half_base;
    };

    unsigned long long r[8];
    r[0] = large_digit_twist_p1<0, false>(load_digit(tid), small_digits);
    r[1] = large_digit_twist_p1<1, false>(load_digit(tid + 512U), small_digits);
    r[2] = large_digit_twist_p1<2, false>(load_digit(tid + 1024U), small_digits);
    r[3] = large_digit_twist_p1<3, false>(load_digit(tid + 1536U), small_digits);
    r[4] = large_digit_twist_p1<4, false>(load_digit(tid + 2048U), small_digits);
    r[5] = large_digit_twist_p1<5, false>(load_digit(tid + 2560U), small_digits);
    r[6] = large_digit_twist_p1<6, false>(load_digit(tid + 3072U), small_digits);
    r[7] = large_digit_twist_p1<7, false>(load_digit(tid + 3584U), small_digits);

    ntt4096_fused_forward_from_twisted_p1<false>(r, scratch, fwd_twiddles, tid, false);

    unsigned long long *out = tr_sample + (size_t)poly_global * 4096ULL;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        out[tid + 512U * k] = r[k];
    }
}
#endif

// Fused external-product MAC + negacyclic inverse NTT + torus32 add for degree 4096.
// Grid: batch_len * output_polynomials blocks of 512 threads.
// Uses Narrow=true so 64 registers/thread keeps 2 blocks/SM (100% occupancy) on sm_75.
#if VEYL_HAS_DEGREE(4096)
extern "C" __global__ void __launch_bounds__(512, 2) fused_mac_inverse_ntt_add_4096(
        const unsigned long long *__restrict__ tr_sample,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ source_accum,
        int *__restrict__ dest_accum,
        const int *__restrict__ key_step,
        const unsigned long long *__restrict__ inv_twiddles,
        int key_row_stride,
        int input_polynomials,
        int decomp_length,
        int output_polynomials)
{
    __shared__ unsigned long long scratch[4096];
    const unsigned int poly_global = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int out_poly = poly_global % (unsigned int)output_polynomials;
    const unsigned int batch_idx = poly_global / (unsigned int)output_polynomials;
    const unsigned long long *__restrict__ key_row =
        key + (size_t)(*key_step) * (size_t)key_row_stride;
    const unsigned long long *__restrict__ sample_batch =
        tr_sample + (size_t)batch_idx * (size_t)input_polynomials
        * (size_t)decomp_length * 4096ULL;

    unsigned long long r[8];
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        r[k] = 0ULL;
    }

    const unsigned int total_in = (unsigned int)(input_polynomials * decomp_length);
    for (unsigned int idx = 0U; idx < total_in; ++idx)
    {
        const unsigned long long *__restrict__ sp = sample_batch + (size_t)idx * 4096ULL;
        const unsigned long long *__restrict__ kp =
            key_row + ((size_t)idx * (size_t)output_polynomials + (size_t)out_poly) * 4096ULL;
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int off = tid + 512U * k;
            r[k] = add_mod(r[k], mul_mod(__ldg(sp + off), __ldg(kp + off)));
        }
    }

    ntt4096_fused_inverse_registers<true, false, true>(r, scratch, inv_twiddles, tid);

    const int *__restrict__ src = source_accum + (size_t)poly_global * 4096ULL;
    int *__restrict__ dst = dest_accum + (size_t)poly_global * 4096ULL;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int off = tid + 512U * k;
        unsigned int base = (unsigned int)__ldg(src + off);
        unsigned int delta = (unsigned int)ff_to_i32(r[k]);
        dst[off] = (int)(k < 3U ? (base + delta) : (base - delta));
    }
}
#endif

// Fused shifted TLWE decomposition + negacyclic forward NTT for degree 8192.
// Grid: batch_len * output_polynomials * decomp_length blocks of 512 threads,
// 64 KiB dynamic shared memory.
#if VEYL_HAS_DEGREE(8192)
extern "C" __global__ void __launch_bounds__(512, 1) fused_decompose_forward_ntt_8192(
        const int *__restrict__ source_accum,
        unsigned long long *__restrict__ tr_sample,
        const int *__restrict__ powers,
        const int *__restrict__ power_step,
        const unsigned long long *__restrict__ fwd_twiddles,
        int power_count,
        int output_polynomials,
        int decomp_length,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    extern __shared__ unsigned long long scratch[];
    const unsigned int poly_global = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int decomp_idx = poly_global % (unsigned int)decomp_length;
    const unsigned int poly_batch = poly_global / (unsigned int)decomp_length;
    const unsigned int batch_idx = poly_batch / (unsigned int)output_polynomials;
    const int *__restrict__ src_poly = source_accum + (size_t)poly_batch * 8192ULL;
    const int power = __ldg(
        powers + (size_t)batch_idx * (size_t)power_count + (*power_step)) & 16383;
    const int decomp_shift = 32 - ((int)decomp_idx + 1) * log2_base;
    const bool small_digits = (log2_base <= 16);

    auto load_digit = [&](unsigned int i) -> int {
        unsigned int diff = i - (unsigned int)power;
        int shifted = __ldg(src_poly + (diff & 8191U));
        if (diff & 8192U) shifted = (int)(0U - (unsigned int)shifted);
        unsigned int delta = (unsigned int)shifted - (unsigned int)__ldg(src_poly + i);
        int sample = (int)(delta + (unsigned int)offset);
        return ((sample >> decomp_shift) & mask) - half_base;
    };

    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int tid_eff = tid + 512U * u;
        unsigned long long r[8];
        r[0] = large_digit_twist_p1<0, false>(load_digit(tid_eff), small_digits);
        r[1] = large_digit_twist_p1<1, false>(load_digit(tid_eff + 1024U), small_digits);
        r[2] = large_digit_twist_p1<2, false>(load_digit(tid_eff + 2048U), small_digits);
        r[3] = large_digit_twist_p1<3, false>(load_digit(tid_eff + 3072U), small_digits);
        r[4] = large_digit_twist_p1<4, false>(load_digit(tid_eff + 4096U), small_digits);
        r[5] = large_digit_twist_p1<5, false>(load_digit(tid_eff + 5120U), small_digits);
        r[6] = large_digit_twist_p1<6, false>(load_digit(tid_eff + 6144U), small_digits);
        r[7] = large_digit_twist_p1<7, false>(load_digit(tid_eff + 7168U), small_digits);
        ntt8192_fused_forward_pass1_chunk<false>(r, scratch, tid_eff);
    }
    __syncthreads();

    unsigned long long *out = tr_sample + (size_t)poly_global * 8192ULL;
    ntt8192_fused_forward_passes2345_store<false, false>(scratch, out, fwd_twiddles, tid);
}
#endif

// Fused external-product MAC + negacyclic inverse NTT + torus32 add for degree 8192.
// Grid: batch_len * output_polynomials blocks of 512 threads, 64 KiB dynamic shared memory.
#if VEYL_HAS_DEGREE(8192)
extern "C" __global__ void __launch_bounds__(512, 1) fused_mac_inverse_ntt_add_8192(
        const unsigned long long *__restrict__ tr_sample,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ source_accum,
        int *__restrict__ dest_accum,
        const int *__restrict__ key_step,
        const unsigned long long *__restrict__ inv_twiddles,
        int key_row_stride,
        int input_polynomials,
        int decomp_length,
        int output_polynomials)
{
    extern __shared__ unsigned long long scratch[];
    const unsigned int poly_global = (unsigned int)blockIdx.x;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int out_poly = poly_global % (unsigned int)output_polynomials;
    const unsigned int batch_idx = poly_global / (unsigned int)output_polynomials;
    const unsigned long long *__restrict__ key_row =
        key + (size_t)(*key_step) * (size_t)key_row_stride;
    const unsigned long long *__restrict__ sample_batch =
        tr_sample + (size_t)batch_idx * (size_t)input_polynomials
        * (size_t)decomp_length * 8192ULL;
    const unsigned int total_in = (unsigned int)(input_polynomials * decomp_length);

    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = tid + 512U * u;
        unsigned long long r[4] = {0ULL, 0ULL, 0ULL, 0ULL};
        for (unsigned int idx = 0U; idx < total_in; ++idx)
        {
            const unsigned long long *__restrict__ sp = sample_batch + (size_t)idx * 8192ULL;
            const unsigned long long *__restrict__ kp =
                key_row + ((size_t)idx * (size_t)output_polynomials + (size_t)out_poly) * 8192ULL;
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned int off = 2048U * k + b;
                r[k] = add_mod(r[k], mul_mod(__ldg(sp + off), __ldg(kp + off)));
            }
        }
        ntt8192_fused_inverse_pass1_chunk<false>(r, scratch, inv_twiddles, b);
    }
    __syncthreads();

    ntt8192_fused_inverse_passes234<false>(scratch, inv_twiddles, tid);

    const int *__restrict__ src = source_accum + (size_t)poly_global * 8192ULL;
    int *__restrict__ dst = dest_accum + (size_t)poly_global * 8192ULL;
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int tid_eff = tid + 512U * u;
        unsigned long long r[8];
        ntt8192_fused_inverse_pass5_chunk<false, false, true>(r, scratch, tid_eff);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned int off = tid_eff + 1024U * k;
            unsigned int base = (unsigned int)__ldg(src + off);
            unsigned int delta = (unsigned int)ff_to_i32(r[k]);
            dst[off] = (int)(k < 3U ? (base + delta) : (base - delta));
        }
    }
}
#endif

// Monotonic group barrier across co-resident blocks of one sample. Callers
// issue __stcg + __threadfence() on all writing threads before calling; only
// thread 0 touches the L2 counter.
__device__ __forceinline__ void coop_group_barrier(
        unsigned int *counter, unsigned int target)
{
    __syncthreads();
    if (threadIdx.x == 0U)
    {
        __threadfence();
        atomicAdd(counter, 1U);
        while (atomicAdd(counter, 0U) < target)
        {
        }
        __threadfence();
    }
    __syncthreads();
}

// Small-batch cooperative fused blind rotation for degree 4096 (P=2, L=3).
// 16 blocks per sample: role = 2*b2 + poly (b2 in 0..7 slice, poly in 0..1).
// 192 threads per block (3 groups of 64 for levels 0..2), 12 KiB static smem.
// Reuses stage1 (tr_sample) for forward Pass 1 and aliases level 0 for inverse
// Pass 3 -> Pass 4, and uses mac_ex0/mac_ex1 (transformed_result/inverse_work)
// as a parity-double-buffered cross-polynomial MAC exchange.
#if VEYL_HAS_DEGREE(4096)
extern "C" __global__ void __launch_bounds__(192, 4) blind_rotate_4096_3x2_coop16_fused(
        const int *__restrict__ source_accum,
        int *__restrict__ dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        unsigned long long *__restrict__ stage1,
        unsigned long long *__restrict__ mac_ex0,
        unsigned long long *__restrict__ mac_ex1,
        unsigned int *__restrict__ counters,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count,
        int key_row_stride,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    __shared__ unsigned long long sh[3 * 512];
    int *sh_samp = (int *)sh;
    const unsigned int sample = (unsigned int)blockIdx.x >> 4;
    const unsigned int role = (unsigned int)blockIdx.x & 15U;
    const unsigned int b2 = role >> 1;
    const unsigned int poly = role & 1U;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int lvl = tid >> 6;
    const unsigned int tid64 = tid & 63U;

    const unsigned int t = 64U * b2 + tid64;
    const int decomp_shift = 32 - ((int)lvl + 1) * log2_base;
    const bool small_digits = (log2_base <= 16);

    const size_t accum_poly_off = ((size_t)sample * 2ULL + (size_t)poly) * 4096ULL;
    const int *__restrict__ src0_poly = source_accum + accum_poly_off;
    int *__restrict__ dst_poly = dest_accum + accum_poly_off;

    unsigned long long *__restrict__ stage1_poly =
        stage1 + ((size_t)sample * 2ULL + (size_t)poly) * (3ULL * 4096ULL);
    unsigned long long *__restrict__ stage1_pl = stage1_poly + (size_t)lvl * 4096ULL;
    unsigned long long *__restrict__ inv_stage_poly = stage1_poly;

    unsigned int *__restrict__ poly_counter =
        counters + ((size_t)sample * 10ULL + (size_t)poly) * 32ULL;
    unsigned int *__restrict__ pair_counter =
        counters + ((size_t)sample * 10ULL + 2ULL + (size_t)b2) * 32ULL;

    unsigned long long *s_own = sh + lvl * 512U;
    const unsigned int b3 = 8U * b2 + (tid64 >> 3);
    const unsigned int local_base3 = 64U * (tid64 >> 3) + (tid64 & 7U);

    #pragma unroll 1
    for (int step = 0; step < power_count; ++step)
    {
        const int power = __ldg(powers + (size_t)sample * (size_t)power_count + step) & 8191;

        // Stage 1: load rotated accumulator delta once into shared memory, then
        // decompose + Pass-1 radix-8 across all 3 levels in parallel.
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int i = t + 512U * k;
                unsigned int diff = i - (unsigned int)power;
                int shifted = (step == 0)
                    ? __ldg(src0_poly + (diff & 4095U))
                    : __ldcg(dst_poly + (diff & 4095U));
                int orig = (step == 0)
                    ? __ldg(src0_poly + i)
                    : __ldcg(dst_poly + i);
                if (diff & 4096U) shifted = (int)(0U - (unsigned int)shifted);
                unsigned int delta = (unsigned int)shifted - (unsigned int)orig;
                sh_samp[64U * k + tid64] = (int)(delta + (unsigned int)offset);
            }
        }
        __syncthreads();

        unsigned long long r[8];
        r[0] = large_digit_twist_p1<0, false>(((sh_samp[tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[1] = large_digit_twist_p1<1, false>(((sh_samp[64U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[2] = large_digit_twist_p1<2, false>(((sh_samp[128U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[3] = large_digit_twist_p1<3, false>(((sh_samp[192U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[4] = large_digit_twist_p1<4, false>(((sh_samp[256U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[5] = large_digit_twist_p1<5, false>(((sh_samp[320U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[6] = large_digit_twist_p1<6, false>(((sh_samp[384U + tid64] >> decomp_shift) & mask) - half_base, small_digits);
        r[7] = large_digit_twist_p1<7, false>(((sh_samp[448U + tid64] >> decomp_shift) & mask) - half_base, small_digits);

        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            __stcg(stage1_pl + 512U * k + t, r[k]);
        __threadfence();
        coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 1));

        // Stage 2a: Forward Passes 2, 3, 4 on slice b2 across all 3 levels.
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = __ldcg(stage1_pl + 512U * b2 + 64U * k + tid64);
            if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + (k - 1U) * 8U + b2));
            r[k] = val;
        }
        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            s_own[ntt2048_fused_swizzle(64U * k + tid64)] = r[k];
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = s_own[ntt2048_fused_swizzle(local_base3 + 8U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + 56U + (k - 1U) * 64U + b3));
            r[k] = val;
        }
        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            s_own[ntt2048_fused_swizzle(local_base3 + 8U * k)] = r[k];
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = s_own[ntt2048_fused_swizzle(8U * tid64 + k)];
            if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + 504U + (k - 1U) * 512U + t));
            r[k] = val;
        }
        __syncthreads();
        ntt2048_dif_radix8<false>(r);

        // Stage 2b: Key MAC + intra-block level reduction in sh[3 * 512].
        const unsigned long long *__restrict__ key_row =
            key + (size_t)step * (size_t)key_row_stride;
        const size_t in_idx = (size_t)poly * 3ULL + (size_t)lvl;
        const unsigned long long *__restrict__ k_own =
            key_row + (in_idx * 2ULL + (size_t)poly) * 4096ULL + t;
        const unsigned long long *__restrict__ k_cross =
            key_row + (in_idx * 2ULL + (size_t)(poly ^ 1U)) * 4096ULL + t;

        unsigned long long acc[8];
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long fk = r[k];
                acc[k] = mul_mod(fk, __ldg(k_own + 512U * k));
                sh[64U * k + tid64] = mul_mod(fk, __ldg(k_cross + 512U * k));
            }
        }
        else
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long fk = r[k];
                s_own[64U * k + tid64] = mul_mod(fk, __ldg(k_own + 512U * k));
                acc[k] = mul_mod(fk, __ldg(k_cross + 512U * k));
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int off = 64U * k + tid64;
                acc[k] = add_mod(acc[k], add_mod(sh[512U + off], sh[1024U + off]));
            }
        }
        else if (lvl == 1U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int off = 64U * k + tid64;
                sh[off] = add_mod(acc[k], sh[off]);
            }
        }
        __syncthreads();

        unsigned long long *__restrict__ mac_ex = (step & 1) ? mac_ex1 : mac_ex0;
        if (lvl == 2U)
        {
            unsigned long long *__restrict__ out_ex =
                mac_ex + ((size_t)sample * 2ULL + (size_t)poly) * 4096ULL + 512U * b2;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int off = 64U * k + tid64;
                __stcg(out_ex + off, add_mod(acc[k], sh[off]));
            }
            __threadfence();
        }
        coop_group_barrier(pair_counter, 2U * (unsigned int)(step + 1));

        // Stage 2c: add partner's cross partial + Inverse Passes 1, 2, 3.
        if (lvl == 0U)
        {
            const unsigned long long *__restrict__ in_ex =
                mac_ex + ((size_t)sample * 2ULL + (size_t)(poly ^ 1U)) * 4096ULL + 512U * b2;
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = add_mod(acc[k], __ldcg(in_ex + 64U * k + tid64));
            ntt2048_dit_inv_radix8<false>(r);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<false>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + 504U + (k - 1U) * 512U + t));
                sh[ntt2048_fused_swizzle(8U * tid64 + k)] = val;
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = sh[ntt2048_fused_swizzle(local_base3 + 8U * k)];
            ntt2048_dit_inv_radix8<false>(r);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<false>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + 56U + (k - 1U) * 64U + b3));
                sh[ntt2048_fused_swizzle(local_base3 + 8U * k)] = val;
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = sh[ntt2048_fused_swizzle(64U * k + tid64)];
            ntt2048_dit_inv_radix8<false>(r);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<false>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b2));
                __stcg(inv_stage_poly + 512U * b2 + 64U * k + tid64, val);
            }
            __threadfence();
        }
        coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 2));

        // Stage 3: Inverse Pass 4 + torus32 accumulator update.
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = __ldcg(inv_stage_poly + 512U * k + t);
            ntt2048_dit_inv_radix8<false>(r);
            r[1] = ntt2048_mul_pow2_fixed<180, false>(r[1]);
            r[2] = ntt2048_mul_pow2_fixed<168, false>(r[2]);
            r[3] = ntt2048_mul_pow2_fixed<60, false>(r[3]);
            r[4] = ntt2048_mul_pow2_fixed<48, false>(r[4]);
            r[5] = ntt2048_mul_pow2_fixed<36, false>(r[5]);
            r[6] = ntt2048_mul_pow2_fixed<24, false>(r[6]);
            r[7] = ntt2048_mul_pow2_fixed<12, false>(r[7]);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int off = t + 512U * k;
                unsigned int base = (unsigned int)(
                    step == 0 ? __ldg(src0_poly + off) : __ldcg(dst_poly + off));
                unsigned int delta = (unsigned int)ff_to_i32(r[k]);
                __stcg(dst_poly + off, (int)(k < 3U ? (base + delta) : (base - delta)));
            }
            __threadfence();
        }
        if (step + 1 < power_count)
        {
            coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 3));
        }
    }
}
#endif

// Small-batch cooperative fused blind rotation for degree 8192 (P=2, L=3).
// 16 blocks per sample: role = 2*b2 + poly (b2 in 0..7 slice, poly in 0..1).
// 384 threads per block (3 groups of 128 for levels 0..2), 24 KiB static smem.
#if VEYL_HAS_DEGREE(8192)
extern "C" __global__ void __launch_bounds__(384, 2) blind_rotate_8192_3x2_coop16_fused(
        const int *__restrict__ source_accum,
        int *__restrict__ dest_accum,
        const unsigned long long *__restrict__ key,
        const int *__restrict__ powers,
        unsigned long long *__restrict__ stage1,
        unsigned long long *__restrict__ mac_ex0,
        unsigned long long *__restrict__ mac_ex1,
        unsigned int *__restrict__ counters,
        const unsigned long long *__restrict__ fwd_twiddles,
        const unsigned long long *__restrict__ inv_twiddles,
        int power_count,
        int key_row_stride,
        int log2_base,
        int mask,
        int half_base,
        int offset)
{
    __shared__ unsigned long long sh[3 * 1024];
    int *sh_samp = (int *)sh;
    const unsigned int sample = (unsigned int)blockIdx.x >> 4;
    const unsigned int role = (unsigned int)blockIdx.x & 15U;
    const unsigned int b2 = role >> 1;
    const unsigned int poly = role & 1U;
    const unsigned int tid = (unsigned int)threadIdx.x;
    const unsigned int lvl = tid >> 7;
    const unsigned int tid128 = tid & 127U;

    const unsigned int t = 128U * b2 + tid128;
    const int decomp_shift = 32 - ((int)lvl + 1) * log2_base;
    const bool small_digits = (log2_base <= 16);

    const size_t accum_poly_off = ((size_t)sample * 2ULL + (size_t)poly) * 8192ULL;
    const int *__restrict__ src0_poly = source_accum + accum_poly_off;
    int *__restrict__ dst_poly = dest_accum + accum_poly_off;

    unsigned long long *__restrict__ stage1_poly =
        stage1 + ((size_t)sample * 2ULL + (size_t)poly) * (3ULL * 8192ULL);
    unsigned long long *__restrict__ stage1_pl = stage1_poly + (size_t)lvl * 8192ULL;
    unsigned long long *__restrict__ inv_stage_poly = stage1_poly;

    unsigned int *__restrict__ poly_counter =
        counters + ((size_t)sample * 10ULL + (size_t)poly) * 32ULL;
    unsigned int *__restrict__ pair_counter =
        counters + ((size_t)sample * 10ULL + 2ULL + (size_t)b2) * 32ULL;

    unsigned long long *s_own = sh + lvl * 1024U;
    const unsigned int b3 = 8U * b2 + (tid128 >> 4);
    const unsigned int local_base3 = 128U * (tid128 >> 4) + (tid128 & 15U);

    #pragma unroll 1
    for (int step = 0; step < power_count; ++step)
    {
        const int power = __ldg(powers + (size_t)sample * (size_t)power_count + step) & 16383;

        // Stage 1: load rotated accumulator delta once into shared memory, then
        // decompose + Pass-1 radix-8 across all 3 levels in parallel.
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int i = t + 1024U * k;
                unsigned int diff = i - (unsigned int)power;
                int shifted = (step == 0)
                    ? __ldg(src0_poly + (diff & 8191U))
                    : __ldcg(dst_poly + (diff & 8191U));
                int orig = (step == 0)
                    ? __ldg(src0_poly + i)
                    : __ldcg(dst_poly + i);
                if (diff & 8192U) shifted = (int)(0U - (unsigned int)shifted);
                unsigned int delta = (unsigned int)shifted - (unsigned int)orig;
                sh_samp[128U * k + tid128] = (int)(delta + (unsigned int)offset);
            }
        }
        __syncthreads();

        unsigned long long r[8];
        r[0] = large_digit_twist_p1<0, false>(((sh_samp[tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[1] = large_digit_twist_p1<1, false>(((sh_samp[128U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[2] = large_digit_twist_p1<2, false>(((sh_samp[256U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[3] = large_digit_twist_p1<3, false>(((sh_samp[384U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[4] = large_digit_twist_p1<4, false>(((sh_samp[512U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[5] = large_digit_twist_p1<5, false>(((sh_samp[640U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[6] = large_digit_twist_p1<6, false>(((sh_samp[768U + tid128] >> decomp_shift) & mask) - half_base, small_digits);
        r[7] = large_digit_twist_p1<7, false>(((sh_samp[896U + tid128] >> decomp_shift) & mask) - half_base, small_digits);

        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            __stcg(stage1_pl + 1024U * k + t, r[k]);
        __threadfence();
        coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 1));

        // Stage 2a: Forward Passes 2, 3, 4, 5 on slice b2 across all 3 levels.
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = __ldcg(stage1_pl + 1024U * b2 + 128U * k + tid128);
            if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + (k - 1U) * 8U + b2));
            r[k] = val;
        }
        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            s_own[ntt8192_fused_swizzle(128U * k + tid128)] = r[k];
        __syncthreads();

        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
        {
            unsigned long long val = s_own[ntt8192_fused_swizzle(local_base3 + 16U * k)];
            if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + 56U + (k - 1U) * 64U + b3));
            r[k] = val;
        }
        ntt2048_dif_radix8<false>(r);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            s_own[ntt8192_fused_swizzle(local_base3 + 16U * k)] = r[k];
        __syncthreads();

        unsigned int sub_b4_0 = tid128 >> 2;
        unsigned int j4 = tid128 & 3U;
        #pragma unroll 1
        for (unsigned int u = 0U; u < 2U; ++u)
        {
            unsigned int sub_b4 = sub_b4_0 + 32U * u;
            unsigned int b4 = 64U * b2 + sub_b4;
            unsigned int local_base4 = 16U * sub_b4 + j4;
            unsigned long long r4[4];
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned long long val = s_own[ntt8192_fused_swizzle(local_base4 + 4U * k)];
                if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + 504U + (k - 1U) * 512U + b4));
                r4[k] = val;
            }
            ntt2048_dif_radix4<false>(r4);
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
                s_own[ntt8192_fused_swizzle(local_base4 + 4U * k)] = r4[k];
        }
        __syncthreads();

        #pragma unroll
        for (unsigned int u = 0U; u < 2U; ++u)
        {
            unsigned int sub_b5 = tid128 + 128U * u;
            unsigned int b5 = 256U * b2 + sub_b5;
            unsigned int local_base5 = 4U * sub_b5;
            #pragma unroll
            for (unsigned int k = 0U; k < 4U; ++k)
            {
                unsigned long long val = s_own[ntt8192_fused_swizzle(local_base5 + k)];
                if (k != 0U) val = mul_mod(val, __ldg(fwd_twiddles + 2040U + (k - 1U) * 2048U + b5));
                r[4U * u + k] = val;
            }
        }
        __syncthreads();
        ntt2048_dif_radix4<false>(r);
        ntt2048_dif_radix4<false>(r + 4);

        // Stage 2b: Key MAC + intra-block level reduction in sh[3 * 1024].
        const unsigned long long *__restrict__ key_row =
            key + (size_t)step * (size_t)key_row_stride;
        const size_t in_idx = (size_t)poly * 3ULL + (size_t)lvl;
        const unsigned long long *__restrict__ k_own =
            key_row + (in_idx * 2ULL + (size_t)poly) * 8192ULL + 256U * b2;
        const unsigned long long *__restrict__ k_cross =
            key_row + (in_idx * 2ULL + (size_t)(poly ^ 1U)) * 8192ULL + 256U * b2;

        unsigned long long acc[8];
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned long long fk = r[4U * u + k];
                    unsigned int ki = 2048U * k + sub_b;
                    acc[4U * u + k] = mul_mod(fk, __ldg(k_own + ki));
                    sh[256U * k + sub_b] = mul_mod(fk, __ldg(k_cross + ki));
                }
            }
        }
        else
        {
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned long long fk = r[4U * u + k];
                    unsigned int ki = 2048U * k + sub_b;
                    s_own[256U * k + sub_b] = mul_mod(fk, __ldg(k_own + ki));
                    acc[4U * u + k] = mul_mod(fk, __ldg(k_cross + ki));
                }
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned int off = 256U * k + sub_b;
                    acc[4U * u + k] = add_mod(
                        acc[4U * u + k], add_mod(sh[1024U + off], sh[2048U + off]));
                }
            }
        }
        else if (lvl == 1U)
        {
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned int off = 256U * k + sub_b;
                    sh[off] = add_mod(acc[4U * u + k], sh[off]);
                }
            }
        }
        __syncthreads();

        unsigned long long *__restrict__ mac_ex = (step & 1) ? mac_ex1 : mac_ex0;
        if (lvl == 2U)
        {
            unsigned long long *__restrict__ out_ex =
                mac_ex + ((size_t)sample * 2ULL + (size_t)poly) * 8192ULL + 1024U * b2;
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned int off = 256U * k + sub_b;
                    __stcg(out_ex + off, add_mod(acc[4U * u + k], sh[off]));
                }
            }
            __threadfence();
        }
        coop_group_barrier(pair_counter, 2U * (unsigned int)(step + 1));

        // Stage 2c: add partner's cross partial + Inverse Passes 1, 2, 3, 4.
        if (lvl == 0U)
        {
            const unsigned long long *__restrict__ in_ex =
                mac_ex + ((size_t)sample * 2ULL + (size_t)(poly ^ 1U)) * 8192ULL + 1024U * b2;
            #pragma unroll
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b = tid128 + 128U * u;
                unsigned int b = 256U * b2 + sub_b;
                unsigned long long r4[4];
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                    r4[k] = add_mod(acc[4U * u + k], __ldcg(in_ex + 256U * k + sub_b));
                ntt2048_dit_inv_radix4<false>(r4);
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned long long val = (k == 0U)
                        ? ntt2048_canonicalize<false>(r4[0])
                        : mul_mod(r4[k], __ldg(inv_twiddles + 2040U + (k - 1U) * 2048U + b));
                    sh[ntt8192_fused_swizzle(4U * sub_b + k)] = val;
                }
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            unsigned int sub_b2_0 = tid128 >> 2;
            unsigned int j2 = tid128 & 3U;
            #pragma unroll 1
            for (unsigned int u = 0U; u < 2U; ++u)
            {
                unsigned int sub_b2 = sub_b2_0 + 32U * u;
                unsigned int b = 64U * b2 + sub_b2;
                unsigned int local_base = 16U * sub_b2 + j2;
                unsigned long long r4[4];
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                    r4[k] = sh[ntt8192_fused_swizzle(local_base + 4U * k)];
                ntt2048_dit_inv_radix4<false>(r4);
                #pragma unroll
                for (unsigned int k = 0U; k < 4U; ++k)
                {
                    unsigned long long val = (k == 0U)
                        ? ntt2048_canonicalize<false>(r4[0])
                        : mul_mod(r4[k], __ldg(inv_twiddles + 504U + (k - 1U) * 512U + b));
                    sh[ntt8192_fused_swizzle(local_base + 4U * k)] = val;
                }
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = sh[ntt8192_fused_swizzle(local_base3 + 16U * k)];
            ntt2048_dit_inv_radix8<false>(r);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<false>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + 56U + (k - 1U) * 64U + b3));
                sh[ntt8192_fused_swizzle(local_base3 + 16U * k)] = val;
            }
        }
        __syncthreads();

        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = sh[ntt8192_fused_swizzle(128U * k + tid128)];
            ntt2048_dit_inv_radix8<false>(r);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned long long val = (k == 0U)
                    ? ntt2048_canonicalize<false>(r[0])
                    : mul_mod(r[k], __ldg(inv_twiddles + (k - 1U) * 8U + b2));
                __stcg(inv_stage_poly + 1024U * b2 + 128U * k + tid128, val);
            }
            __threadfence();
        }
        coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 2));

        // Stage 3: Inverse Pass 5 + torus32 accumulator update.
        if (lvl == 0U)
        {
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
                r[k] = __ldcg(inv_stage_poly + 1024U * k + t);
            ntt2048_dit_inv_radix8<false>(r);
            r[1] = ntt2048_mul_pow2_fixed<180, false>(r[1]);
            r[2] = ntt2048_mul_pow2_fixed<168, false>(r[2]);
            r[3] = ntt2048_mul_pow2_fixed<60, false>(r[3]);
            r[4] = ntt2048_mul_pow2_fixed<48, false>(r[4]);
            r[5] = ntt2048_mul_pow2_fixed<36, false>(r[5]);
            r[6] = ntt2048_mul_pow2_fixed<24, false>(r[6]);
            r[7] = ntt2048_mul_pow2_fixed<12, false>(r[7]);
            #pragma unroll
            for (unsigned int k = 0U; k < 8U; ++k)
            {
                unsigned int off = t + 1024U * k;
                unsigned int base = (unsigned int)(
                    step == 0 ? __ldg(src0_poly + off) : __ldcg(dst_poly + off));
                unsigned int delta = (unsigned int)ff_to_i32(r[k]);
                __stcg(dst_poly + off, (int)(k < 3U ? (base + delta) : (base - delta)));
            }
            __threadfence();
        }
        if (step + 1 < power_count)
        {
            coop_group_barrier(poly_counter, 8U * (unsigned int)(3 * step + 3));
        }
    }
}
#endif
"""


@dataclass(frozen=True)
class _ExternalProductKernelBundle:
    module: object
    external_product_accumulate: object
    external_product_accumulate_2x2x2: object
    decompose_tlwe: object
    decompose_tlwe_shifted: object
    blind_rotate_chunk_1024_2x2: object | None
    blind_rotate_chunk_2048_2x2: object | None
    blind_rotate_chunk_2048_2x2_grouped: object | None
    blind_rotate_2048_2x2_coop2: object | None
    blind_rotate_chunk_2048_2x2_48k: object | None
    blind_rotate_chunk_4096_2x2: object | None
    blind_rotate_1024_2x2_coop2: object | None
    prepare_fused_2048_key: object | None = None
    blind_rotate_chunk_2048_2x2_grouped_fused: object | None = None
    blind_rotate_2048_2x2_coop2_fused: object | None = None
    transform_tgsw_2048_crt28: object | None = None
    blind_rotate_chunk_2048_2x2_grouped_fused_crt28: object | None = None
    blind_rotate_chunk_2048_2x2_grouped256_fused_crt28: object | None = None
    blind_rotate_2048_2x2_coop2_fused_crt28: object | None = None
    prepare_fused_1024_key: object | None = None
    blind_rotate_chunk_1024_2x2_fused: object | None = None
    blind_rotate_1024_2x2_coop2_fused: object | None = None
    prepare_fused_4096_key: object | None = None
    prepare_fused_8192_key: object | None = None
    fused_decompose_forward_ntt_4096: object | None = None
    fused_mac_inverse_ntt_add_4096: object | None = None
    fused_decompose_forward_ntt_8192: object | None = None
    fused_mac_inverse_ntt_add_8192: object | None = None
    blind_rotate_4096_3x2_coop16_fused: object | None = None
    blind_rotate_8192_3x2_coop16_fused: object | None = None


@dataclass
class _ExternalProductWorkspace:
    accum: cupy.ndarray
    decomp: cupy.ndarray
    key_row: cupy.ndarray
    key_step: cupy.ndarray
    powers: cupy.ndarray
    power_step: cupy.ndarray
    step_values: cupy.ndarray
    step_views: tuple
    chunk_size_values: tuple
    tr_sample: cupy.ndarray
    transformed_result: cupy.ndarray
    inverse_work: cupy.ndarray
    inverse_result: cupy.ndarray
    accum_view: cupy.ndarray
    accum_polynomials: cupy.ndarray
    key_row_view: cupy.ndarray
    decomp_polynomials: cupy.ndarray
    tr_sample_polynomials: cupy.ndarray
    transformed_result_polynomials: cupy.ndarray
    inverse_work_polynomials: cupy.ndarray
    inverse_result_view: cupy.ndarray
    inverse_result_polynomials: cupy.ndarray
    batch_len_arg: numpy.ndarray
    output_polynomials_arg: numpy.ndarray
    decomp_length_arg: numpy.ndarray
    polynomial_degree_arg: numpy.ndarray
    log2_base_arg: numpy.ndarray
    mask_arg: numpy.ndarray
    half_base_arg: numpy.ndarray
    offset_arg: numpy.ndarray
    power_count_arg: numpy.ndarray
    key_row_stride_arg: numpy.ndarray
    external_total_arg: numpy.ndarray
    decomp_total_arg: numpy.ndarray
    coop_exchange_u64: cupy.ndarray | None = None
    coop_barrier_counter: cupy.ndarray | None = None
    extracted_a: cupy.ndarray | None = None
    extracted_b: cupy.ndarray | None = None
    graph_state: object | None = None
    graph_failed: bool = False
    blind_rotate_graph_states: dict[tuple, object] = field(default_factory=dict, repr=False)
    blind_rotate_graph_failed: set[tuple] = field(default_factory=set, repr=False)


@dataclass
class _BlindRotateWorkspace:
    accum: cupy.ndarray
    powers: cupy.ndarray
    step_values: cupy.ndarray
    step_views: tuple
    chunk_size_values: tuple
    accum_view: cupy.ndarray
    batch_len_arg: numpy.ndarray
    output_polynomials_arg: numpy.ndarray
    polynomial_degree_arg: numpy.ndarray
    log2_base_arg: numpy.ndarray
    mask_arg: numpy.ndarray
    half_base_arg: numpy.ndarray
    offset_arg: numpy.ndarray
    power_count_arg: numpy.ndarray
    key_row_stride_arg: numpy.ndarray
    coop_exchange_u64: cupy.ndarray | None = None
    coop_barrier_counter: cupy.ndarray | None = None
    extracted_a: cupy.ndarray | None = None
    extracted_b: cupy.ndarray | None = None
    batch_len: int = 0
    power_count: int = 0
    key_row_stride: int = 0
    log2_base: int = 0
    mask: int = 0
    half_base: int = 0
    offset: int = 0
    blind_rotate_graph_states: dict[tuple, object] = field(default_factory=dict, repr=False)
    blind_rotate_graph_failed: set[tuple] = field(default_factory=set, repr=False)


@dataclass
class _CapturedExternalProductGraph:
    graph: object
    graph_exec: object


@dataclass(frozen=True)
class _SharedNTT1024Tables:
    cdata_fw: cupy.ndarray
    cdata_inv: cupy.ndarray
    shift_powers: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT1024FusedTables:
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT2048Tables:
    bitrev: cupy.ndarray
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray
    forward_twist: cupy.ndarray
    inverse_twist_scaled: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT2048FusedTables:
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT2048CRT28Tables:
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT4096Tables:
    bitrev: cupy.ndarray
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray
    forward_twist: cupy.ndarray
    inverse_twist_scaled: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT4096FusedTables:
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray


@dataclass(frozen=True)
class _SharedNTT8192FusedTables:
    forward_twiddles: cupy.ndarray
    inverse_twiddles: cupy.ndarray


def _default_monolithic_chunk_size(variant: str | None) -> int:
    if _MONOLITHIC_CHUNK_SIZE_OVERRIDE is not None:
        return _MONOLITHIC_CHUNK_SIZE_OVERRIDE
    if variant == '1024':
        return 4
    if variant == '2048':
        # Degree-2048 monolithic chunks run at most 16 blind-rotation steps per launch.
        return 16
    return 1


def _monolithic_chunk_count(steps: int, chunk_size: int) -> int:
    return (steps + chunk_size - 1) // chunk_size


@lru_cache(maxsize=1)
def _shared_ntt_1024_host_tables():
    degree = 1024
    twd = numpy.empty(degree, dtype=numpy.uint64)
    twd_inv = numpy.empty(degree, dtype=numpy.uint64)

    w = ntt_cpu.GaloisNumber(0xa70dc47e4cbdf43f) ** (2**32 // degree)
    for tid0 in range(2):
        for tid1 in range(8):
            for tid2 in range(8):
                cid = (tid0 << 6) + (tid1 << 3) + tid2
                for i in range(8):
                    exponent = (
                        (tid0 * 8 + tid1 // 4 * 4 + (tid2 % 4))
                        * (i * 8 + (tid1 % 4) * 2 + tid2 // 4))
                    idx = (i * degree // 8) + cid
                    twd[idx] = numpy.uint64((w ** exponent).val)
                    twd_inv[idx] = numpy.uint64((w ** ((degree - exponent) % degree)).val)

    twd_sqrt = numpy.empty(degree, dtype=numpy.uint64)
    twd_sqrt_inv = numpy.empty(degree, dtype=numpy.uint64)
    psi = ntt_cpu.GaloisNumber(0xa70dc47e4cbdf43f) ** (2**32 // (2 * degree))
    n_inv = ntt_cpu.GaloisNumber(1) / (ntt_cpu.GaloisNumber(2) ** 10)
    for idx in range(degree):
        twd_sqrt[idx] = numpy.uint64((psi ** idx).val)
        twd_sqrt_inv[idx] = numpy.uint64(((psi ** ((2 * degree - idx) % (2 * degree))) * n_inv).val)

    shift_powers = numpy.empty(193, dtype=numpy.uint64)
    current = ntt_cpu.GaloisNumber(1)
    two = ntt_cpu.GaloisNumber(2)
    for idx in range(193):
        shift_powers[idx] = numpy.uint64(current.val)
        current *= two

    return dict(
        cdata_fw=numpy.concatenate([twd, twd_sqrt]),
        cdata_inv=numpy.concatenate([twd_inv, twd_sqrt_inv]),
        shift_powers=shift_powers,
        )


_SHARED_TABLE_DEVICES: set[int] = set()


def _upload_static_tables(device_id: int, builder):
    with cupy.cuda.Device(device_id):
        upload_stream = cupy.cuda.Stream(non_blocking=True)
        with upload_stream:
            result = builder()
        upload_stream.synchronize()
        _SHARED_TABLE_DEVICES.add(int(device_id))
        return result


@lru_cache(maxsize=8)
def _shared_ntt_1024_device_tables(device_id: int):
    tables = _shared_ntt_1024_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT1024Tables(
            cdata_fw=cupy.asarray(tables['cdata_fw']),
            cdata_inv=cupy.asarray(tables['cdata_inv']),
            shift_powers=cupy.asarray(tables['shift_powers']),
        ))


@lru_cache(maxsize=8)
def _shared_ntt_1024_fused_device_tables(device_id: int):
    tables = fused_ntt1024_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT1024FusedTables(
            forward_twiddles=cupy.asarray(tables['forward_twiddles']),
            inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
        ))


@lru_cache(maxsize=8)
def _shared_ntt_2048_device_tables(device_id: int):
    tables = _ntt_device_tables(device_id, 2048)
    return _SharedNTT2048Tables(
        bitrev=tables.bitrev,
        forward_twiddles=tables.forward_twiddles,
        inverse_twiddles=tables.inverse_twiddles,
        forward_twist=tables.forward_twist,
        inverse_twist_scaled=tables.inverse_twist_scaled,
        )


@lru_cache(maxsize=8)
def _shared_ntt_2048_fused_device_tables(device_id: int):
    tables = fused_ntt2048_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT2048FusedTables(
            forward_twiddles=cupy.asarray(tables['forward_twiddles']),
            inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
        ))


@lru_cache(maxsize=8)
def _shared_ntt_2048_crt28_device_tables(device_id: int):
    tables = crt28_ntt2048_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT2048CRT28Tables(
            forward_twiddles=cupy.asarray(tables['forward_twiddles']),
            inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
        ))


@lru_cache(maxsize=8)
def _shared_ntt_4096_device_tables(device_id: int):
    tables = _ntt_device_tables(device_id, 4096)
    return _SharedNTT4096Tables(
        bitrev=tables.bitrev,
        forward_twiddles=tables.forward_twiddles,
        inverse_twiddles=tables.inverse_twiddles,
        forward_twist=tables.forward_twist,
        inverse_twist_scaled=tables.inverse_twist_scaled,
        )


@lru_cache(maxsize=8)
def _shared_ntt_4096_fused_device_tables(device_id: int):
    tables = fused_ntt4096_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT4096FusedTables(
            forward_twiddles=cupy.asarray(tables['forward_twiddles']),
            inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
        ))


@lru_cache(maxsize=8)
def _shared_ntt_8192_fused_device_tables(device_id: int):
    tables = fused_ntt8192_host_tables()
    return _upload_static_tables(
        device_id,
        lambda: _SharedNTT8192FusedTables(
            forward_twiddles=cupy.asarray(tables['forward_twiddles']),
            inverse_twiddles=cupy.asarray(tables['inverse_twiddles']),
        ))


def _tgsw_module_source(degree: int | None = None, *, include_crt28: bool = True) -> str:
    """Source of the kernels for one ring degree, or for all degrees with ``None``."""
    include_crt28 = include_crt28 and degree in (None, 2048)
    return (
        f'#define VEYL_HAS_DEGREE(n) ({degree or 0} == 0 || {degree or 0} == (n))\n'
        + GOLDILOCKS_PRELUDE
        + NTT2048_CORE_SOURCE
        + (NTT2048_CRT28_CORE_SOURCE if include_crt28 else '')
        + NTT1024_CORE_SOURCE
        + NTT_LARGE_CORE_SOURCE
        + _EXTERNAL_PRODUCT_SOURCE
        + _MONOLITHIC_BLIND_ROTATE_SOURCE
        + (_CRT28_BLIND_ROTATE_SOURCE if include_crt28 else '')
        + _FUSED_LARGE_NTT_SOURCE
    )


@cached_kernel_compiler
def _compile_tgsw_kernels(device_id: int, arch: str, degree: int | None = None):
    def build(include_crt28):
        return _compile_module(
            device_id, arch, _tgsw_module_source(degree, include_crt28=include_crt28),
            'veyl_tgsw_external_product.cu')

    # CRT28 kernels are optional: without them, keys fall back to Goldilocks.
    include_crt28 = degree in (None, 2048)
    try:
        module, load = build(include_crt28)
    except Exception as error:
        if not include_crt28:
            raise
        _log_nvidia(logging.WARNING, 'CRT28 kernels unavailable: %s', error)
        include_crt28 = False
        module, load = build(False)

    def load_for(kernel_degree, name):
        return load(name) if degree in (None, kernel_degree) else None

    def optional(name):
        if not include_crt28:
            return None
        try:
            return load(name)
        except Exception as error:
            _log_nvidia(logging.WARNING, 'CRT28 kernel %s unavailable: %s', name, error)
            return None

    return _ExternalProductKernelBundle(
        module=module,
        external_product_accumulate=load('external_product_accumulate'),
        external_product_accumulate_2x2x2=load('external_product_accumulate_2x2x2'),
        decompose_tlwe=load('decompose_tlwe'),
        decompose_tlwe_shifted=load('decompose_tlwe_shifted'),
        blind_rotate_chunk_1024_2x2=load_for(1024, 'blind_rotate_chunk_1024_2x2'),
        blind_rotate_chunk_2048_2x2=load_for(2048, 'blind_rotate_chunk_2048_2x2'),
        blind_rotate_chunk_2048_2x2_grouped=load_for(2048, 'blind_rotate_chunk_2048_2x2_grouped'),
        blind_rotate_2048_2x2_coop2=load_for(2048, 'blind_rotate_2048_2x2_coop2'),
        blind_rotate_chunk_2048_2x2_48k=load_for(2048, 'blind_rotate_chunk_2048_2x2_48k'),
        blind_rotate_chunk_4096_2x2=load_for(4096, 'blind_rotate_chunk_4096_2x2'),
        blind_rotate_1024_2x2_coop2=load_for(1024, 'blind_rotate_1024_2x2_coop2'),
        prepare_fused_2048_key=load_for(2048, 'prepare_fused_2048_key'),
        blind_rotate_chunk_2048_2x2_grouped_fused=load_for(
            2048, 'blind_rotate_chunk_2048_2x2_grouped_fused'),
        blind_rotate_2048_2x2_coop2_fused=load_for(2048, 'blind_rotate_2048_2x2_coop2_fused'),
        transform_tgsw_2048_crt28=optional('transform_tgsw_2048_crt28'),
        blind_rotate_chunk_2048_2x2_grouped_fused_crt28=optional(
            'blind_rotate_chunk_2048_2x2_grouped_fused_crt28'),
        blind_rotate_chunk_2048_2x2_grouped256_fused_crt28=optional(
            'blind_rotate_chunk_2048_2x2_grouped256_fused_crt28'),
        blind_rotate_2048_2x2_coop2_fused_crt28=optional(
            'blind_rotate_2048_2x2_coop2_fused_crt28'),
        prepare_fused_1024_key=load_for(1024, 'prepare_fused_1024_key'),
        blind_rotate_chunk_1024_2x2_fused=load_for(1024, 'blind_rotate_chunk_1024_2x2_fused'),
        blind_rotate_1024_2x2_coop2_fused=load_for(1024, 'blind_rotate_1024_2x2_coop2_fused'),
        prepare_fused_4096_key=load_for(4096, 'prepare_fused_4096_key'),
        prepare_fused_8192_key=load_for(8192, 'prepare_fused_8192_key'),
        fused_decompose_forward_ntt_4096=load_for(4096, 'fused_decompose_forward_ntt_4096'),
        fused_mac_inverse_ntt_add_4096=load_for(4096, 'fused_mac_inverse_ntt_add_4096'),
        fused_decompose_forward_ntt_8192=load_for(8192, 'fused_decompose_forward_ntt_8192'),
        fused_mac_inverse_ntt_add_8192=load_for(8192, 'fused_mac_inverse_ntt_add_8192'),
        blind_rotate_4096_3x2_coop16_fused=load_for(4096, 'blind_rotate_4096_3x2_coop16_fused'),
        blind_rotate_8192_3x2_coop16_fused=load_for(8192, 'blind_rotate_8192_3x2_coop16_fused'),
        )


def _get_array_module(array):
    if cupy is not None and isinstance(array, cupy.ndarray):
        return cupy
    return numpy


def _as_host_array(array, dtype=None):
    host = array.get() if hasattr(array, 'get') else array
    return numpy.asarray(host, dtype=dtype)


def _product(shape) -> int:
    if len(shape) == 0:
        return 1
    return math.prod(shape)


def _wrap_torus32(values):
    xp = _get_array_module(values)
    wrapped = xp.asarray(values, dtype=xp.int64).astype(xp.uint32, copy=False)
    return wrapped.view(xp.int32)


def decompose_tlwe_samples(params: 'TGswParams', accum, *, out=None):
    tlwe_params = params.tlwe_params
    mask_size = tlwe_params.mask_size
    polynomial_degree = tlwe_params.polynomial_degree
    decomp_length = params.decomp_length

    xp = _get_array_module(accum)
    accum_arr = xp.asarray(accum)
    expected_shape = accum_arr.shape[:-2] + (mask_size + 1, polynomial_degree)
    if accum_arr.shape != expected_shape:
        raise ValueError(f"Expected TLWE shape {expected_shape}, got {accum_arr.shape}")

    batch_shape = accum_arr.shape[:-2]
    if xp is cupy:
        batch_len = _product(batch_shape)
        output_polynomials = mask_size + 1
        total = batch_len * output_polynomials * decomp_length * polynomial_degree
        mask = (1 << params.bs_log2_base) - 1
        half_base = 1 << (params.bs_log2_base - 1)
        if out is None:
            result = cupy.empty(
                (batch_len, output_polynomials, decomp_length, polynomial_degree),
                dtype=cupy.int32)
        else:
            result = cupy.asarray(out, dtype=cupy.int32)
            result = cupy.ascontiguousarray(result).reshape(
                batch_len, output_polynomials, decomp_length, polynomial_degree)
        kernels = _compile_tgsw_kernels(
            cupy.cuda.runtime.getDevice(),
            f'compute_{cupy.cuda.Device().compute_capability[0]}{cupy.cuda.Device().compute_capability[1]}',
            polynomial_degree)
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)

        _launch_1d(
            kernels.decompose_tlwe,
            total,
            stream_ptr,
            cupy.ascontiguousarray(
                accum_arr.astype(cupy.int32, copy=False).reshape(
                    batch_len,
                    output_polynomials,
                    polynomial_degree)),
            result,
            numpy.array(output_polynomials, dtype=numpy.int32),
            numpy.array(decomp_length, dtype=numpy.int32),
            numpy.array(polynomial_degree, dtype=numpy.int32),
            numpy.array(params.bs_log2_base, dtype=numpy.int32),
            numpy.array(mask, dtype=numpy.int32),
            numpy.array(half_base, dtype=numpy.int32),
            numpy.array(numpy.int32(params.offset), dtype=numpy.int32),
            numpy.array(total, dtype=numpy.int32))

        return result.reshape(batch_shape + (output_polynomials, decomp_length, polynomial_degree))

    accum_int64 = xp.asarray(accum_arr, dtype=xp.int64)
    ps = xp.arange(1, decomp_length + 1, dtype=xp.int64).reshape(
        (1,) * len(batch_shape) + (1, decomp_length, 1))
    sample_coefs = accum_int64.reshape(batch_shape + (mask_size + 1, 1, polynomial_degree))
    decomp_shift = 32 - ps * params.bs_log2_base
    mask = (1 << params.bs_log2_base) - 1
    half_base = 1 << (params.bs_log2_base - 1)
    offset = numpy.int64(params.offset)

    decomposed = (((sample_coefs + offset) >> decomp_shift) & mask) - half_base
    return decomposed.astype(xp.int32, copy=False)


_TGSW_FIELD_MARKER_TAG = 'veyl-tfhe-tgsw-field'
_TGSW_FIELD_FORMAT_VERSION = 3
_TGSW_FIELD_MARKER = (_TGSW_FIELD_MARKER_TAG, _TGSW_FIELD_FORMAT_VERSION)
_HOST_COPY_CHUNK_BYTES = 16 * 1024 * 1024
_QUARANTINED_PINNED_BUFFERS = []


def _alloc_pinned_host(shape, dtype):
    nbytes = _product(shape) * numpy.dtype(dtype).itemsize
    mem = cupy.cuda.alloc_pinned_memory(nbytes)
    return numpy.ndarray(shape, dtype=dtype, buffer=mem, order='C')


class NvidiaTransformedTGswSampleArray:
    def __init__(self, params, coeffs, ring, ntt_field=NTT2048_FIELD_GOLDILOCKS, *, owned=False):
        if numpy.dtype(coeffs.dtype) != numpy.uint64:
            # Kernels read the storage as uint64 (Goldilocks values or packed CRT28 pairs).
            raise TypeError(f"Transformed TGSW coefficients must be uint64, got {coeffs.dtype}")
        self.params = params
        self.storage = coeffs
        self.ring = ring
        self.ntt_field = normalize_ntt2048_field(ntt_field)
        if self.ntt_field == NTT2048_FIELD_CRT28:
            if ring.degree != 2048:
                raise ValueError(f"CRT28 is only valid for degree 2048, got {ring.degree}")
            # Also covers keys restored from pickles or built directly.
            validate_crt28_ntt2048_bounds(params)
        self.single_layout = (self.ntt_field == NTT2048_FIELD_GOLDILOCKS
                              and cupy is not None and isinstance(coeffs, cupy.ndarray))
        if self.single_layout and (not owned or not coeffs.flags.c_contiguous):
            self.storage = coeffs.copy(order='C')
        self.fused = False
        self.layout_lock = RLock()
        self._reader_events = {}
        self._layout_event = None
        self._layout_writer = None
        self._layout_valid = True
        if self.single_layout:
            with self.storage.device:
                stream, self._layout_writer = self._layout_stream()
                self._layout_event = record_stream_event(stream)

    def _layout_stream(self):
        stream = cupy.cuda.get_current_stream()
        return stream, stream_key_for(stream, self.storage.device.id)

    def _wait_for_layout(self, stream, owner):
        if not self._layout_valid:
            raise RuntimeError("Goldilocks key layout is unavailable after a CUDA failure")
        if (self._layout_event is not None and owner != self._layout_writer
                and owner not in self._reader_events):
            stream.wait_event(self._layout_event)

    @contextmanager
    def _read_layout(self):
        # Hold the lock through submission and event publication, including failed launches.
        with self.layout_lock, self.storage.device:
            stream, owner = self._layout_stream()
            self._wait_for_layout(stream, owner)
            failed = False
            try:
                yield stream
            except BaseException:
                failed = True
                raise
            finally:
                try:
                    self._reader_events[owner] = record_stream_event(
                        stream, event=self._reader_events.get(owner))
                except Exception:
                    self._layout_valid = False
                    if failed:
                        _log_nvidia(
                            logging.WARNING,
                            "Failed to record Goldilocks reader event after submission error; "
                            "key layout invalidated",
                            exc_info=True)
                    else:
                        raise
                except BaseException:
                    self._layout_valid = False
                    raise
                else:
                    if len(self._reader_events) > 8:
                        for key, event in tuple(self._reader_events.items()):
                            if key != owner and event_status(event) == 'done':
                                del self._reader_events[key]

    @property
    def shape(self):
        return self.storage.shape[:-4]

    @property
    def coeffs(self):
        """Stored field coefficients. Device Goldilocks keys expose a natural-order snapshot."""
        if not self.single_layout:
            return self.storage
        with self._read_layout():
            result = self.storage.copy()
            if self.fused:
                convert_key_layout(result, fused=False)
            return result

    def set_layout(self, fused):
        with self.layout_lock, self.storage.device:
            stream, owner = self._layout_stream()
            self._wait_for_layout(stream, owner)
            if self.fused != fused:
                for reader, event in self._reader_events.items():
                    if reader != owner:
                        stream.wait_event(event)
                # A conversion can fail after submitting part of the permutation.
                self._layout_valid = False
                convert_key_layout(self.storage, fused=fused)
                self._layout_event = record_stream_event(stream, event=self._layout_event)
                self._layout_writer = owner
                self._reader_events.clear()
                self.fused = fused
                self._layout_valid = True
            return self.storage

    def copy_natural_row(self, dest, row):
        with self._read_layout() if self.single_layout else nullcontext():
            cupy.copyto(dest, cupy.asarray(self.storage[row], dtype=cupy.uint64))
            if self.fused:
                convert_key_layout(dest, fused=False)

    def __reduce__(self):
        # Never pickle device pointers, row views, or a lock.
        return (_restore_transformed_key,
                (self.params, self._host_coeffs(), self.ring, self.ntt_field,
                 isinstance(self.storage, cupy.ndarray) if cupy is not None else False))

    def _retire_pinned_buffer(self, staging, stream, done_event):
        # Keep both endpoints alive until any submitted async D2H finishes.
        confirmed = False
        try:
            with self.storage.device:
                if done_event is not None:
                    try:
                        done_event.synchronize()
                        confirmed = True
                    except Exception:
                        pass
                if not confirmed:
                    if stream is not None and hasattr(stream, 'synchronize'):
                        stream.synchronize()
                    else:
                        device_id = getattr(self.storage.device, 'id', None)
                        cupy.cuda.Device(device_id).synchronize()
                    confirmed = True
        except Exception:
            pass
        finally:
            if not confirmed:
                _QUARANTINED_PINNED_BUFFERS.append((staging, self.storage))

    def _host_coeffs(self):
        if self.single_layout:
            if self.storage.size == 0:
                return numpy.empty(self.storage.shape, dtype=numpy.uint64)
            degree = self.storage.shape[-1]
            src_polys = self.storage.reshape(-1, degree)
            num_polys = src_polys.shape[0]
            poly_bytes = degree * numpy.dtype(numpy.uint64).itemsize
            chunk_polys = max(1, min(num_polys, _HOST_COPY_CHUNK_BYTES // poly_bytes))
            host = numpy.empty(self.storage.shape, dtype=numpy.uint64, order='C')
            host_polys = host.reshape(num_polys, degree)
            with self.storage.device:
                staging = _alloc_pinned_host((chunk_polys, degree), numpy.uint64)
            done_event = None
            for start in range(0, num_polys, chunk_polys):
                end = min(start + chunk_polys, num_polys)
                staging_view = staging[:end - start]
                src_chunk = src_polys[start:end]
                stream = None
                chunk_event = None
                copy_submitted = False
                sync_attempted = False
                chunk_done = False
                try:
                    with self._read_layout() as stream:
                        was_fused = self.fused
                        copy_submitted = True
                        src_chunk.get(
                            stream=stream, out=staging_view, blocking=False)
                        done_event = record_stream_event(stream, event=done_event)
                        chunk_event = done_event
                    sync_attempted = True
                    with self.storage.device:
                        chunk_event.synchronize()
                    chunk_done = True
                finally:
                    if copy_submitted and not chunk_done:
                        self._retire_pinned_buffer(
                            staging, stream, None if sync_attempted else chunk_event)
                dst_chunk = host_polys[start:end]
                numpy.copyto(dst_chunk, staging_view)
                if was_fused:
                    natural_host_coeffs(dst_chunk)
            return host
        host = _as_host_array(self.storage, dtype=numpy.uint64)
        if self.fused:
            natural_host_coeffs(host)
        return host

    def dump(self, file_obj):
        if self.ntt_field != NTT2048_FIELD_GOLDILOCKS:
            pickle.dump(_TGSW_FIELD_MARKER + (self.ntt_field,), file_obj)
        pickle.dump(self.params, file_obj)
        pickle.dump(self._host_coeffs(), file_obj)

    @classmethod
    def load(cls, file_obj, *, to_device: bool = True):
        first = load_object(file_obj)
        if isinstance(first, tuple) and len(first) == 3 and first[0] == _TGSW_FIELD_MARKER_TAG:
            version, raw_field = first[1], first[2]
            if version != _TGSW_FIELD_FORMAT_VERSION:
                raise ValueError(
                    f"Unsupported serialized TGSW field format version {version!r} for "
                    f"{raw_field!r}; expected {_TGSW_FIELD_FORMAT_VERSION} (regenerate the key)")
            ntt_field = normalize_ntt2048_field(raw_field)
            params = load_object(file_obj)
        else:
            ntt_field = NTT2048_FIELD_GOLDILOCKS
            params = first
        if not isinstance(params, TGswParams):
            raise ValueError(f"Expected TGswParams for a bootstrap key, got {type(params).__name__}")
        coeffs = load_array(file_obj, numpy.uint64)
        ring = RingConfig(params.tlwe_params.polynomial_degree, coeff_dtype=numpy.int64)

        if to_device and cupy is not None:
            coeffs = cupy.asarray(coeffs, dtype=cupy.uint64, order='C')
        else:
            coeffs = numpy.asarray(coeffs, dtype=numpy.uint64)

        return cls(params, coeffs, ring, ntt_field=ntt_field, owned=to_device)

    def __eq__(self, other):
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and self.ring == other.ring
            and self.ntt_field == other.ntt_field
            and numpy.array_equal(
                self._host_coeffs(),
                other._host_coeffs()))


def _restore_transformed_key(params, coeffs, ring, ntt_field, device):
    if device:
        coeffs = cupy.asarray(coeffs)
    return NvidiaTransformedTGswSampleArray(params, coeffs, ring, ntt_field, owned=device)


def _with_device(method):
    @wraps(method)
    def scoped(self, *args, **kwargs):
        with self._device_scope():
            return method(self, *args, **kwargs)
    return scoped


def _with_workspace_lock(method):
    @wraps(method)
    def submit(self, *args, **kwargs):
        # Keep both slots and their graph execs alive through host submission,
        # scoped to the backend's owning CUDA device.
        with self._device_scope():
            with self._workspace_lock:
                return method(self, *args, **kwargs)
    return submit


class NvidiaTGswNTT:
    def __init__(self, params: 'TGswParams', device_id: int | None = None):
        self._self_ref = weakref.ref(self)
        tlwe_params = params.tlwe_params
        self.params = params
        self.ring = RingConfig(tlwe_params.polynomial_degree, coeff_dtype=numpy.int64)
        self.ntt = NegacyclicNTT(self.ring, device_id=device_id)
        self._device_id = self.ntt.device_id
        self._closed = False
        self._close_lock = Lock()
        # The first gate needs the primitives too. Compile both modules at the same time.
        # A failure there is not cached: the first use compiles again and raises it.
        with ThreadPoolExecutor(1) as executor:
            executor.submit(_compile_primitives, self.ntt.device_id, self.ntt._arch)
            self._external_product_kernel = _compile_tgsw_kernels(
                self.ntt.device_id, self.ntt._arch, self.ring.degree)
        self._use_specialized_accumulate = (
            self.params.tlwe_params.mask_size + 1 == 2 and self.params.decomp_length == 2)
        device_attrs = cupy.cuda.Device(self.ntt.device_id).attributes
        self._diagnostic_device_attrs = {
            'MaxThreadsPerBlock': int(device_attrs.get('MaxThreadsPerBlock', 0)),
            'MaxSharedMemoryPerBlock': int(device_attrs.get('MaxSharedMemoryPerBlock', 0)),
            'MaxSharedMemoryPerBlockOptin': int(device_attrs.get('MaxSharedMemoryPerBlockOptin', 0)),
            'CooperativeLaunch': int(device_attrs.get('CooperativeLaunch', 0)),
            'MultiProcessorCount': int(device_attrs.get('MultiProcessorCount', 0)),
        }
        _log_nvidia(
            logging.DEBUG,
            "Initializing backend device=%d degree=%d decomp_length=%d bs_log2_base=%d attrs=%s",
            self.ntt.device_id,
            self.ring.degree,
            self.params.decomp_length,
            self.params.bs_log2_base,
            self._diagnostic_device_attrs)
        self._sm_count = int(device_attrs.get('MultiProcessorCount', 0))
        self._chunk_1024_fused_available = False
        self._coop_1024_fused_tile_batch = 0
        self._coop_1024_sm_count = 0
        self._shared_ntt_1024_fused_tables = None
        self._grouped_2048_available = False
        self._grouped_2048_fused_available = False
        self._grouped_2048_crt28_available = False
        self._grouped256_2048_crt28_available = False
        self._grouped_2048_failures = 0
        self._coop_2048_tile_batch = 0
        self._coop_2048_fused_tile_batch = 0
        self._coop_2048_crt28_tile_batch = 0
        self._coop_2048_sample_capacity = 0
        self._coop_2048_failures = 0
        self._shared_ntt_2048_fused_tables = None
        self._shared_ntt_2048_crt28_tables = None
        self._fused_large_ntt_available = False
        self._fused_large_ntt_failures = 0
        self._coop_large_tile_batch = 0
        self._coop_large_sample_capacity = 0
        self._coop_large_failures = 0
        self._shared_ntt_4096_fused_tables = None
        self._shared_ntt_8192_fused_tables = None
        self._last_blind_rotate_variant = None
        self._last_blind_rotate_mode = None
        self._last_blind_rotate_fallback = False
        self._monolithic_blind_rotate_variant = monolithic_variant(
            self.ring.degree, tlwe_params.mask_size + 1, params.decomp_length, device_attrs)
        self._use_monolithic_blind_rotate = self._monolithic_blind_rotate_variant is not None
        if self._monolithic_blind_rotate_variant == '1024':
            self._shared_ntt_tables = _shared_ntt_1024_device_tables(self.ntt.device_id)
            self._shared_ntt_1024_fused_tables = _shared_ntt_1024_fused_device_tables(
                self.ntt.device_id)
            self._chunk_1024_fused_available = (
                getattr(self._external_product_kernel, 'blind_rotate_chunk_1024_2x2_fused', None)
                is not None)
        elif self._monolithic_blind_rotate_variant == '2048':
            self._shared_ntt_tables = _shared_ntt_2048_device_tables(self.ntt.device_id)
            self._shared_ntt_2048_fused_tables = _shared_ntt_2048_fused_device_tables(
                self.ntt.device_id)
            self._shared_ntt_2048_crt28_tables = _shared_ntt_2048_crt28_device_tables(
                self.ntt.device_id)
            try:
                self._configure_2048_function(
                    self._external_product_kernel.blind_rotate_chunk_2048_2x2)
            except Exception as error:
                if isinstance(error, CudaDriverError) and error.code not in (1, 701, 801):
                    raise
                _log_nvidia(
                    logging.WARNING,
                    "Disabling 2048 monolithic kernel after cuFuncSetAttribute failure",
                    exc_info=True)
                self._monolithic_blind_rotate_variant = None
                self._use_monolithic_blind_rotate = False
                self._shared_ntt_tables = None
                self._shared_ntt_2048_fused_tables = None
                self._shared_ntt_2048_crt28_tables = None
            if self._use_monolithic_blind_rotate:
                self._enable_grouped_2048()
        elif self._monolithic_blind_rotate_variant == '2048_48k':
            self._shared_ntt_tables = _shared_ntt_2048_device_tables(self.ntt.device_id)
        elif self._monolithic_blind_rotate_variant == '4096':
            self._shared_ntt_tables = _shared_ntt_4096_device_tables(self.ntt.device_id)
            try:
                _check_cuda(
                    driver.cuFuncSetAttribute(
                        self._external_product_kernel.blind_rotate_chunk_4096_2x2,
                        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        64 * 1024),
                    'cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)')
                _check_cuda(
                    driver.cuFuncSetAttribute(
                        self._external_product_kernel.blind_rotate_chunk_4096_2x2,
                        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100),
                    'cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)')
            except Exception:
                _log_nvidia(
                    logging.WARNING,
                    "Disabling 4096 two-level monolithic kernel after cuFuncSetAttribute failure",
                    exc_info=True)
                self._monolithic_blind_rotate_variant = None
                self._use_monolithic_blind_rotate = False
                self._shared_ntt_tables = None
        else:
            self._shared_ntt_tables = None

        # Small-batch cooperative 1024 path: capacity is gated on all blocks
        # of a launch being co-resident (2 blocks per sample), and on the
        # empirical crossover batch size.
        self._coop_1024_tile_batch = 0
        if (
                self._monolithic_blind_rotate_variant == '1024'
                and device_attrs.get('CooperativeLaunch', 0) >= 1):
            try:
                occupancy_result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    self._external_product_kernel.blind_rotate_1024_2x2_coop2,
                    _COOP_1024_BLOCK_SIZE, 0)
                _check_cuda(occupancy_result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
                max_blocks = occupancy_result[1] * device_attrs.get('MultiProcessorCount', 0)
                self._coop_1024_tile_batch = min(
                    max_blocks // _COOP_1024_BLOCKS_PER_SAMPLE, _COOP_1024_MAX_BATCH)
            except Exception:
                _log_nvidia(
                    logging.WARNING,
                    "Failed to evaluate cooperative 1024 occupancy; path disabled",
                    exc_info=True)
                self._coop_1024_tile_batch = 0
            fused_coop_1024 = getattr(
                self._external_product_kernel, 'blind_rotate_1024_2x2_coop2_fused', None)
            if fused_coop_1024 is not None:
                try:
                    occupancy_result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                        fused_coop_1024, _COOP_1024_BLOCK_SIZE, 0)
                    _check_cuda(occupancy_result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
                    self._coop_1024_sm_count = device_attrs.get('MultiProcessorCount', 0)
                    max_blocks = occupancy_result[1] * self._coop_1024_sm_count
                    # Full co-resident capacity; dispatch applies the crossovers.
                    self._coop_1024_fused_tile_batch = max_blocks // _COOP_1024_BLOCKS_PER_SAMPLE
                except Exception:
                    _log_nvidia(
                        logging.WARNING,
                        "Failed to evaluate fused cooperative 1024 occupancy; fused cooperative path disabled",
                        exc_info=True)
                    self._coop_1024_fused_tile_batch = 0

        if self._grouped_2048_available and device_attrs.get('CooperativeLaunch', 0) >= 1:
            self._enable_coop_2048(device_attrs)

        if not self._use_monolithic_blind_rotate and self.ring.degree in (4096, 8192):
            self._enable_fused_large_ntt(device_attrs)
            if self._fused_large_ntt_available:
                self._enable_coop_large_ntt(device_attrs)

        self._monolithic_chunk_size = _default_monolithic_chunk_size(
            self._monolithic_blind_rotate_variant)
        _log_nvidia(
            logging.INFO,
            "Backend selected variant=%s use_monolithic=%s degree=%d specialized_accumulate=%s "
            "chunk_size=%d coop_large_tile_batch=%d",
            self._monolithic_blind_rotate_variant,
            self._use_monolithic_blind_rotate,
            self.ring.degree,
            self._use_specialized_accumulate,
            self._monolithic_chunk_size,
            self._coop_large_tile_batch)
        self._workspace_lock = RLock()
        self._workspace_cache = {}
        self._blind_rotate_workspace_cache = {}
        self._workspace_group_events = {}
        self._retired_workspaces = []
        self._quarantined_groups = set()
        self._quarantined_workspaces = []
        self._table_use_events = {}
        self._table_use_quarantined = False
        # Both workspace families share one retention budget.
        # Evict both slots together: captured graphs reference their buffers.
        self._workspace_group_cap = env_int('VEYL_WORKSPACE_CACHE_GROUPS', 64, minimum=1)
        self._workspace_byte_budget = workspace_cache_budget_bytes(self._device_id)
        self._workspace_group_order = []
        from ..tgsw import _BACKEND_CLEANUP
        _BACKEND_CLEANUP.start()
        self._retire_on_del = _BACKEND_CLEANUP.submit

    @staticmethod
    def _configure_2048_function(function):
        for attribute, value in (
                (driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                 64 * 1024),
                (driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                 100)):
            _check_cuda(driver.cuFuncSetAttribute(function, attribute, value),
                        'cuFuncSetAttribute')

    def _disable_grouped_2048(self, reason):
        self._grouped_2048_available = False
        self._grouped_2048_fused_available = False
        self._grouped_2048_failures += 1
        _log_nvidia(logging.WARNING, 'Disabling grouped 2048 blind rotation: %s', reason)

    def _enable_grouped_2048(self):
        try:
            self._configure_2048_function(
                self._external_product_kernel.blind_rotate_chunk_2048_2x2_grouped)
            self._grouped_2048_available = True
        except Exception as error:
            if isinstance(error, CudaDriverError) and error.code not in (1, 701, 801):
                raise
            self._disable_grouped_2048('function attribute setup failed')
            return
        for fn_name, flag_attr in (
                ('blind_rotate_chunk_2048_2x2_grouped_fused', '_grouped_2048_fused_available'),
                ('blind_rotate_chunk_2048_2x2_grouped_fused_crt28', '_grouped_2048_crt28_available')):
            fused_fn = getattr(self._external_product_kernel, fn_name, None)
            if fused_fn is not None:
                try:
                    self._configure_2048_function(fused_fn)
                    setattr(self, flag_attr, True)
                except Exception as error:
                    if isinstance(error, CudaDriverError) and error.code not in (1, 701, 801):
                        raise
                    setattr(self, flag_attr, False)
        grouped256_fn = getattr(
            self._external_product_kernel,
            'blind_rotate_chunk_2048_2x2_grouped256_fused_crt28',
            None)
        if getattr(self, '_grouped_2048_crt28_available', False) and grouped256_fn is not None:
            try:
                _check_cuda(
                    driver.cuFuncSetAttribute(
                        grouped256_fn,
                        driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                        100),
                    'cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)')
                occ_result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    grouped256_fn, _GROUPED256_2048_BLOCK_SIZE, 0)
                _check_cuda(occ_result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
                self._grouped256_2048_crt28_available = int(occ_result[1]) >= 2
            except Exception as error:
                if isinstance(error, CudaDriverError) and error.code not in (1, 2, 701, 801):
                    raise
                self._grouped256_2048_crt28_available = False

    def _enable_coop_2048(self, device_attrs):
        try:
            result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                self._external_product_kernel.blind_rotate_2048_2x2_coop2,
                _COOP_2048_BLOCK_SIZE, 0)
            _check_cuda(result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
            self._coop_2048_sample_capacity = (
                int(result[1]) * int(device_attrs.get('MultiProcessorCount', 0))
                // _COOP_2048_BLOCKS_PER_SAMPLE)
            self._coop_2048_tile_batch = min(
                self._coop_2048_sample_capacity, _COOP_2048_MAX_BATCH)
        except Exception as error:
            if isinstance(error, CudaDriverError) and error.code not in (1, 2, 701, 801):
                raise
            self._disable_coop_2048(str(error))
            return
        sms = int(device_attrs.get('MultiProcessorCount', 0))
        for fn_name, tile_attr in (
                ('blind_rotate_2048_2x2_coop2_fused', '_coop_2048_fused_tile_batch'),
                ('blind_rotate_2048_2x2_coop2_fused_crt28', '_coop_2048_crt28_tile_batch')):
            fn = getattr(self._external_product_kernel, fn_name, None)
            if fn is None:
                continue
            try:
                result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                    fn, _COOP_2048_BLOCK_SIZE, 0)
                _check_cuda(result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
                cap = int(result[1]) * sms // _COOP_2048_BLOCKS_PER_SAMPLE
                setattr(self, tile_attr, min(cap, _COOP_2048_MAX_BATCH))
            except Exception as error:
                if isinstance(error, CudaDriverError) and error.code not in (1, 2, 701, 801):
                    raise
                setattr(self, tile_attr, 0)

    def _disable_coop_2048(self, reason):
        self._coop_2048_tile_batch = 0
        self._coop_2048_fused_tile_batch = 0
        self._coop_2048_failures += 1
        _log_nvidia(logging.WARNING, 'Disabling cooperative 2048 blind rotation: %s', reason)

    def _disable_fused_large_ntt(self, reason):
        self._fused_large_ntt_available = False
        self._coop_large_tile_batch = 0
        self._fused_large_ntt_failures += 1
        _log_nvidia(logging.WARNING, 'Disabling fused large-ring NTT path: %s', reason)

    def _disable_coop_large(self, reason):
        self._coop_large_tile_batch = 0
        self._coop_large_failures += 1
        _log_nvidia(logging.WARNING, 'Disabling cooperative large-ring blind rotation: %s', reason)

    def _enable_coop_large_ntt(self, device_attrs):
        if (
                self.params.tlwe_params.mask_size + 1 != 2
                or self.params.decomp_length != 3
                or device_attrs.get('CooperativeLaunch', 0) < 1):
            return
        degree = self.ring.degree
        if degree == 4096:
            fn = getattr(self._external_product_kernel, 'blind_rotate_4096_3x2_coop16_fused', None)
            block_size = _COOP_4096_BLOCK_SIZE
            shared_bytes = _COOP_4096_SHARED_MEMORY_BYTES
        elif degree == 8192:
            fn = getattr(self._external_product_kernel, 'blind_rotate_8192_3x2_coop16_fused', None)
            block_size = _COOP_8192_BLOCK_SIZE
            shared_bytes = _COOP_8192_SHARED_MEMORY_BYTES
        else:
            return
        if (
                fn is None
                or device_attrs.get('MaxThreadsPerBlock', 0) < block_size
                or device_attrs.get('MaxSharedMemoryPerBlock', 0) < shared_bytes):
            return
        try:
            result = driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(fn, block_size, 0)
            _check_cuda(result, 'cuOccupancyMaxActiveBlocksPerMultiprocessor')
            sms = int(device_attrs.get('MultiProcessorCount', 0))
            capacity = int(result[1]) * sms // _COOP_LARGE_BLOCKS_PER_SAMPLE
            self._coop_large_sample_capacity = capacity
            self._coop_large_tile_batch = capacity
        except Exception as error:
            if isinstance(error, CudaDriverError) and error.code not in (1, 2, 701, 801):
                raise
            self._disable_coop_large(str(error))

    @staticmethod
    def _coop_large_ntt_enabled() -> bool:
        return env_flag_strict_on('VEYL_NVIDIA_COOP_LARGE')

    def _enable_fused_large_ntt(self, device_attrs):
        if device_attrs.get('MaxThreadsPerBlock', 0) < _FUSED_LARGE_NTT_BLOCK_SIZE:
            return
        degree = self.ring.degree
        if degree == 4096:
            if device_attrs.get('MaxSharedMemoryPerBlock', 0) < _FUSED_4096_SHARED_MEMORY_BYTES:
                return
            fns = (
                getattr(self._external_product_kernel, 'prepare_fused_4096_key', None),
                getattr(self._external_product_kernel, 'fused_decompose_forward_ntt_4096', None),
                getattr(self._external_product_kernel, 'fused_mac_inverse_ntt_add_4096', None),
            )
            if any(fn is None for fn in fns):
                return
            for fn in fns:
                try:
                    _check_cuda(
                        driver.cuFuncSetAttribute(
                            fn,
                            driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
                            100),
                        'cuFuncSetAttribute(PREFERRED_SHARED_MEMORY_CARVEOUT)')
                except Exception as error:
                    if isinstance(error, CudaDriverError) and error.code not in (1, 701, 801):
                        raise
            self._shared_ntt_4096_fused_tables = _shared_ntt_4096_fused_device_tables(
                self.ntt.device_id)
            self._fused_large_ntt_available = True
            return

        if degree == 8192:
            if device_attrs.get('MaxSharedMemoryPerBlockOptin', 0) < _FUSED_8192_SHARED_MEMORY_BYTES:
                return
            fns = (
                getattr(self._external_product_kernel, 'prepare_fused_8192_key', None),
                getattr(self._external_product_kernel, 'fused_decompose_forward_ntt_8192', None),
                getattr(self._external_product_kernel, 'fused_mac_inverse_ntt_add_8192', None),
            )
            if any(fn is None for fn in fns):
                return
            try:
                for fn in fns:
                    self._configure_2048_function(fn)
            except Exception as error:
                if isinstance(error, CudaDriverError) and error.code not in (1, 701, 801):
                    raise
                self._disable_fused_large_ntt('8192 shared-memory attribute setup failed')
                return
            self._shared_ntt_8192_fused_tables = _shared_ntt_8192_fused_device_tables(
                self.ntt.device_id)
            self._fused_large_ntt_available = True

    @staticmethod
    def _fused_large_ntt_enabled() -> bool:
        return env_flag_strict_on(
            'VEYL_NVIDIA_FUSED_LARGE_NTT')

    @staticmethod
    def _fused_1024_mode(kernel_env: str) -> str:
        return env_mode_with_fallback(
            kernel_env,
            'VEYL_NVIDIA_FUSED_1024')

    @staticmethod
    def _fused_2048_mode(kernel_env: str) -> str:
        return env_mode_with_fallback(
            kernel_env,
            'VEYL_NVIDIA_FUSED_2048')

    def _blind_rotate_variant(self, batch_len=0, *, ntt_field=NTT2048_FIELD_GOLDILOCKS):
        key_field = normalize_ntt2048_field(ntt_field)
        if key_field == NTT2048_FIELD_CRT28:
            if (self._monolithic_blind_rotate_variant != '2048'
                    or not getattr(self, '_grouped_2048_crt28_available', False)):
                raise RuntimeError(
                    "CRT28 bootstrap key requires degree-2048 fused CRT28 blind-rotation kernels")
            # The kernels decompose with this backend's parameters, which may differ from
            # the key's; check them against the CRT28 bound once per backend.
            checked = getattr(self, '_crt28_params_ok', None)
            if checked is None or checked[0] is not self.params:
                try:
                    validate_crt28_ntt2048_bounds(self.params)
                    params_ok = True
                except ValueError:
                    params_ok = False
                checked = self._crt28_params_ok = (self.params, params_ok)
            if not checked[1]:
                raise ValueError(
                    "CRT28 bootstrap key used with parameters outside the CRT28 exactness bound")
            if (batch_len > 0
                    and env_flag_enabled(
                        'VEYL_NVIDIA_COOP_2048')):
                coop_mode = env_mode_with_fallback(
                    'VEYL_NVIDIA_FUSED_COOP_2048',
                    'VEYL_NVIDIA_FUSED_2048')
                if (coop_mode in ('1', 'true', 'yes', 'on')
                        and batch_len <= getattr(self, '_coop_2048_crt28_tile_batch', 0)):
                    return '2048_coop2_fused_crt28'
            sm_count = getattr(self, '_sm_count', 0)
            if (getattr(self, '_grouped256_2048_crt28_available', False)
                    and sm_count > 0
                    and batch_len > sm_count):
                return '2048_grouped256_fused_crt28'
            return '2048_grouped_fused_crt28'
        if self._monolithic_blind_rotate_variant == '1024':
            if (batch_len > 0
                    and env_flag_enabled(
                        'VEYL_NVIDIA_COOP_BLIND_ROTATE')):
                coop_mode = env_mode_with_fallback(
                    'VEYL_NVIDIA_FUSED_COOP_1024',
                    'VEYL_NVIDIA_FUSED_1024')
                # The fused chunk kernel runs one sample per SM, so it wins from
                # batch 9 until it needs a second wave; the cooperative kernel
                # then wins up to its capacity (measured on a GTX 1650 Ti).
                if (coop_mode in ('1', 'true', 'yes', 'on')
                        and batch_len <= getattr(self, '_coop_1024_fused_tile_batch', 0)
                        and (batch_len <= _COOP_1024_MAX_BATCH
                             or batch_len > getattr(self, '_coop_1024_sm_count', 0))):
                    return '1024_coop2_fused'
                if batch_len <= getattr(self, '_coop_1024_tile_batch', 0):
                    return '1024_coop2'
            chunk_mode = env_mode_with_fallback(
                'VEYL_NVIDIA_FUSED_CHUNK_1024',
                'VEYL_NVIDIA_FUSED_1024')
            if (chunk_mode in ('1', 'true', 'yes', 'on')
                    and getattr(self, '_chunk_1024_fused_available', False)):
                return '1024_fused'
            return '1024'
        if (self._monolithic_blind_rotate_variant == '2048'
                and self._grouped_2048_available
                and env_flag_enabled(
                    'VEYL_NVIDIA_GROUPED_2048')):
            if (batch_len > 0
                    and env_flag_enabled(
                        'VEYL_NVIDIA_COOP_2048')):
                coop_mode = env_mode_with_fallback(
                    'VEYL_NVIDIA_FUSED_COOP_2048',
                    'VEYL_NVIDIA_FUSED_2048')
                if (coop_mode in ('1', 'true', 'yes', 'on')
                        and batch_len <= getattr(self, '_coop_2048_fused_tile_batch', 0)):
                    return '2048_coop2_fused'
                if batch_len <= self._coop_2048_tile_batch:
                    return '2048_coop2'
            grouped_mode = env_mode_with_fallback(
                'VEYL_NVIDIA_FUSED_GROUPED_2048',
                'VEYL_NVIDIA_FUSED_2048')
            if (grouped_mode in ('1', 'true', 'yes', 'on')
                    and getattr(self, '_grouped_2048_fused_available', False)):
                return '2048_grouped_fused'
            return '2048_grouped'
        if self._monolithic_blind_rotate_variant is not None:
            return self._monolithic_blind_rotate_variant
        degree = self.params.tlwe_params.polynomial_degree
        if (getattr(self, '_fused_large_ntt_available', False)
                and degree in (4096, 8192)
                and self._fused_large_ntt_enabled()):
            if (batch_len > 0
                    and batch_len <= getattr(self, '_coop_large_tile_batch', 0)
                    and self._coop_large_ntt_enabled()):
                return f'generic_coop16_{degree}_fused'
            return f'generic_fused_{degree}'
        return 'generic'

    @staticmethod
    def _launch_rejected(error):
        # Only these statuses establish that this launch was not enqueued.
        # 720 (cooperative grid too large) is specific to cooperative launches.
        return (isinstance(error, CudaDriverError)
                and error.call in ('cuLaunchKernel', 'cuLaunchCooperativeKernel', 'cuGraphLaunch')
                and (error.code in (1, 701)
                     or (error.code == 720 and error.call == 'cuLaunchCooperativeKernel')))

    def _weakref_cleared(self) -> bool:
        self_ref = getattr(self, '_self_ref', None)
        return self_ref is not None and self_ref() is None

    def __del__(self):
        retire = getattr(self, '_retire_on_del', None)
        if retire is not None and not getattr(self, '_close_complete', False) and not sys.is_finalizing():
            self._retire_on_del = None
            retire(self.close)

    def _require_open(self):
        if self._closed:
            raise RuntimeError("The NVIDIA TGSW backend is closed")

    def _device_scope(self):
        device_id = getattr(self, '_device_id', None)
        if device_id is None:
            return nullcontext()
        if cupy is not _REAL_CUPY:
            return cupy.cuda.Device(int(device_id))
        return device_context(device_id)

    def _current_stream_key(self):
        device_id = getattr(self, '_device_id', None)
        return current_stream_key() if device_id is None else current_stream_key(device_id)

    def _quarantine_workspace_items(self, items):
        quarantined = getattr(self, '_quarantined_workspaces', None)
        if quarantined is None:
            self._quarantined_workspaces = quarantined = []
        quarantined.append(tuple(items))

    def _record_workspace_group_event(self, group, stream=None):
        events = getattr(self, '_workspace_group_events', None)
        if events is None:
            self._workspace_group_events = events = {}
        if stream is None:
            stream = cupy.cuda.get_current_stream()
        try:
            events[group] = record_stream_event(stream, event=events.get(group))
        except Exception:
            quarantined = getattr(self, '_quarantined_groups', None)
            if quarantined is None:
                self._quarantined_groups = quarantined = set()
            quarantined.add(group)
            self._workspace_group_order.remove(group)
            self._evict_workspace_group(group)
            raise

    def _record_table_use_event(self, stream=None):
        with self._workspace_lock:
            events = getattr(self, '_table_use_events', None)
            if events is None:
                self._table_use_events = events = {}
            if stream is None:
                stream = cupy.cuda.get_current_stream()
            owner = self._current_stream_key()
            try:
                events[owner] = record_stream_event(stream, event=events.get(owner))
            except Exception:
                self._table_use_quarantined = True
                raise
            if len(events) > 8:
                for key, event in tuple(events.items()):
                    if key != owner and event_status(event) == 'done':
                        del events[key]

    def _reap_retired_workspaces(self):
        retired = getattr(self, '_retired_workspaces', None)
        if not retired:
            return
        remaining = []
        for items, event in retired:
            status = event_status(event)
            if status == 'done':
                for item in items:
                    if not isinstance(item, cupy.ndarray):
                        self._destroy_workspace_graphs(item)
            elif status == 'failed':
                self._quarantine_workspace_items(items)
            else:
                remaining.append((items, event))
        retired[:] = remaining

    def _evict_workspace_group(self, victim):
        victim_is_blind_rotate, owner, batch_len, power_count = victim
        victim_cache = (
            self._blind_rotate_workspace_cache if victim_is_blind_rotate
            else self._workspace_cache)
        evicted = []
        for slot in (0, 1):
            workspace = victim_cache.pop((owner, batch_len, power_count, slot), None)
            if workspace is not None:
                evicted.append(workspace)
        events = getattr(self, '_workspace_group_events', None)
        event = events.pop(victim, None) if events is not None else None
        quarantined_groups = getattr(self, '_quarantined_groups', None)
        was_quarantined = (
            quarantined_groups is not None and victim in quarantined_groups)
        if was_quarantined:
            quarantined_groups.discard(victim)
        if not evicted:
            return
        status = 'failed' if was_quarantined else event_status(event)
        if status == 'failed':
            self._quarantine_workspace_items(evicted)
            return
        if status == 'done':
            for workspace in evicted:
                self._destroy_workspace_graphs(workspace)
            return
        # Keep in-flight buffers and graphs alive until veyl-tfhe's recorded event
        # completes, without synchronizing the owning stream or device.
        retired = getattr(self, '_retired_workspaces', None)
        if retired is None:
            self._retired_workspaces = [(tuple(evicted), event)]
        else:
            retired.append((tuple(evicted), event))

    def _touch_workspace_group(self, cache, group, *, allocated: bool = True):
        group = (cache is self._blind_rotate_workspace_cache, *group)
        order = self._workspace_group_order
        retired = getattr(self, '_retired_workspaces', None)
        if not allocated and not retired and order and order[-1] == group:
            return
        if retired:
            self._reap_retired_workspaces()
        if group in order:
            order.remove(group)
        order.append(group)

        while len(order) > 1 and (
                len(order) > self._workspace_group_cap
                or self._cached_workspace_bytes() > self._workspace_byte_budget):
            self._evict_workspace_group(order.pop(0))

    def _cached_workspace_bytes(self):
        allocations = {}

        def account(obj):
            if isinstance(obj, cupy.ndarray):
                owner = obj
                while isinstance(owner.base, cupy.ndarray):
                    owner = owner.base
                allocations[int(owner.data.ptr)] = int(owner.nbytes)
                return
            for value in vars(obj).values():
                if isinstance(value, cupy.ndarray):
                    owner = value
                    while isinstance(owner.base, cupy.ndarray):
                        owner = owner.base
                    allocations[int(owner.data.ptr)] = int(owner.nbytes)

        for workspace in (
                *self._workspace_cache.values(),
                *self._blind_rotate_workspace_cache.values()):
            account(workspace)
        for items, _event in getattr(self, '_retired_workspaces', ()):
            for item in items:
                account(item)
        for items in getattr(self, '_quarantined_workspaces', ()):
            for item in items:
                account(item)
        return sum(allocations.values())

    @contextmanager
    def _workspace_submission(self, blind, batch, steps):
        self._require_open()
        group = (blind, self._current_stream_key(), batch, steps)
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            # Even a failed second allocation or launch can leave GPU work pending.
            if group in self._workspace_group_order:
                if failed:
                    try:
                        self._record_workspace_group_event(group)
                    except Exception:
                        _log_nvidia(
                            logging.WARNING,
                            "Failed to record workspace event after submission error; "
                            "workspace group quarantined",
                            exc_info=True)
                else:
                    self._record_workspace_group_event(group)

    def _destroy_workspace_graphs(self, workspace):
        state = getattr(workspace, 'graph_state', None)
        if state is not None:
            self._destroy_graph_state(state)
            workspace.graph_state = None
        states = getattr(workspace, 'blind_rotate_graph_states', None)
        if states:
            # CUDA defers destruction of in-flight graph executions.
            for graph_state in states.values():
                self._destroy_graph_state(graph_state)
            states.clear()

    @_with_workspace_lock
    def drop_key_graphs(self, key_ptr: int):
        retired_workspaces = [
            item for items, _event in getattr(self, '_retired_workspaces', ())
            for item in items if not isinstance(item, cupy.ndarray)]
        quarantined_workspaces = [
            item for items in getattr(self, '_quarantined_workspaces', ())
            for item in items if not isinstance(item, cupy.ndarray)]
        for workspace in (
                *self._workspace_cache.values(),
                *self._blind_rotate_workspace_cache.values(),
                *retired_workspaces,
                *quarantined_workspaces):
            states = getattr(workspace, 'blind_rotate_graph_states', None)
            if states:
                for key in tuple(states):
                    if key[0] == key_ptr:
                        self._destroy_graph_state(states.pop(key))
            failures = getattr(workspace, 'blind_rotate_graph_failed', None)
            if failures:
                failures.difference_update(key for key in tuple(failures) if key[0] == key_ptr)

    @_with_device
    def close(self):
        with self._close_lock:
            self._close()

    def _close(self):
        force_device_sync = self._weakref_cleared()
        with self._workspace_lock:
            if getattr(self, '_close_complete', False):
                return
            self._closed = True
            if force_device_sync:
                pending_events = ()
                needs_device_sync = bool(
                    self._workspace_cache
                    or self._blind_rotate_workspace_cache
                    or getattr(self, '_workspace_group_events', None)
                    or getattr(self, '_table_use_events', None)
                    or getattr(self, '_retired_workspaces', None)
                    or getattr(self, '_quarantined_workspaces', None)
                    or getattr(self, '_quarantined_groups', None)
                    or getattr(self, '_table_use_quarantined', False)
                    or getattr(self, '_shared_ntt_tables', None) is not None
                    or getattr(self, '_shared_ntt_1024_fused_tables', None) is not None
                    or getattr(self, '_shared_ntt_2048_fused_tables', None) is not None
                    or getattr(self, '_shared_ntt_2048_crt28_tables', None) is not None
                    or getattr(self, '_shared_ntt_4096_fused_tables', None) is not None
                    or getattr(self, '_shared_ntt_8192_fused_tables', None) is not None
                    or getattr(self, 'ntt', None) is not None)
            else:
                pending_events = [
                    *getattr(self, '_workspace_group_events', {}).values(),
                    *getattr(self, '_table_use_events', {}).values(),
                    *(event for _items, event in getattr(self, '_retired_workspaces', ())),
                ]
                needs_device_sync = bool(
                    getattr(self, '_quarantined_workspaces', ())
                    or getattr(self, '_quarantined_groups', ())
                    or getattr(self, '_table_use_quarantined', False))

        # Keep every resource attached until completion is established. A failed
        # wait leaves a closed backend whose teardown can be retried.
        for event in pending_events:
            status = event_status(event)
            if status == 'pending':
                try:
                    event.synchronize()
                except Exception:
                    needs_device_sync = True
            elif status == 'failed':
                needs_device_sync = True
        if needs_device_sync:
            cupy.cuda.Device().synchronize()

        with self._workspace_lock:
            detached_workspaces = [
                *self._workspace_cache.values(),
                *self._blind_rotate_workspace_cache.values(),
            ]
            for items, _event in getattr(self, '_retired_workspaces', ()):
                detached_workspaces.extend(items)
            for items in getattr(self, '_quarantined_workspaces', ()):
                detached_workspaces.extend(items)
            self._workspace_cache.clear()
            self._blind_rotate_workspace_cache.clear()
            self._workspace_group_order.clear()
            if hasattr(self, '_workspace_group_events'):
                self._workspace_group_events.clear()
            if hasattr(self, '_retired_workspaces'):
                self._retired_workspaces.clear()
            if hasattr(self, '_quarantined_workspaces'):
                self._quarantined_workspaces.clear()
            if hasattr(self, '_quarantined_groups'):
                self._quarantined_groups.clear()
            if hasattr(self, '_table_use_events'):
                self._table_use_events.clear()
            self._table_use_quarantined = False
            self._shared_ntt_tables = None
            self._shared_ntt_1024_fused_tables = None
            self._shared_ntt_2048_fused_tables = None
            self._shared_ntt_2048_crt28_tables = None
            self._shared_ntt_4096_fused_tables = None
            self._shared_ntt_8192_fused_tables = None
            self.ntt = None

        try:
            for item in detached_workspaces:
                if not isinstance(item, cupy.ndarray):
                    self._destroy_workspace_graphs(item)
        except Exception:
            pass
        self._close_complete = True

    @_with_workspace_lock
    def diagnostics(self) -> dict[str, object]:
        self._reap_retired_workspaces()
        retired_workspaces = tuple(
            item for items, _event in getattr(self, '_retired_workspaces', ())
            for item in items if not isinstance(item, cupy.ndarray))
        quarantined_workspaces = tuple(
            item for items in getattr(self, '_quarantined_workspaces', ())
            for item in items if not isinstance(item, cupy.ndarray))
        workspaces = (
            tuple(self._workspace_cache.values())
            + tuple(self._blind_rotate_workspace_cache.values())
            + retired_workspaces
            + quarantined_workspaces)
        graph_count = 0
        graph_failures = 0
        for workspace in workspaces:
            graph_count += int(getattr(workspace, 'graph_state', None) is not None)
            graph_failures += int(getattr(workspace, 'graph_failed', False))
            graph_count += len(getattr(workspace, 'blind_rotate_graph_states', ()))
            graph_failures += len(getattr(workspace, 'blind_rotate_graph_failed', ()))
        return {
            'device_id': self._device_id,
            'ring_degree': self.ring.degree,
            'decomp_length': self.params.decomp_length,
            'bs_log2_base': self.params.bs_log2_base,
            'use_specialized_accumulate': self._use_specialized_accumulate,
            'monolithic_blind_rotate_variant': self._monolithic_blind_rotate_variant,
            'grouped_2048_available': self._grouped_2048_available,
            'grouped_2048_fused_available': getattr(self, '_grouped_2048_fused_available', False),
            'grouped_2048_crt28_available': getattr(self, '_grouped_2048_crt28_available', False),
            'grouped256_2048_crt28_available': getattr(
                self, '_grouped256_2048_crt28_available', False),
            'grouped_2048_failures': self._grouped_2048_failures,
            'coop_2048_tile_batch': self._coop_2048_tile_batch,
            'coop_2048_fused_tile_batch': getattr(self, '_coop_2048_fused_tile_batch', 0),
            'coop_2048_crt28_tile_batch': getattr(self, '_coop_2048_crt28_tile_batch', 0),
            'coop_2048_sample_capacity': self._coop_2048_sample_capacity,
            'coop_2048_failures': self._coop_2048_failures,
            'last_blind_rotate_variant': self._last_blind_rotate_variant,
            'last_blind_rotate_mode': self._last_blind_rotate_mode,
            'last_blind_rotate_fallback': self._last_blind_rotate_fallback,
            'use_monolithic_blind_rotate': self._use_monolithic_blind_rotate,
            'monolithic_chunk_size': self._monolithic_chunk_size,
            'coop_large_tile_batch': getattr(self, '_coop_large_tile_batch', 0),
            'coop_large_sample_capacity': getattr(self, '_coop_large_sample_capacity', 0),
            'coop_large_failures': getattr(self, '_coop_large_failures', 0),
            'coop_1024_tile_batch': self._coop_1024_tile_batch,
            'coop_1024_fused_tile_batch': getattr(self, '_coop_1024_fused_tile_batch', 0),
            'chunk_1024_fused_available': getattr(self, '_chunk_1024_fused_available', False),
            'fused_large_ntt_available': getattr(self, '_fused_large_ntt_available', False),
            'fused_large_ntt_failures': getattr(self, '_fused_large_ntt_failures', 0),
            'workspace_cache_groups': len(self._workspace_group_order),
            'workspace_cache_bytes': self._cached_workspace_bytes(),
            'graph_count': graph_count,
            'graph_capture_failures': graph_failures,
            'workspace_cache_group_cap': self._workspace_group_cap,
            'workspace_cache_byte_budget': self._workspace_byte_budget,
            'closed': self._closed,
            'device_attributes': dict(self._diagnostic_device_attrs),
        }

    @_with_device
    def _workspace(self, batch_len: int, *, slot: int = 0, power_count: int = 0):
        return self._workspace_on_device(batch_len, slot=slot, power_count=power_count)

    def _workspace_on_device(self, batch_len: int, *, slot: int = 0, power_count: int = 0):
        group = (self._current_stream_key(), batch_len, power_count)
        key = (*group, slot)
        workspace = self._workspace_cache.get(key)
        if workspace is not None:
            self._touch_workspace_group(self._workspace_cache, group, allocated=False)
            return workspace

        mask_size = self.params.tlwe_params.mask_size
        output_polynomials = mask_size + 1
        decomp_length = self.params.decomp_length
        polynomial_degree = self.params.tlwe_params.polynomial_degree
        accum = cupy.empty(
            (batch_len, output_polynomials, polynomial_degree),
            dtype=cupy.int32)
        decomp = cupy.empty(
            (batch_len, output_polynomials, decomp_length, polynomial_degree),
            dtype=cupy.int32)
        key_row = cupy.empty(
            (output_polynomials, decomp_length, output_polynomials, polynomial_degree),
            dtype=cupy.uint64)
        key_step = cupy.zeros((1,), dtype=cupy.int32)
        powers = cupy.empty((batch_len, power_count), dtype=cupy.int32)
        power_step = cupy.zeros((1,), dtype=cupy.int32)
        step_values = cupy.arange(power_count, dtype=cupy.int32)
        step_views = tuple(step_values[step_idx:step_idx + 1] for step_idx in range(power_count))
        chunk_size_values = tuple(
            numpy.array(chunk_size, dtype=numpy.int32) for chunk_size in range(power_count + 1))
        tr_sample = cupy.empty(
            (batch_len, output_polynomials, decomp_length, polynomial_degree),
            dtype=cupy.uint64)
        transformed_result = cupy.empty(
            (batch_len, output_polynomials, polynomial_degree),
            dtype=cupy.uint64)
        inverse_work = cupy.empty(
            (batch_len, output_polynomials, polynomial_degree),
            dtype=cupy.uint64)
        inverse_result = cupy.empty(
            (batch_len, output_polynomials, polynomial_degree),
            dtype=cupy.int64)
        external_total = batch_len * output_polynomials * polynomial_degree
        decomp_total = batch_len * output_polynomials * decomp_length * polynomial_degree
        mask = (1 << self.params.bs_log2_base) - 1
        half_base = 1 << (self.params.bs_log2_base - 1)
        coop_exchange_u64 = None
        coop_barrier_counter = None
        extracted_a = None
        extracted_b = None
        if slot == 0:
            extracted_a = cupy.empty((batch_len, mask_size * polynomial_degree), dtype=cupy.int32)
            extracted_b = cupy.empty((batch_len,), dtype=cupy.int32)
        if (
                slot == 0 and getattr(self, '_coop_large_tile_batch', 0) > 0
                and 0 < batch_len <= self._coop_large_tile_batch):
            coop_barrier_counter = cupy.zeros(
                (batch_len, _COOP_LARGE_BARRIER_SLOTS_PER_SAMPLE, 32), dtype=cupy.uint32)
        workspace = _ExternalProductWorkspace(
            accum=accum,
            decomp=decomp,
            key_row=key_row,
            key_step=key_step,
            powers=powers,
            power_step=power_step,
            step_values=step_values,
            step_views=step_views,
            chunk_size_values=chunk_size_values,
            tr_sample=tr_sample,
            transformed_result=transformed_result,
            inverse_work=inverse_work,
            inverse_result=inverse_result,
            accum_view=accum.reshape(batch_len, output_polynomials, polynomial_degree),
            accum_polynomials=accum.reshape(-1, polynomial_degree),
            key_row_view=key_row.reshape(
                output_polynomials, decomp_length, output_polynomials, polynomial_degree),
            decomp_polynomials=decomp.reshape(-1, polynomial_degree),
            tr_sample_polynomials=tr_sample.reshape(-1, polynomial_degree),
            transformed_result_polynomials=transformed_result.reshape(-1, polynomial_degree),
            inverse_work_polynomials=inverse_work.reshape(-1, polynomial_degree),
            inverse_result_view=inverse_result.reshape(
                batch_len, output_polynomials, polynomial_degree),
            inverse_result_polynomials=inverse_result.reshape(-1, polynomial_degree),
            batch_len_arg=numpy.array(batch_len, dtype=numpy.int32),
            output_polynomials_arg=numpy.array(output_polynomials, dtype=numpy.int32),
            decomp_length_arg=numpy.array(decomp_length, dtype=numpy.int32),
            polynomial_degree_arg=numpy.array(polynomial_degree, dtype=numpy.int32),
            log2_base_arg=numpy.array(self.params.bs_log2_base, dtype=numpy.int32),
            mask_arg=numpy.array(mask, dtype=numpy.int32),
            half_base_arg=numpy.array(half_base, dtype=numpy.int32),
            offset_arg=numpy.array(numpy.int32(self.params.offset), dtype=numpy.int32),
            power_count_arg=numpy.array(power_count, dtype=numpy.int32),
            key_row_stride_arg=numpy.array(
                output_polynomials * decomp_length * output_polynomials * polynomial_degree,
                dtype=numpy.int32),
            external_total_arg=numpy.array(external_total, dtype=numpy.int32),
            decomp_total_arg=numpy.array(decomp_total, dtype=numpy.int32),
            coop_exchange_u64=coop_exchange_u64,
            coop_barrier_counter=coop_barrier_counter,
            extracted_a=extracted_a,
            extracted_b=extracted_b,
            )
        self._workspace_cache[key] = workspace
        self._touch_workspace_group(self._workspace_cache, group)
        return workspace

    @_with_device
    def _blind_rotate_workspace(self, batch_len: int, *, slot: int = 0, power_count: int = 0):
        return self._blind_rotate_workspace_on_device(
            batch_len, slot=slot, power_count=power_count)

    def _blind_rotate_workspace_on_device(self, batch_len: int, *, slot: int = 0, power_count: int = 0):
        group = (self._current_stream_key(), batch_len, power_count)
        key = (*group, slot)
        workspace = self._blind_rotate_workspace_cache.get(key)
        if workspace is not None:
            self._touch_workspace_group(self._blind_rotate_workspace_cache, group, allocated=False)
            return workspace

        mask_size = self.params.tlwe_params.mask_size
        output_polynomials = mask_size + 1
        decomp_length = self.params.decomp_length
        polynomial_degree = self.params.tlwe_params.polynomial_degree
        accum = cupy.empty(
            (batch_len, output_polynomials, polynomial_degree),
            dtype=cupy.int32)
        powers = cupy.empty((batch_len, power_count), dtype=cupy.int32)
        step_values = cupy.arange(power_count, dtype=cupy.int32)
        step_views = tuple(step_values[step_idx:step_idx + 1] for step_idx in range(power_count))
        chunk_size_values = tuple(
            numpy.array(chunk_size, dtype=numpy.int32) for chunk_size in range(power_count + 1))

        mask = (1 << self.params.bs_log2_base) - 1
        half_base = 1 << (self.params.bs_log2_base - 1)
        offset_int = int(numpy.int32(self.params.offset))
        key_row_stride = output_polynomials * decomp_length * output_polynomials * polynomial_degree
        coop_exchange_u64 = None
        coop_barrier_counter = None
        extracted_a = None
        extracted_b = None
        if slot == 0:
            extracted_a = cupy.empty((batch_len, mask_size * polynomial_degree), dtype=cupy.int32)
            extracted_b = cupy.empty((batch_len,), dtype=cupy.int32)
        if (
                slot == 0 and ((self._monolithic_blind_rotate_variant == '1024'
                 and 0 < batch_len <= max(
                     self._coop_1024_tile_batch,
                     getattr(self, '_coop_1024_fused_tile_batch', 0)))
                or (self._monolithic_blind_rotate_variant == '2048'
                    and 0 < batch_len <= max(
                        self._coop_2048_tile_batch,
                        getattr(self, '_coop_2048_fused_tile_batch', 0),
                        getattr(self, '_coop_2048_crt28_tile_batch', 0))))):
            # Parity-double-buffered MAC-partial exchange plus one padded
            # barrier counter per sample (32 words keeps counters on
            # separate cache sectors).
            coop_exchange_u64 = cupy.empty(
                (batch_len, 2, 2, polynomial_degree), dtype=cupy.uint64)
            coop_barrier_counter = cupy.zeros((batch_len, 32), dtype=cupy.uint32)

        workspace = _BlindRotateWorkspace(
            accum=accum,
            powers=powers,
            step_values=step_values,
            step_views=step_views,
            chunk_size_values=chunk_size_values,
            accum_view=accum.reshape(batch_len, output_polynomials, polynomial_degree),
            batch_len_arg=numpy.array(batch_len, dtype=numpy.int32),
            output_polynomials_arg=numpy.array(output_polynomials, dtype=numpy.int32),
            polynomial_degree_arg=numpy.array(polynomial_degree, dtype=numpy.int32),
            log2_base_arg=numpy.array(self.params.bs_log2_base, dtype=numpy.int32),
            mask_arg=numpy.array(mask, dtype=numpy.int32),
            half_base_arg=numpy.array(half_base, dtype=numpy.int32),
            offset_arg=numpy.array(offset_int, dtype=numpy.int32),
            power_count_arg=numpy.array(power_count, dtype=numpy.int32),
            key_row_stride_arg=numpy.array(key_row_stride, dtype=numpy.int32),
            coop_exchange_u64=coop_exchange_u64,
            coop_barrier_counter=coop_barrier_counter,
            extracted_a=extracted_a,
            extracted_b=extracted_b,
            batch_len=int(batch_len),
            power_count=int(power_count),
            key_row_stride=int(key_row_stride),
            log2_base=int(self.params.bs_log2_base),
            mask=int(mask),
            half_base=int(half_base),
            offset=offset_int,
            )
        self._blind_rotate_workspace_cache[key] = workspace
        self._touch_workspace_group(self._blind_rotate_workspace_cache, group)
        return workspace

    def _launch_decompose(self, workspace: _ExternalProductWorkspace, *, stream_ptr: int):
        _launch_1d(
            self._external_product_kernel.decompose_tlwe,
            int(workspace.decomp_total_arg),
            stream_ptr,
            workspace.accum_view,
            workspace.decomp,
            workspace.output_polynomials_arg,
            workspace.decomp_length_arg,
            workspace.polynomial_degree_arg,
            workspace.log2_base_arg,
            workspace.mask_arg,
            workspace.half_base_arg,
            workspace.offset_arg,
            workspace.decomp_total_arg)

    def _launch_decompose_shifted(
            self,
            source_state,
            workspace: _ExternalProductWorkspace,
            *,
            power_step_arg=None,
            stream_ptr: int):
        if power_step_arg is None:
            power_step_arg = workspace.power_step
        _launch_1d(
            self._external_product_kernel.decompose_tlwe_shifted,
            int(workspace.decomp_total_arg),
            stream_ptr,
            source_state,
            workspace.decomp,
            workspace.powers,
            power_step_arg,
            workspace.power_count_arg,
            workspace.output_polynomials_arg,
            workspace.decomp_length_arg,
            workspace.polynomial_degree_arg,
            workspace.log2_base_arg,
            workspace.mask_arg,
            workspace.half_base_arg,
            workspace.offset_arg,
            workspace.decomp_total_arg)

    def _launch_accumulate(
            self,
            workspace: _ExternalProductWorkspace,
            key_coeffs,
            *,
            key_step_arg,
            stream_ptr: int):
        if self._use_specialized_accumulate:
            _launch_1d(
                self._external_product_kernel.external_product_accumulate_2x2x2,
                int(workspace.external_total_arg),
                stream_ptr,
                workspace.tr_sample,
                key_coeffs,
                workspace.transformed_result,
                key_step_arg,
                workspace.key_row_stride_arg,
                workspace.polynomial_degree_arg,
                workspace.external_total_arg)
            return

        _launch_1d(
            self._external_product_kernel.external_product_accumulate,
            int(workspace.external_total_arg),
            stream_ptr,
            workspace.tr_sample,
            key_coeffs,
            workspace.transformed_result,
            key_step_arg,
            workspace.key_row_stride_arg,
            workspace.batch_len_arg,
            workspace.output_polynomials_arg,
            workspace.decomp_length_arg,
            workspace.output_polynomials_arg,
            workspace.polynomial_degree_arg,
            workspace.external_total_arg)

    def _launch_monolithic_blind_rotate_chunk(
            self,
            source_workspace: _BlindRotateWorkspace,
            workspace: _BlindRotateWorkspace,
            key_coeffs,
            *,
            step_arg,
            step_idx: int,
            chunk_size_arg,
            stream_ptr: int,
            variant: str | None = None,
            dest_accum_override=None,
            ext_b=None):
        if not self._use_monolithic_blind_rotate or self._shared_ntt_tables is None:
            raise RuntimeError("Monolithic blind-rotate chunk requested without shared-NTT support")

        if self._monolithic_blind_rotate_variant == '1024':
            if variant == '1024_fused':
                fused_tables = self._shared_ntt_1024_fused_tables
                if fused_tables is None:
                    raise RuntimeError("Fused 1024 chunk kernel requested without fused tables")
                _launch_blockwise(
                    self._external_product_kernel.blind_rotate_chunk_1024_2x2_fused,
                    int(workspace.batch_len_arg),
                    _MONOLITHIC_BLOCK_SIZE,
                    stream_ptr,
                    source_workspace.accum_view,
                    workspace.accum_view,
                    key_coeffs,
                    workspace.powers,
                    step_arg,
                    fused_tables.forward_twiddles,
                    fused_tables.inverse_twiddles,
                    workspace.power_count_arg,
                    workspace.key_row_stride_arg,
                    chunk_size_arg,
                    workspace.log2_base_arg,
                    workspace.mask_arg,
                    workspace.half_base_arg,
                    workspace.offset_arg)
                return
            _launch_blockwise(
                self._external_product_kernel.blind_rotate_chunk_1024_2x2,
                int(workspace.batch_len_arg),
                _MONOLITHIC_BLOCK_SIZE,
                stream_ptr,
                source_workspace.accum_view,
                workspace.accum_view,
                key_coeffs,
                workspace.powers,
                step_arg,
                self._shared_ntt_tables.cdata_fw,
                self._shared_ntt_tables.cdata_inv,
                self._shared_ntt_tables.shift_powers,
                workspace.power_count_arg,
                workspace.key_row_stride_arg,
                chunk_size_arg,
                workspace.log2_base_arg,
                workspace.mask_arg,
                workspace.half_base_arg,
                workspace.offset_arg)
            return

        if self._monolithic_blind_rotate_variant == '2048':
            if variant in ('2048_grouped_fused_crt28', '2048_grouped256_fused_crt28'):
                crt28_tables = self._shared_ntt_2048_crt28_tables
                if crt28_tables is None:
                    raise RuntimeError("Fused 2048 CRT28 grouped kernel requested without CRT28 tables")
                is_grouped256 = (variant == '2048_grouped256_fused_crt28')
                batch_grid = getattr(workspace, 'batch_len', 0) or int(workspace.batch_len_arg)
                if getattr(workspace, 'power_count', 0):
                    power_count = workspace.power_count
                    key_row_stride = workspace.key_row_stride
                    log2_base = workspace.log2_base
                    mask = workspace.mask
                    half_base = workspace.half_base
                    offset = workspace.offset
                else:
                    power_count = workspace.power_count_arg
                    key_row_stride = workspace.key_row_stride_arg
                    log2_base = workspace.log2_base_arg
                    mask = workspace.mask_arg
                    half_base = workspace.half_base_arg
                    offset = workspace.offset_arg
                _launch_blockwise(
                    (self._external_product_kernel.blind_rotate_chunk_2048_2x2_grouped256_fused_crt28
                     if is_grouped256
                     else self._external_product_kernel.blind_rotate_chunk_2048_2x2_grouped_fused_crt28),
                    batch_grid,
                    _GROUPED256_2048_BLOCK_SIZE if is_grouped256 else _MONOLITHIC_2048_BLOCK_SIZE,
                    stream_ptr,
                    source_workspace.accum_view,
                    dest_accum_override if dest_accum_override is not None else workspace.accum_view,
                    key_coeffs,
                    workspace.powers,
                    step_arg,
                    crt28_tables.forward_twiddles,
                    crt28_tables.inverse_twiddles,
                    power_count,
                    key_row_stride,
                    chunk_size_arg,
                    log2_base,
                    mask,
                    half_base,
                    offset,
                    ext_b if ext_b is not None else NULL_PTR,
                    shared_mem_bytes=0 if is_grouped256 else 64 * 1024)
                return
            if variant == '2048_grouped_fused':
                fused_tables = self._shared_ntt_2048_fused_tables
                if fused_tables is None:
                    raise RuntimeError("Fused 2048 grouped kernel requested without fused tables")
                _launch_blockwise(
                    self._external_product_kernel.blind_rotate_chunk_2048_2x2_grouped_fused,
                    int(workspace.batch_len_arg),
                    _MONOLITHIC_2048_BLOCK_SIZE,
                    stream_ptr,
                    source_workspace.accum_view,
                    workspace.accum_view,
                    key_coeffs,
                    workspace.powers,
                    step_arg,
                    fused_tables.forward_twiddles,
                    fused_tables.inverse_twiddles,
                    workspace.power_count_arg,
                    workspace.key_row_stride_arg,
                    chunk_size_arg,
                    workspace.log2_base_arg,
                    workspace.mask_arg,
                    workspace.half_base_arg,
                    workspace.offset_arg,
                    shared_mem_bytes=64 * 1024)
                return
            _launch_blockwise(
                (self._external_product_kernel.blind_rotate_chunk_2048_2x2_grouped
                 if variant == '2048_grouped'
                 else self._external_product_kernel.blind_rotate_chunk_2048_2x2),
                int(workspace.batch_len_arg),
                _MONOLITHIC_2048_BLOCK_SIZE,
                stream_ptr,
                source_workspace.accum_view,
                workspace.accum_view,
                key_coeffs,
                workspace.powers,
                step_arg,
                self._shared_ntt_tables.bitrev,
                self._shared_ntt_tables.forward_twiddles,
                self._shared_ntt_tables.inverse_twiddles,
                self._shared_ntt_tables.forward_twist,
                self._shared_ntt_tables.inverse_twist_scaled,
                workspace.power_count_arg,
                workspace.key_row_stride_arg,
                chunk_size_arg,
                workspace.log2_base_arg,
                workspace.mask_arg,
                workspace.half_base_arg,
                workspace.offset_arg,
                shared_mem_bytes=64 * 1024)
            return

        if self._monolithic_blind_rotate_variant == '2048_48k':
            _launch_blockwise(
                self._external_product_kernel.blind_rotate_chunk_2048_2x2_48k,
                int(workspace.batch_len_arg),
                _MONOLITHIC_2048_BLOCK_SIZE,
                stream_ptr,
                source_workspace.accum_view,
                workspace.accum_view,
                key_coeffs,
                workspace.powers,
                step_arg,
                self._shared_ntt_tables.bitrev,
                self._shared_ntt_tables.forward_twiddles,
                self._shared_ntt_tables.inverse_twiddles,
                self._shared_ntt_tables.forward_twist,
                self._shared_ntt_tables.inverse_twist_scaled,
                workspace.power_count_arg,
                workspace.key_row_stride_arg,
                chunk_size_arg,
                workspace.log2_base_arg,
                workspace.mask_arg,
                workspace.half_base_arg,
                workspace.offset_arg,
                shared_mem_bytes=_MONOLITHIC_SHARED_MEMORY_BYTES)
            return

        if self._monolithic_blind_rotate_variant == '4096':
            _launch_blockwise(
                self._external_product_kernel.blind_rotate_chunk_4096_2x2,
                int(workspace.batch_len_arg),
                _MONOLITHIC_4096_BLOCK_SIZE,
                stream_ptr,
                source_workspace.accum_view,
                workspace.accum_view,
                key_coeffs,
                workspace.powers,
                step_arg,
                self._shared_ntt_tables.bitrev,
                self._shared_ntt_tables.forward_twiddles,
                self._shared_ntt_tables.inverse_twiddles,
                self._shared_ntt_tables.forward_twist,
                self._shared_ntt_tables.inverse_twist_scaled,
                workspace.power_count_arg,
                workspace.key_row_stride_arg,
                chunk_size_arg,
                workspace.log2_base_arg,
                workspace.mask_arg,
                workspace.half_base_arg,
                workspace.offset_arg,
                shared_mem_bytes=64 * 1024)
            return

        raise RuntimeError(
            f"Unknown monolithic blind-rotate variant {self._monolithic_blind_rotate_variant!r}")

    def _launch_external_product_sequence(self, workspace: _ExternalProductWorkspace, *, stream_ptr: int):
        self._launch_decompose(workspace, stream_ptr=stream_ptr)
        self.ntt._forward_device(
            workspace.decomp_polynomials,
            workspace.tr_sample_polynomials,
            stream_ptr=stream_ptr)
        self._launch_accumulate(
            workspace, workspace.key_row_view, key_step_arg=workspace.key_step, stream_ptr=stream_ptr)
        self.ntt._inverse_device(
            workspace.transformed_result_polynomials,
            workspace.inverse_work_polynomials,
            workspace.inverse_result_polynomials,
            stream_ptr=stream_ptr)

    def _launch_shifted_external_product_accumulate_sequence_full_key(
            self,
            source_workspace: _ExternalProductWorkspace,
            workspace: _ExternalProductWorkspace,
            key_coeffs,
            *,
            key_step_arg=None,
            power_step_arg=None,
            stream_ptr: int):
        self._launch_decompose_shifted(
            source_workspace.accum_view,
            workspace,
            power_step_arg=power_step_arg,
            stream_ptr=stream_ptr)
        self.ntt._forward_device(
            workspace.decomp_polynomials,
            workspace.tr_sample_polynomials,
            stream_ptr=stream_ptr)
        self._launch_accumulate(
            workspace,
            key_coeffs,
            key_step_arg=workspace.key_step if key_step_arg is None else key_step_arg,
            stream_ptr=stream_ptr)
        self.ntt._inverse_device_add_torus32(
            workspace.transformed_result_polynomials,
            workspace.inverse_work_polynomials,
            source_workspace.accum_polynomials,
            workspace.accum_polynomials,
            stream_ptr=stream_ptr)

    def _launch_fused_large_blind_rotate_step(
            self,
            source_workspace: _ExternalProductWorkspace,
            workspace: _ExternalProductWorkspace,
            key_coeffs,
            *,
            step_arg,
            variant: str,
            stream_ptr: int):
        batch_len = int(workspace.batch_len_arg)
        output_polynomials = int(workspace.output_polynomials_arg)
        decomp_length = int(workspace.decomp_length_arg)
        fwd_blocks = batch_len * output_polynomials * decomp_length
        inv_blocks = batch_len * output_polynomials
        if variant == 'generic_fused_4096':
            tables = self._shared_ntt_4096_fused_tables
            if tables is None:
                raise RuntimeError("Fused 4096 large-NTT path requested without fused tables")
            fwd_kernel = self._external_product_kernel.fused_decompose_forward_ntt_4096
            inv_kernel = self._external_product_kernel.fused_mac_inverse_ntt_add_4096
            shared_bytes = 0
        elif variant == 'generic_fused_8192':
            tables = self._shared_ntt_8192_fused_tables
            if tables is None:
                raise RuntimeError("Fused 8192 large-NTT path requested without fused tables")
            fwd_kernel = self._external_product_kernel.fused_decompose_forward_ntt_8192
            inv_kernel = self._external_product_kernel.fused_mac_inverse_ntt_add_8192
            shared_bytes = _FUSED_8192_SHARED_MEMORY_BYTES
        else:
            raise RuntimeError(f"Unknown fused large-NTT variant {variant!r}")

        _launch_blockwise(
            fwd_kernel,
            fwd_blocks,
            _FUSED_LARGE_NTT_BLOCK_SIZE,
            stream_ptr,
            source_workspace.accum_view,
            workspace.tr_sample,
            workspace.powers,
            step_arg,
            tables.forward_twiddles,
            workspace.power_count_arg,
            workspace.output_polynomials_arg,
            workspace.decomp_length_arg,
            workspace.log2_base_arg,
            workspace.mask_arg,
            workspace.half_base_arg,
            workspace.offset_arg,
            shared_mem_bytes=shared_bytes)

        _launch_blockwise(
            inv_kernel,
            inv_blocks,
            _FUSED_LARGE_NTT_BLOCK_SIZE,
            stream_ptr,
            workspace.tr_sample,
            key_coeffs,
            source_workspace.accum_view,
            workspace.accum_view,
            step_arg,
            tables.inverse_twiddles,
            workspace.key_row_stride_arg,
            workspace.output_polynomials_arg,
            workspace.decomp_length_arg,
            workspace.output_polynomials_arg,
            shared_mem_bytes=shared_bytes)

    def _destroy_graph_state(self, graph_state: _CapturedExternalProductGraph, *, strict=False):
        try:
            _check_cuda(driver.cuGraphExecDestroy(graph_state.graph_exec), 'cuGraphExecDestroy')
        except Exception:
            if strict:
                raise
            pass
        try:
            _check_cuda(driver.cuGraphDestroy(graph_state.graph), 'cuGraphDestroy')
        except Exception:
            if strict:
                raise
            pass

    def _ensure_graph(self, workspace: _ExternalProductWorkspace):
        if workspace.graph_state is not None or workspace.graph_failed:
            return workspace.graph_state
        if not hasattr(driver, 'cuStreamBeginCapture') or not hasattr(driver, 'cuGraphInstantiate'):
            workspace.graph_failed = True
            return None

        capture_started = False
        captured_graph = None
        capture_stream = cupy.cuda.Stream(non_blocking=True)
        stream_ptr = int(capture_stream.ptr)

        try:
            _check_cuda(
                driver.cuStreamBeginCapture(
                    stream_ptr,
                    driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED),
                'cuStreamBeginCapture')
            capture_started = True
            self._launch_external_product_sequence(workspace, stream_ptr=stream_ptr)
            capture_result = driver.cuStreamEndCapture(stream_ptr)
            capture_started = False
            _check_cuda(capture_result, 'cuStreamEndCapture')
            captured_graph = capture_result[1]
            if not captured_graph:
                raise RuntimeError('cuStreamEndCapture returned a null graph')

            instantiate_result = driver.cuGraphInstantiate(captured_graph, 0)
            _check_cuda(instantiate_result, 'cuGraphInstantiate')
            workspace.graph_state = _CapturedExternalProductGraph(
                graph=captured_graph,
                graph_exec=instantiate_result[1])
            return workspace.graph_state
        except Exception:
            workspace.graph_failed = True

            if capture_started:
                try:
                    capture_result = driver.cuStreamEndCapture(stream_ptr)
                    if len(capture_result) > 1 and capture_result[1]:
                        _check_cuda(driver.cuGraphDestroy(capture_result[1]), 'cuGraphDestroy')
                except Exception:
                    pass

            if captured_graph:
                try:
                    _check_cuda(driver.cuGraphDestroy(captured_graph), 'cuGraphDestroy')
                except Exception:
                    pass

            return None

    def _ensure_blind_rotate_graph(
            self,
            workspaces,
            key_coeffs,
            steps: int,
            variant: str,
            *,
            launch_key_coeffs=None,
            extract_to_workspace: bool = False):
        source_workspace = workspaces[0]
        extract_graph = bool(
            extract_to_workspace
            and variant in ('2048_grouped_fused_crt28', '2048_grouped256_fused_crt28')
            and getattr(source_workspace, 'extracted_a', None) is not None
            and getattr(source_workspace, 'extracted_b', None) is not None)
        graph_key = (
            (int(key_coeffs.data.ptr), variant, 'extract_ws')
            if extract_graph
            else (int(key_coeffs.data.ptr), variant))
        effective_key = key_coeffs if launch_key_coeffs is None else launch_key_coeffs
        graph_state = source_workspace.blind_rotate_graph_states.get(graph_key)
        if graph_state is not None or graph_key in source_workspace.blind_rotate_graph_failed:
            return graph_state
        if not hasattr(driver, 'cuStreamBeginCapture') or not hasattr(driver, 'cuGraphInstantiate'):
            source_workspace.blind_rotate_graph_failed.add(graph_key)
            return None

        capture_started = False
        captured_graph = None
        capture_stream = cupy.cuda.Stream(non_blocking=True)
        stream_ptr = int(capture_stream.ptr)

        try:
            _check_cuda(
                driver.cuStreamBeginCapture(
                    stream_ptr,
                    driver.CUstreamCaptureMode.CU_STREAM_CAPTURE_MODE_RELAXED),
                'cuStreamBeginCapture')
            capture_started = True

            if self._use_monolithic_blind_rotate:
                chunk_size_default = self._monolithic_chunk_size
                for chunk_idx, step_idx in enumerate(range(0, steps, chunk_size_default)):
                    src_workspace = workspaces[chunk_idx & 1]
                    dst_workspace = workspaces[(chunk_idx + 1) & 1]
                    chunk_size = min(chunk_size_default, steps - step_idx)
                    extra = {}
                    if extract_graph and (step_idx + chunk_size == steps):
                        extra['dest_accum_override'] = source_workspace.extracted_a
                        extra['ext_b'] = source_workspace.extracted_b
                    self._launch_monolithic_blind_rotate_chunk(
                        src_workspace,
                        dst_workspace,
                        effective_key,
                        step_arg=workspaces[0].step_views[step_idx],
                        step_idx=step_idx,
                        chunk_size_arg=workspaces[0].chunk_size_values[chunk_size],
                        stream_ptr=stream_ptr,
                        variant=variant,
                        **extra)
            else:
                for step_idx in range(steps):
                    src_workspace = workspaces[step_idx & 1]
                    dst_workspace = workspaces[(step_idx + 1) & 1]
                    step_arg = workspaces[0].step_views[step_idx]
                    if variant in ('generic_fused_4096', 'generic_fused_8192'):
                        self._launch_fused_large_blind_rotate_step(
                            src_workspace,
                            dst_workspace,
                            effective_key,
                            step_arg=step_arg,
                            variant=variant,
                            stream_ptr=stream_ptr)
                    else:
                        self._launch_shifted_external_product_accumulate_sequence_full_key(
                            src_workspace,
                            dst_workspace,
                            effective_key,
                            key_step_arg=step_arg,
                            power_step_arg=step_arg,
                            stream_ptr=stream_ptr)

            capture_result = driver.cuStreamEndCapture(stream_ptr)
            capture_started = False
            _check_cuda(capture_result, 'cuStreamEndCapture')
            captured_graph = capture_result[1]
            if not captured_graph:
                raise RuntimeError('cuStreamEndCapture returned a null graph')

            instantiate_result = driver.cuGraphInstantiate(captured_graph, 0)
            _check_cuda(instantiate_result, 'cuGraphInstantiate')
            graph_state = _CapturedExternalProductGraph(
                graph=captured_graph,
                graph_exec=instantiate_result[1])
            source_workspace.blind_rotate_graph_states[graph_key] = graph_state
            _log_nvidia(
                logging.DEBUG,
                "Captured blind-rotate CUDA graph variant=%s steps=%d",
                variant,
                steps)
            return graph_state
        except Exception as error:
            _log_nvidia(
                logging.WARNING,
                "Failed to capture blind-rotate CUDA graph variant=%s steps=%d",
                variant,
                steps,
                exc_info=True)
            source_workspace.blind_rotate_graph_failed.add(graph_key)

            if capture_started:
                try:
                    capture_result = driver.cuStreamEndCapture(stream_ptr)
                    _check_cuda(capture_result, 'cuStreamEndCapture')
                    if len(capture_result) > 1 and capture_result[1]:
                        _check_cuda(driver.cuGraphDestroy(capture_result[1]), 'cuGraphDestroy')
                except CudaDriverError as cleanup_error:
                    if cleanup_error.code not in (1, *range(900, 909)):
                        raise
                except Exception:
                    pass

            if captured_graph:
                try:
                    _check_cuda(driver.cuGraphDestroy(captured_graph), 'cuGraphDestroy')
                except CudaDriverError as cleanup_error:
                    if cleanup_error.code != 1:
                        raise
                except Exception:
                    pass

            if isinstance(error, CudaDriverError):
                if self._launch_rejected(error) and variant == '1024_fused':
                    self._chunk_1024_fused_available = False
                elif self._launch_rejected(error) and variant == '2048_grouped_fused':
                    self._grouped_2048_fused_available = False
                elif self._launch_rejected(error) and variant == '2048_grouped256_fused_crt28':
                    self._grouped256_2048_crt28_available = False
                elif self._launch_rejected(error) and variant == '2048_grouped_fused_crt28':
                    self._grouped_2048_crt28_available = False
                    self._grouped256_2048_crt28_available = False
                elif self._launch_rejected(error) and variant == '2048_grouped':
                    self._disable_grouped_2048(str(error))
                elif (self._launch_rejected(error)
                        and variant in ('generic_fused_4096', 'generic_fused_8192')):
                    self._disable_fused_large_ntt(str(error))
                elif error.code not in (1, 2, 701, 801, *range(900, 909)):
                    raise
            return None

    def _full_key_coeffs(
            self,
            bootstrap_key: NvidiaTransformedTGswSampleArray,
            output_polynomials: int,
            decomp_length: int,
            polynomial_degree: int):
        expected_key_suffix = (
            output_polynomials,
            decomp_length,
            output_polynomials,
            polynomial_degree)
        coeffs = bootstrap_key.storage
        if coeffs.ndim < 5 or coeffs.shape[1:] != expected_key_suffix:
            raise ValueError(
                f"Expected bootstrap key shape (bk_len, {expected_key_suffix}), got {coeffs.shape}")
        return cupy.asarray(coeffs, dtype=cupy.uint64, order='C')

    @_with_device
    def transform_samples(self, samples, *, return_device: bool = False):
        self._require_open()
        tlwe_params = self.params.tlwe_params
        mask_size = tlwe_params.mask_size
        decomp_length = self.params.decomp_length
        polynomial_degree = tlwe_params.polynomial_degree

        xp = _get_array_module(samples)
        dtype = xp.int32 if getattr(samples, 'dtype', None) == numpy.int32 else xp.int64
        samples_arr = xp.asarray(samples, dtype=dtype)
        expected_suffix = (mask_size + 1, decomp_length, mask_size + 1, polynomial_degree)
        if samples_arr.shape[-4:] != expected_suffix:
            raise ValueError(f"Expected sample suffix {expected_suffix}, got {samples_arr.shape[-4:]}")

        ntt_field = requested_ntt2048_field(polynomial_degree)
        if ntt_field != NTT2048_FIELD_GOLDILOCKS:
            supported = (self._monolithic_blind_rotate_variant == '2048'
                         and getattr(self, '_grouped_2048_crt28_available', False)
                         and self._external_product_kernel.transform_tgsw_2048_crt28 is not None
                         and self._shared_ntt_2048_crt28_tables is not None)
            if ntt_field is None:
                try:
                    validate_crt28_ntt2048_bounds(self.params)
                except ValueError:
                    supported = False
                ntt_field = NTT2048_FIELD_CRT28 if supported else NTT2048_FIELD_GOLDILOCKS
            else:
                validate_crt28_ntt2048_bounds(self.params)
                if not supported:
                    raise ValueError(
                        "VEYL_NVIDIA_NTT2048_FIELD='crt28' requires degree-2048 2x2 fused "
                        "CRT28 blind-rotation support")
        if ntt_field == NTT2048_FIELD_CRT28:
            if samples_arr.dtype != xp.int32:
                if samples_arr.size:
                    lo = int(samples_arr.min().item())
                    hi = int(samples_arr.max().item())
                    if lo < -(1 << 31) or hi > (1 << 31) - 1:
                        raise ValueError(
                            "CRT28 bootstrap key coefficients must fit in signed int32 "
                            f"([-2^31, 2^31 - 1]), got range [{lo}, {hi}]")
                samples_i32 = cupy.ascontiguousarray(
                    cupy.asarray(samples_arr.astype(xp.int32, copy=False)))
            else:
                samples_i32 = cupy.ascontiguousarray(cupy.asarray(samples_arr), dtype=cupy.int32)
            total_polys = int(samples_i32.size) // polynomial_degree
            transformed_dev = cupy.empty(samples_arr.shape, dtype=cupy.uint64)
            stream = cupy.cuda.get_current_stream()
            stream_ptr = int(stream.ptr)
            failed = False
            try:
                _launch_blockwise(
                    self._external_product_kernel.transform_tgsw_2048_crt28,
                    total_polys,
                    256,
                    stream_ptr,
                    samples_i32,
                    transformed_dev,
                    self._shared_ntt_2048_crt28_tables.forward_twiddles,
                    numpy.array(total_polys, dtype=numpy.int32))
                transformed = transformed_dev if return_device else cupy.asnumpy(transformed_dev)
            except BaseException:
                failed = True
                raise
            finally:
                if return_device or failed:
                    try:
                        self._record_table_use_event(stream)
                    except Exception:
                        if failed:
                            _log_nvidia(
                                logging.WARNING,
                                "Failed to record key-transform event after submission error; "
                                "backend table retirement quarantined",
                                exc_info=True)
                        else:
                            raise
            return NvidiaTransformedTGswSampleArray(
                self.params, transformed, self.ring, ntt_field=NTT2048_FIELD_CRT28)

        stream = cupy.cuda.get_current_stream()
        failed = False
        try:
            transformed = self.ntt.forward(
                samples_arr.reshape(-1, polynomial_degree), return_device=return_device)
        except BaseException:
            failed = True
            raise
        finally:
            if return_device or failed:
                try:
                    self._record_table_use_event(stream)
                except Exception:
                    if failed:
                        _log_nvidia(
                            logging.WARNING,
                            "Failed to record key-transform event after submission error; "
                            "backend table retirement quarantined",
                            exc_info=True)
                    else:
                        raise
        transformed = transformed.reshape(samples_arr.shape)
        return NvidiaTransformedTGswSampleArray(
            self.params, transformed, self.ring, owned=return_device)

    @_with_device
    def external_product(
            self,
            accum,
            bootstrap_key: NvidiaTransformedTGswSampleArray | numpy.ndarray,
            bk_row_idx: int,
            *,
            return_device: bool = False):
        self._require_open()
        if (isinstance(bootstrap_key, NvidiaTransformedTGswSampleArray)
                and normalize_ntt2048_field(getattr(bootstrap_key, 'ntt_field', None))
                != NTT2048_FIELD_GOLDILOCKS):
            raise ValueError(
                "external_product requires a Goldilocks-transformed bootstrap key; "
                f"got ntt_field={bootstrap_key.ntt_field!r}")
        tlwe_params = self.params.tlwe_params
        mask_size = tlwe_params.mask_size
        decomp_length = self.params.decomp_length
        polynomial_degree = tlwe_params.polynomial_degree
        output_polynomials = mask_size + 1

        accum_xp = _get_array_module(accum)
        accum_arr = accum_xp.asarray(accum)
        batch_shape = accum_arr.shape[:-2]
        expected_accum_shape = batch_shape + (output_polynomials, polynomial_degree)
        if accum_arr.shape != expected_accum_shape:
            raise ValueError(f"Expected accumulator shape {expected_accum_shape}, got {accum_arr.shape}")
        if cupy is None:
            raise RuntimeError("CuPy is required for NVIDIA TGSW operations")

        accum_dev = cupy.asarray(accum_arr, dtype=cupy.int32, order='C')
        wrapped_key = isinstance(bootstrap_key, NvidiaTransformedTGswSampleArray)
        coeffs = bootstrap_key.storage if wrapped_key else bootstrap_key
        if not isinstance(coeffs, cupy.ndarray):
            coeffs = _as_host_array(coeffs)
        expected_suffix = (output_polynomials, decomp_length, output_polynomials, polynomial_degree)
        if coeffs.shape[1:] != expected_suffix:
            raise ValueError(f"Expected bootstrap key shape (bk_len, {expected_suffix}), got {coeffs.shape}")
        if not 0 <= bk_row_idx < coeffs.shape[0]:
            raise IndexError(f"bk_row_idx must be in [0, {coeffs.shape[0]}), got {bk_row_idx}")
        # A resident Goldilocks key must hold its layout through the row copy.
        # Pageable inputs can stage on the caller's stream before submission.
        row = None if wrapped_key and bootstrap_key.single_layout else cupy.asarray(
            coeffs[bk_row_idx], dtype=cupy.uint64, order='C')

        batch_len = _product(batch_shape)
        with self._workspace_lock:
            with self._workspace_submission(False, batch_len, 0):
                workspace = self._workspace(batch_len)

                cupy.copyto(workspace.accum_view, accum_dev.reshape(workspace.accum_view.shape))
                if row is None:
                    bootstrap_key.copy_natural_row(workspace.key_row_view, bk_row_idx)
                else:
                    cupy.copyto(workspace.key_row_view, row)

                stream_ptr = int(cupy.cuda.get_current_stream().ptr)
                workspace.key_step.fill(0)
                graph_state = self._ensure_graph(workspace)

                if graph_state is not None:
                    try:
                        _check_cuda(driver.cuGraphLaunch(graph_state.graph_exec, stream_ptr), 'cuGraphLaunch')
                    except Exception:
                        workspace.graph_failed = True
                        workspace.graph_state = None
                        self._destroy_graph_state(graph_state)
                        self._launch_external_product_sequence(workspace, stream_ptr=stream_ptr)
                else:
                    self._launch_external_product_sequence(workspace, stream_ptr=stream_ptr)

                result = workspace.inverse_result_view.reshape(
                    batch_shape + (output_polynomials, polynomial_degree))
                wrapped = _wrap_torus32(result)
        return wrapped if return_device else cupy.asnumpy(wrapped)

    def _rotate_key(
            self, workspaces, key, coeffs, steps, batch_len, *,
            counters_cleared: bool = False, extract_out=None,
            extract_to_workspace: bool = False, stream_ptr: int | None = None):
        if key.ntt_field == NTT2048_FIELD_GOLDILOCKS:
            if not key.single_layout:
                # The host key has already been uploaded by _full_key_coeffs.
                key = NvidiaTransformedTGswSampleArray(key.params, coeffs, key.ring, owned=True)
            with key._read_layout():
                return self._run_blind_rotate_workspaces(
                    workspaces, coeffs, steps, batch_len, resident=key,
                    counters_cleared=counters_cleared, extract_out=extract_out,
                    extract_to_workspace=extract_to_workspace, stream_ptr=stream_ptr)
        return self._run_blind_rotate_workspaces(
            workspaces, coeffs, steps, batch_len, ntt_field=key.ntt_field,
            counters_cleared=counters_cleared, extract_out=extract_out,
            extract_to_workspace=extract_to_workspace, stream_ptr=stream_ptr)

    def _run_blind_rotate_workspaces(
            self, workspaces, key_coeffs, steps, batch_len, *, resident=None,
            ntt_field=NTT2048_FIELD_GOLDILOCKS, counters_cleared: bool = False,
            extract_out=None, extract_to_workspace: bool = False,
            stream_ptr: int | None = None):
        if batch_len == 0:
            return workspaces[0]
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        key_field = normalize_ntt2048_field(ntt_field)
        variant = self._blind_rotate_variant(batch_len, ntt_field=key_field)
        self._last_blind_rotate_variant = variant
        self._last_blind_rotate_mode = 'empty' if steps == 0 else 'explicit'
        self._last_blind_rotate_fallback = False
        self._last_blind_rotate_extracted = False
        _log_nvidia(
            logging.DEBUG,
            "Blind rotate batch_len=%d steps=%d degree=%d field=%s variant=%s",
            batch_len,
            steps,
            self.params.tlwe_params.polynomial_degree,
            key_field,
            variant)
        if steps == 0:
            return workspaces[0]

        def coefficients(variant):
            if key_field == NTT2048_FIELD_CRT28:
                return key_coeffs
            fused = 'fused' in variant
            if resident is not None:
                return resident.set_layout(fused)
            if fused:
                raise RuntimeError(
                    "Fused Goldilocks blind rotation requires a resident key")
            return key_coeffs

        if variant in ('2048_coop2', '2048_coop2_fused', '2048_coop2_fused_crt28'):
            source, dest = workspaces
            source_steps = getattr(source, 'power_count', 0) or int(source.power_count_arg)
            if (source.coop_exchange_u64 is None or source.coop_barrier_counter is None
                    or steps != source_steps):
                raise RuntimeError('Cooperative 2048 workspace does not match the rotation')
            with _profile_stage('blind_rotation_compute', launches=1 if counters_cleared else 2):
                if not counters_cleared:
                    source.coop_barrier_counter.fill(0)
                direct_extracted = False
                try:
                    if variant == '2048_coop2':
                        self._launch_coop_2048(source, dest, coefficients(variant), stream_ptr=stream_ptr)
                    elif variant == '2048_coop2_fused_crt28':
                        if extract_out is not None:
                            self._launch_coop_2048_fused_crt28(
                                source, dest, key_coeffs, stream_ptr=stream_ptr,
                                dest_accum_override=extract_out[0], ext_b=extract_out[1])
                            direct_extracted = True
                        else:
                            self._launch_coop_2048_fused_crt28(
                                source, dest, key_coeffs, stream_ptr=stream_ptr)
                    else:
                        prepared_key = coefficients(variant)
                        self._launch_coop_2048_fused(
                            source, dest, prepared_key, stream_ptr=stream_ptr)
                except Exception as error:
                    if not self._launch_rejected(error):
                        raise
                    if variant == '2048_coop2_fused_crt28':
                        self._coop_2048_crt28_tile_batch = 0
                        if not getattr(self, '_grouped_2048_crt28_available', False):
                            raise
                        self._last_blind_rotate_fallback = True
                        sm_count = getattr(self, '_sm_count', 0)
                        variant = (
                            '2048_grouped256_fused_crt28'
                            if (getattr(self, '_grouped256_2048_crt28_available', False)
                                and sm_count > 0
                                and batch_len > sm_count)
                            else '2048_grouped_fused_crt28')
                    else:
                        if variant == '2048_coop2_fused':
                            self._coop_2048_fused_tile_batch = 0
                        else:
                            self._disable_coop_2048(str(error))
                        self._last_blind_rotate_fallback = True
                        grouped_mode = self._fused_2048_mode('VEYL_NVIDIA_FUSED_GROUPED_2048')
                        variant = (
                            '2048_grouped_fused'
                            if (grouped_mode in ('1', 'true', 'yes', 'on')
                                and getattr(self, '_grouped_2048_fused_available', False))
                            else '2048_grouped')
                else:
                    self._last_blind_rotate_mode = 'cooperative'
                    self._last_blind_rotate_extracted = direct_extracted
                    return dest

        if variant in ('1024_coop2', '1024_coop2_fused'):
            source, dest = workspaces[0], workspaces[1]
            source_steps = getattr(source, 'power_count', 0) or int(source.power_count_arg)
            if (source.coop_exchange_u64 is not None
                    and source.coop_barrier_counter is not None
                    and steps == source_steps):
                with _profile_stage('blind_rotation_compute', launches=1 if counters_cleared else 2):
                    if not counters_cleared:
                        source.coop_barrier_counter.fill(0)
                    try:
                        if variant == '1024_coop2_fused':
                            prepared_key = coefficients(variant)
                            self._launch_coop_1024_fused(
                                source, dest, prepared_key, stream_ptr=stream_ptr)
                        else:
                            _launch_cooperative_blockwise(
                                self._external_product_kernel.blind_rotate_1024_2x2_coop2,
                                batch_len * _COOP_1024_BLOCKS_PER_SAMPLE,
                                _COOP_1024_BLOCK_SIZE,
                                stream_ptr,
                                source.accum_view,
                                dest.accum_view,
                                coefficients(variant),
                                source.powers,
                                source.coop_exchange_u64,
                                source.coop_barrier_counter,
                                self._shared_ntt_tables.cdata_fw,
                                self._shared_ntt_tables.cdata_inv,
                                self._shared_ntt_tables.shift_powers,
                                source.power_count_arg,
                                source.key_row_stride_arg,
                                source.log2_base_arg,
                                source.mask_arg,
                                source.half_base_arg,
                                source.offset_arg)
                        self._last_blind_rotate_variant = variant
                        self._last_blind_rotate_mode = 'cooperative'
                        return dest
                    except Exception as error:
                        if isinstance(error, CudaDriverError) and not self._launch_rejected(error):
                            raise
                        if variant == '1024_coop2_fused':
                            self._coop_1024_fused_tile_batch = 0
                        else:
                            self._coop_1024_tile_batch = 0
                        self._last_blind_rotate_fallback = True
                        _log_nvidia(
                            logging.WARNING,
                            "Cooperative 1024 blind-rotate launch failed; "
                            "falling back to single-block kernel",
                            exc_info=True)
            chunk_mode = self._fused_1024_mode('VEYL_NVIDIA_FUSED_CHUNK_1024')
            variant = (
                '1024_fused'
                if (chunk_mode in ('1', 'true', 'yes', 'on')
                    and getattr(self, '_chunk_1024_fused_available', False))
                else '1024')

        if variant in ('generic_coop16_4096_fused', 'generic_coop16_8192_fused'):
            source, dest = workspaces
            if (source.coop_barrier_counter is None
                    or steps != int(source.power_count_arg)):
                raise RuntimeError('Cooperative large-ring workspace does not match the rotation')
            degree = 4096 if variant == 'generic_coop16_4096_fused' else 8192
            with _profile_stage('blind_rotation_compute', launches=1 if counters_cleared else 2):
                if not counters_cleared:
                    source.coop_barrier_counter.fill(0)
                try:
                    prepared_key = coefficients(variant)
                    self._launch_coop_large_fused(
                        source, dest, prepared_key, variant=variant, stream_ptr=stream_ptr)
                except Exception as error:
                    if not self._launch_rejected(error):
                        raise
                    self._disable_coop_large(str(error))
                    self._last_blind_rotate_fallback = True
                    variant = f'generic_fused_{degree}'
                else:
                    self._last_blind_rotate_mode = 'cooperative'
                    return dest

        while True:
            # Restore the layout even on a graph-cache hit. The graph records
            # the storage address and the variant, not the contents of the key.
            launch_key_coeffs = coefficients(variant)
            use_extract_graph = bool(
                extract_to_workspace
                and extract_out is not None
                and variant in ('2048_grouped_fused_crt28', '2048_grouped256_fused_crt28')
                and getattr(workspaces[0], 'extracted_a', None) is not None
                and getattr(workspaces[0], 'extracted_b', None) is not None)
            graph_kwargs = {}
            if launch_key_coeffs is not key_coeffs:
                graph_kwargs['launch_key_coeffs'] = launch_key_coeffs
            if use_extract_graph:
                graph_kwargs['extract_to_workspace'] = True
            graph_state = self._ensure_blind_rotate_graph(
                workspaces, key_coeffs, steps, variant, **graph_kwargs)
            if variant == '1024_fused' and not getattr(
                    self, '_chunk_1024_fused_available', False):
                variant = '1024'
                self._last_blind_rotate_fallback = True
                continue
            if variant == '2048_grouped256_fused_crt28' and not getattr(
                    self, '_grouped256_2048_crt28_available', False):
                variant = '2048_grouped_fused_crt28'
                self._last_blind_rotate_fallback = True
                continue
            if variant == '2048_grouped_fused' and not getattr(
                    self, '_grouped_2048_fused_available', False):
                variant = '2048_grouped'
                self._last_blind_rotate_fallback = True
                continue
            if variant == '2048_grouped' and not self._grouped_2048_available:
                variant = '2048'
                self._last_blind_rotate_fallback = True
                continue
            if (variant in ('generic_fused_4096', 'generic_fused_8192')
                    and not getattr(self, '_fused_large_ntt_available', False)):
                variant = 'generic'
                self._last_blind_rotate_fallback = True
                continue
            if graph_state is None:
                break
            with _profile_stage('blind_rotation_compute', launches=1):
                try:
                    _check_cuda(
                        driver.cuGraphLaunch(graph_state.graph_exec, stream_ptr), 'cuGraphLaunch')
                except Exception as error:
                    if not self._launch_rejected(error):
                        raise
                    graph_key = (
                        (int(key_coeffs.data.ptr), variant, 'extract_ws')
                        if use_extract_graph
                        else (int(key_coeffs.data.ptr), variant))
                    workspaces[0].blind_rotate_graph_failed.add(graph_key)
                    workspaces[0].blind_rotate_graph_states.pop(graph_key, None)
                    self._destroy_graph_state(graph_state, strict=True)
                    self._last_blind_rotate_fallback = True
                    if variant == '1024_fused':
                        self._chunk_1024_fused_available = False
                        variant = '1024'
                        continue
                    if variant == '2048_grouped256_fused_crt28':
                        self._grouped256_2048_crt28_available = False
                        variant = '2048_grouped_fused_crt28'
                        continue
                    if variant == '2048_grouped_fused':
                        self._grouped_2048_fused_available = False
                        variant = '2048_grouped'
                        continue
                    if variant == '2048_grouped':
                        self._disable_grouped_2048(str(error))
                        variant = '2048'
                        continue
                    if variant in ('generic_fused_4096', 'generic_fused_8192'):
                        self._disable_fused_large_ntt(str(error))
                        variant = 'generic'
                        continue
                    break
            self._last_blind_rotate_variant = variant
            self._last_blind_rotate_mode = 'graph'
            self._last_blind_rotate_extracted = use_extract_graph
            return (
                workspaces[_monolithic_chunk_count(steps, self._monolithic_chunk_size) & 1]
                if self._use_monolithic_blind_rotate
                else workspaces[steps & 1])

        source_workspace = workspaces[0]
        if self._use_monolithic_blind_rotate:
            chunk_size_default = self._monolithic_chunk_size
            for step_idx in range(0, steps, chunk_size_default):
                workspace = workspaces[((step_idx // chunk_size_default) + 1) & 1]
                chunk_size = min(chunk_size_default, steps - step_idx)
                is_last_chunk = (step_idx + chunk_size == steps)
                direct_extract_chunk = bool(
                    is_last_chunk
                    and extract_out is not None
                    and variant in ('2048_grouped_fused_crt28', '2048_grouped256_fused_crt28'))
                launch_args = dict(
                    step_arg=workspace.step_views[step_idx], step_idx=step_idx,
                    chunk_size_arg=workspace.chunk_size_values[chunk_size], stream_ptr=stream_ptr)
                if direct_extract_chunk:
                    launch_args['dest_accum_override'] = extract_out[0]
                    launch_args['ext_b'] = extract_out[1]
                try:
                    self._launch_monolithic_blind_rotate_chunk(
                        source_workspace, workspace, launch_key_coeffs, variant=variant,
                        **launch_args)
                except Exception as error:
                    if variant == '2048_grouped_fused_crt28' and self._launch_rejected(error):
                        # A CRT28 key has no Goldilocks fallback; new keys will use Goldilocks.
                        self._grouped_2048_crt28_available = False
                        self._grouped256_2048_crt28_available = False
                        raise RuntimeError(
                            'CRT28 grouped blind rotation was rejected by the device; '
                            'regenerate the key with VEYL_NVIDIA_NTT2048_FIELD=goldilocks') from error
                    if (variant not in (
                            '1024_fused', '2048_grouped', '2048_grouped_fused',
                            '2048_grouped256_fused_crt28')
                            or not self._launch_rejected(error)):
                        raise
                    self._last_blind_rotate_fallback = True
                    if variant == '1024_fused':
                        self._chunk_1024_fused_available = False
                        variant = '1024'
                        launch_key_coeffs = coefficients(variant)
                    elif variant == '2048_grouped256_fused_crt28':
                        self._grouped256_2048_crt28_available = False
                        variant = '2048_grouped_fused_crt28'
                    elif variant == '2048_grouped_fused':
                        self._grouped_2048_fused_available = False
                        variant = '2048_grouped'
                        launch_key_coeffs = coefficients(variant)
                    else:
                        self._disable_grouped_2048(str(error))
                        variant = '2048'
                    # Retry this chunk from its unchanged source, never the whole rotation.
                    try:
                        self._launch_monolithic_blind_rotate_chunk(
                            source_workspace, workspace, launch_key_coeffs, variant=variant,
                            **launch_args)
                    except Exception as retry_error:
                        if (variant == '2048_grouped_fused_crt28'
                                and self._launch_rejected(retry_error)):
                            self._grouped_2048_crt28_available = False
                            raise RuntimeError(
                                'CRT28 grouped blind rotation was rejected by the device; '
                                'regenerate the key with VEYL_NVIDIA_NTT2048_FIELD=goldilocks'
                                ) from retry_error
                        raise
                if direct_extract_chunk:
                    self._last_blind_rotate_extracted = True
                source_workspace = workspace
        else:
            for step_idx in range(steps):
                workspace = workspaces[(step_idx + 1) & 1]
                if variant in ('generic_fused_4096', 'generic_fused_8192'):
                    try:
                        self._launch_fused_large_blind_rotate_step(
                            source_workspace,
                            workspace,
                            launch_key_coeffs,
                            step_arg=workspaces[0].step_views[step_idx],
                            variant=variant,
                            stream_ptr=stream_ptr)
                    except Exception as error:
                        if not self._launch_rejected(error):
                            raise
                        self._last_blind_rotate_fallback = True
                        self._disable_fused_large_ntt(str(error))
                        variant = 'generic'
                        launch_key_coeffs = coefficients(variant)
                        workspace.power_step.fill(step_idx)
                        workspace.key_step.fill(step_idx)
                        self._launch_shifted_external_product_accumulate_sequence_full_key(
                            source_workspace,
                            workspace,
                            launch_key_coeffs,
                            stream_ptr=stream_ptr)
                else:
                    workspace.power_step.fill(step_idx)
                    workspace.key_step.fill(step_idx)
                    self._launch_shifted_external_product_accumulate_sequence_full_key(
                        source_workspace,
                        workspace,
                        launch_key_coeffs,
                        stream_ptr=stream_ptr)
                source_workspace = workspace
        self._last_blind_rotate_variant = variant
        return source_workspace

    def _launch_coop_large_fused(self, source, dest, key_coeffs, *, variant: str, stream_ptr: int):
        if variant == 'generic_coop16_4096_fused':
            tables = self._shared_ntt_4096_fused_tables
            if tables is None:
                raise RuntimeError("Cooperative 4096 fused kernel requested without fused tables")
            fn = self._external_product_kernel.blind_rotate_4096_3x2_coop16_fused
            block_size = _COOP_4096_BLOCK_SIZE
        elif variant == 'generic_coop16_8192_fused':
            tables = self._shared_ntt_8192_fused_tables
            if tables is None:
                raise RuntimeError("Cooperative 8192 fused kernel requested without fused tables")
            fn = self._external_product_kernel.blind_rotate_8192_3x2_coop16_fused
            block_size = _COOP_8192_BLOCK_SIZE
        else:
            raise RuntimeError(f"Unknown cooperative large-ring variant {variant!r}")
        _launch_cooperative_blockwise(
            fn,
            int(source.batch_len_arg) * _COOP_LARGE_BLOCKS_PER_SAMPLE,
            block_size,
            stream_ptr,
            source.accum_view,
            dest.accum_view,
            key_coeffs,
            source.powers,
            source.tr_sample,
            source.transformed_result,
            source.inverse_work,
            source.coop_barrier_counter,
            tables.forward_twiddles,
            tables.inverse_twiddles,
            source.power_count_arg,
            source.key_row_stride_arg,
            source.log2_base_arg,
            source.mask_arg,
            source.half_base_arg,
            source.offset_arg)

    def _launch_coop_1024_fused(self, source, dest, key_coeffs, *, stream_ptr: int):
        tables = self._shared_ntt_1024_fused_tables
        if tables is None:
            raise RuntimeError("Fused 1024 cooperative kernel requested without fused tables")
        _launch_cooperative_blockwise(
            self._external_product_kernel.blind_rotate_1024_2x2_coop2_fused,
            int(source.batch_len_arg) * _COOP_1024_BLOCKS_PER_SAMPLE,
            _COOP_1024_BLOCK_SIZE,
            stream_ptr,
            source.accum_view,
            dest.accum_view,
            key_coeffs,
            source.powers,
            source.coop_exchange_u64,
            source.coop_barrier_counter,
            tables.forward_twiddles,
            tables.inverse_twiddles,
            source.power_count_arg,
            source.key_row_stride_arg,
            source.log2_base_arg,
            source.mask_arg,
            source.half_base_arg,
            source.offset_arg)

    def _launch_coop_2048(self, source, dest, key_coeffs, *, stream_ptr):
        tables = self._shared_ntt_tables
        _launch_cooperative_blockwise(
            self._external_product_kernel.blind_rotate_2048_2x2_coop2,
            int(source.batch_len_arg) * _COOP_2048_BLOCKS_PER_SAMPLE,
            _COOP_2048_BLOCK_SIZE, stream_ptr,
            source.accum_view, dest.accum_view, key_coeffs, source.powers,
            source.coop_exchange_u64, source.coop_barrier_counter,
            tables.bitrev, tables.forward_twiddles, tables.inverse_twiddles,
            tables.forward_twist, tables.inverse_twist_scaled,
            source.power_count_arg, source.key_row_stride_arg, source.log2_base_arg,
            source.mask_arg, source.half_base_arg, source.offset_arg)

    def _launch_coop_2048_fused(self, source, dest, key_coeffs, *, stream_ptr):
        tables = self._shared_ntt_2048_fused_tables
        if tables is None:
            raise RuntimeError("Fused 2048 cooperative kernel requested without fused tables")
        fn = self._external_product_kernel.blind_rotate_2048_2x2_coop2_fused
        _launch_cooperative_blockwise(
            fn,
            int(source.batch_len_arg) * _COOP_2048_BLOCKS_PER_SAMPLE,
            _COOP_2048_BLOCK_SIZE, stream_ptr,
            source.accum_view, dest.accum_view, key_coeffs, source.powers,
            source.coop_exchange_u64, source.coop_barrier_counter,
            tables.forward_twiddles, tables.inverse_twiddles,
            source.power_count_arg, source.key_row_stride_arg, source.log2_base_arg,
            source.mask_arg, source.half_base_arg, source.offset_arg)

    def _launch_coop_2048_fused_crt28(
            self, source, dest, key_coeffs, *, stream_ptr,
            dest_accum_override=None, ext_b=None):
        tables = self._shared_ntt_2048_crt28_tables
        if tables is None:
            raise RuntimeError("Fused 2048 CRT28 cooperative kernel requested without CRT28 tables")
        fn = self._external_product_kernel.blind_rotate_2048_2x2_coop2_fused_crt28
        batch_len = getattr(source, 'batch_len', 0) or int(source.batch_len_arg)
        if getattr(source, 'power_count', 0):
            power_count = source.power_count
            key_row_stride = source.key_row_stride
            log2_base = source.log2_base
            mask = source.mask
            half_base = source.half_base
            offset = source.offset
        else:
            power_count = source.power_count_arg
            key_row_stride = source.key_row_stride_arg
            log2_base = source.log2_base_arg
            mask = source.mask_arg
            half_base = source.half_base_arg
            offset = source.offset_arg
        _launch_cooperative_blockwise(
            fn,
            batch_len * _COOP_2048_BLOCKS_PER_SAMPLE,
            _COOP_2048_BLOCK_SIZE, stream_ptr,
            source.accum_view,
            dest_accum_override if dest_accum_override is not None else dest.accum_view,
            key_coeffs, source.powers,
            source.coop_exchange_u64, source.coop_barrier_counter,
            tables.forward_twiddles, tables.inverse_twiddles,
            power_count, key_row_stride, log2_base,
            mask, half_base, offset,
            ext_b if ext_b is not None else NULL_PTR)

    @_with_device
    def blind_rotate(
            self,
            accum,
            bootstrap_key: NvidiaTransformedTGswSampleArray,
            bara,
            *,
            return_device: bool = False):
        self._require_open()
        output_polynomials = self.params.tlwe_params.mask_size + 1
        polynomial_degree = self.params.tlwe_params.polynomial_degree

        accum_arr = cupy.asarray(accum, dtype=cupy.int32)
        if accum_arr.ndim < 2 or accum_arr.shape[-2:] != (output_polynomials, polynomial_degree):
            raise ValueError(
                "Expected accumulator shape (..., "
                f"{output_polynomials}, {polynomial_degree}), got {accum_arr.shape}")

        bara_arr = cupy.asarray(bara, dtype=cupy.int32)
        batch_shape = accum_arr.shape[:-2]
        if bara_arr.shape[:-1] != batch_shape:
            raise ValueError(
                f"Expected bara batch shape {batch_shape}, got {bara_arr.shape[:-1]}")

        steps = bara_arr.shape[-1]
        key_coeffs = self._full_key_coeffs(
            bootstrap_key,
            output_polynomials,
            self.params.decomp_length,
            polynomial_degree)
        key_rows = key_coeffs.shape[0]
        if steps != key_rows:
            raise ValueError(
                f"Expected bara length {key_rows}, got {steps}")

        batch_len = _product(batch_shape)
        if batch_len == 0:
            return accum_arr if return_device else cupy.asnumpy(accum_arr)
        with self._workspace_lock:
            with self._workspace_submission(self._use_monolithic_blind_rotate, batch_len, steps):
                workspace_factory = (
                    self._blind_rotate_workspace
                    if self._use_monolithic_blind_rotate
                    else self._workspace)
                workspaces = (
                    workspace_factory(batch_len, slot=0, power_count=steps),
                    workspace_factory(batch_len, slot=1, power_count=steps),
                    )
                accum_view = accum_arr.reshape(batch_len, output_polynomials, polynomial_degree)
                with _profile_stage('blind_rotation_input_copies', launches=3):
                    cupy.copyto(workspaces[0].accum_view, accum_view)
                    for workspace in workspaces:
                        cupy.copyto(workspace.powers, bara_arr.reshape(batch_len, steps))
                final_workspace = self._rotate_key(
                    workspaces, bootstrap_key, key_coeffs, steps, batch_len)

                with _profile_stage('blind_rotation_output_copy', launches=1):
                    cupy.copyto(accum_view, final_workspace.accum_view)

        return accum_arr if return_device else cupy.asnumpy(accum_arr)

    def blind_rotate_from_mu(
            self, mu, barb, bara, bootstrap_key: NvidiaTransformedTGswSampleArray,
            *, return_device: bool = False, _consume=None):
        """Rotate a constant accumulator and submit its consumer while the workspace is held."""
        return self._rotate_from_phases(
            barb, bara, bootstrap_key, return_device, _consume, mu=mu)

    def blind_rotate_from_test_vector(
            self, test_vectors, barb, bara, bootstrap_key: NvidiaTransformedTGswSampleArray,
            *, lut_indices=None, return_device: bool = False, _consume=None):
        """Rotate LUT accumulators and submit their consumer while the workspace is held."""
        return self._rotate_from_phases(
            barb, bara, bootstrap_key, return_device, _consume,
            test_vectors=test_vectors, lut_indices=lut_indices)

    @_with_device
    def _rotate_from_phases(
            self, barb, bara, bootstrap_key, return_device, consume,
            *, mu=None, test_vectors=None, lut_indices=None):
        from .primitives import init_blind_rotate_accumulator_cuda, init_blind_rotate_accumulator_lut_cuda

        self._require_open()
        output_polynomials = self.params.tlwe_params.mask_size + 1
        polynomial_degree = self.params.tlwe_params.polynomial_degree
        barb_arr = cupy.asarray(barb, dtype=cupy.int32)
        bara_arr = cupy.asarray(bara, dtype=cupy.int32)
        batch_shape = barb_arr.shape
        if bara_arr.shape[:-1] != batch_shape:
            raise ValueError(
                f"Expected bara batch shape {batch_shape}, got {bara_arr.shape[:-1]}")

        steps = bara_arr.shape[-1]
        key_coeffs = self._full_key_coeffs(
            bootstrap_key,
            output_polynomials,
            self.params.decomp_length,
            polynomial_degree)
        if steps != key_coeffs.shape[0]:
            raise ValueError(f"Expected bara length {key_coeffs.shape[0]}, got {steps}")

        batch_len = _product(batch_shape)
        if batch_len == 0:
            result = cupy.empty(batch_shape + (output_polynomials, polynomial_degree), cupy.int32)
            if consume is not None:
                return consume(result)
            return result if return_device else cupy.asnumpy(result)
        with self._workspace_lock:
            with self._workspace_submission(self._use_monolithic_blind_rotate, batch_len, steps):
                workspace_factory = (
                    self._blind_rotate_workspace
                    if self._use_monolithic_blind_rotate
                    else self._workspace)
                workspaces = (
                    workspace_factory(batch_len, slot=0, power_count=steps),
                    workspace_factory(batch_len, slot=1, power_count=steps),
                    )
                if test_vectors is None:
                    with _profile_stage('direct_accumulator_init', launches=1):
                        init_blind_rotate_accumulator_cuda(
                            workspaces[0].accum_view,
                            workspaces[0].powers,
                            workspaces[1].powers,
                            bara_arr.reshape(batch_len, steps),
                            barb_arr.reshape(batch_len),
                            mu=int(mu))
                else:
                    tv_arr = cupy.asarray(test_vectors, dtype=cupy.int32)
                    if tv_arr.ndim > 2:
                        if lut_indices is not None:
                            raise ValueError("test_vectors with lut_indices must be 1D or 2D")
                        if tv_arr.shape[:-1] != batch_shape or tv_arr.shape[-1] != polynomial_degree:
                            raise ValueError(
                                f"Expected test_vectors shape {batch_shape + (polynomial_degree,)}, "
                                f"got {tv_arr.shape}")
                        tv_arr = tv_arr.reshape(batch_len, polynomial_degree)
                    with _profile_stage('direct_accumulator_init_lut', launches=1):
                        init_blind_rotate_accumulator_lut_cuda(
                            workspaces[0].accum_view,
                            workspaces[0].powers,
                            workspaces[1].powers,
                            bara_arr.reshape(batch_len, steps),
                            barb_arr.reshape(batch_len),
                            tv_arr,
                            lut_indices=lut_indices)

                final_workspace = self._rotate_key(
                    workspaces, bootstrap_key, key_coeffs, steps, batch_len)
                result = final_workspace.accum_view.reshape(
                    batch_shape + (output_polynomials, polynomial_degree))
                if consume is not None:
                    return consume(result)
                # Copy out before releasing _workspace_lock so any D2H wait runs unlocked.
                detached = result.copy()
        return detached if return_device else cupy.asnumpy(detached)

    def _get_primitives(self):
        prims = getattr(self, '_primitives', None)
        if prims is None:
            from .primitives import _primitives_for_device
            prims = self._primitives = _primitives_for_device(self._device_id)
        return prims

    @staticmethod
    def _contiguous_extract_target(extract_target, batch_len: int, mask_size: int, degree: int):
        if extract_target is None or batch_len <= 0:
            return None
        ext_a = extract_target.a
        ext_b = extract_target.b
        if (
                type(ext_a) is cupy.ndarray
                and type(ext_b) is cupy.ndarray
                and ext_a.dtype == cupy.int32
                and ext_b.dtype == cupy.int32
                and ext_a.flags.c_contiguous
                and ext_b.flags.c_contiguous
                and ext_a.size == batch_len * mask_size * degree
                and ext_b.size == batch_len):
            return (ext_a, ext_b)
        return None

    def _finish_extracted_rotation(
            self, final_workspace, workspaces, batch_shape, batch_len: int,
            mask_size: int, polynomial_degree: int, stream_ptr: int,
            extract_target, extract_out, consume_extracted):
        if not self._last_blind_rotate_extracted and batch_len > 0:
            if extract_out is not None:
                with _profile_stage('tlwe_to_lwe_extraction', launches=1):
                    self._get_primitives().extract_lwe_from_tlwe(
                        extract_out[0],
                        extract_out[1],
                        final_workspace.accum_view,
                        batch_len=batch_len,
                        mask_size=mask_size,
                        degree=polynomial_degree,
                        stream_ptr=stream_ptr)
            elif extract_target is not None:
                from ..tlwe import _extract_lwe_coefficients
                with _profile_stage('tlwe_to_lwe_extraction', launches=3):
                    _extract_lwe_coefficients(
                        extract_target,
                        final_workspace.accum_view,
                        self.params.tlwe_params,
                        batch_shape)
        if consume_extracted is not None:
            return consume_extracted(workspaces[0].extracted_a, workspaces[0].extracted_b)
        return None

    @_with_device
    def blind_rotate_fused_gate(
            self,
            source0_a,
            source0_b,
            source1_a,
            source1_b,
            bootstrap_key: NvidiaTransformedTGswSampleArray,
            *,
            result_shape,
            gate_constant: int,
            coefficients,
            mu: int,
            mux_else=None,
            extract_target=None,
            _consume_extracted=None) -> bool:
        """Fused 2-input gate phase/accum init, blind rotation, and direct extraction."""
        self._require_open()
        mask_size = self.params.tlwe_params.mask_size
        output_polynomials = mask_size + 1
        polynomial_degree = self.params.tlwe_params.polynomial_degree
        result_shape = tuple(result_shape)
        batch_len = _product(result_shape)
        key_coeffs = self._full_key_coeffs(
            bootstrap_key,
            output_polynomials,
            self.params.decomp_length,
            polynomial_degree)
        steps = key_coeffs.shape[0]
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        primitives = self._get_primitives()

        with self._workspace_lock:
            with self._workspace_submission(self._use_monolithic_blind_rotate, batch_len, steps):
                workspace_factory = (
                    self._blind_rotate_workspace_on_device
                    if self._use_monolithic_blind_rotate
                    else self._workspace_on_device)
                workspaces = (
                    workspace_factory(batch_len, slot=0, power_count=steps),
                    workspace_factory(batch_len, slot=1, power_count=steps),
                    )
                coop_counters = workspaces[0].coop_barrier_counter
                with _profile_stage('fused_gate_phases_init_accum', launches=1):
                    try:
                        primitives.fused_gate_phases_init_accum(
                            workspaces[0].accum_view,
                            workspaces[0].powers,
                            workspaces[1].powers,
                            source0_a,
                            source0_b,
                            source1_a,
                            source1_b,
                            result_shape=result_shape,
                            gate_constant=int(gate_constant),
                            coefficients=coefficients,
                            mu=int(mu),
                            mux_else=mux_else,
                            coop_counters=coop_counters,
                            stream_ptr=stream_ptr)
                    except ValueError:
                        return False
                if batch_len == 0:
                    return True

                if extract_target is not None:
                    extract_out = self._contiguous_extract_target(
                        extract_target, batch_len, mask_size, polynomial_degree)
                    extract_to_workspace = False
                else:
                    extract_out = (workspaces[0].extracted_a, workspaces[0].extracted_b)
                    extract_to_workspace = True

                final_workspace = self._rotate_key(
                    workspaces,
                    bootstrap_key,
                    key_coeffs,
                    steps,
                    batch_len,
                    counters_cleared=(coop_counters is not None),
                    extract_out=extract_out,
                    extract_to_workspace=extract_to_workspace,
                    stream_ptr=stream_ptr)
                self._finish_extracted_rotation(
                    final_workspace, workspaces, result_shape, batch_len,
                    mask_size, polynomial_degree, stream_ptr,
                    extract_target, extract_out, _consume_extracted)
        return True

    @_with_device
    def blind_rotate_from_lwe(
            self,
            source_a,
            source_b,
            bootstrap_key: NvidiaTransformedTGswSampleArray,
            *,
            mu=None,
            test_vectors=None,
            lut_indices=None,
            extract_target=None,
            _consume_extracted=None):
        """Fused single-input modulus-switch/accum init, blind rotation, and direct extraction."""
        self._require_open()
        mask_size = self.params.tlwe_params.mask_size
        output_polynomials = mask_size + 1
        polynomial_degree = self.params.tlwe_params.polynomial_degree
        batch_shape = (
            source_b.shape if type(source_b) is cupy.ndarray
            else cupy.asarray(source_b).shape)
        batch_len = _product(batch_shape)
        key_coeffs = self._full_key_coeffs(
            bootstrap_key,
            output_polynomials,
            self.params.decomp_length,
            polynomial_degree)
        steps = key_coeffs.shape[0]
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        primitives = self._get_primitives()

        with self._workspace_lock:
            with self._workspace_submission(self._use_monolithic_blind_rotate, batch_len, steps):
                workspace_factory = (
                    self._blind_rotate_workspace_on_device
                    if self._use_monolithic_blind_rotate
                    else self._workspace_on_device)
                workspaces = (
                    workspace_factory(batch_len, slot=0, power_count=steps),
                    workspace_factory(batch_len, slot=1, power_count=steps),
                    )
                coop_counters = workspaces[0].coop_barrier_counter
                if test_vectors is None:
                    with _profile_stage('modulus_switch_init_accum', launches=1):
                        primitives.modulus_switch_init_accum(
                            workspaces[0].accum_view,
                            workspaces[0].powers,
                            workspaces[1].powers,
                            source_a,
                            source_b,
                            mu=int(mu),
                            coop_counters=coop_counters,
                            stream_ptr=stream_ptr)
                else:
                    tv_arr = cupy.asarray(test_vectors, dtype=cupy.int32)
                    if tv_arr.ndim > 2:
                        if lut_indices is not None:
                            raise ValueError("test_vectors with lut_indices must be 1D or 2D")
                        if tv_arr.shape[:-1] != batch_shape or tv_arr.shape[-1] != polynomial_degree:
                            raise ValueError(
                                f"Expected test_vectors shape {batch_shape + (polynomial_degree,)}, "
                                f"got {tv_arr.shape}")
                        tv_arr = tv_arr.reshape(batch_len, polynomial_degree)
                    with _profile_stage('modulus_switch_init_accum_lut', launches=1):
                        primitives.modulus_switch_init_accum_lut(
                            workspaces[0].accum_view,
                            workspaces[0].powers,
                            workspaces[1].powers,
                            source_a,
                            source_b,
                            tv_arr,
                            lut_indices=lut_indices,
                            coop_counters=coop_counters,
                            stream_ptr=stream_ptr)
                if batch_len == 0:
                    return None

                if extract_target is not None:
                    extract_out = self._contiguous_extract_target(
                        extract_target, batch_len, mask_size, polynomial_degree)
                    extract_to_workspace = False
                else:
                    extract_out = (workspaces[0].extracted_a, workspaces[0].extracted_b)
                    extract_to_workspace = True

                final_workspace = self._rotate_key(
                    workspaces,
                    bootstrap_key,
                    key_coeffs,
                    steps,
                    batch_len,
                    counters_cleared=(coop_counters is not None),
                    extract_out=extract_out,
                    extract_to_workspace=extract_to_workspace,
                    stream_ptr=stream_ptr)
                return self._finish_extracted_rotation(
                    final_workspace, workspaces, batch_shape, batch_len,
                    mask_size, polynomial_degree, stream_ptr,
                    extract_target, extract_out, _consume_extracted)
