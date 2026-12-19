from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache, wraps

import numpy

from .._env import env_flag_enabled
from ._driver import (
    NULL_PTR,
    cached_kernel_compiler,
    compile_module as _compile_module,
    launch_1d as _launch_1d,
    launch_blockwise as _launch_blockwise,
    )
from .naf import NAF_SOURCE
from .profiling import stage as _profile_stage
from .runtime import NvidiaRuntime, ensure_cuda_path
from .streams import device_context

ensure_cuda_path()

import cupy


_BLOCK_SIZE = 256
_ZERO_LL4 = (ctypes.c_int64 * 4)(0, 0, 0, 0)

_KEYSWITCH_BATCH_BLOCK_OUT = 128
_KEYSWITCH_BATCH_TARGET_BLOCKS = 64
_KEYSWITCH_BATCH_SMEM_BUDGET = 4096
_FUSED_GATE_MAX_NDIM = 8

_KERNEL_SOURCE = r"""
__device__ inline long long shape_dim(longlong4 lo, longlong4 hi, int dim)
{
    switch (dim)
    {
        case 0: return lo.x;
        case 1: return lo.y;
        case 2: return lo.z;
        case 3: return lo.w;
        case 4: return hi.x;
        case 5: return hi.y;
        case 6: return hi.z;
        default: return hi.w;
    }
}

__device__ __forceinline__ long long warp_reduce_sum_i64(long long val)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ unsigned int warp_reduce_sum_u32(unsigned int val)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_sum_f32(float val)
{
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
    {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ long long block_reduce_sum_i64_smem(long long val, long long *sh_warp)
{
    int lane = (int)(threadIdx.x & 31u);
    int warp = (int)(threadIdx.x >> 5);
    int num_warps = ((int)blockDim.x + 31) >> 5;
    val = warp_reduce_sum_i64(val);
    if (lane == 0)
    {
        sh_warp[warp] = val;
    }
    __syncthreads();
    long long total = 0LL;
    if (warp == 0)
    {
        total = (lane < num_warps) ? sh_warp[lane] : 0LL;
        total = warp_reduce_sum_i64(total);
    }
    return total;
}

__device__ __forceinline__ long long block_reduce_sum_i64(long long val)
{
    __shared__ long long sh_warp[32];
    return block_reduce_sum_i64_smem(val, sh_warp);
}

""" + NAF_SOURCE + r"""
extern "C" __global__ void fused_gate_phases(
        int *__restrict__ bara,
        int *__restrict__ barb,
        const int *__restrict__ source0_a,
        const int *__restrict__ source0_b,
        const int *__restrict__ source1_a,
        const int *__restrict__ source1_b,
        long long lanes_per_branch,
        int lwe_size,
        int gate_constant,
        int coefficient0,
        int coefficient1,
        unsigned int half_interval,
        unsigned int interval,
        int interval_log2,
        longlong4 result_shape_lo,
        longlong4 result_shape_hi,
        longlong4 source0_shape_lo,
        longlong4 source0_shape_hi,
        longlong4 source1_shape_lo,
        longlong4 source1_shape_hi,
        const int *__restrict__ mux_else_a,
        const int *__restrict__ mux_else_b,
        longlong4 mux_else_shape_lo,
        longlong4 mux_else_shape_hi)
{
    long long batch_idx = (long long)blockIdx.x;
    long long lane = batch_idx;
    if (lane >= lanes_per_branch)
    {
        // The second MUX branch uses -selector and the else operand.
        lane -= lanes_per_branch;
        coefficient0 = -coefficient0;
        source1_a = mux_else_a;
        source1_b = mux_else_b;
        source1_shape_lo = mux_else_shape_lo;
        source1_shape_hi = mux_else_shape_hi;
    }

    __shared__ long long sh_src_idx[2];
    if (threadIdx.x == 0)
    {
        long long remaining = lane;
        long long source0_idx = 0;
        long long source1_idx = 0;
        long long source0_stride = 1;
        long long source1_stride = 1;
        for (int dim = 7; dim >= 0; --dim)
        {
            long long result_dim = shape_dim(result_shape_lo, result_shape_hi, dim);
            long long coord = remaining % result_dim;
            remaining /= result_dim;
            long long source0_dim = shape_dim(source0_shape_lo, source0_shape_hi, dim);
            long long source1_dim = shape_dim(source1_shape_lo, source1_shape_hi, dim);
            source0_idx += (source0_dim == 1 ? 0 : coord) * source0_stride;
            source1_idx += (source1_dim == 1 ? 0 : coord) * source1_stride;
            source0_stride *= source0_dim;
            source1_stride *= source1_dim;
        }
        sh_src_idx[0] = source0_idx;
        sh_src_idx[1] = source1_idx;
    }
    __syncthreads();

    long long source0_idx = sh_src_idx[0];
    long long source1_idx = sh_src_idx[1];
    const int *s0_row = source0_a + source0_idx * (long long)lwe_size;
    const int *s1_row = source1_a + source1_idx * (long long)lwe_size;
    int *out_row = bara + batch_idx * (long long)lwe_size;
    unsigned int interval_mask = interval - 1u;

    long long local_e_sum = 0LL;
    for (int coeff_idx = (int)threadIdx.x; coeff_idx < lwe_size; coeff_idx += (int)blockDim.x)
    {
        unsigned int value =
            (unsigned int)coefficient0 * (unsigned int)s0_row[coeff_idx]
            + (unsigned int)coefficient1 * (unsigned int)s1_row[coeff_idx];
        unsigned int shifted = value + half_interval;
        out_row[coeff_idx] = (int)(shifted >> interval_log2);
        unsigned int rem = shifted & interval_mask;
        local_e_sum += (long long)rem - (long long)half_interval;
    }

    long long total_e = block_reduce_sum_i64(local_e_sum);
    if (threadIdx.x == 0)
    {
        unsigned int b_val = (unsigned int)gate_constant
            + (unsigned int)coefficient0 * (unsigned int)source0_b[source0_idx]
            + (unsigned int)coefficient1 * (unsigned int)source1_b[source1_idx];
        unsigned long long num = (
            ((unsigned long long)b_val << 1)
            - (unsigned long long)total_e
            + (unsigned long long)interval) & 0x1FFFFFFFFULL;
        barb[batch_idx] = (int)(num >> (interval_log2 + 1));
    }
}

extern "C" __global__ void modulus_switch_phases(
        int *__restrict__ bara,
        int *__restrict__ barb,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        long long batch_len,
        int lwe_size,
        unsigned int half_interval,
        unsigned int interval,
        int interval_log2)
{
    long long batch_idx = (long long)blockIdx.x;
    if (batch_idx >= batch_len)
    {
        return;
    }

    const int *src_row = source_a + batch_idx * (long long)lwe_size;
    int *out_row = bara + batch_idx * (long long)lwe_size;
    unsigned int interval_mask = interval - 1u;

    long long local_e_sum = 0LL;
    for (int coeff_idx = (int)threadIdx.x; coeff_idx < lwe_size; coeff_idx += (int)blockDim.x)
    {
        unsigned int shifted = (unsigned int)src_row[coeff_idx] + half_interval;
        out_row[coeff_idx] = (int)(shifted >> interval_log2);
        unsigned int rem = shifted & interval_mask;
        local_e_sum += (long long)rem - (long long)half_interval;
    }

    long long total_e = block_reduce_sum_i64(local_e_sum);
    if (threadIdx.x == 0)
    {
        unsigned int b_val = (unsigned int)source_b[batch_idx];
        unsigned long long num = (
            ((unsigned long long)b_val << 1)
            - (unsigned long long)total_e
            + (unsigned long long)interval) & 0x1FFFFFFFFULL;
        barb[batch_idx] = (int)(num >> (interval_log2 + 1));
    }
}

extern "C" __global__ void init_blind_rotate_accumulator(
        int *__restrict__ accum,
        int *__restrict__ powers0,
        int *__restrict__ powers1,
        const int *__restrict__ bara,
        const int *__restrict__ barb,
        int mu,
        int batch_len,
        int power_count,
        int output_polynomials,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int accum_total = batch_len * output_polynomials * degree;
    if (idx < accum_total)
    {
        int coeff_idx = idx % degree;
        int poly_idx = (idx / degree) % output_polynomials;
        int batch_idx = idx / (output_polynomials * degree);
        if (poly_idx + 1 < output_polynomials)
        {
            accum[idx] = 0;
        }
        else
        {
            int mod = degree << 1;
            int power = (mod - (barb[batch_idx] & (mod - 1))) & (mod - 1);
            bool negate = power < degree ? coeff_idx < power : coeff_idx >= power - degree;
            accum[idx] = negate ? (int)(0u - (unsigned int)mu) : mu;
        }
    }

    int powers_total = batch_len * power_count;
    if (idx < powers_total)
    {
        int value = bara[idx];
        powers0[idx] = value;
        powers1[idx] = value;
    }
}

extern "C" __global__ void init_blind_rotate_accumulator_lut(
        int *__restrict__ accum,
        int *__restrict__ powers0,
        int *__restrict__ powers1,
        const int *__restrict__ bara,
        const int *__restrict__ barb,
        const int *__restrict__ test_vectors,
        const int *__restrict__ lut_indices,
        int lut_stride,
        int batch_len,
        int power_count,
        int output_polynomials,
        int degree,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int accum_total = batch_len * output_polynomials * degree;
    if (idx < accum_total)
    {
        int coeff_idx = idx % degree;
        int poly_idx = (idx / degree) % output_polynomials;
        int batch_idx = idx / (output_polynomials * degree);
        if (poly_idx + 1 < output_polynomials)
        {
            accum[idx] = 0;
        }
        else
        {
            int mod = degree << 1;
            int b_mod = barb[batch_idx] & (mod - 1);
            int power = (mod - b_mod) & (mod - 1);
            size_t lut_offset = lut_indices != nullptr
                ? (size_t)lut_indices[batch_idx] * (size_t)degree
                : (size_t)batch_idx * (size_t)lut_stride;
            const int *lut = test_vectors + lut_offset;
            unsigned int value;
            if (power < degree)
            {
                if (coeff_idx < power)
                {
                    value = 0u - (unsigned int)lut[degree - power + coeff_idx];
                }
                else
                {
                    value = (unsigned int)lut[coeff_idx - power];
                }
            }
            else
            {
                int shifted = power - degree;
                if (coeff_idx < shifted)
                {
                    value = (unsigned int)lut[degree - shifted + coeff_idx];
                }
                else
                {
                    value = 0u - (unsigned int)lut[coeff_idx - shifted];
                }
            }
            accum[idx] = (int)value;
        }
    }

    int powers_total = batch_len * power_count;
    if (idx < powers_total)
    {
        int value = bara[idx];
        powers0[idx] = value;
        powers1[idx] = value;
    }
}

extern "C" __global__ void fused_gate_phases_init_accum(
        int *__restrict__ accum,
        int *__restrict__ powers0,
        int *__restrict__ powers1,
        unsigned int *__restrict__ coop_counters,
        int coop_counter_words,
        const int *__restrict__ source0_a,
        const int *__restrict__ source0_b,
        const int *__restrict__ source1_a,
        const int *__restrict__ source1_b,
        long long batch_len,
        long long lanes_per_branch,
        int lwe_size,
        int output_polynomials,
        int degree,
        int mu,
        int gate_constant,
        int coefficient0,
        int coefficient1,
        unsigned int half_interval,
        unsigned int interval,
        int interval_log2,
        int broadcast_needed,
        longlong4 result_shape_lo,
        longlong4 result_shape_hi,
        longlong4 source0_shape_lo,
        longlong4 source0_shape_hi,
        longlong4 source1_shape_lo,
        longlong4 source1_shape_hi,
        const int *__restrict__ mux_else_a,
        const int *__restrict__ mux_else_b,
        longlong4 mux_else_shape_lo,
        longlong4 mux_else_shape_hi)
{
    long long batch_idx = (long long)blockIdx.x;
    if (batch_idx >= batch_len)
    {
        return;
    }

    long long lane = batch_idx;
    if (lane >= lanes_per_branch)
    {
        // The second MUX branch uses -selector and the else operand.
        lane -= lanes_per_branch;
        coefficient0 = -coefficient0;
        source1_a = mux_else_a;
        source1_b = mux_else_b;
        source1_shape_lo = mux_else_shape_lo;
        source1_shape_hi = mux_else_shape_hi;
    }

    long long source0_idx = lane;
    long long source1_idx = lane;
    if (broadcast_needed != 0)
    {
        __shared__ long long sh_src_idx[2];
        if (threadIdx.x == 0)
        {
            long long remaining = lane;
            long long s0 = 0;
            long long s1 = 0;
            long long s0_stride = 1;
            long long s1_stride = 1;
            for (int dim = 7; dim >= 0; --dim)
            {
                long long result_dim = shape_dim(result_shape_lo, result_shape_hi, dim);
                long long coord = remaining % result_dim;
                remaining /= result_dim;
                long long source0_dim = shape_dim(source0_shape_lo, source0_shape_hi, dim);
                long long source1_dim = shape_dim(source1_shape_lo, source1_shape_hi, dim);
                s0 += (source0_dim == 1 ? 0 : coord) * s0_stride;
                s1 += (source1_dim == 1 ? 0 : coord) * s1_stride;
                s0_stride *= source0_dim;
                s1_stride *= source1_dim;
            }
            sh_src_idx[0] = s0;
            sh_src_idx[1] = s1;
        }
        __syncthreads();
        source0_idx = sh_src_idx[0];
        source1_idx = sh_src_idx[1];
    }

    const int *s0_row = source0_a + source0_idx * (long long)lwe_size;
    const int *s1_row = source1_a + source1_idx * (long long)lwe_size;
    int *p0_row = powers0 + batch_idx * (long long)lwe_size;
    int *p1_row = (powers1 != nullptr) ? (powers1 + batch_idx * (long long)lwe_size) : nullptr;
    unsigned int interval_mask = interval - 1u;

    long long local_e_sum = 0LL;
    for (int coeff_idx = (int)threadIdx.x; coeff_idx < lwe_size; coeff_idx += (int)blockDim.x)
    {
        unsigned int value =
            (unsigned int)coefficient0 * (unsigned int)s0_row[coeff_idx]
            + (unsigned int)coefficient1 * (unsigned int)s1_row[coeff_idx];
        unsigned int shifted = value + half_interval;
        int bara_val = (int)(shifted >> interval_log2);
        p0_row[coeff_idx] = bara_val;
        if (p1_row != nullptr)
        {
            p1_row[coeff_idx] = bara_val;
        }
        unsigned int rem = shifted & interval_mask;
        local_e_sum += (long long)rem - (long long)half_interval;
    }

    int *accum_row = accum + batch_idx * (long long)(output_polynomials * degree);
    for (int poly_idx = 0; poly_idx + 1 < output_polynomials; ++poly_idx)
    {
        int *mask_row = accum_row + (long long)poly_idx * (long long)degree;
        for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
        {
            mask_row[c] = 0;
        }
    }
    if (coop_counters != nullptr)
    {
        unsigned int *c_row = coop_counters + batch_idx * (long long)coop_counter_words;
        for (int c = (int)threadIdx.x; c < coop_counter_words; c += (int)blockDim.x)
        {
            c_row[c] = 0u;
        }
    }

    __shared__ int sh_barb;
    long long total_e = block_reduce_sum_i64(local_e_sum);
    if (threadIdx.x == 0)
    {
        unsigned int b_val = (unsigned int)gate_constant
            + (unsigned int)coefficient0 * (unsigned int)source0_b[source0_idx]
            + (unsigned int)coefficient1 * (unsigned int)source1_b[source1_idx];
        unsigned long long num = (
            ((unsigned long long)b_val << 1)
            - (unsigned long long)total_e
            + (unsigned long long)interval) & 0x1FFFFFFFFULL;
        sh_barb = (int)(num >> (interval_log2 + 1));
    }
    __syncthreads();

    int power = ((degree << 1) - sh_barb) % (degree << 1);
    int neg_mu = (int)(0u - (unsigned int)mu);
    int *body_row = accum_row + (long long)(output_polynomials - 1) * (long long)degree;
    for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
    {
        bool negate = (power < degree) ? (c < power) : (c >= power - degree);
        body_row[c] = negate ? neg_mu : mu;
    }
}

extern "C" __global__ void modulus_switch_init_accum(
        int *__restrict__ accum,
        int *__restrict__ powers0,
        int *__restrict__ powers1,
        unsigned int *__restrict__ coop_counters,
        int coop_counter_words,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        long long batch_len,
        int lwe_size,
        int output_polynomials,
        int degree,
        int mu,
        unsigned int half_interval,
        unsigned int interval,
        int interval_log2)
{
    long long batch_idx = (long long)blockIdx.x;
    if (batch_idx >= batch_len)
    {
        return;
    }

    const int *src_row = source_a + batch_idx * (long long)lwe_size;
    int *p0_row = powers0 + batch_idx * (long long)lwe_size;
    int *p1_row = (powers1 != nullptr) ? (powers1 + batch_idx * (long long)lwe_size) : nullptr;
    unsigned int interval_mask = interval - 1u;

    long long local_e_sum = 0LL;
    for (int coeff_idx = (int)threadIdx.x; coeff_idx < lwe_size; coeff_idx += (int)blockDim.x)
    {
        unsigned int shifted = (unsigned int)src_row[coeff_idx] + half_interval;
        int bara_val = (int)(shifted >> interval_log2);
        p0_row[coeff_idx] = bara_val;
        if (p1_row != nullptr)
        {
            p1_row[coeff_idx] = bara_val;
        }
        unsigned int rem = shifted & interval_mask;
        local_e_sum += (long long)rem - (long long)half_interval;
    }

    int *accum_row = accum + batch_idx * (long long)(output_polynomials * degree);
    for (int poly_idx = 0; poly_idx + 1 < output_polynomials; ++poly_idx)
    {
        int *mask_row = accum_row + (long long)poly_idx * (long long)degree;
        for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
        {
            mask_row[c] = 0;
        }
    }
    if (coop_counters != nullptr)
    {
        unsigned int *c_row = coop_counters + batch_idx * (long long)coop_counter_words;
        for (int c = (int)threadIdx.x; c < coop_counter_words; c += (int)blockDim.x)
        {
            c_row[c] = 0u;
        }
    }

    __shared__ int sh_barb;
    long long total_e = block_reduce_sum_i64(local_e_sum);
    if (threadIdx.x == 0)
    {
        unsigned int b_val = (unsigned int)source_b[batch_idx];
        unsigned long long num = (
            ((unsigned long long)b_val << 1)
            - (unsigned long long)total_e
            + (unsigned long long)interval) & 0x1FFFFFFFFULL;
        sh_barb = (int)(num >> (interval_log2 + 1));
    }
    __syncthreads();

    int power = ((degree << 1) - sh_barb) % (degree << 1);
    int neg_mu = (int)(0u - (unsigned int)mu);
    int *body_row = accum_row + (long long)(output_polynomials - 1) * (long long)degree;
    for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
    {
        bool negate = (power < degree) ? (c < power) : (c >= power - degree);
        body_row[c] = negate ? neg_mu : mu;
    }
}

extern "C" __global__ void modulus_switch_init_accum_lut(
        int *__restrict__ accum,
        int *__restrict__ powers0,
        int *__restrict__ powers1,
        unsigned int *__restrict__ coop_counters,
        int coop_counter_words,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        const int *__restrict__ test_vectors,
        const int *__restrict__ lut_indices,
        int lut_stride,
        long long batch_len,
        int lwe_size,
        int output_polynomials,
        int degree,
        unsigned int half_interval,
        unsigned int interval,
        int interval_log2)
{
    long long batch_idx = (long long)blockIdx.x;
    if (batch_idx >= batch_len)
    {
        return;
    }

    const int *src_row = source_a + batch_idx * (long long)lwe_size;
    int *p0_row = powers0 + batch_idx * (long long)lwe_size;
    int *p1_row = (powers1 != nullptr) ? (powers1 + batch_idx * (long long)lwe_size) : nullptr;
    unsigned int interval_mask = interval - 1u;

    long long local_e_sum = 0LL;
    for (int coeff_idx = (int)threadIdx.x; coeff_idx < lwe_size; coeff_idx += (int)blockDim.x)
    {
        unsigned int shifted = (unsigned int)src_row[coeff_idx] + half_interval;
        int bara_val = (int)(shifted >> interval_log2);
        p0_row[coeff_idx] = bara_val;
        if (p1_row != nullptr)
        {
            p1_row[coeff_idx] = bara_val;
        }
        unsigned int rem = shifted & interval_mask;
        local_e_sum += (long long)rem - (long long)half_interval;
    }

    int *accum_row = accum + batch_idx * (long long)(output_polynomials * degree);
    for (int poly_idx = 0; poly_idx + 1 < output_polynomials; ++poly_idx)
    {
        int *mask_row = accum_row + (long long)poly_idx * (long long)degree;
        for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
        {
            mask_row[c] = 0;
        }
    }
    if (coop_counters != nullptr)
    {
        unsigned int *c_row = coop_counters + batch_idx * (long long)coop_counter_words;
        for (int c = (int)threadIdx.x; c < coop_counter_words; c += (int)blockDim.x)
        {
            c_row[c] = 0u;
        }
    }

    __shared__ int sh_barb;
    long long total_e = block_reduce_sum_i64(local_e_sum);
    if (threadIdx.x == 0)
    {
        unsigned int b_val = (unsigned int)source_b[batch_idx];
        unsigned long long num = (
            ((unsigned long long)b_val << 1)
            - (unsigned long long)total_e
            + (unsigned long long)interval) & 0x1FFFFFFFFULL;
        sh_barb = (int)(num >> (interval_log2 + 1));
    }
    __syncthreads();

    int mod = degree << 1;
    int b_mod = sh_barb & (mod - 1);
    int power = (mod - b_mod) & (mod - 1);
    size_t lut_offset = lut_indices != nullptr
        ? (size_t)lut_indices[batch_idx] * (size_t)degree
        : (size_t)batch_idx * (size_t)lut_stride;
    const int *lut = test_vectors + lut_offset;
    int *body_row = accum_row + (long long)(output_polynomials - 1) * (long long)degree;
    for (int c = (int)threadIdx.x; c < degree; c += (int)blockDim.x)
    {
        unsigned int value;
        if (power < degree)
        {
            if (c < power)
            {
                value = 0u - (unsigned int)lut[degree - power + c];
            }
            else
            {
                value = (unsigned int)lut[c - power];
            }
        }
        else
        {
            int shifted_p = power - degree;
            if (c < shifted_p)
            {
                value = (unsigned int)lut[degree - shifted_p + c];
            }
            else
            {
                value = 0u - (unsigned int)lut[c - shifted_p];
            }
        }
        body_row[c] = (int)value;
    }
}

extern "C" __global__ void extract_lwe_from_tlwe(
        int *__restrict__ result_a,
        int *__restrict__ result_b,
        const int *__restrict__ tlwe_a,
        long long batch_len,
        int mask_size,
        int degree)
{
    long long total = batch_len * (long long)mask_size * (long long)degree;
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx >= total)
    {
        return;
    }
    int c = (int)(idx % (long long)degree);
    long long poly_linear = idx / (long long)degree;
    int m = (int)(poly_linear % (long long)mask_size);
    long long b = poly_linear / (long long)mask_size;
    long long tlwe_base = (b * (long long)(mask_size + 1) + (long long)m) * (long long)degree;
    if (c == 0)
    {
        result_a[idx] = tlwe_a[tlwe_base];
        if (m == 0)
        {
            result_b[b] = tlwe_a[(b * (long long)(mask_size + 1) + (long long)mask_size) * (long long)degree];
        }
    }
    else
    {
        result_a[idx] = (int)(0u - (unsigned int)tlwe_a[tlwe_base + (long long)(degree - c)]);
    }
}

extern "C" __global__ void lwe_keyswitch_init(
        unsigned int *__restrict__ result_a,
        unsigned int *__restrict__ result_b,
        float *__restrict__ result_cv,
        const int *__restrict__ source_b,
        long long total_a,
        long long batch_len)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx < total_a)
    {
        result_a[idx] = 0u;
    }
    if (idx < batch_len)
    {
        result_b[idx] = (unsigned int)source_b[idx];
        result_cv[idx] = 0.0f;
    }
}

extern "C" __global__ void combine_mux_lwe(
        int *__restrict__ ext_a,
        int *__restrict__ ext_b,
        int mux_const,
        long long total_in_a,
        long long batch_len)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx < total_in_a)
    {
        ext_a[idx] = (int)((unsigned int)ext_a[idx] + (unsigned int)ext_a[idx + total_in_a]);
    }
    if (idx < batch_len)
    {
        ext_b[idx] = (int)(
            (unsigned int)mux_const
            + (unsigned int)ext_b[idx]
            + (unsigned int)ext_b[idx + batch_len]);
    }
}

extern "C" __global__ void lwe_keyswitch_init_mux(
        unsigned int *__restrict__ result_a,
        unsigned int *__restrict__ result_b,
        float *__restrict__ result_cv,
        int *__restrict__ ext_a,
        const int *__restrict__ ext_b,
        int mux_const,
        long long total_out_a,
        long long total_in_a,
        long long batch_len)
{
    long long idx = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;
    if (idx < total_out_a)
    {
        result_a[idx] = 0u;
    }
    if (idx < total_in_a)
    {
        ext_a[idx] = (int)((unsigned int)ext_a[idx] + (unsigned int)ext_a[idx + total_in_a]);
    }
    if (idx < batch_len)
    {
        result_b[idx] =
            (unsigned int)mux_const
            + (unsigned int)ext_b[idx]
            + (unsigned int)ext_b[idx + batch_len];
        result_cv[idx] = 0.0f;
    }
}

// Centered-NAF binary-row keyswitch fallback (flat mode):
// key KS[j, k] = LWE_s(s'_j * 2^(31 - k)), digits d in {-1, 0, +1}, <= ceil(l/2) nonzero.
extern "C" __global__ void lwe_keyswitch_naf(
        int *result_a,
        int *result_b,
        float *result_cv,
        const int *__restrict__ ks_a,
        const int *__restrict__ ks_b,
        const float *__restrict__ ks_cv,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        int input_size,
        int output_size,
        int decomp_length,
        unsigned int round_offset,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int batch_idx = idx / output_size;
    int out_idx = idx - batch_idx * output_size;
    size_t out_stride = (size_t)output_size;

    unsigned int res_a = 0u;

    if (out_idx == 0)
    {
        unsigned int res_b = (unsigned int)source_b[batch_idx];
        float res_cv = 0.0f;
        long long r_sum = 0LL;
        unsigned int rem_mask = (round_offset << 1) - 1u;

        for (int j = 0; j < input_size; ++j)
        {
            unsigned int tmp = (unsigned int)source_a[(size_t)batch_idx * (size_t)input_size + (size_t)j] + round_offset;
            r_sum += ks_residual_i64(tmp, round_offset, rem_mask);
            unsigned int pos_a, neg_a;
            centered_naf_aligned(tmp, decomp_length, pos_a, neg_a);
            size_t row_base = (size_t)j * (size_t)decomp_length;
            for (int k = 0; k < decomp_length; ++k)
            {
                unsigned int p_bit = pos_a >> 31;
                unsigned int n_bit = neg_a >> 31;
                pos_a <<= 1;
                neg_a <<= 1;
                if (p_bit != 0u)
                {
                    size_t ks_base = row_base + (size_t)k;
                    res_a -= (unsigned int)ks_a[ks_base * out_stride];
                    res_b -= (unsigned int)ks_b[ks_base];
                    res_cv += ks_cv[ks_base];
                }
                else if (n_bit != 0u)
                {
                    size_t ks_base = row_base + (size_t)k;
                    res_a += (unsigned int)ks_a[ks_base * out_stride];
                    res_b += (unsigned int)ks_b[ks_base];
                    res_cv += ks_cv[ks_base];
                }
            }
        }

        res_b -= (unsigned int)round_half_even_div2(r_sum);

        result_a[idx] = (int)res_a;
        result_b[batch_idx] = (int)res_b;
        result_cv[batch_idx] = res_cv;
        return;
    }

    for (int j = 0; j < input_size; ++j)
    {
        unsigned int tmp = (unsigned int)source_a[(size_t)batch_idx * (size_t)input_size + (size_t)j] + round_offset;
        unsigned int pos_a, neg_a;
        centered_naf_aligned(tmp, decomp_length, pos_a, neg_a);
        size_t row_base = (size_t)j * (size_t)decomp_length;
        for (int k = 0; k < decomp_length; ++k)
        {
            unsigned int p_bit = pos_a >> 31;
            unsigned int n_bit = neg_a >> 31;
            pos_a <<= 1;
            neg_a <<= 1;
            if (p_bit != 0u)
            {
                size_t ks_index = (row_base + (size_t)k) * out_stride + (size_t)out_idx;
                res_a -= (unsigned int)ks_a[ks_index];
            }
            else if (n_bit != 0u)
            {
                size_t ks_index = (row_base + (size_t)k) * out_stride + (size_t)out_idx;
                res_a += (unsigned int)ks_a[ks_index];
            }
        }
    }

    result_a[idx] = (int)res_a;
}

// Compacted small-batch centered-NAF keyswitch (B_TILE in {1, 4}):
// Compacts nonzero rows in shared memory in strictly increasing row order with
// warp-uniform sign bits (b1: u16 (t<<1)|neg_bit; b4: u32 (t<<8)|(neg_mask4<<4)|pos_mask4)
// and streams ks_a via unrolled 128-bit coalesced loads (VEC4=1) or scalar loads (VEC4=0),
// accumulating directly with sign -d (add on d=-1, sub on d=+1).
template <int B_TILE, int VEC4>
__device__ __forceinline__ void lwe_keyswitch_naf_small_impl(
        unsigned int *__restrict__ result_a,
        unsigned int *__restrict__ result_b,
        float *__restrict__ result_cv,
        const int *__restrict__ ks_a,
        const int *__restrict__ ks_b,
        const float *__restrict__ ks_cv,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        int batch_len,
        int input_size,
        int output_size,
        int decomp_length,
        unsigned int round_offset,
        int tile_j,
        int num_tiles,
        int num_out_blocks,
        int num_batch_tiles,
        int chunk_j)
{
    extern __shared__ unsigned int sh_mem[];
    int *sh_warp_cnt = reinterpret_cast<int *>(sh_mem);
    unsigned int *sh_entries_u32 = sh_mem + 16;
    unsigned short *sh_entries_u16 = reinterpret_cast<unsigned short *>(sh_entries_u32);

    int bid = (int)blockIdx.x;
    int batch_tile_idx = bid % num_batch_tiles;
    int rem = bid / num_batch_tiles;
    int out_block_idx = rem % num_out_blocks;
    int tile_idx = rem / num_out_blocks;

    int b0 = batch_tile_idx * B_TILE;
    int b_count = min(B_TILE, batch_len - b0);
    if (b_count <= 0 || tile_idx >= num_tiles)
    {
        return;
    }

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int num_warps = (int)blockDim.x >> 5;

    unsigned int out_v4 = (unsigned int)(output_size >> 2);
    int col = out_block_idx * (int)blockDim.x + tid;
    bool active_out = VEC4 ? (col < (int)out_v4) : (col < output_size);

    int j0 = tile_idx * tile_j;
    int j_end = min(input_size, j0 + tile_j);

    uint4 acc[B_TILE];
    #pragma unroll
    for (int b = 0; b < B_TILE; ++b)
    {
        acc[b] = make_uint4(0u, 0u, 0u, 0u);
    }

    unsigned int local_b[B_TILE];
    float local_cv[B_TILE];
    #pragma unroll
    for (int b = 0; b < B_TILE; ++b)
    {
        local_b[b] = 0u;
        local_cv[b] = 0.0f;
    }

    const int4 *ks_a_v4 = reinterpret_cast<const int4 *>(ks_a);
    size_t out_stride = (size_t)output_size;

    for (int j_chunk = j0; j_chunk < j_end; j_chunk += chunk_j)
    {
        int jc_count = min(chunk_j, j_end - j_chunk);
        int chunk_rows = jc_count * decomp_length;

        // Phase 1: Order-preserving warp-ballot compaction of nonzero rows.
        int nz_count = 0;
        for (int t_base = 0; t_base < chunk_rows; t_base += (int)blockDim.x)
        {
            int t = t_base + tid;
            bool nz = false;
            unsigned int entry_val = 0u;

            if (t < chunk_rows)
            {
                int jc = t / decomp_length;
                int k = t - jc * decomp_length;
                int j = j_chunk + jc;
                int bit_shift = 31 - k;

                if constexpr (B_TILE == 1)
                {
                    unsigned int tmp =
                        (unsigned int)__ldg(source_a + (size_t)b0 * input_size + j)
                        + round_offset;
                    unsigned int pos_a, neg_a;
                    centered_naf_aligned(tmp, decomp_length, pos_a, neg_a);
                    unsigned int p_bit = (pos_a >> bit_shift) & 1u;
                    unsigned int n_bit = (neg_a >> bit_shift) & 1u;
                    nz = ((p_bit | n_bit) != 0u);
                    entry_val = ((unsigned int)t << 1) | n_bit;
                }
                else
                {
                    unsigned int pos_mask4 = 0u;
                    unsigned int neg_mask4 = 0u;
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        if (b < b_count)
                        {
                            unsigned int tmp =
                                (unsigned int)__ldg(source_a + (size_t)(b0 + b) * input_size + j)
                                + round_offset;
                            unsigned int pos_a, neg_a;
                            centered_naf_aligned(tmp, decomp_length, pos_a, neg_a);
                            pos_mask4 |= (((pos_a >> bit_shift) & 1u) << b);
                            neg_mask4 |= (((neg_a >> bit_shift) & 1u) << b);
                        }
                    }
                    nz = ((pos_mask4 | neg_mask4) != 0u);
                    entry_val = ((unsigned int)t << 8) | (neg_mask4 << 4) | pos_mask4;
                }
            }

            unsigned int ballot = __ballot_sync(0xffffffffu, nz);
            int warp_pos = __popc(ballot & ((1u << lane) - 1u));
            if (lane == 0)
            {
                sh_warp_cnt[warp] = __popc(ballot);
            }
            __syncthreads();

            int warp_off = 0;
            int wave_total = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w)
            {
                if (w < num_warps)
                {
                    int c = sh_warp_cnt[w];
                    if (w < warp)
                    {
                        warp_off += c;
                    }
                    wave_total += c;
                }
            }

            if (nz)
            {
                int pos = nz_count + warp_off + warp_pos;
                if constexpr (B_TILE == 1)
                {
                    sh_entries_u16[pos] = (unsigned short)entry_val;
                }
                else
                {
                    sh_entries_u32[pos] = entry_val;
                }
            }
            nz_count += wave_total;
            __syncthreads();
        }

        // Phase 2: Warp-uniform unrolled streaming over compacted nonzero rows.
        size_t row_base = (size_t)j_chunk * (size_t)decomp_length;
        if (active_out && nz_count > 0)
        {
            if constexpr (VEC4)
            {
                const int4 *ks_base = ks_a_v4 + row_base * (size_t)out_v4 + (size_t)col;
                if constexpr (B_TILE == 1)
                {
                    int i = 0;
                    for (; i + 3 < nz_count; i += 4)
                    {
                        unsigned int e0 = sh_entries_u16[i + 0];
                        unsigned int e1 = sh_entries_u16[i + 1];
                        unsigned int e2 = sh_entries_u16[i + 2];
                        unsigned int e3 = sh_entries_u16[i + 3];
                        int4 v0 = __ldg(ks_base + (size_t)(e0 >> 1) * (size_t)out_v4);
                        int4 v1 = __ldg(ks_base + (size_t)(e1 >> 1) * (size_t)out_v4);
                        int4 v2 = __ldg(ks_base + (size_t)(e2 >> 1) * (size_t)out_v4);
                        int4 v3 = __ldg(ks_base + (size_t)(e3 >> 1) * (size_t)out_v4);
                        if (e0 & 1u)
                        {
                            acc[0].x += (unsigned int)v0.x;
                            acc[0].y += (unsigned int)v0.y;
                            acc[0].z += (unsigned int)v0.z;
                            acc[0].w += (unsigned int)v0.w;
                        }
                        else
                        {
                            acc[0].x -= (unsigned int)v0.x;
                            acc[0].y -= (unsigned int)v0.y;
                            acc[0].z -= (unsigned int)v0.z;
                            acc[0].w -= (unsigned int)v0.w;
                        }
                        if (e1 & 1u)
                        {
                            acc[0].x += (unsigned int)v1.x;
                            acc[0].y += (unsigned int)v1.y;
                            acc[0].z += (unsigned int)v1.z;
                            acc[0].w += (unsigned int)v1.w;
                        }
                        else
                        {
                            acc[0].x -= (unsigned int)v1.x;
                            acc[0].y -= (unsigned int)v1.y;
                            acc[0].z -= (unsigned int)v1.z;
                            acc[0].w -= (unsigned int)v1.w;
                        }
                        if (e2 & 1u)
                        {
                            acc[0].x += (unsigned int)v2.x;
                            acc[0].y += (unsigned int)v2.y;
                            acc[0].z += (unsigned int)v2.z;
                            acc[0].w += (unsigned int)v2.w;
                        }
                        else
                        {
                            acc[0].x -= (unsigned int)v2.x;
                            acc[0].y -= (unsigned int)v2.y;
                            acc[0].z -= (unsigned int)v2.z;
                            acc[0].w -= (unsigned int)v2.w;
                        }
                        if (e3 & 1u)
                        {
                            acc[0].x += (unsigned int)v3.x;
                            acc[0].y += (unsigned int)v3.y;
                            acc[0].z += (unsigned int)v3.z;
                            acc[0].w += (unsigned int)v3.w;
                        }
                        else
                        {
                            acc[0].x -= (unsigned int)v3.x;
                            acc[0].y -= (unsigned int)v3.y;
                            acc[0].z -= (unsigned int)v3.z;
                            acc[0].w -= (unsigned int)v3.w;
                        }
                    }
                    for (; i < nz_count; ++i)
                    {
                        unsigned int e0 = sh_entries_u16[i];
                        int4 v0 = __ldg(ks_base + (size_t)(e0 >> 1) * (size_t)out_v4);
                        if (e0 & 1u)
                        {
                            acc[0].x += (unsigned int)v0.x;
                            acc[0].y += (unsigned int)v0.y;
                            acc[0].z += (unsigned int)v0.z;
                            acc[0].w += (unsigned int)v0.w;
                        }
                        else
                        {
                            acc[0].x -= (unsigned int)v0.x;
                            acc[0].y -= (unsigned int)v0.y;
                            acc[0].z -= (unsigned int)v0.z;
                            acc[0].w -= (unsigned int)v0.w;
                        }
                    }
                }
                else
                {
                    int i = 0;
                    for (; i + 1 < nz_count; i += 2)
                    {
                        unsigned int e0 = sh_entries_u32[i + 0];
                        unsigned int e1 = sh_entries_u32[i + 1];
                        int4 v0 = __ldg(ks_base + (size_t)(e0 >> 8) * (size_t)out_v4);
                        int4 v1 = __ldg(ks_base + (size_t)(e1 >> 8) * (size_t)out_v4);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                        {
                            if (e0 & (1u << (b + 4)))
                            {
                                acc[b].x += (unsigned int)v0.x;
                                acc[b].y += (unsigned int)v0.y;
                                acc[b].z += (unsigned int)v0.z;
                                acc[b].w += (unsigned int)v0.w;
                            }
                            else if (e0 & (1u << b))
                            {
                                acc[b].x -= (unsigned int)v0.x;
                                acc[b].y -= (unsigned int)v0.y;
                                acc[b].z -= (unsigned int)v0.z;
                                acc[b].w -= (unsigned int)v0.w;
                            }
                            if (e1 & (1u << (b + 4)))
                            {
                                acc[b].x += (unsigned int)v1.x;
                                acc[b].y += (unsigned int)v1.y;
                                acc[b].z += (unsigned int)v1.z;
                                acc[b].w += (unsigned int)v1.w;
                            }
                            else if (e1 & (1u << b))
                            {
                                acc[b].x -= (unsigned int)v1.x;
                                acc[b].y -= (unsigned int)v1.y;
                                acc[b].z -= (unsigned int)v1.z;
                                acc[b].w -= (unsigned int)v1.w;
                            }
                        }
                    }
                    for (; i < nz_count; ++i)
                    {
                        unsigned int e0 = sh_entries_u32[i];
                        int4 v0 = __ldg(ks_base + (size_t)(e0 >> 8) * (size_t)out_v4);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                        {
                            if (e0 & (1u << (b + 4)))
                            {
                                acc[b].x += (unsigned int)v0.x;
                                acc[b].y += (unsigned int)v0.y;
                                acc[b].z += (unsigned int)v0.z;
                                acc[b].w += (unsigned int)v0.w;
                            }
                            else if (e0 & (1u << b))
                            {
                                acc[b].x -= (unsigned int)v0.x;
                                acc[b].y -= (unsigned int)v0.y;
                                acc[b].z -= (unsigned int)v0.z;
                                acc[b].w -= (unsigned int)v0.w;
                            }
                        }
                    }
                }
            }
            else
            {
                const int *ks_base = ks_a + row_base * out_stride + (size_t)col;
                if constexpr (B_TILE == 1)
                {
                    for (int i = 0; i < nz_count; ++i)
                    {
                        unsigned int e0 = sh_entries_u16[i];
                        unsigned int kv = (unsigned int)__ldg(ks_base + (size_t)(e0 >> 1) * out_stride);
                        if (e0 & 1u)
                        {
                            acc[0].x += kv;
                        }
                        else
                        {
                            acc[0].x -= kv;
                        }
                    }
                }
                else
                {
                    for (int i = 0; i < nz_count; ++i)
                    {
                        unsigned int e0 = sh_entries_u32[i];
                        unsigned int kv = (unsigned int)__ldg(ks_base + (size_t)(e0 >> 8) * out_stride);
                        #pragma unroll
                        for (int b = 0; b < 4; ++b)
                        {
                            if (e0 & (1u << (b + 4)))
                            {
                                acc[b].x += kv;
                            }
                            else if (e0 & (1u << b))
                            {
                                acc[b].x -= kv;
                            }
                        }
                    }
                }
            }
        }

        // Parallel ks_b / ks_cv accumulation across all threads in out_block_idx == 0.
        if (out_block_idx == 0)
        {
            for (int i = tid; i < nz_count; i += (int)blockDim.x)
            {
                if constexpr (B_TILE == 1)
                {
                    unsigned int e0 = sh_entries_u16[i];
                    size_t kb_idx = row_base + (size_t)(e0 >> 1);
                    unsigned int kv_b = (unsigned int)__ldg(ks_b + kb_idx);
                    local_b[0] += (e0 & 1u) ? kv_b : (0u - kv_b);
                    local_cv[0] += __ldg(ks_cv + kb_idx);
                }
                else
                {
                    unsigned int e0 = sh_entries_u32[i];
                    size_t kb_idx = row_base + (size_t)(e0 >> 8);
                    unsigned int kv_b = (unsigned int)__ldg(ks_b + kb_idx);
                    float kv_cv = __ldg(ks_cv + kb_idx);
                    #pragma unroll
                    for (int b = 0; b < 4; ++b)
                    {
                        if (e0 & (1u << (b + 4)))
                        {
                            local_b[b] += kv_b;
                            local_cv[b] += kv_cv;
                        }
                        else if (e0 & (1u << b))
                        {
                            local_b[b] -= kv_b;
                            local_cv[b] += kv_cv;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write result_a (accumulator holds -sum(d * ks_a)).
    if (active_out)
    {
        if constexpr (VEC4)
        {
            int out_idx = col << 2;
            if (num_tiles == 1)
            {
                uint4 *res_v4 = reinterpret_cast<uint4 *>(result_a);
                #pragma unroll
                for (int b = 0; b < B_TILE; ++b)
                {
                    if (b < b_count)
                    {
                        res_v4[(size_t)(b0 + b) * (size_t)out_v4 + (size_t)col] = acc[b];
                    }
                }
            }
            else
            {
                #pragma unroll
                for (int b = 0; b < B_TILE; ++b)
                {
                    if (b < b_count)
                    {
                        unsigned int *dst = result_a + (size_t)(b0 + b) * out_stride + out_idx;
                        atomicAdd(dst + 0, acc[b].x);
                        atomicAdd(dst + 1, acc[b].y);
                        atomicAdd(dst + 2, acc[b].z);
                        atomicAdd(dst + 3, acc[b].w);
                    }
                }
            }
        }
        else
        {
            if (num_tiles == 1)
            {
                #pragma unroll
                for (int b = 0; b < B_TILE; ++b)
                {
                    if (b < b_count)
                    {
                        result_a[(size_t)(b0 + b) * out_stride + col] = acc[b].x;
                    }
                }
            }
            else
            {
                #pragma unroll
                for (int b = 0; b < B_TILE; ++b)
                {
                    if (b < b_count)
                    {
                        unsigned int *dst = result_a + (size_t)(b0 + b) * out_stride + col;
                        atomicAdd(dst, acc[b].x);
                    }
                }
            }
        }
    }

    // Parallel block reduction for ks_b, ks_cv, and mean compensation.
    if (out_block_idx == 0)
    {
        unsigned int *sh_red_u32 = sh_mem;
        float *sh_red_f32 = reinterpret_cast<float *>(sh_mem + 32);
        unsigned int *sh_tot_u32 = sh_mem + 64;
        float *sh_tot_f32 = reinterpret_cast<float *>(sh_mem + 68);
        long long *sh_red_i64 = reinterpret_cast<long long *>(sh_mem + 72);

        #pragma unroll
        for (int b = 0; b < B_TILE; ++b)
        {
            unsigned int sb = warp_reduce_sum_u32(local_b[b]);
            float scv = warp_reduce_sum_f32(local_cv[b]);
            if (lane == 0)
            {
                sh_red_u32[b * 8 + warp] = sb;
                sh_red_f32[b * 8 + warp] = scv;
            }
        }
        __syncthreads();

        if (warp == 0)
        {
            for (int b = 0; b < b_count; ++b)
            {
                unsigned int tb = (lane < num_warps) ? sh_red_u32[b * 8 + lane] : 0u;
                float tcv = (lane < num_warps) ? sh_red_f32[b * 8 + lane] : 0.0f;
                tb = warp_reduce_sum_u32(tb);
                tcv = warp_reduce_sum_f32(tcv);
                if (lane == 0)
                {
                    sh_tot_u32[b] = tb;
                    sh_tot_f32[b] = tcv;
                }
            }
        }
        __syncthreads();

        unsigned int rem_mask = (round_offset << 1) - 1u;
        for (int b = 0; b < b_count; ++b)
        {
            long long tot_r = 0LL;
            if (num_tiles == 1 || tile_idx == 0)
            {
                const int *src_row = source_a + (size_t)(b0 + b) * input_size;
                long long lr = 0LL;
                for (int j = tid; j < input_size; j += (int)blockDim.x)
                {
                    unsigned int tmp = (unsigned int)__ldg(src_row + j) + round_offset;
                    lr += ks_residual_i64(tmp, round_offset, rem_mask);
                }
                tot_r = block_reduce_sum_i64_smem(lr, sh_red_i64);
            }
            if (tid == 0)
            {
                unsigned int tot_b = sh_tot_u32[b];
                float tot_cv = sh_tot_f32[b];
                unsigned int delta = (num_tiles == 1 || tile_idx == 0)
                    ? (unsigned int)round_half_even_div2(tot_r)
                    : 0u;
                if (num_tiles == 1)
                {
                    unsigned int sb0 = (unsigned int)__ldg(source_b + b0 + b);
                    result_b[b0 + b] = sb0 + tot_b - delta;
                    result_cv[b0 + b] = tot_cv;
                }
                else
                {
                    atomicAdd(result_b + b0 + b, tot_b - delta);
                    atomicAdd(result_cv + b0 + b, tot_cv);
                }
            }
            __syncthreads();
        }
    }
}

// Warp-broadcast shared-memory tiled GEMM centered-NAF keyswitch (B_TILE in {8, 16, 32}):
// 128 threads cooperatively load TK=8 rows x 128 outputs of ks_a via 128-bit
// coalesced loads into 4 KiB shared memory (with 1-stage register software prefetch
// when PREFETCH=1), then each lane owns one batch item and B_TILE outputs read via
// conflict-free LDS.128 broadcasts. Branchless multiply by du = -d in {-1, 0, +1}
// avoids divergent +/- branches across batch lanes.
template <int B_TILE, int VEC4, int PREFETCH>
__device__ __forceinline__ void lwe_keyswitch_naf_gemm_impl(
        unsigned int *__restrict__ result_a,
        unsigned int *__restrict__ result_b,
        float *__restrict__ result_cv,
        const int *__restrict__ ks_a,
        const int *__restrict__ ks_b,
        const float *__restrict__ ks_cv,
        const int *__restrict__ source_a,
        const int *__restrict__ source_b,
        int batch_len,
        int input_size,
        int output_size,
        int decomp_length,
        unsigned int round_offset,
        int tile_j,
        int num_tiles,
        int num_out_blocks,
        int num_batch_tiles)
{
    constexpr int TK = 8;
    constexpr int BLOCK_OUT = 128;
    constexpr int OUT_PER_LANE = B_TILE;

    __shared__ int4 sh_K_v4[TK][32];
    __shared__ unsigned int sh_kb[TK];
    __shared__ float sh_kcv[TK];

    int bid = (int)blockIdx.x;
    int batch_tile_idx = bid % num_batch_tiles;
    int rem = bid / num_batch_tiles;
    int out_block_idx = rem % num_out_blocks;
    int tile_idx = rem / num_out_blocks;

    int b0 = batch_tile_idx * B_TILE;
    int b_count = min(B_TILE, batch_len - b0);
    if (b_count <= 0 || tile_idx >= num_tiles)
    {
        return;
    }

    int tid = (int)threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    int lb = lane & (B_TILE - 1);
    int grp = lane / B_TILE;
    int lane_out_v4 = warp * 8 + grp * (OUT_PER_LANE >> 2);

    int out0 = out_block_idx * BLOCK_OUT;
    int out0_v4 = out0 >> 2;
    int out_v4 = output_size >> 2;

    int j0 = tile_idx * tile_j;
    int j_end = min(input_size, j0 + tile_j);
    int r0 = j0 * decomp_length;
    int r_end = j_end * decomp_length;

    unsigned int acc[OUT_PER_LANE];
    #pragma unroll
    for (int o = 0; o < OUT_PER_LANE; ++o)
    {
        acc[o] = 0u;
    }

    unsigned int acc_b = 0u;
    float acc_cv = 0.0f;
    long long r_sum_local = 0LL;
    unsigned int rem_mask = (round_offset << 1) - 1u;
    bool track_b = (out_block_idx == 0 && warp == 0 && grp == 0 && lb < b_count);

    int j = j0;
    int k = 0;
    unsigned int cur = 0u;
    unsigned int cur_neg = 0u;
    const int *src_ptr = source_a + (size_t)(b0 + lb) * input_size;
    if (lb < b_count && j < j_end)
    {
        unsigned int tmp = (unsigned int)__ldg(src_ptr + j) + round_offset;
        if (track_b && num_tiles == 1)
        {
            r_sum_local += ks_residual_i64(tmp, round_offset, rem_mask);
        }
        centered_naf_aligned(tmp, decomp_length, cur, cur_neg);
    }

    const int4 *ks_a_v4 = reinterpret_cast<const int4 *>(ks_a);
    int *sh_K_i32 = reinterpret_cast<int *>(sh_K_v4);
    size_t stride_v4 = (size_t)out_v4;
    bool load_in_bounds = (out0_v4 + lane < out_v4);
    const int4 *ks_load_ptr = ks_a_v4 + (size_t)(r0 + warp) * stride_v4 + (out0_v4 + lane);
    size_t stride4_v4 = 4 * stride_v4;
    size_t stride8_v4 = 8 * stride_v4;
    const int4 *sh_K_lane_base = &sh_K_v4[0][lane_out_v4];

    auto load_tile_to_smem = [&](int r, int rc, const int4 *lp) __attribute__((always_inline)) {
        if constexpr (VEC4)
        {
            if (rc == TK && load_in_bounds)
            {
                int4 v0 = __ldg(lp);
                int4 v1 = __ldg(lp + stride4_v4);
                sh_K_v4[warp][lane] = v0;
                sh_K_v4[warp + 4][lane] = v1;
            }
            else
            {
                if (warp < rc && load_in_bounds)
                {
                    sh_K_v4[warp][lane] = __ldg(lp);
                }
                if (warp + 4 < rc && load_in_bounds)
                {
                    sh_K_v4[warp + 4][lane] = __ldg(lp + stride4_v4);
                }
            }
        }
        else
        {
            int c0 = out0 + (lane << 2);
            for (int t = warp; t < rc; t += 4)
            {
                const int *row_ptr = ks_a + (size_t)(r + t) * (size_t)output_size + c0;
                #pragma unroll
                for (int c = 0; c < 4; ++c)
                {
                    sh_K_i32[t * 128 + (lane << 2) + c] =
                        (c0 + c < output_size) ? __ldg(row_ptr + c) : 0;
                }
            }
        }
        if (out_block_idx == 0 && tid < rc)
        {
            sh_kb[tid] = (unsigned int)__ldg(ks_b + (r + tid));
            sh_kcv[tid] = __ldg(ks_cv + (r + tid));
        }
    };

    auto compute_tile = [&](int rc) __attribute__((always_inline)) {
        const int4 *sh_p = sh_K_lane_base;
        for (int t = 0; t < rc; ++t, sh_p += 32)
        {
            unsigned int p_bit = cur >> 31;
            unsigned int n_bit = cur_neg >> 31;
            cur <<= 1;
            cur_neg <<= 1;
            unsigned int du = (unsigned int)((int)n_bit - (int)p_bit);
            #pragma unroll
            for (int ov = 0; ov < (OUT_PER_LANE >> 2); ++ov)
            {
                int4 kv = sh_p[ov];
                acc[ov * 4 + 0] += du * (unsigned int)kv.x;
                acc[ov * 4 + 1] += du * (unsigned int)kv.y;
                acc[ov * 4 + 2] += du * (unsigned int)kv.z;
                acc[ov * 4 + 3] += du * (unsigned int)kv.w;
            }
            if (track_b)
            {
                acc_b += du * sh_kb[t];
                if ((p_bit | n_bit) != 0u)
                {
                    acc_cv += sh_kcv[t];
                }
            }

            if (++k == decomp_length)
            {
                k = 0;
                ++j;
                if (lb < b_count && j < j_end)
                {
                    unsigned int tmp = (unsigned int)__ldg(src_ptr + j) + round_offset;
                    if (track_b && num_tiles == 1)
                    {
                        r_sum_local += ks_residual_i64(tmp, round_offset, rem_mask);
                    }
                    centered_naf_aligned(tmp, decomp_length, cur, cur_neg);
                }
            }
        }
    };

    if constexpr (PREFETCH && VEC4)
    {
        if (r0 < r_end)
        {
            int rc0 = min(TK, r_end - r0);
            load_tile_to_smem(r0, rc0, ks_load_ptr);
            __syncthreads();

            for (int r = r0; r < r_end; r += TK)
            {
                int rc = min(TK, r_end - r);
                int r_next = r + TK;
                int rc_next = min(TK, r_end - r_next);
                ks_load_ptr += stride8_v4;

                int4 p_v0 = make_int4(0, 0, 0, 0);
                int4 p_v1 = make_int4(0, 0, 0, 0);
                unsigned int p_kb = 0u;
                float p_kcv = 0.0f;
                if (rc_next > 0)
                {
                    if (rc_next == TK && load_in_bounds)
                    {
                        p_v0 = __ldg(ks_load_ptr);
                        p_v1 = __ldg(ks_load_ptr + stride4_v4);
                    }
                    else
                    {
                        if (warp < rc_next && load_in_bounds)
                        {
                            p_v0 = __ldg(ks_load_ptr);
                        }
                        if (warp + 4 < rc_next && load_in_bounds)
                        {
                            p_v1 = __ldg(ks_load_ptr + stride4_v4);
                        }
                    }
                    if (out_block_idx == 0 && tid < rc_next)
                    {
                        p_kb = (unsigned int)__ldg(ks_b + (r_next + tid));
                        p_kcv = __ldg(ks_cv + (r_next + tid));
                    }
                }

                compute_tile(rc);

                if (rc_next > 0)
                {
                    __syncthreads();
                    if (warp < rc_next && load_in_bounds)
                    {
                        sh_K_v4[warp][lane] = p_v0;
                    }
                    if (warp + 4 < rc_next && load_in_bounds)
                    {
                        sh_K_v4[warp + 4][lane] = p_v1;
                    }
                    if (out_block_idx == 0 && tid < rc_next)
                    {
                        sh_kb[tid] = p_kb;
                        sh_kcv[tid] = p_kcv;
                    }
                    __syncthreads();
                }
            }
        }
    }
    else
    {
        for (int r = r0; r < r_end; r += TK, ks_load_ptr += stride8_v4)
        {
            int rc = min(TK, r_end - r);
            load_tile_to_smem(r, rc, ks_load_ptr);
            __syncthreads();
            compute_tile(rc);
            __syncthreads();
        }
    }

    // Coalesced writeback of result_a reusing sh_K_v4 as a TK x 128 transpose buffer.
    __syncthreads();
    unsigned int *sh_tr = reinterpret_cast<unsigned int *>(sh_K_v4);
    int out_idx = out0 + tid;
    bool active_out = (out_idx < output_size);
    size_t out_stride = (size_t)output_size;

    for (int b_blk = 0; b_blk < b_count; b_blk += TK)
    {
        int db_count = min(TK, b_count - b_blk);
        if (lb >= b_blk && lb < b_blk + db_count)
        {
            unsigned int *dst_row = sh_tr + (lb - b_blk) * 128 + (lane_out_v4 << 2);
            #pragma unroll
            for (int o = 0; o < OUT_PER_LANE; ++o)
            {
                dst_row[o] = acc[o];
            }
        }
        __syncthreads();

        if (active_out)
        {
            for (int db = 0; db < db_count; ++db)
            {
                unsigned int val = sh_tr[db * 128 + tid];
                unsigned int *dst = result_a + (size_t)(b0 + b_blk + db) * out_stride + out_idx;
                if (num_tiles == 1)
                {
                    *dst = val;
                }
                else
                {
                    atomicAdd(dst, val);
                }
            }
        }
        __syncthreads();
    }

    // Coalesced parallel MC + writeback of result_b / result_cv in out_block_idx == 0.
    if (out_block_idx == 0)
    {
        unsigned int *sh_delta = reinterpret_cast<unsigned int *>(sh_K_v4);
        if (num_tiles > 1 && tile_idx == 0)
        {
            for (int b_iter = warp; b_iter < b_count; b_iter += 4)
            {
                const int *sr = source_a + (size_t)(b0 + b_iter) * input_size;
                long long lr = 0LL;
                for (int jj = lane; jj < input_size; jj += 32)
                {
                    unsigned int tmp = (unsigned int)__ldg(sr + jj) + round_offset;
                    lr += ks_residual_i64(tmp, round_offset, rem_mask);
                }
                long long tot_r = warp_reduce_sum_i64(lr);
                if (lane == 0)
                {
                    sh_delta[b_iter] = (unsigned int)round_half_even_div2(tot_r);
                }
            }
            __syncthreads();
        }
        if (track_b)
        {
            unsigned int delta = 0u;
            if (num_tiles == 1)
            {
                delta = (unsigned int)round_half_even_div2(r_sum_local);
            }
            else if (tile_idx == 0)
            {
                delta = sh_delta[lb];
            }
            if (num_tiles == 1)
            {
                unsigned int sb0 = (unsigned int)__ldg(source_b + b0 + lb);
                result_b[b0 + lb] = sb0 + acc_b - delta;
                result_cv[b0 + lb] = acc_cv;
            }
            else
            {
                atomicAdd(result_b + b0 + lb, acc_b - delta);
                atomicAdd(result_cv + b0 + lb, acc_cv);
            }
        }
    }
}

#define VEYL_DEFINE_KS_NAF_SMALL(NAME, BT, V4) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
        unsigned int *result_a, \
        unsigned int *result_b, \
        float *result_cv, \
        const int *__restrict__ ks_a, \
        const int *__restrict__ ks_b, \
        const float *__restrict__ ks_cv, \
        const int *__restrict__ source_a, \
        const int *__restrict__ source_b, \
        int batch_len, \
        int input_size, \
        int output_size, \
        int decomp_length, \
        unsigned int round_offset, \
        int tile_j, \
        int num_tiles, \
        int num_out_blocks, \
        int num_batch_tiles, \
        int chunk_j) \
{ \
    lwe_keyswitch_naf_small_impl<BT, V4>( \
        result_a, result_b, result_cv, \
        ks_a, ks_b, ks_cv, source_a, source_b, \
        batch_len, input_size, output_size, \
        decomp_length, round_offset, \
        tile_j, num_tiles, num_out_blocks, num_batch_tiles, chunk_j); \
}

#define VEYL_DEFINE_KS_NAF_GEMM(NAME, BT, V4, PF, MINBLK) \
extern "C" __global__ __launch_bounds__(128, MINBLK) void NAME( \
        unsigned int *result_a, \
        unsigned int *result_b, \
        float *result_cv, \
        const int *__restrict__ ks_a, \
        const int *__restrict__ ks_b, \
        const float *__restrict__ ks_cv, \
        const int *__restrict__ source_a, \
        const int *__restrict__ source_b, \
        int batch_len, \
        int input_size, \
        int output_size, \
        int decomp_length, \
        unsigned int round_offset, \
        int tile_j, \
        int num_tiles, \
        int num_out_blocks, \
        int num_batch_tiles) \
{ \
    lwe_keyswitch_naf_gemm_impl<BT, V4, PF>( \
        result_a, result_b, result_cv, \
        ks_a, ks_b, ks_cv, source_a, source_b, \
        batch_len, input_size, output_size, \
        decomp_length, round_offset, \
        tile_j, num_tiles, num_out_blocks, num_batch_tiles); \
}

VEYL_DEFINE_KS_NAF_SMALL(lwe_keyswitch_naf_small_1_v4, 1, 1)
VEYL_DEFINE_KS_NAF_SMALL(lwe_keyswitch_naf_small_1_v1, 1, 0)
VEYL_DEFINE_KS_NAF_SMALL(lwe_keyswitch_naf_small_4_v4, 4, 1)
VEYL_DEFINE_KS_NAF_SMALL(lwe_keyswitch_naf_small_4_v1, 4, 0)

VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_8_v4, 8, 1, 1, 6)
VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_8_v1, 8, 0, 0, 6)
VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_16_v4, 16, 1, 1, 6)
VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_16_v1, 16, 0, 0, 6)
VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_32_v4, 32, 1, 1, 5)
VEYL_DEFINE_KS_NAF_GEMM(lwe_keyswitch_naf_gemm_32_v1, 32, 0, 0, 5)

#undef VEYL_DEFINE_KS_NAF_SMALL
#undef VEYL_DEFINE_KS_NAF_GEMM

extern "C" __global__ void negacyclic_shift(
        int *result,
        const int *source,
        const int *powers,
        int poly_batch_len,
        int polynomial_degree,
        int minus_one,
        int total)
{
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= total)
    {
        return;
    }

    int coeff_idx = idx % polynomial_degree;
    int poly_idx = (idx / polynomial_degree) % poly_batch_len;
    int batch_idx = idx / (poly_batch_len * polynomial_degree);
    int poly_base = (batch_idx * poly_batch_len + poly_idx) * polynomial_degree;

    int mod = polynomial_degree << 1;
    int power = powers[batch_idx] % mod;
    if (power < 0)
    {
        power += mod;
    }

    unsigned int value;
    if (power < polynomial_degree)
    {
        if (coeff_idx < power)
        {
            int src_idx = polynomial_degree - power + coeff_idx;
            value = 0u - (unsigned int)source[poly_base + src_idx];
        }
        else
        {
            int src_idx = coeff_idx - power;
            value = (unsigned int)source[poly_base + src_idx];
        }
    }
    else
    {
        int shifted = power - polynomial_degree;
        if (coeff_idx < shifted)
        {
            int src_idx = polynomial_degree - shifted + coeff_idx;
            value = (unsigned int)source[poly_base + src_idx];
        }
        else
        {
            int src_idx = coeff_idx - shifted;
            value = 0u - (unsigned int)source[poly_base + src_idx];
        }
    }

    if (minus_one != 0)
    {
        value -= (unsigned int)source[poly_base + coeff_idx];
    }

    result[poly_base + coeff_idx] = (int)value;
}
"""


@dataclass(frozen=True)
class _KeyswitchPlan:
    mode: str
    b_tile: int = 0
    block_out: int = _BLOCK_SIZE
    block_threads: int = _BLOCK_SIZE
    num_batch_tiles: int = 0
    num_out_blocks: int = 0
    num_tiles: int = 0
    tile_j: int = 0
    chunk_j: int = 0
    shared_mem_bytes: int = 0
    vec4: bool = False


def _batch_tiled_keyswitch_enabled() -> bool:
    return env_flag_enabled(
        'VEYL_NVIDIA_KEYSWITCH_BATCH_TILED')


def _select_keyswitch_plan(
        batch_len: int,
        input_size: int,
        output_size: int,
        decomp_length: int,
        *,
        batch_tiled_enabled: bool | None = None,
        vec4_aligned: bool = True) -> _KeyswitchPlan:
    if batch_tiled_enabled is None:
        batch_tiled_enabled = _batch_tiled_keyswitch_enabled()

    if batch_tiled_enabled and batch_len >= 1:
        if batch_len == 1:
            b_tile = 1
        elif batch_len <= 4:
            b_tile = 4
        elif batch_len <= 8:
            b_tile = 8
        elif batch_len <= 16:
            b_tile = 16
        else:
            b_tile = 32

        vec4 = bool(vec4_aligned and output_size > 0 and (output_size & 3) == 0)
        num_batch_tiles = (batch_len + b_tile - 1) // b_tile

        if b_tile in (1, 4):
            if vec4:
                out_v4 = output_size >> 2
                block_threads = 128 if out_v4 <= 128 else 256
                block_out = block_threads * 4
            else:
                block_threads = 256
                block_out = 256
            num_out_blocks = max(1, (output_size + block_out - 1) // block_out)
            base_blocks = num_batch_tiles * num_out_blocks
            min_tile_j = 16
            max_tiles = max(1, (input_size + min_tile_j - 1) // min_tile_j)
            desired_tiles = max(
                1,
                (_KEYSWITCH_BATCH_TARGET_BLOCKS + base_blocks - 1) // base_blocks)
            num_tiles = min(max_tiles, desired_tiles)
            tile_j = max(1, (input_size + num_tiles - 1) // num_tiles)
            num_tiles = max(1, (input_size + tile_j - 1) // tile_j)

            entry_bytes = 2 if b_tile == 1 else 4
            usable_bytes = _KEYSWITCH_BATCH_SMEM_BUDGET - 64
            max_chunk_rows = min(4095, usable_bytes // entry_bytes)
            if vec4 and (output_size >> 2) > 0:
                max_chunk_rows = min(max_chunk_rows, ((1 << 31) - 1) // (output_size >> 2))
            if decomp_length <= max_chunk_rows:
                chunk_j = min(tile_j, max(1, max_chunk_rows // decomp_length))
                shared_mem_bytes = max(
                    352,
                    ((64 + chunk_j * decomp_length * entry_bytes + 15) // 16) * 16)
                return _KeyswitchPlan(
                    mode=f'naf_batch_tiled_{b_tile}',
                    b_tile=b_tile,
                    block_out=block_out,
                    block_threads=block_threads,
                    num_batch_tiles=num_batch_tiles,
                    num_out_blocks=num_out_blocks,
                    num_tiles=num_tiles,
                    tile_j=tile_j,
                    chunk_j=chunk_j,
                    shared_mem_bytes=shared_mem_bytes,
                    vec4=vec4)
        else:
            block_out = _KEYSWITCH_BATCH_BLOCK_OUT
            block_threads = _KEYSWITCH_BATCH_BLOCK_OUT
            num_out_blocks = max(1, (output_size + block_out - 1) // block_out)
            base_blocks = num_batch_tiles * num_out_blocks
            min_tile_j = 32
            max_tiles = max(1, (input_size + min_tile_j - 1) // min_tile_j)
            desired_tiles = max(
                1,
                (_KEYSWITCH_BATCH_TARGET_BLOCKS + base_blocks - 1) // base_blocks)
            num_tiles = min(max_tiles, desired_tiles)
            tile_j = max(1, (input_size + num_tiles - 1) // num_tiles)
            num_tiles = max(1, (input_size + tile_j - 1) // tile_j)
            return _KeyswitchPlan(
                mode=f'naf_batch_tiled_{b_tile}',
                b_tile=b_tile,
                block_out=block_out,
                block_threads=block_threads,
                num_batch_tiles=num_batch_tiles,
                num_out_blocks=num_out_blocks,
                num_tiles=num_tiles,
                tile_j=tile_j,
                chunk_j=0,
                shared_mem_bytes=0,
                vec4=vec4)
    return _KeyswitchPlan(
        mode='naf_flat',
        block_out=_BLOCK_SIZE,
        block_threads=_BLOCK_SIZE)


@dataclass(frozen=True)
class _KernelBundle:
    module: object
    fused_gate_phases: object
    modulus_switch_phases: object
    init_blind_rotate_accumulator: object
    init_blind_rotate_accumulator_lut: object
    fused_gate_phases_init_accum: object
    modulus_switch_init_accum: object
    modulus_switch_init_accum_lut: object
    extract_lwe_from_tlwe: object
    lwe_keyswitch_init: object
    combine_mux_lwe: object
    lwe_keyswitch_init_mux: object
    lwe_keyswitch_naf: object
    lwe_keyswitch_naf_small: dict
    lwe_keyswitch_naf_gemm: dict
    negacyclic_shift: object


@cached_kernel_compiler
def _compile_kernels(device_id: int, arch: str):
    module, load = _compile_module(
        device_id, arch, _KERNEL_SOURCE, 'veyl_primitives.cu',
        options=(b'--std=c++17',))

    naf_small = {
        (1, True): load('lwe_keyswitch_naf_small_1_v4'),
        (1, False): load('lwe_keyswitch_naf_small_1_v1'),
        (4, True): load('lwe_keyswitch_naf_small_4_v4'),
        (4, False): load('lwe_keyswitch_naf_small_4_v1'),
    }
    naf_gemm = {
        (8, True): load('lwe_keyswitch_naf_gemm_8_v4'),
        (8, False): load('lwe_keyswitch_naf_gemm_8_v1'),
        (16, True): load('lwe_keyswitch_naf_gemm_16_v4'),
        (16, False): load('lwe_keyswitch_naf_gemm_16_v1'),
        (32, True): load('lwe_keyswitch_naf_gemm_32_v4'),
        (32, False): load('lwe_keyswitch_naf_gemm_32_v1'),
    }

    return _KernelBundle(
        module=module,
        fused_gate_phases=load('fused_gate_phases'),
        modulus_switch_phases=load('modulus_switch_phases'),
        init_blind_rotate_accumulator=load('init_blind_rotate_accumulator'),
        init_blind_rotate_accumulator_lut=load('init_blind_rotate_accumulator_lut'),
        fused_gate_phases_init_accum=load('fused_gate_phases_init_accum'),
        modulus_switch_init_accum=load('modulus_switch_init_accum'),
        modulus_switch_init_accum_lut=load('modulus_switch_init_accum_lut'),
        extract_lwe_from_tlwe=load('extract_lwe_from_tlwe'),
        lwe_keyswitch_init=load('lwe_keyswitch_init'),
        combine_mux_lwe=load('combine_mux_lwe'),
        lwe_keyswitch_init_mux=load('lwe_keyswitch_init_mux'),
        lwe_keyswitch_naf=load('lwe_keyswitch_naf'),
        lwe_keyswitch_naf_small=naf_small,
        lwe_keyswitch_naf_gemm=naf_gemm,
        negacyclic_shift=load('negacyclic_shift'),
        )


def _batch_len(shape) -> int:
    n = len(shape)
    if n == 1:
        return int(shape[0])
    if n == 0:
        return 1
    prod = 1
    for dim in shape:
        prod *= int(dim)
    return prod


def _prepare_input(array, shape, dtype):
    if (type(array) is cupy.ndarray
            and array.dtype == dtype
            and array.flags.c_contiguous):
        return array if array.shape == shape else array.reshape(shape)
    result = cupy.asarray(array, dtype=dtype)
    return cupy.ascontiguousarray(result.reshape(shape))


def _prepare_output(array, shape):
    if type(array) is cupy.ndarray and array.flags.c_contiguous:
        return (array if array.shape == shape else array.reshape(shape)), None
    original = cupy.asarray(array)
    reshaped = original.reshape(shape) if original.flags.c_contiguous else None
    if reshaped is not None:
        return reshaped, None
    return cupy.empty(shape, dtype=original.dtype), original


def _padded_shape_ll4(shape):
    padded = (1,) * (_FUSED_GATE_MAX_NDIM - len(shape)) + shape
    return (
        (ctypes.c_int64 * 4)(padded[0], padded[1], padded[2], padded[3]),
        (ctypes.c_int64 * 4)(padded[4], padded[5], padded[6], padded[7]),
    )


def _with_device(method):
    @wraps(method)
    def scoped(self, *args, **kwargs):
        with device_context(self.device_id):
            return method(self, *args, **kwargs)
    return scoped


def _with_requested_device(helper):
    @wraps(helper)
    def scoped(*args, **kwargs):
        with device_context(kwargs.get('device_id')):
            return helper(*args, **kwargs)
    return scoped


class NvidiaKernelPrimitives:
    def __init__(self, device_id: int | None = None):
        self.device_id = cupy.cuda.runtime.getDevice() if device_id is None else device_id
        device = NvidiaRuntime.get_device_info(self.device_id)
        self._kernels = _compile_kernels(
            self.device_id,
            f'compute_{device.major}{device.minor}')

    @_with_device
    def fused_gate_phases(
            self, bara, barb, source0_a, source0_b, source1_a, source1_b, *,
            result_shape, gate_constant: int, coefficients, mspace_size: int, mux_else=None):
        result_shape = tuple(result_shape)
        if mux_else is not None and result_shape[:1] != (2,):
            raise ValueError("MUX phases require a leading branch dimension of two")
        lane_shape = result_shape if mux_else is None else result_shape[1:]
        if len(lane_shape) > _FUSED_GATE_MAX_NDIM:
            raise ValueError(f"Fused gate phases support at most {_FUSED_GATE_MAX_NDIM} dimensions")
        if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
            raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")

        bara_arr, barb_arr = cupy.asarray(bara), cupy.asarray(barb)
        sources = [(cupy.asarray(source0_a), cupy.asarray(source0_b)),
                   (cupy.asarray(source1_a), cupy.asarray(source1_b))]
        if mux_else is not None:
            sources.append((cupy.asarray(mux_else[0]), cupy.asarray(mux_else[1])))
        lwe_size = sources[0][0].shape[-1]
        if (
                bara_arr.shape != result_shape + (lwe_size,)
                or barb_arr.shape != result_shape
                or not (bara_arr.flags.c_contiguous and barb_arr.flags.c_contiguous)
                or any(mask.shape != body.shape + (lwe_size,)
                       or numpy.broadcast_shapes(lane_shape, body.shape) != lane_shape
                       or not (mask.flags.c_contiguous and body.flags.c_contiguous)
                       for mask, body in sources)):
            raise ValueError("Fused gate phases require contiguous, broadcast-compatible LWE arrays")

        def padded(shape):
            return numpy.asarray((1,) * (_FUSED_GATE_MAX_NDIM - len(shape)) + shape, dtype=numpy.int64)

        result_dims = padded(lane_shape)
        source0_dims = padded(sources[0][1].shape)
        source1_dims = padded(sources[1][1].shape)
        else_dims = padded(sources[2][1].shape) if mux_else is not None else source1_dims
        lanes_per_branch = _batch_len(lane_shape)
        if lanes_per_branch == 0:
            return
        interval = 2**32 // mspace_size
        interval_log2 = interval.bit_length() - 1
        coefficient0, coefficient1 = coefficients
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_blockwise(
            self._kernels.fused_gate_phases,
            lanes_per_branch * (2 if mux_else is not None else 1),
            _BLOCK_SIZE,
            stream_ptr,
            bara_arr,
            barb_arr,
            *sources[0],
            *sources[1],
            numpy.array(lanes_per_branch, dtype=numpy.int64),
            numpy.array(lwe_size, dtype=numpy.int32),
            numpy.array(gate_constant, dtype=numpy.int32),
            numpy.array(coefficient0, dtype=numpy.int32),
            numpy.array(coefficient1, dtype=numpy.int32),
            numpy.array(interval // 2, dtype=numpy.uint32),
            numpy.array(interval, dtype=numpy.uint32),
            numpy.array(interval_log2, dtype=numpy.int32),
            result_dims[:4], result_dims[4:],
            source0_dims[:4], source0_dims[4:],
            source1_dims[:4], source1_dims[4:],
            *sources[-1], else_dims[:4], else_dims[4:])

    @_with_device
    def fused_gate_phases_init_accum(
            self,
            accum,
            powers0,
            powers1,
            source0_a,
            source0_b,
            source1_a,
            source1_b,
            *,
            result_shape,
            gate_constant: int,
            coefficients,
            mu: int,
            mux_else=None,
            coop_counters=None,
            stream_ptr: int | None = None):
        result_shape = tuple(result_shape)
        if mux_else is not None:
            if result_shape[:1] != (2,):
                raise ValueError("MUX phases require a leading branch dimension of two")
            lane_shape = result_shape[1:]
        else:
            lane_shape = result_shape
        if len(lane_shape) > _FUSED_GATE_MAX_NDIM:
            raise ValueError(f"Fused gate phases support at most {_FUSED_GATE_MAX_NDIM} dimensions")

        if (
                type(source0_a) is cupy.ndarray
                and type(source0_b) is cupy.ndarray
                and type(source1_a) is cupy.ndarray
                and type(source1_b) is cupy.ndarray):
            source0_a_arr, source0_b_arr = source0_a, source0_b
            source1_a_arr, source1_b_arr = source1_a, source1_b
        else:
            source0_a_arr = cupy.asarray(source0_a)
            source0_b_arr = cupy.asarray(source0_b)
            source1_a_arr = cupy.asarray(source1_a)
            source1_b_arr = cupy.asarray(source1_b)
        if mux_else is not None:
            me_a, me_b = mux_else
            if type(me_a) is cupy.ndarray and type(me_b) is cupy.ndarray:
                mux_else_a_arr, mux_else_b_arr = me_a, me_b
            else:
                mux_else_a_arr = cupy.asarray(me_a)
                mux_else_b_arr = cupy.asarray(me_b)
        else:
            mux_else_a_arr = mux_else_b_arr = None
        accum_arr = accum if type(accum) is cupy.ndarray else cupy.asarray(accum)
        powers0_arr = powers0 if type(powers0) is cupy.ndarray else cupy.asarray(powers0)
        powers1_arr = (
            None if powers1 is None
            else (powers1 if type(powers1) is cupy.ndarray else cupy.asarray(powers1)))

        if accum_arr.ndim != 3 or powers0_arr.ndim != 2:
            raise ValueError("Direct accumulator initialization requires contiguous flat batches")
        batch_len, output_polynomials, degree = accum_arr.shape
        mspace_size = 2 * degree
        if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
            raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")

        s0_shape = source0_b_arr.shape
        s1_shape = source1_b_arr.shape
        lwe_size = source0_a_arr.shape[-1] if source0_a_arr.ndim >= 1 else -1
        lanes_per_branch = _batch_len(lane_shape)
        expected_batch = 2 * lanes_per_branch if mux_else is not None else lanes_per_branch
        if mux_else is not None:
            me_shape = mux_else_b_arr.shape
            broadcast_needed = int(
                s0_shape != lane_shape or s1_shape != lane_shape or me_shape != lane_shape)
        else:
            me_shape = None
            broadcast_needed = int(s0_shape != lane_shape or s1_shape != lane_shape)
        if (
                source0_a_arr.shape != s0_shape + (lwe_size,)
                or source1_a_arr.shape != s1_shape + (lwe_size,)
                or (mux_else is not None and mux_else_a_arr.shape != me_shape + (lwe_size,))
                or powers0_arr.shape != (batch_len, lwe_size)
                or (powers1_arr is not None and powers1_arr.shape != (batch_len, lwe_size))
                or batch_len != expected_batch
                or (broadcast_needed and (
                    numpy.broadcast_shapes(lane_shape, s0_shape) != lane_shape
                    or numpy.broadcast_shapes(lane_shape, s1_shape) != lane_shape
                    or (mux_else is not None
                        and numpy.broadcast_shapes(lane_shape, me_shape) != lane_shape)))
                or not (
                    accum_arr.flags.c_contiguous
                    and powers0_arr.flags.c_contiguous
                    and (powers1_arr is None or powers1_arr.flags.c_contiguous)
                    and source0_a_arr.flags.c_contiguous
                    and source0_b_arr.flags.c_contiguous
                    and source1_a_arr.flags.c_contiguous
                    and source1_b_arr.flags.c_contiguous
                    and (mux_else is None or (
                        mux_else_a_arr.flags.c_contiguous and mux_else_b_arr.flags.c_contiguous)))):
            raise ValueError("Fused gate phases require contiguous, broadcast-compatible LWE arrays")

        if batch_len == 0:
            return
        if broadcast_needed:
            result_lo, result_hi = _padded_shape_ll4(lane_shape)
            source0_lo, source0_hi = _padded_shape_ll4(s0_shape)
            source1_lo, source1_hi = _padded_shape_ll4(s1_shape)
            if mux_else is not None:
                mux_else_lo, mux_else_hi = _padded_shape_ll4(me_shape)
            else:
                mux_else_lo = mux_else_hi = _ZERO_LL4
        else:
            result_lo = result_hi = source0_lo = source0_hi = source1_lo = source1_hi = _ZERO_LL4
            mux_else_lo = mux_else_hi = _ZERO_LL4

        if coop_counters is not None:
            coop_arg = coop_counters
            coop_words = int(coop_counters.size // batch_len)
        else:
            coop_arg = NULL_PTR
            coop_words = 0

        interval = 2**32 // mspace_size
        interval_log2 = interval.bit_length() - 1
        coefficient0, coefficient1 = coefficients
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_blockwise(
            self._kernels.fused_gate_phases_init_accum,
            batch_len,
            _BLOCK_SIZE,
            stream_ptr,
            accum_arr,
            powers0_arr,
            powers1_arr if powers1_arr is not None else NULL_PTR,
            coop_arg,
            coop_words,
            source0_a_arr,
            source0_b_arr,
            source1_a_arr,
            source1_b_arr,
            ctypes.c_int64(batch_len),
            ctypes.c_int64(lanes_per_branch),
            int(lwe_size),
            int(output_polynomials),
            int(degree),
            int(mu),
            int(gate_constant),
            int(coefficient0),
            int(coefficient1),
            ctypes.c_uint32(interval // 2),
            ctypes.c_uint32(interval),
            int(interval_log2),
            broadcast_needed,
            result_lo, result_hi,
            source0_lo, source0_hi,
            source1_lo, source1_hi,
            mux_else_a_arr if mux_else_a_arr is not None else NULL_PTR,
            mux_else_b_arr if mux_else_b_arr is not None else NULL_PTR,
            mux_else_lo, mux_else_hi)

    @_with_device
    def modulus_switch_init_accum(
            self,
            accum,
            powers0,
            powers1,
            source_a,
            source_b,
            *,
            mu: int,
            coop_counters=None,
            stream_ptr: int | None = None):
        accum_arr = accum if type(accum) is cupy.ndarray else cupy.asarray(accum)
        powers0_arr = powers0 if type(powers0) is cupy.ndarray else cupy.asarray(powers0)
        powers1_arr = (
            None if powers1 is None
            else (powers1 if type(powers1) is cupy.ndarray else cupy.asarray(powers1)))
        batch_len, output_polynomials, degree = accum_arr.shape
        lwe_size = powers0_arr.shape[1]
        if batch_len == 0:
            return
        source_a_input = _prepare_input(source_a, (batch_len, lwe_size), numpy.int32)
        source_b_input = _prepare_input(source_b, (batch_len,), numpy.int32)
        mspace_size = 2 * degree
        if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
            raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")
        interval = 2**32 // mspace_size
        interval_log2 = interval.bit_length() - 1
        if coop_counters is not None:
            coop_arg = coop_counters
            coop_words = int(coop_counters.size // batch_len)
        else:
            coop_arg = NULL_PTR
            coop_words = 0
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_blockwise(
            self._kernels.modulus_switch_init_accum,
            batch_len,
            _BLOCK_SIZE,
            stream_ptr,
            accum_arr,
            powers0_arr,
            powers1_arr if powers1_arr is not None else NULL_PTR,
            coop_arg,
            coop_words,
            source_a_input,
            source_b_input,
            ctypes.c_int64(batch_len),
            int(lwe_size),
            int(output_polynomials),
            int(degree),
            int(mu),
            ctypes.c_uint32(interval // 2),
            ctypes.c_uint32(interval),
            int(interval_log2))

    @_with_device
    def modulus_switch_init_accum_lut(
            self,
            accum,
            powers0,
            powers1,
            source_a,
            source_b,
            test_vectors,
            *,
            lut_indices=None,
            coop_counters=None,
            stream_ptr: int | None = None):
        accum_arr = accum if type(accum) is cupy.ndarray else cupy.asarray(accum)
        powers0_arr = powers0 if type(powers0) is cupy.ndarray else cupy.asarray(powers0)
        powers1_arr = (
            None if powers1 is None
            else (powers1 if type(powers1) is cupy.ndarray else cupy.asarray(powers1)))
        tv_arr = cupy.ascontiguousarray(cupy.asarray(test_vectors, dtype=numpy.int32))
        batch_len, output_polynomials, degree = accum_arr.shape
        lwe_size = powers0_arr.shape[1]
        if tv_arr.shape[-1] != degree or tv_arr.ndim not in (1, 2):
            raise ValueError(
                f"Expected test_vectors shape ({degree},) or (K, {degree}), got {tv_arr.shape}")
        if lut_indices is not None:
            idx_arg = cupy.ascontiguousarray(
                cupy.asarray(lut_indices, dtype=numpy.int32).reshape(batch_len))
            lut_stride = 0
        else:
            idx_arg = NULL_PTR
            if tv_arr.ndim == 1 or tv_arr.shape[0] == 1:
                lut_stride = 0
            elif tv_arr.shape[0] == batch_len:
                lut_stride = degree
            else:
                raise ValueError(
                    f"test_vectors batch size {tv_arr.shape[0]} does not match batch_len {batch_len} "
                    "without lut_indices")
        if batch_len == 0:
            return
        source_a_input = _prepare_input(source_a, (batch_len, lwe_size), numpy.int32)
        source_b_input = _prepare_input(source_b, (batch_len,), numpy.int32)
        mspace_size = 2 * degree
        if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
            raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")
        interval = 2**32 // mspace_size
        interval_log2 = interval.bit_length() - 1
        if coop_counters is not None:
            coop_arg = coop_counters
            coop_words = int(coop_counters.size // batch_len)
        else:
            coop_arg = NULL_PTR
            coop_words = 0
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_blockwise(
            self._kernels.modulus_switch_init_accum_lut,
            batch_len,
            _BLOCK_SIZE,
            stream_ptr,
            accum_arr,
            powers0_arr,
            powers1_arr if powers1_arr is not None else NULL_PTR,
            coop_arg,
            coop_words,
            source_a_input,
            source_b_input,
            tv_arr,
            idx_arg,
            int(lut_stride),
            ctypes.c_int64(batch_len),
            int(lwe_size),
            int(output_polynomials),
            int(degree),
            ctypes.c_uint32(interval // 2),
            ctypes.c_uint32(interval),
            int(interval_log2))

    @_with_device
    def extract_lwe_from_tlwe(
            self,
            result_a,
            result_b,
            tlwe_a,
            *,
            batch_len: int,
            mask_size: int,
            degree: int,
            stream_ptr: int | None = None):
        total = batch_len * mask_size * degree
        if total <= 0:
            return
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_1d(
            self._kernels.extract_lwe_from_tlwe,
            total,
            stream_ptr,
            result_a,
            result_b,
            tlwe_a,
            ctypes.c_int64(batch_len),
            int(mask_size),
            int(degree))

    @_with_device
    def modulus_switch_phases(
            self, bara, barb, source_a, source_b, *, mspace_size: int):
        if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
            raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")
        source_a_arr = cupy.asarray(source_a)
        source_b_arr = cupy.asarray(source_b)
        lwe_size = source_a_arr.shape[-1]
        batch_shape = source_b_arr.shape
        batch_len = _batch_len(batch_shape)
        if batch_len == 0:
            return
        bara_work, bara_original = _prepare_output(bara, (batch_len, lwe_size))
        barb_work, barb_original = _prepare_output(barb, (batch_len,))
        source_a_input = _prepare_input(source_a_arr, (batch_len, lwe_size), numpy.int32)
        source_b_input = _prepare_input(source_b_arr, (batch_len,), numpy.int32)

        interval = 2**32 // mspace_size
        interval_log2 = interval.bit_length() - 1
        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_blockwise(
            self._kernels.modulus_switch_phases,
            batch_len,
            _BLOCK_SIZE,
            stream_ptr,
            bara_work,
            barb_work,
            source_a_input,
            source_b_input,
            ctypes.c_int64(batch_len),
            int(lwe_size),
            ctypes.c_uint32(interval // 2),
            ctypes.c_uint32(interval),
            int(interval_log2))
        if bara_original is not None:
            bara_original[...] = bara_work.reshape(bara_original.shape)
        if barb_original is not None:
            barb_original[...] = barb_work.reshape(barb_original.shape)

    @_with_device
    def init_blind_rotate_accumulator(
            self, accum, powers0, powers1, bara, barb, *, mu: int):
        accum_arr = cupy.asarray(accum)
        powers0_arr = cupy.asarray(powers0)
        powers1_arr = cupy.asarray(powers1)
        bara_arr = cupy.asarray(bara)
        barb_arr = cupy.asarray(barb)
        if (
                accum_arr.ndim != 3
                or powers0_arr.ndim != 2
                or powers0_arr.shape != powers1_arr.shape
                or powers0_arr.shape != bara_arr.shape
                or barb_arr.shape != (accum_arr.shape[0],)
                or powers0_arr.shape[0] != accum_arr.shape[0]
                or not all(array.flags.c_contiguous for array in (
                    accum_arr, powers0_arr, powers1_arr, bara_arr, barb_arr))):
            raise ValueError("Direct accumulator initialization requires contiguous flat batches")

        batch_len, output_polynomials, degree = accum_arr.shape
        power_count = powers0_arr.shape[1]
        total = max(batch_len * output_polynomials * degree, batch_len * power_count)
        _launch_1d(
            self._kernels.init_blind_rotate_accumulator,
            total,
            int(cupy.cuda.get_current_stream().ptr),
            accum_arr,
            powers0_arr,
            powers1_arr,
            bara_arr,
            barb_arr,
            int(mu),
            int(batch_len),
            int(power_count),
            int(output_polynomials),
            int(degree),
            int(total))

    @_with_device
    def init_blind_rotate_accumulator_lut(
            self, accum, powers0, powers1, bara, barb, test_vectors, *, lut_indices=None):
        accum_arr = cupy.asarray(accum)
        powers0_arr = cupy.asarray(powers0)
        powers1_arr = cupy.asarray(powers1)
        bara_arr = cupy.asarray(bara)
        barb_arr = cupy.asarray(barb)
        tv_arr = cupy.ascontiguousarray(cupy.asarray(test_vectors, dtype=numpy.int32))
        if (
                accum_arr.ndim != 3
                or powers0_arr.ndim != 2
                or powers0_arr.shape != powers1_arr.shape
                or powers0_arr.shape != bara_arr.shape
                or barb_arr.shape != (accum_arr.shape[0],)
                or powers0_arr.shape[0] != accum_arr.shape[0]
                or not all(array.flags.c_contiguous for array in (
                    accum_arr, powers0_arr, powers1_arr, bara_arr, barb_arr))):
            raise ValueError("Direct LUT accumulator initialization requires contiguous flat batches")

        batch_len, output_polynomials, degree = accum_arr.shape
        if tv_arr.shape[-1] != degree or tv_arr.ndim not in (1, 2):
            raise ValueError(
                f"Expected test_vectors shape ({degree},) or (K, {degree}), got {tv_arr.shape}")

        if lut_indices is not None:
            idx_arr = cupy.ascontiguousarray(cupy.asarray(lut_indices, dtype=numpy.int32).reshape(batch_len))
            lut_stride = 0
            idx_arg = idx_arr
        else:
            idx_arg = NULL_PTR
            if tv_arr.ndim == 1:
                lut_stride = 0
            elif tv_arr.shape[0] == 1:
                lut_stride = 0
            elif tv_arr.shape[0] == batch_len:
                lut_stride = degree
            else:
                raise ValueError(
                    f"test_vectors batch size {tv_arr.shape[0]} does not match batch_len {batch_len} "
                    "without lut_indices")

        power_count = powers0_arr.shape[1]
        total = max(batch_len * output_polynomials * degree, batch_len * power_count)
        if total == 0:
            return
        _launch_1d(
            self._kernels.init_blind_rotate_accumulator_lut,
            total,
            int(cupy.cuda.get_current_stream().ptr),
            accum_arr,
            powers0_arr,
            powers1_arr,
            bara_arr,
            barb_arr,
            tv_arr,
            idx_arg,
            int(lut_stride),
            int(batch_len),
            int(power_count),
            int(output_polynomials),
            int(degree),
            int(total))

    @_with_device
    def combine_mux_lwe(
            self,
            ext_a,
            ext_b,
            *,
            mux_const: int,
            batch_len: int,
            input_size: int,
            stream_ptr: int | None = None):
        if batch_len <= 0:
            return
        total_in_a = batch_len * input_size
        if stream_ptr is None:
            stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_1d(
            self._kernels.combine_mux_lwe,
            max(total_in_a, batch_len),
            stream_ptr,
            ext_a,
            ext_b,
            int(mux_const),
            ctypes.c_int64(total_in_a),
            ctypes.c_int64(batch_len))

    @_with_device
    def lwe_keyswitch(
            self,
            result_a,
            result_b,
            result_cv,
            ks_a,
            ks_b,
            ks_cv,
            source_a,
            source_b,
            *,
            input_size: int,
            output_size: int,
            decomp_length: int,
            mux_const: int | None = None):
        if decomp_length < 1 or decomp_length >= 32:
            raise ValueError(
                f"Keyswitch decomp_length ({decomp_length}) must be in [1, 31]")

        batch_shape = (
            source_b.shape if type(source_b) is cupy.ndarray
            else cupy.asarray(source_b).shape)
        if mux_const is None:
            batch_len = _batch_len(batch_shape)
            source_lanes = batch_len
        else:
            source_lanes = _batch_len(batch_shape)
            if source_lanes & 1:
                raise ValueError("MUX keyswitch requires an even number of extracted lanes")
            batch_len = source_lanes // 2
        round_offset = 1 << (31 - decomp_length)
        total = batch_len * output_size

        result_a_work, result_a_original = _prepare_output(result_a, (batch_len, output_size))
        result_b_work, result_b_original = _prepare_output(result_b, (batch_len,))
        result_cv_work, result_cv_original = _prepare_output(result_cv, (batch_len,))

        ks_a_input = _prepare_input(ks_a, (input_size, decomp_length, output_size), numpy.int32)
        ks_b_input = _prepare_input(ks_b, (input_size, decomp_length), numpy.int32)
        ks_cv_input = _prepare_input(ks_cv, (input_size, decomp_length), numpy.float32)
        source_a_input = _prepare_input(source_a, (source_lanes, input_size), numpy.int32)
        source_b_input = _prepare_input(source_b, (source_lanes,), numpy.int32)

        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        vec4_aligned = (
            (int(ks_a_input.data.ptr) & 15) == 0
            and (int(result_a_work.data.ptr) & 15) == 0)
        plan = _select_keyswitch_plan(
            batch_len, input_size, output_size, decomp_length,
            vec4_aligned=vec4_aligned)
        if plan.mode.startswith('naf_batch_tiled_'):
            grid_blocks = plan.num_batch_tiles * plan.num_out_blocks * plan.num_tiles
            launches = 2 if (plan.num_tiles > 1 or mux_const is not None) else 1
            with _profile_stage('key_switch_kernels', launches=launches):
                if mux_const is not None and batch_len > 0:
                    if plan.num_tiles > 1:
                        total_in_a = batch_len * input_size
                        _launch_1d(
                            self._kernels.lwe_keyswitch_init_mux,
                            max(total, total_in_a, batch_len),
                            stream_ptr,
                            result_a_work,
                            result_b_work,
                            result_cv_work,
                            source_a_input,
                            source_b_input,
                            int(mux_const),
                            ctypes.c_int64(total),
                            ctypes.c_int64(total_in_a),
                            ctypes.c_int64(batch_len))
                    else:
                        self.combine_mux_lwe(
                            source_a_input,
                            source_b_input,
                            mux_const=int(mux_const),
                            batch_len=batch_len,
                            input_size=input_size,
                            stream_ptr=stream_ptr)
                elif plan.num_tiles > 1 and batch_len > 0:
                    _launch_1d(
                        self._kernels.lwe_keyswitch_init,
                        max(total, batch_len),
                        stream_ptr,
                        result_a_work,
                        result_b_work,
                        result_cv_work,
                        source_b_input,
                        ctypes.c_int64(total),
                        ctypes.c_int64(batch_len))
                if batch_len > 0 and output_size > 0 and input_size > 0:
                    if plan.b_tile in (1, 4):
                        kernel = self._kernels.lwe_keyswitch_naf_small[(plan.b_tile, plan.vec4)]
                        _launch_blockwise(
                            kernel,
                            grid_blocks,
                            plan.block_threads,
                            stream_ptr,
                            result_a_work,
                            result_b_work,
                            result_cv_work,
                            ks_a_input,
                            ks_b_input,
                            ks_cv_input,
                            source_a_input,
                            source_b_input,
                            int(batch_len),
                            int(input_size),
                            int(output_size),
                            int(decomp_length),
                            ctypes.c_uint32(round_offset),
                            int(plan.tile_j),
                            int(plan.num_tiles),
                            int(plan.num_out_blocks),
                            int(plan.num_batch_tiles),
                            int(plan.chunk_j),
                            shared_mem_bytes=plan.shared_mem_bytes)
                    else:
                        kernel = self._kernels.lwe_keyswitch_naf_gemm[(plan.b_tile, plan.vec4)]
                        _launch_blockwise(
                            kernel,
                            grid_blocks,
                            plan.block_threads,
                            stream_ptr,
                            result_a_work,
                            result_b_work,
                            result_cv_work,
                            ks_a_input,
                            ks_b_input,
                            ks_cv_input,
                            source_a_input,
                            source_b_input,
                            int(batch_len),
                            int(input_size),
                            int(output_size),
                            int(decomp_length),
                            ctypes.c_uint32(round_offset),
                            int(plan.tile_j),
                            int(plan.num_tiles),
                            int(plan.num_out_blocks),
                            int(plan.num_batch_tiles))
        else:
            launches = (
                (2 if (batch_len > 0 and total > 0) else 0)
                if mux_const is not None
                else 1)
            with _profile_stage('key_switch_kernels', launches=launches):
                if mux_const is not None and batch_len > 0:
                    self.combine_mux_lwe(
                        source_a_input,
                        source_b_input,
                        mux_const=int(mux_const),
                        batch_len=batch_len,
                        input_size=input_size,
                        stream_ptr=stream_ptr)
                if total > 0:
                    _launch_1d(
                        self._kernels.lwe_keyswitch_naf,
                        total,
                        stream_ptr,
                        result_a_work,
                        result_b_work,
                        result_cv_work,
                        ks_a_input,
                        ks_b_input,
                        ks_cv_input,
                        source_a_input,
                        source_b_input,
                        int(input_size),
                        int(output_size),
                        int(decomp_length),
                        ctypes.c_uint32(round_offset),
                        int(total))

        if result_a_original is not None:
            result_a_original[...] = result_a_work.reshape(result_a_original.shape)
        if result_b_original is not None:
            result_b_original[...] = result_b_work.reshape(result_b_original.shape)
        if result_cv_original is not None:
            result_cv_original[...] = result_cv_work.reshape(result_cv_original.shape)

    @_with_device
    def negacyclic_shift(
            self,
            result,
            source,
            powers,
            *,
            batch_shape,
            minus_one: bool):

        result_arr = cupy.asarray(result)
        source_arr = cupy.asarray(source)
        if result_arr.ndim == 0 or source_arr.ndim == 0 or result_arr.shape != source_arr.shape:
            raise ValueError(f"Expected matching polynomial arrays, got {result_arr.shape} and {source_arr.shape}")

        polynomial_degree = result_arr.shape[-1]
        batch_len = _batch_len(batch_shape)
        poly_batch_shape = result_arr.shape[len(batch_shape):-1]
        poly_batch_len = _batch_len(poly_batch_shape)
        total = batch_len * poly_batch_len * polynomial_degree

        result_work, result_original = _prepare_output(
            result_arr,
            (batch_len, poly_batch_len, polynomial_degree))
        source_input = _prepare_input(
            source_arr,
            (batch_len, poly_batch_len, polynomial_degree),
            numpy.int32)
        powers_input = _prepare_input(powers, (batch_len,), numpy.int32)

        stream_ptr = int(cupy.cuda.get_current_stream().ptr)
        _launch_1d(
            self._kernels.negacyclic_shift,
            total,
            stream_ptr,
            result_work,
            source_input,
            powers_input,
            int(poly_batch_len),
            int(polynomial_degree),
            1 if minus_one else 0,
            int(total))

        if result_original is not None:
            result_original[...] = result_work.reshape(result_original.shape)


@lru_cache(maxsize=4)
def _primitives_for_device(device_id: int):
    return NvidiaKernelPrimitives(device_id=device_id)


@_with_requested_device
def combine_mux_lwe_cuda(
        ext_a,
        ext_b,
        *,
        mux_const: int,
        batch_len: int,
        input_size: int,
        stream_ptr: int | None = None,
        device_id: int | None = None):
    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).combine_mux_lwe(
        ext_a,
        ext_b,
        mux_const=mux_const,
        batch_len=batch_len,
        input_size=input_size,
        stream_ptr=stream_ptr)


@_with_requested_device
def lwe_keyswitch_cuda(
        result_a,
        result_b,
        result_cv,
        ks_a,
        ks_b,
        ks_cv,
        source_a,
        source_b,
        *,
        input_size: int,
        output_size: int,
        decomp_length: int,
        mux_const: int | None = None,
        device_id: int | None = None):

    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).lwe_keyswitch(
        result_a,
        result_b,
        result_cv,
        ks_a,
        ks_b,
        ks_cv,
        source_a,
        source_b,
        input_size=input_size,
        output_size=output_size,
        decomp_length=decomp_length,
        mux_const=mux_const)


@_with_requested_device
def fused_gate_phases_cuda(
        bara,
        barb,
        source0_a,
        source0_b,
        source1_a,
        source1_b,
        *,
        result_shape,
        gate_constant: int,
        coefficients,
        mspace_size: int,
        mux_else=None,
        device_id: int | None = None) -> bool:
    try:
        dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
        _primitives_for_device(dev).fused_gate_phases(
            bara,
            barb,
            source0_a,
            source0_b,
            source1_a,
            source1_b,
            result_shape=result_shape,
            gate_constant=gate_constant,
            coefficients=coefficients,
            mux_else=mux_else,
            mspace_size=mspace_size)
    except ValueError:
        return False
    return True


@_with_requested_device
def extract_lwe_from_tlwe_cuda(
        result_a,
        result_b,
        tlwe_a,
        *,
        batch_len: int,
        mask_size: int,
        degree: int,
        stream_ptr: int | None = None,
        device_id: int | None = None):
    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).extract_lwe_from_tlwe(
        result_a,
        result_b,
        tlwe_a,
        batch_len=batch_len,
        mask_size=mask_size,
        degree=degree,
        stream_ptr=stream_ptr)


@_with_requested_device
def modulus_switch_phases_cuda(
        bara,
        barb,
        source_a,
        source_b,
        *,
        mspace_size: int,
        device_id: int | None = None):
    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).modulus_switch_phases(
        bara,
        barb,
        source_a,
        source_b,
        mspace_size=mspace_size)


@_with_requested_device
def init_blind_rotate_accumulator_cuda(accum, powers0, powers1, bara, barb, *, mu: int, device_id: int | None = None):
    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).init_blind_rotate_accumulator(
        accum, powers0, powers1, bara, barb, mu=mu)


@_with_requested_device
def init_blind_rotate_accumulator_lut_cuda(
        accum, powers0, powers1, bara, barb, test_vectors, *, lut_indices=None, device_id: int | None = None):
    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).init_blind_rotate_accumulator_lut(
        accum, powers0, powers1, bara, barb, test_vectors, lut_indices=lut_indices)


@_with_requested_device
def negacyclic_shift_cuda(
        result,
        source,
        powers,
        *,
        powers_view: bool = False,
        powers_idx: int = 0,
        minus_one: bool = False,
        invert_powers: bool = False,
        device_id: int | None = None):

    source_arr = cupy.asarray(source)
    if source_arr.ndim == 0:
        raise ValueError("Expected a polynomial batch, got a scalar input")

    polynomial_degree = source_arr.shape[-1]
    powers_arr = cupy.asarray(powers)
    batch_shape = powers_arr.shape[:-1] if powers_view else powers_arr.shape
    batch_len = _batch_len(batch_shape)

    if powers_view:
        selected_powers = powers_arr.reshape(batch_len, powers_arr.shape[-1])[:, powers_idx]
    else:
        selected_powers = powers_arr.reshape(batch_len)

    if invert_powers:
        selected_powers = 2 * polynomial_degree - selected_powers

    selected_powers = cupy.ascontiguousarray(selected_powers.astype(numpy.int32, copy=False))

    dev = cupy.cuda.runtime.getDevice() if device_id is None else int(device_id)
    _primitives_for_device(dev).negacyclic_shift(
        result,
        source,
        selected_powers,
        batch_shape=batch_shape,
        minus_one=minus_one)
