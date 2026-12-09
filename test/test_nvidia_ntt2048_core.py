"""Host-table and GPU exactness checks for both input layouts of the degree-2048 NTT core."""

import numpy
import pytest

from veyl_tfhe.nvidia.ntt2048_core import fused_ntt2048_host_tables
from veyl_tfhe.transform import ntt_cpu


DEGREE = 2048
MODULUS = 2**64 - 2**32 + 1


def _bitrev(value, bits):
    return int(f'{value:0{bits}b}'[::-1], 2)


def _residues():
    rng = numpy.random.default_rng(2048192)
    boundaries = {0, 1, 2, MODULUS // 2, MODULUS - 2, MODULUS - 1}
    for k in range(64):
        boundaries.update(x for x in (2**k - 1, 2**k, 2**k + 1) if x < MODULUS)
    return numpy.array(sorted(boundaries) + rng.integers(
        0, MODULUS, size=512, dtype=numpy.uint64).tolist(), dtype=numpy.uint64)


def _field_operand_pairs():
    word = 2**32
    boundaries = {0, 1, 2, MODULUS // 2, MODULUS - 2, MODULUS - 1}
    for high in (0, 1, 2, 0x7fffffff, 0x80000000, 0xfffffffe, 0xffffffff):
        for delta in (-2, -1, 0, 1, 2):
            value = high * word + delta
            if 0 <= value < MODULUS:
                boundaries.add(value)
    pairs = [(a, b) for a in sorted(boundaries) for b in sorted(boundaries)]
    for a in sorted(boundaries):
        for center in (MODULUS - a, 2**64 - a, a):
            pairs.extend((a, b) for b in (center - 1, center, center + 1) if 0 <= b < MODULUS)
    rng = numpy.random.default_rng(20483264)
    pairs.extend(map(tuple, rng.integers(0, MODULUS, size=(4096, 2), dtype=numpy.uint64).tolist()))
    return numpy.asarray(pairs, dtype=numpy.uint64).T.copy()


def _cpu_radix2(values, root):
    data = list(map(int, values))
    n = len(data)
    half = 1
    while half < n:
        for start in range(0, n, 2 * half):
            for offset in range(half):
                left, right = start + offset, start + offset + half
                u = data[left]
                v = data[right] * pow(root, offset * n // (2 * half), MODULUS) % MODULUS
                data[left], data[right] = (u + v) % MODULUS, (u - v) % MODULUS
        half *= 2
    return data


def test_fused_2048_host_tables_structure_and_roots():
    tables = fused_ntt2048_host_tables()
    fwd = tables['forward_twiddles']
    inv = tables['inverse_twiddles']
    assert fwd.dtype == numpy.uint64 and inv.dtype == numpy.uint64
    assert fwd.shape == inv.shape and fwd.size > 0
    assert numpy.all(fwd < MODULUS) and numpy.all(inv < MODULUS)
    assert numpy.all(fwd > 0) and numpy.all(inv > 0)
    psi = int(ntt_cpu.root_of_unity(2 * DEGREE).val)
    assert pow(psi, DEGREE, MODULUS) == MODULUS - 1
    assert pow(psi, 2 * DEGREE, MODULUS) == 1


_MICRO_KERNEL_SOURCE = r"""
extern "C" __global__ void test_ntt2048_pow2(
        const unsigned long long *input, unsigned long long *output, int count)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < count * 192) output[i] = ntt2048_mul_pow2(input[i / 192], i % 192);
}

extern "C" __global__ void test_ntt2048_fixed_roots(
        const unsigned long long *input, unsigned long long *output, int count)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    unsigned long long x = input[i];
    output[6*i] = ntt2048_mul_pow2_fixed<24>(x);
    output[6*i+1] = ntt2048_mul_pow2_fixed<48>(x);
    output[6*i+2] = ntt2048_mul_pow2_fixed<72>(x);
    output[6*i+3] = ntt2048_mul_pow2_fixed<120>(x);
    output[6*i+4] = ntt2048_mul_pow2_fixed<144>(x);
    output[6*i+5] = ntt2048_mul_pow2_fixed<168>(x);
}

extern "C" __global__ void test_ntt2048_field(
        const unsigned long long *a, const unsigned long long *b,
        unsigned long long *output, int count)
{
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= count) return;
    output[2*i] = ntt2048_add(a[i], b[i]);
    output[2*i+1] = ntt2048_sub(a[i], b[i]);
}

template<bool Candidate>
__device__ __forceinline__ void test_ntt2048_transform(
        const unsigned long long *input, unsigned long long *output,
        const unsigned int *bitrev, const unsigned long long *twiddles,
        const unsigned long long *twist, int inverse, int mode,
        unsigned long long *data)
{
    unsigned int tid = threadIdx.x;
    int base = (int)blockIdx.x * 2048;
    for (unsigned int i = tid; i < 2048; i += blockDim.x)
    {
        unsigned long long value = input[base + i];
        if (mode == 1) value = mul_mod(signed_to_field((long long)value), twist[i]);
        unsigned int dst = bitrev[i];
        if constexpr (Candidate && TEST_SWIZZLED_INPUT) dst = ntt2048_swizzle(dst);
        data[dst] = value;
    }
    __syncthreads();
    if (Candidate)
    {
        if (inverse) ntt2048_inverse_core_unscaled<TEST_SWIZZLED_INPUT>(data, twiddles, tid);
        else ntt2048_forward_core<TEST_SWIZZLED_INPUT>(data, twiddles, tid);
    }
    else shared_ntt_inplace_2048(data, twiddles, tid);
    for (unsigned int i = tid; i < 2048; i += blockDim.x)
    {
        unsigned long long value = data[i];
        if (mode == 2) value = (unsigned long long)field_to_signed(mul_mod(value, twist[i]));
        output[base + i] = value;
    }
}

extern "C" __global__ void test_ntt2048_reference(
        const unsigned long long *input, unsigned long long *output,
        const unsigned int *bitrev, const unsigned long long *twiddles,
        const unsigned long long *twist, int inverse, int mode)
{
    extern __shared__ unsigned long long data[];
    test_ntt2048_transform<false>(input, output, bitrev, twiddles, twist, inverse, mode, data);
}

extern "C" __global__ void test_ntt2048_candidate(
        const unsigned long long *input, unsigned long long *output,
        const unsigned int *bitrev, const unsigned long long *twiddles,
        const unsigned long long *twist, int inverse, int mode)
{
    extern __shared__ unsigned long long data[];
    test_ntt2048_transform<true>(input, output, bitrev, twiddles, twist, inverse, mode, data);
}

extern "C" __global__ void test_ntt2048_registers(
        const unsigned long long *input, unsigned long long *output,
        const unsigned int *bitrev, const unsigned long long *twiddles,
        const unsigned long long *twist, int inverse, int mode)
{
    extern __shared__ unsigned long long data[];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 2048;
    for (unsigned int i = tid; i < 2048; i += 256)
    {
        unsigned long long value = input[base + i];
        if (mode == 1) value = mul_mod(signed_to_field((long long)value), twist[i]);
        unsigned int dst = bitrev[i];
        if constexpr (TEST_SWIZZLED_INPUT) dst = ntt2048_swizzle(dst);
        data[dst] = value;
    }
    __syncthreads();
    unsigned long long r[8];
    ntt2048_forward_core_registers<TEST_SWIZZLED_INPUT>(data, twiddles, tid, r);
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k) output[base + tid + 256 * k] = r[k];
}

extern "C" __global__ void test_ntt2048_register_groups(
        const unsigned long long *input, unsigned long long *output,
        const unsigned int *bitrev, const unsigned long long *twiddles)
{
    extern __shared__ unsigned long long data[];
    unsigned int group = threadIdx.x >> 8;
    unsigned int tid = threadIdx.x & 255;
    unsigned int base = (blockIdx.x * 2 + group) * 2048;
    unsigned long long *scratch = data + group * 2048;
    for (unsigned int i = tid; i < 2048; i += 256)
    {
        unsigned int dst = bitrev[i];
        if constexpr (TEST_SWIZZLED_INPUT) dst = ntt2048_swizzle(dst);
        scratch[dst] = input[base + i];
    }
    __syncthreads();
    unsigned long long r[8];
    ntt2048_forward_core_registers<TEST_SWIZZLED_INPUT>(scratch, twiddles, tid, r);
    #pragma unroll
    for (unsigned int k = 0; k < 8; ++k) output[base + tid + 256 * k] = r[k];
}

extern "C" __global__ void test_ntt2048_fused_conv(
        const int *digits,
        const unsigned long long *key_natural,
        long long *output,
        const unsigned long long *fwd_twiddles,
        const unsigned long long *inv_twiddles)
{
    __shared__ unsigned long long scratch[2048];
    __shared__ unsigned long long key_prep[2048];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 2048U;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int i = tid + 256U * k;
        scratch[i ^ ((i >> 4) & 15U)] = key_natural[base + i];
    }
    __syncthreads();
    unsigned int br8 = __brev(tid) >> 24;
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
    {
        unsigned int br3 = ((k & 1U) << 2) | (k & 2U) | (k >> 2);
        unsigned int src_i = 256U * br3 + br8;
        key_prep[tid + 256U * k] = ntt2048_mul_pow2_fixed<181>(
            scratch[src_i ^ ((src_i >> 4) & 15U)]);
    }
    __syncthreads();
    unsigned long long r[8];
    r[0] = ntt2048_digit_twist_p1<0>(digits[base + tid]);
    r[1] = ntt2048_digit_twist_p1<1>(digits[base + tid + 256U]);
    r[2] = ntt2048_digit_twist_p1<2>(digits[base + tid + 512U]);
    r[3] = ntt2048_digit_twist_p1<3>(digits[base + tid + 768U]);
    r[4] = ntt2048_digit_twist_p1<4>(digits[base + tid + 1024U]);
    r[5] = ntt2048_digit_twist_p1<5>(digits[base + tid + 1280U]);
    r[6] = ntt2048_digit_twist_p1<6>(digits[base + tid + 1536U]);
    r[7] = ntt2048_digit_twist_p1<7>(digits[base + tid + 1792U]);
    ntt2048_fused_forward_from_twisted_p1<false, true>(r, scratch, fwd_twiddles, tid, true);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = mul_mod(r[k], key_prep[tid + 256U * k]);
    ntt2048_fused_inverse_registers<false, true, false>(r, scratch, inv_twiddles, tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        output[base + tid + 256U * k] = field_to_signed(r[k]);
}
"""


def _cuda_source(swizzled_input=False):
    from veyl_tfhe.nvidia.field_arithmetic import GOLDILOCKS_PRELUDE
    from veyl_tfhe.nvidia.ntt1024_core import NTT1024_CORE_SOURCE
    from veyl_tfhe.nvidia.ntt2048_core import NTT2048_CORE_SOURCE
    from veyl_tfhe.nvidia.tgsw import _EXTERNAL_PRODUCT_SOURCE, _MONOLITHIC_BLIND_ROTATE_SOURCE

    return (GOLDILOCKS_PRELUDE + NTT2048_CORE_SOURCE + NTT1024_CORE_SOURCE
            + _EXTERNAL_PRODUCT_SOURCE + _MONOLITHIC_BLIND_ROTATE_SOURCE
            + f'\nconstexpr bool TEST_SWIZZLED_INPUT = {str(swizzled_input).lower()};\n'
            + _MICRO_KERNEL_SOURCE)


@pytest.fixture(scope='module', params=[False, True], ids=['linear_input', 'swizzled_input'])
def gpu(request):
    cupy = pytest.importorskip('cupy')
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f'CUDA unavailable: {type(exc).__name__}: {exc}')
    if count == 0:
        pytest.skip('No CUDA device available')

    from cuda.bindings import driver
    from veyl_tfhe.nvidia._driver import check_cuda, compile_module, launch_1d, launch_blockwise
    from veyl_tfhe.nvidia.ntt import _host_tables

    device = cupy.cuda.Device()
    module, load = compile_module(device.id, f'compute_{device.compute_capability}',
                                  _cuda_source(request.param), 'test_ntt2048_core.cu')
    functions = {name: load('test_ntt2048_' + name)
                 for name in ('reference', 'candidate', 'pow2', 'fixed_roots', 'field',
                              'registers', 'register_groups', 'fused_conv')}
    attr = driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES
    for name in ('reference', 'candidate', 'registers', 'register_groups'):
        check_cuda(driver.cuFuncSetAttribute(functions[name], attr, 65536), 'cuFuncSetAttribute')
    tables = {name: cupy.asarray(value) for name, value in _host_tables(DEGREE).items()}
    return cupy, functions, tables, launch_blockwise, launch_1d, module


def _gpu_transform(gpu, values, variant, inverse=False, mode=0):
    cupy, functions, tables, launch, _, _module = gpu
    source = cupy.asarray(numpy.asarray(values).reshape(-1, DEGREE))
    output = cupy.empty(source.shape, dtype=cupy.uint64)
    threads = 256 if variant in ('candidate', 'registers') else 512
    launch(functions[variant], source.shape[0], threads, cupy.cuda.get_current_stream().ptr,
           source, output, tables['bitrev'],
           tables['inverse_twiddles' if inverse else 'forward_twiddles'],
           tables['inverse_twist_scaled' if inverse else 'forward_twist'],
           numpy.int32(inverse), numpy.int32(mode), shared_mem_bytes=65536)
    result = cupy.asnumpy(output)
    return result.view(numpy.int64) if mode == 2 else result


def _all_patterns():
    basis = numpy.zeros((4, DEGREE), dtype=numpy.uint64)
    for row, pos in enumerate((0, 1, 31, 2047)):
        basis[row, pos] = 1 if row % 2 == 0 else MODULUS - 1
    decomp = numpy.array([[int(x) % MODULUS for x in row] for row in (
        [-512] * DEGREE, [511] * DEGREE, [(i % 1024) - 512 for i in range(DEGREE)])], dtype=numpy.uint64)
    return numpy.vstack([
        numpy.zeros((1, DEGREE), dtype=numpy.uint64),
        basis,
        numpy.tile(numpy.array([1, MODULUS - 1], dtype=numpy.uint64), (1, DEGREE // 2)),
        decomp,
        numpy.tile(numpy.array([0, 1, 2**32 - 1, 2**32, MODULUS // 2, MODULUS - 2, MODULUS - 1, 2],
                               dtype=numpy.uint64), (1, DEGREE // 8)),
        numpy.random.default_rng(20486432).integers(0, MODULUS, size=(4, DEGREE), dtype=numpy.uint64),
    ])


@pytest.mark.gpu
def test_mul_pow2_and_branchless_field_arithmetic(gpu):
    cupy, functions, _, _, launch, _module = gpu
    values = _residues()
    output = cupy.empty((len(values), 192), dtype=cupy.uint64)
    launch(functions['pow2'], output.size, cupy.cuda.get_current_stream().ptr,
           cupy.asarray(values), output, numpy.int32(len(values)))
    expected = numpy.array([[int(x) * pow(2, k, MODULUS) % MODULUS
                             for k in range(192)] for x in values], dtype=numpy.uint64)
    numpy.testing.assert_array_equal(cupy.asnumpy(output), expected)
    fixed = cupy.empty((len(values), 6), dtype=cupy.uint64)
    launch(functions['fixed_roots'], len(values), cupy.cuda.get_current_stream().ptr,
           cupy.asarray(values), fixed, numpy.int32(len(values)))
    numpy.testing.assert_array_equal(cupy.asnumpy(fixed), expected[:, [24, 48, 72, 120, 144, 168]])

    a, b = _field_operand_pairs()
    field_out = cupy.empty((len(a), 2), dtype=cupy.uint64)
    launch(functions['field'], len(a), cupy.cuda.get_current_stream().ptr,
           cupy.asarray(a), cupy.asarray(b), field_out, numpy.int32(len(a)))
    exp_field = numpy.array([[(int(x) + int(y)) % MODULUS, (int(x) - int(y)) % MODULUS]
                             for x, y in zip(a, b)], dtype=numpy.uint64)
    actual = cupy.asnumpy(field_out)
    assert numpy.all(actual < MODULUS)
    numpy.testing.assert_array_equal(actual, exp_field)


@pytest.mark.gpu
@pytest.mark.parametrize('inverse', [False, True])
def test_core_matches_shared_helper_and_cpu(gpu, inverse):
    values = _all_patterns()
    reference = _gpu_transform(gpu, values, 'reference', inverse)
    candidate = _gpu_transform(gpu, values, 'candidate', inverse)
    numpy.testing.assert_array_equal(candidate, reference)
    root = int(ntt_cpu.root_of_unity(DEGREE).val)
    if inverse:
        root = pow(root, -1, MODULUS)
    bitrev = [_bitrev(i, 11) for i in range(DEGREE)]
    expected = [_cpu_radix2(row[bitrev], root) for row in values]
    numpy.testing.assert_array_equal(candidate, numpy.array(expected, dtype=numpy.uint64))


@pytest.mark.gpu
def test_register_outputs_and_groups_match_shared_helper(gpu):
    values = _all_patterns()
    expected = _gpu_transform(gpu, values, 'reference')
    numpy.testing.assert_array_equal(_gpu_transform(gpu, values, 'registers'), expected)

    cupy, functions, tables, launch, _, _module = gpu
    paired = numpy.empty((2 * len(values), DEGREE), dtype=numpy.uint64)
    paired[::2] = values
    paired[1::2] = numpy.random.default_rng(512256).integers(0, MODULUS, size=values.shape, dtype=numpy.uint64)
    source = cupy.asarray(paired)
    output = cupy.empty_like(source)
    launch(functions['register_groups'], len(values), 512, cupy.cuda.get_current_stream().ptr,
           source, output, tables['bitrev'], tables['forward_twiddles'], shared_mem_bytes=65536)
    numpy.testing.assert_array_equal(cupy.asnumpy(output), _gpu_transform(gpu, paired, 'reference'))


@pytest.mark.gpu
def test_negacyclic_wrapper_and_fused_conv_match_existing_ntt(gpu):
    from veyl_tfhe.nvidia import NegacyclicNTT, RingConfig

    cupy, functions, _, launch, _, _module = gpu
    ntt = NegacyclicNTT(RingConfig(DEGREE))
    rng = numpy.random.default_rng(20482048)

    fwd_vals = rng.integers(-2**31, 2**31, size=(3, DEGREE), dtype=numpy.int64)
    fwd_vals[0] = numpy.resize(numpy.array([0, -512, 511, -1, 1], dtype=numpy.int64), DEGREE)
    expected_fwd = ntt.forward(fwd_vals)
    actual_fwd = _gpu_transform(gpu, fwd_vals, 'candidate', mode=1)
    numpy.testing.assert_array_equal(actual_fwd, expected_fwd)
    numpy.testing.assert_array_equal(_gpu_transform(gpu, fwd_vals, 'registers', mode=1), expected_fwd)
    numpy.testing.assert_array_equal(_gpu_transform(gpu, actual_fwd, 'candidate', inverse=True, mode=2), fwd_vals)

    inv_vals = rng.integers(0, MODULUS, size=(3, DEGREE), dtype=numpy.uint64)
    numpy.testing.assert_array_equal(
        _gpu_transform(gpu, inv_vals, 'candidate', inverse=True, mode=2), ntt.inverse(inv_vals))

    fused_tables = {k: cupy.asarray(v) for k, v in fused_ntt2048_host_tables().items()}
    digits = rng.integers(-512, 512, size=(4, DEGREE), dtype=numpy.int32)
    digits[0] = numpy.resize(numpy.array([0, -512, 511, -1, 1], dtype=numpy.int32), DEGREE)
    rhs = rng.integers(-2**31, 2**31, size=(4, DEGREE), dtype=numpy.int64)
    key_nat = ntt.forward(rhs, return_device=True)
    output = cupy.empty((4, DEGREE), dtype=numpy.int64)
    launch(functions['fused_conv'], 4, 256, cupy.cuda.get_current_stream().ptr,
           cupy.asarray(digits), key_nat, output,
           fused_tables['forward_twiddles'], fused_tables['inverse_twiddles'])
    numpy.testing.assert_array_equal(cupy.asnumpy(output), ntt.multiply(digits.astype(numpy.int64), rhs))
