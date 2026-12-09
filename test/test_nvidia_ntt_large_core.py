"""Host-table, offline NVRTC, and GPU A/B exactness tests for fused 4096 and 8192 NTTs."""

import uuid

import numpy
import pytest

from veyl_tfhe.transform import ntt_cpu

MODULUS = 2**64 - 2**32 + 1


def test_large_ntt_tables_and_roots():
    from veyl_tfhe.nvidia.ntt_large_core import fused_ntt4096_host_tables, fused_ntt8192_host_tables

    for degree, fn, expected_len in (
        (4096, fused_ntt4096_host_tables, 4088),
        (8192, fused_ntt8192_host_tables, 8184),
    ):
        tables = fn()
        for name in ('forward_twiddles', 'inverse_twiddles'):
            arr = tables[name]
            assert arr.dtype == numpy.uint64 and arr.shape == (expected_len,)
            assert numpy.all(arr < MODULUS) and numpy.all(arr > 0)
        psi = int(ntt_cpu.root_of_unity(2 * degree).val)
        assert pow(psi, degree, MODULUS) == MODULUS - 1
        assert pow(psi, 2 * degree, MODULUS) == 1


def test_offline_nvrtc_compile_tgsw_with_large_ntt():
    nvrtc = pytest.importorskip('cuda.bindings.nvrtc')
    from veyl_tfhe.nvidia import tgsw

    src = (
        tgsw.GOLDILOCKS_PRELUDE + tgsw.NTT2048_CORE_SOURCE + tgsw.NTT1024_CORE_SOURCE
        + tgsw.NTT_LARGE_CORE_SOURCE + tgsw._EXTERNAL_PRODUCT_SOURCE
        + tgsw._MONOLITHIC_BLIND_ROTATE_SOURCE + tgsw._FUSED_LARGE_NTT_SOURCE
        + _GPU_TEST_SOURCE
        + f'extern "C" __global__ void cache_nonce_{uuid.uuid4().hex}() {{}}\n'
    )
    err, prog = nvrtc.nvrtcCreateProgram(src.encode(), b'veyl_tgsw_external_product.cu', 0, [], [])
    assert int(err) == 0
    try:
        opts = [b'--gpu-architecture=compute_75', b'--std=c++17', b'--device-int128']
        compile_err = nvrtc.nvrtcCompileProgram(prog, len(opts), opts)[0]
        if int(compile_err) != 0:
            _, lsz = nvrtc.nvrtcGetProgramLogSize(prog)
            buf = bytearray(lsz)
            nvrtc.nvrtcGetProgramLog(prog, buf)
            pytest.fail(f'NVRTC compile failed ({compile_err}):\n{buf.decode()}')
        ptx_err, ptx_size = nvrtc.nvrtcGetPTXSize(prog)
        assert int(ptx_err) == 0 and ptx_size > 0
        ptx = bytearray(ptx_size)
        assert int(nvrtc.nvrtcGetPTX(prog, ptx)[0]) == 0
    finally:
        nvrtc.nvrtcDestroyProgram(prog)

    try:
        from cuda.bindings import nvjitlink
    except Exception:
        return
    handle = nvjitlink.create(2, ['-arch=sm_75', '-Xptxas=-v'])
    try:
        nvjitlink.add_data(handle, nvjitlink.InputType.PTX, bytes(ptx), len(ptx), 'tgsw.ptx')
        nvjitlink.complete(handle)
        log = bytearray(nvjitlink.get_info_log_size(handle))
        nvjitlink.get_info_log(handle, log)
    finally:
        nvjitlink.destroy(handle)
    text = log.decode(errors='replace')
    for kernel_name, expected_smem in (
        ('blind_rotate_4096_3x2_coop16_fused', 12288),
        ('blind_rotate_8192_3x2_coop16_fused', 24576),
    ):
        marker = f"Compiling entry function '{kernel_name}' for 'sm_75'"
        idx = text.find(marker)
        assert idx != -1, f'Missing ptxas report for {kernel_name}'
        chunk = text[idx:text.find("Compiling entry function '", idx + len(marker))]
        assert '0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads' in chunk
        assert f'{expected_smem} bytes smem' in chunk


_GPU_TEST_SOURCE = r"""
extern "C" __global__ void __launch_bounds__(512, 2) test_fused_4096_roundtrip_and_conv(
        const unsigned long long *input_u64,
        const unsigned long long *key_prepared,
        unsigned long long *roundtrip_out,
        long long *conv_out,
        const unsigned long long *fwd_twiddles,
        const unsigned long long *inv_twiddles)
{
    __shared__ unsigned long long scratch[4096];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 4096U;

    unsigned long long r[8];
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = input_u64[base + tid + 512U * k];
    ntt4096_fused_forward_registers<false>(r, scratch, fwd_twiddles, tid, true);

    unsigned long long freq[8];
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        freq[k] = r[k];

    #pragma unroll
    for (unsigned int k = 1U; k < 8U; ++k)
        r[k] = ntt2048_canonicalize<false>(r[k]);
    ntt4096_fused_inverse_registers<false, true, false>(r, scratch, inv_twiddles, tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        roundtrip_out[base + tid + 512U * k] = r[k];
    __syncthreads();

    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        r[k] = mul_mod(freq[k], key_prepared[base + tid + 512U * k]);
    ntt4096_fused_inverse_registers<true, false, false>(r, scratch, inv_twiddles, tid);
    #pragma unroll
    for (unsigned int k = 0U; k < 8U; ++k)
        conv_out[base + tid + 512U * k] = field_to_signed(r[k]);
}

extern "C" __global__ void __launch_bounds__(512, 1) test_fused_8192_forward_u64(
        const unsigned long long *input_u64,
        unsigned long long *freq_out,
        const unsigned long long *fwd_twiddles)
{
    extern __shared__ unsigned long long scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 8192U;

    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int tid_eff = tid + 512U * u;
        unsigned long long r[8];
        r[0] = input_u64[base + tid_eff];
        r[1] = ntt2048_mul_pow2_fixed<12, false>(input_u64[base + tid_eff + 1024U]);
        r[2] = ntt2048_mul_pow2_fixed<24, false>(input_u64[base + tid_eff + 2048U]);
        r[3] = ntt2048_mul_pow2_fixed<36, false>(input_u64[base + tid_eff + 3072U]);
        r[4] = ntt2048_mul_pow2_fixed<48, false>(input_u64[base + tid_eff + 4096U]);
        r[5] = ntt2048_mul_pow2_fixed<60, false>(input_u64[base + tid_eff + 5120U]);
        r[6] = ntt2048_mul_pow2_fixed<72, false>(input_u64[base + tid_eff + 6144U]);
        r[7] = ntt2048_mul_pow2_fixed<84, false>(input_u64[base + tid_eff + 7168U]);
        ntt8192_fused_forward_pass1_chunk<false>(r, scratch, tid_eff);
    }
    __syncthreads();
    ntt8192_fused_forward_passes2345_store<false, false>(
        scratch, freq_out + base, fwd_twiddles, tid);
}

extern "C" __global__ void __launch_bounds__(512, 1) test_fused_8192_inverse_roundtrip(
        const unsigned long long *freq_in,
        unsigned long long *out_u64,
        const unsigned long long *inv_twiddles)
{
    extern __shared__ unsigned long long scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 8192U;

    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = tid + 512U * u;
        unsigned long long r[4];
        r[0] = freq_in[base + b];
        r[1] = ntt2048_canonicalize<false>(freq_in[base + 2048U + b]);
        r[2] = ntt2048_canonicalize<false>(freq_in[base + 4096U + b]);
        r[3] = ntt2048_canonicalize<false>(freq_in[base + 6144U + b]);
        ntt8192_fused_inverse_pass1_chunk<false>(r, scratch, inv_twiddles, b);
    }
    __syncthreads();
    ntt8192_fused_inverse_passes234<false>(scratch, inv_twiddles, tid);
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int tid_eff = tid + 512U * u;
        unsigned long long r[8];
        ntt8192_fused_inverse_pass5_chunk<false, true, false>(r, scratch, tid_eff);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            out_u64[base + tid_eff + 1024U * k] = r[k];
    }
}

extern "C" __global__ void __launch_bounds__(512, 1) test_fused_8192_conv(
        const unsigned long long *freq_in,
        const unsigned long long *key_prepared,
        long long *conv_out,
        const unsigned long long *inv_twiddles)
{
    extern __shared__ unsigned long long scratch[];
    unsigned int tid = threadIdx.x;
    unsigned int base = blockIdx.x * 8192U;

    #pragma unroll 1
    for (unsigned int u = 0U; u < 4U; ++u)
    {
        unsigned int b = tid + 512U * u;
        unsigned long long r[4];
        #pragma unroll
        for (unsigned int k = 0U; k < 4U; ++k)
            r[k] = mul_mod(freq_in[base + 2048U * k + b], key_prepared[base + 2048U * k + b]);
        ntt8192_fused_inverse_pass1_chunk<false>(r, scratch, inv_twiddles, b);
    }
    __syncthreads();
    ntt8192_fused_inverse_passes234<false>(scratch, inv_twiddles, tid);
    #pragma unroll 1
    for (unsigned int u = 0U; u < 2U; ++u)
    {
        unsigned int tid_eff = tid + 512U * u;
        unsigned long long r[8];
        ntt8192_fused_inverse_pass5_chunk<false, false, false>(r, scratch, tid_eff);
        #pragma unroll
        for (unsigned int k = 0U; k < 8U; ++k)
            conv_out[base + tid_eff + 1024U * k] = field_to_signed(r[k]);
    }
}
"""


@pytest.fixture(scope='module')
def large_ntt_gpu():
    cupy = pytest.importorskip('cupy')
    try:
        count = cupy.cuda.runtime.getDeviceCount()
    except Exception as exc:
        pytest.skip(f'CUDA unavailable: {type(exc).__name__}: {exc}')
    if count == 0:
        pytest.skip('No CUDA device available')

    from cuda.bindings import driver
    from veyl_tfhe.nvidia import tgsw
    from veyl_tfhe.nvidia._driver import check_cuda, compile_module, launch_blockwise
    from veyl_tfhe.nvidia.ntt_large_core import fused_ntt4096_host_tables, fused_ntt8192_host_tables

    device = cupy.cuda.Device()
    attrs = device.attributes
    if attrs.get('MaxThreadsPerBlock', 0) < 512:
        pytest.skip('Device supports fewer than 512 threads per block')
    src = (
        tgsw.GOLDILOCKS_PRELUDE + tgsw.NTT2048_CORE_SOURCE + tgsw.NTT1024_CORE_SOURCE
        + tgsw.NTT_LARGE_CORE_SOURCE + tgsw._EXTERNAL_PRODUCT_SOURCE
        + tgsw._MONOLITHIC_BLIND_ROTATE_SOURCE + tgsw._FUSED_LARGE_NTT_SOURCE + _GPU_TEST_SOURCE
    )
    module, load = compile_module(device.id, f'compute_{device.compute_capability}', src, 'test_ntt_large_core.cu')
    fns = {
        '4096_prep': load('prepare_fused_4096_key'), '4096_rt_conv': load('test_fused_4096_roundtrip_and_conv'),
        '8192_fwd': load('test_fused_8192_forward_u64'), '8192_rt': load('test_fused_8192_inverse_roundtrip'),
        '8192_conv': load('test_fused_8192_conv'), '8192_prep': load('prepare_fused_8192_key'),
    }
    has_64k = attrs.get('MaxSharedMemoryPerBlockOptin', 0) >= 65536
    if has_64k:
        for name in ('8192_fwd', '8192_rt', '8192_conv', '8192_prep'):
            check_cuda(driver.cuFuncSetAttribute(
                fns[name], driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 65536),
                'cuFuncSetAttribute')
            check_cuda(driver.cuFuncSetAttribute(
                fns[name], driver.CUfunction_attribute.CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100),
                'cuFuncSetAttribute')
    t4096 = {k: cupy.asarray(v) for k, v in fused_ntt4096_host_tables().items()}
    t8192 = {k: cupy.asarray(v) for k, v in fused_ntt8192_host_tables().items()}
    return cupy, fns, t4096, t8192, launch_blockwise, has_64k, module


@pytest.mark.gpu
@pytest.mark.parametrize('degree', [4096, 8192])
def test_gpu_fused_large_ntt_matches_per_stage_random_and_adversarial(large_ntt_gpu, degree):
    from veyl_tfhe.nvidia import NegacyclicNTT, RingConfig

    cupy, fns, t4096, t8192, launch, has_64k, _module = large_ntt_gpu
    if degree == 8192 and not has_64k:
        pytest.skip('Device does not support 64 KiB opt-in shared memory for 8192')

    ntt = NegacyclicNTT(RingConfig(degree))
    rng = numpy.random.default_rng(degree * 101 + 7)
    inv_stride = 512 if degree == 4096 else 1024

    lhs_i64 = numpy.zeros((6, degree), dtype=numpy.int64)
    lhs_i64[1, 0], lhs_i64[1, degree - 1] = 1, -1
    lhs_i64[2] = numpy.resize(numpy.array([-128, 127, -32768, 32767, 0, -1, 1], dtype=numpy.int64), degree)
    lhs_i64[3] = rng.integers(-32768, 32768, size=degree, dtype=numpy.int64)
    lhs_i64[4] = rng.integers(-128, 128, size=degree, dtype=numpy.int64)
    lhs_i64[5] = rng.integers(-2**16, 2**16, size=degree, dtype=numpy.int64)

    rhs_i64 = rng.integers(-2**31, 2**31, size=(6, degree), dtype=numpy.int64)
    rhs_i64[0] = 0
    rhs_i64[1] = 0
    rhs_i64[1, 0] = 1
    rhs_i64[2] = numpy.resize(numpy.array([-2**31, 2**31 - 1, -1, 0, 1], dtype=numpy.int64), degree)

    expected_conv = ntt.multiply(lhs_i64, rhs_i64)
    key_nat = ntt.forward(rhs_i64, return_device=True)

    lhs_u64 = numpy.where(lhs_i64 >= 0, lhs_i64.astype(numpy.uint64),
                          numpy.uint64(MODULUS) - (-lhs_i64).astype(numpy.uint64))
    rt_extra = numpy.zeros((3, degree), dtype=numpy.uint64)
    rt_extra[0] = numpy.resize(numpy.array(
        [0, 1, 2**32 - 1, 2**32, MODULUS // 2, MODULUS - 2, MODULUS - 1], dtype=numpy.uint64), degree)
    rt_extra[1, 0], rt_extra[1, 4 * inv_stride] = 100, MODULUS - 102
    rt_extra[2, 3 * inv_stride], rt_extra[2, 7 * inv_stride] = MODULUS - 1, MODULUS - 5
    all_u64 = numpy.concatenate([lhs_u64, rt_extra], axis=0)
    all_keys = cupy.concatenate([key_nat, key_nat[:3]], axis=0)
    n_rows = all_u64.shape[0]
    stream = int(cupy.cuda.get_current_stream().ptr)

    in_dev = cupy.asarray(all_u64)
    rt_out = cupy.empty_like(in_dev)
    conv_out = cupy.empty((n_rows, degree), dtype=cupy.int64)

    if degree == 4096:
        key_prep = cupy.empty_like(all_keys)
        launch(fns['4096_prep'], n_rows, 512, stream, all_keys, key_prep, numpy.array(n_rows, dtype=numpy.int32))
        launch(fns['4096_rt_conv'], n_rows, 512, stream, in_dev, key_prep, rt_out, conv_out,
               t4096['forward_twiddles'], t4096['inverse_twiddles'])
    else:
        freq_buf, key_prep = cupy.empty_like(in_dev), cupy.empty_like(all_keys)
        launch(fns['8192_prep'], n_rows, 512, stream, all_keys, key_prep,
               numpy.array(n_rows, dtype=numpy.int32), shared_mem_bytes=65536)
        launch(fns['8192_fwd'], n_rows, 512, stream, in_dev, freq_buf, t8192['forward_twiddles'], shared_mem_bytes=65536)
        launch(fns['8192_rt'], n_rows, 512, stream, freq_buf, rt_out, t8192['inverse_twiddles'], shared_mem_bytes=65536)
        launch(fns['8192_conv'], n_rows, 512, stream, freq_buf, key_prep, conv_out,
               t8192['inverse_twiddles'], shared_mem_bytes=65536)

    rt_host = cupy.asnumpy(rt_out)
    assert numpy.all(rt_host < MODULUS)
    numpy.testing.assert_array_equal(rt_host, all_u64)
    numpy.testing.assert_array_equal(cupy.asnumpy(conv_out)[:6], expected_conv)


@pytest.mark.gpu
@pytest.mark.parametrize('degree,batch,steps', [(4096, 1, 1), (4096, 4, 17), (8192, 1, 3), (8192, 4, 17)])
def test_gpu_fused_large_blind_rotate_matches_generic_exact(monkeypatch, degree, batch, steps):
    cupy = pytest.importorskip('cupy')
    from veyl_tfhe.api_low_level import VeylParameters
    from veyl_tfhe.nvidia import NvidiaTGswNTT
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    params = VeylParameters(security_profile=None, tlwe_polynomial_degree=degree).tgsw_params
    backend = NvidiaTGswNTT(params)
    try:
        if not backend._fused_large_ntt_available:
            pytest.skip(f'Fused large-NTT path unavailable at degree {degree}')
        rng = numpy.random.default_rng(degree * 31 + batch * 7 + steps)
        coeffs = cupy.asarray(rng.integers(
            0, MODULUS, size=(steps, 2, params.decomp_length, 2, degree), dtype=numpy.uint64))
        key = NvidiaTransformedTGswSampleArray(params, coeffs, backend.ring)
        accum = rng.integers(-2**31, 2**31, size=(batch, 2, degree), dtype=numpy.int32)
        accum[..., :4] = [-2**31, 2**31 - 1, -1, 0]
        powers = rng.integers(0, 2 * degree, size=(batch, steps), dtype=numpy.int32)
        powers[:, :min(steps, 3)] = [0, degree, 2 * degree - 1][:min(steps, 3)]

        monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '0')
        monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '0')
        baseline = backend.blind_rotate(accum.copy(), key, powers)
        assert backend._last_blind_rotate_variant == 'generic'

        monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')
        fused = backend.blind_rotate(accum.copy(), key, powers)
        assert backend._last_blind_rotate_variant == f'generic_fused_{degree}'
        assert not backend._last_blind_rotate_fallback
        numpy.testing.assert_array_equal(fused, baseline)

        pointer = int(key.storage.data.ptr)
        workspace = backend._workspace(batch, slot=0, power_count=steps)
        assert {(pointer, 'generic'), (pointer, f'generic_fused_{degree}')} <= set(
            workspace.blind_rotate_graph_states) and key.fused
        backend.drop_key_graphs(pointer)
        assert not workspace.blind_rotate_graph_states
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('degree,steps', [(4096, 1), (4096, 17), (8192, 1), (8192, 17)])
def test_gpu_coop_large_blind_rotate_matches_fused_exact(monkeypatch, degree, steps):
    cupy = pytest.importorskip('cupy')
    from veyl_tfhe.api_low_level import VeylParameters
    from veyl_tfhe.nvidia import NvidiaTGswNTT
    from veyl_tfhe.nvidia.tgsw import NvidiaTransformedTGswSampleArray

    params = VeylParameters(security_profile=None, tlwe_polynomial_degree=degree).tgsw_params
    backend = NvidiaTGswNTT(params)
    try:
        capacity = backend._coop_large_tile_batch
        if capacity < 1:
            pytest.skip(f'Cooperative large-ring path unavailable at degree {degree}')
        rng = numpy.random.default_rng(degree * 53 + steps * 11)
        coeffs = cupy.asarray(rng.integers(
            0, MODULUS, size=(steps, 2, params.decomp_length, 2, degree), dtype=numpy.uint64))
        key = NvidiaTransformedTGswSampleArray(params, coeffs, backend.ring)

        for batch in sorted({1, capacity, capacity + 1}):
            accum = rng.integers(-2**31, 2**31, size=(batch, 2, degree), dtype=numpy.int32)
            accum[..., :4] = [-2**31, 2**31 - 1, -1, 0]
            powers = rng.integers(0, 2 * degree, size=(batch, steps), dtype=numpy.int32)
            powers[:, :min(steps, 3)] = [0, degree, 2 * degree - 1][:min(steps, 3)]

            monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')
            monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '0')
            two_kernel = backend.blind_rotate(accum.copy(), key, powers)
            assert backend._last_blind_rotate_variant == f'generic_fused_{degree}'

            monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '1')
            coop = backend.blind_rotate(accum.copy(), key, powers)
            expected_var = f'generic_coop16_{degree}_fused' if batch <= capacity else f'generic_fused_{degree}'
            assert backend._last_blind_rotate_variant == expected_var and not backend._last_blind_rotate_fallback
            numpy.testing.assert_array_equal(coop, two_kernel)
            if batch == 1:
                numpy.testing.assert_array_equal(backend.blind_rotate(accum.copy(), key, powers), two_kernel)
    finally:
        backend.close()


@pytest.mark.gpu
@pytest.mark.parametrize('degree', [4096, 8192])
def test_gpu_large_ring_full_gates_bit_identical(monkeypatch, degree):
    """Checks generic vs fused-large vs coop16-large full NAND/XOR/MUX bit-exactness."""
    cupy = pytest.importorskip('cupy')
    import veyl_tfhe
    from veyl_tfhe.tgsw import _nvidia_tgsw_backend

    cupy.get_default_memory_pool().free_all_blocks()
    with veyl_tfhe.Context(api='NVIDIA', enable_memory_pool=False) as ctx:
        params = veyl_tfhe.VeylParameters(security_profile=None, tlwe_polynomial_degree=degree)
        plan = ctx.plan_cuda_fullstack(
            parameters=params, batch_size=5, memory_fraction=1.0, reserved_memory_mb=128)
        if not plan.can_build_keys or not plan.fits_requested_batch:
            pytest.skip(f'Insufficient VRAM for full-gate degree-{degree} test')
        secret, cloud = ctx.make_key_pair(security_profile=None, tlwe_polynomial_degree=degree)
        vm = ctx.make_virtual_machine(cloud)
        backend = _nvidia_tgsw_backend(cloud.bootstrap_key.tgsw.params, device_id=ctx.thread.device_id)
        if not backend._fused_large_ntt_available:
            pytest.skip(f'Fused large-NTT path unavailable at degree {degree}')
        capacity = backend._coop_large_tile_batch

        rng = numpy.random.default_rng(degree * 19 + 5)
        for batch in sorted({1, capacity, capacity + 1} if capacity >= 1 else {4}):
            lhs = rng.integers(0, 2, size=batch, dtype=numpy.int8).astype(numpy.bool_)
            rhs = rng.integers(0, 2, size=batch, dtype=numpy.int8).astype(numpy.bool_)
            sel = rng.integers(0, 2, size=batch, dtype=numpy.int8).astype(numpy.bool_)
            ct_lhs, ct_rhs, ct_sel = ctx.encrypt(secret, lhs), ctx.encrypt(secret, rhs), ctx.encrypt(secret, sel)

            for name, args, expected in (
                ('nand', (ct_lhs, ct_rhs), ~(lhs & rhs)),
                ('xor', (ct_lhs, ct_rhs), lhs ^ rhs),
                ('mux', (ct_sel, ct_lhs, ct_rhs), numpy.where(sel, lhs, rhs)),
            ):
                monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '0')
                monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '0')
                ref_ct = getattr(vm, f'gate_{name}')(*args)
                assert backend._last_blind_rotate_variant == 'generic'

                monkeypatch.setenv('VEYL_NVIDIA_FUSED_LARGE_NTT', '1')
                fused_ct = getattr(vm, f'gate_{name}')(*args)
                assert backend._last_blind_rotate_variant == f'generic_fused_{degree}'
                numpy.testing.assert_array_equal(ctx.decrypt(secret, fused_ct), expected)
                numpy.testing.assert_array_equal(cupy.asnumpy(fused_ct.a), cupy.asnumpy(ref_ct.a))
                numpy.testing.assert_array_equal(cupy.asnumpy(fused_ct.b), cupy.asnumpy(ref_ct.b))

                if capacity >= 1:
                    monkeypatch.setenv('VEYL_NVIDIA_COOP_LARGE', '1')
                    coop_ct = getattr(vm, f'gate_{name}')(*args)
                    lanes = 2 * batch if name == 'mux' else batch
                    exp_var = f'generic_coop16_{degree}_fused' if lanes <= capacity else f'generic_fused_{degree}'
                    assert backend._last_blind_rotate_variant == exp_var and not backend._last_blind_rotate_fallback
                    numpy.testing.assert_array_equal(cupy.asnumpy(coop_ct.a), cupy.asnumpy(ref_ct.a))
                    numpy.testing.assert_array_equal(cupy.asnumpy(coop_ct.b), cupy.asnumpy(ref_ct.b))
