from contextlib import contextmanager
import pickle

import numpy

from ._env import env_flag_enabled
from ._keygen import keygen_scratch
from ._serialization import load_object
from .cpu_client import CpuThread
from .cuda_env import thread_device as _thread_device
from .memory_management import track_pooled_use
from .numeric_functions import Torus32
from .polynomials import TorusPolynomialArray, shift_tp_inverted_power
from .lwe import (
    LweParams,
    LweKey,
    LweSampleArray,
    LweKeyswitchKey,
    lwe_keyswitch,
    _ExtractedLweView,
    _lwe_keyswitch_mux,
    _lwe_batch_chunks,
    _planner,
    )
from .nvidia.profiling import stage as _profile_stage
from .tgsw import (
    TGswKey,
    TGswSampleArray,
    is_nvidia_transformed_sample_array,
    _borrow_nvidia_tgsw_backend,
    nvidia_transform_tgsw_samples,
    tgsw_encrypt_int,
    )
from .tlwe import (
    TLweSampleArray,
    tlwe_noiseless_trivial,
    tlwe_extract_lwe_samples,
    _extract_lwe_coefficients,
    )


def _direct_accumulator_enabled() -> bool:
    return env_flag_enabled(
        'VEYL_NVIDIA_DIRECT_ACCUMULATOR')


@contextmanager
def _pooled_phase_buffers(thr, memory_pool, b_shape, a_shape):
    """Acquire temporary ``(barb, bara)`` buffers and return all acquired buffers on exit."""
    if memory_pool is None:
        yield thr.array(b_shape, Torus32), thr.array(a_shape, Torus32)
        return
    itemsize = numpy.dtype(Torus32).itemsize
    acquired = []
    try:
        barb_size_bytes = int(numpy.prod(b_shape, dtype=numpy.int64)) * itemsize
        barb_buf = memory_pool.get_buffer(barb_size_bytes, dtype=Torus32)
        acquired.append(barb_buf)
        barb = barb_buf.reshape(b_shape)

        bara_size_bytes = int(numpy.prod(a_shape, dtype=numpy.int64)) * itemsize
        bara_buf = memory_pool.get_buffer(bara_size_bytes, dtype=Torus32)
        acquired.append(bara_buf)
        bara = bara_buf.reshape(a_shape)
        yield barb, bara
    finally:
        if acquired:
            memory_pool.return_buffers(acquired)


_BOOTSTRAP_KEY_FORMAT_MARKER = ('veyl-tfhe-bootstrap-key', 2)
# Torus coefficients of a key made without a GPU. The evaluator transforms them.
_COEFFICIENTS_KIND = 'coefficients'


_UNSUPPORTED_KEY_ERROR = (
    "Unsupported bootstrap key format; create the cloud key again from the secret key")


def _check_transformed(tgsw):
    if isinstance(tgsw, TGswSampleArray):
        raise ValueError(
            "A cloud key made with api='CPU' must be loaded on the GPU before use: "
            "ctx.load_cloud_key(cloud_key.dumps())")


def _check_bootstrap_key_backend(thr, tgsw):
    _check_transformed(tgsw)
    if not is_nvidia_transformed_sample_array(tgsw):
        raise ValueError(_UNSUPPORTED_KEY_ERROR)
    if thr is not None and not getattr(thr, 'nvidia_backend', False):
        raise ValueError("Only NVIDIA threads are supported; use api='NVIDIA'")


class BootstrapKey:

    def __init__(
            self, in_out_params: LweParams, tgsw):

        bk_params = tgsw.params
        accum_params = bk_params.tlwe_params
        extract_params = accum_params.extracted_lweparams

        self.in_out_params = in_out_params
        self.bk_params = bk_params
        self.accum_params = accum_params
        self.extract_params = extract_params
        self.tgsw = tgsw

    @classmethod
    def from_rng(
            cls, thr, rng, lwe_key: LweKey, tgsw_key: TGswKey):

        on_cpu = isinstance(thr, CpuThread)
        if not on_cpu and not getattr(thr, 'nvidia_backend', False):
            raise ValueError("Key generation needs an NvidiaThread or a CpuThread")
        if tgsw_key.params.tlwe_params.transform_type != 'NTT':
            raise ValueError("Full FHE key generation requires transform_type='NTT'")

        in_out_params = lwe_key.params
        bk_params = tgsw_key.params
        accum_params = bk_params.tlwe_params

        if on_cpu:
            bk = TGswSampleArray.empty(thr, bk_params, (in_out_params.size,))
            tgsw_encrypt_int(thr, rng, bk, lwe_key.key, accum_params.min_noise, tgsw_key)
            return cls(in_out_params, bk)

        import cupy
        from .tlwe import _nvidia_polynomial_multiplier

        # Persistent NTT tables belong to the caller's allocator.
        _nvidia_polynomial_multiplier(accum_params.polynomial_degree, thr.device_id)
        with keygen_scratch(cupy):
            bk = TGswSampleArray.empty(thr, bk_params, (in_out_params.size,))
            tgsw_encrypt_int(thr, rng, bk, lwe_key.key, accum_params.min_noise, tgsw_key)

        bk_transformed = nvidia_transform_tgsw_samples(
            bk, device_id=thr.device_id, return_device=True)

        return cls(in_out_params, bk_transformed)

    def dump(self, file_obj):
        if isinstance(self.tgsw, TGswSampleArray):
            kind = _COEFFICIENTS_KIND
        else:
            _check_bootstrap_key_backend(None, self.tgsw)
            kind = 'nvidia'
        pickle.dump(self.in_out_params, file_obj)
        pickle.dump(_BOOTSTRAP_KEY_FORMAT_MARKER + (kind,), file_obj)
        self.tgsw.dump(file_obj)

    @classmethod
    def load(cls, file_obj, thr):
        in_out_params = load_object(file_obj)
        next_obj = load_object(file_obj)

        if isinstance(next_obj, numpy.ndarray):
            raise ValueError("The file contains a secret key, not a cloud key")
        if not isinstance(next_obj, tuple) or next_obj[:2] != _BOOTSTRAP_KEY_FORMAT_MARKER:
            raise ValueError(_UNSUPPORTED_KEY_ERROR)
        if len(next_obj) != 3:
            raise ValueError(f"Invalid bootstrap key format marker {next_obj!r}")
        backend_kind = next_obj[2]
        if backend_kind == _COEFFICIENTS_KIND:
            return cls(in_out_params, TGswSampleArray.load(file_obj))
        if backend_kind != 'nvidia':
            raise ValueError(f"Unknown bootstrap key backend kind {backend_kind!r}")
        if isinstance(thr, CpuThread):
            raise ValueError("A cloud key made on a GPU cannot be loaded with api='CPU'")
        if thr is not None and not getattr(thr, 'nvidia_backend', False):
            raise ValueError("Only NVIDIA threads are supported; use api='NVIDIA'")

        from .nvidia import NvidiaTransformedTGswSampleArray
        with _thread_device(thr):
            tgsw = NvidiaTransformedTGswSampleArray.load(file_obj)

        _check_bootstrap_key_backend(thr, tgsw)
        return cls(in_out_params, tgsw)

    def to_thread(self, thr):
        """Return the key in the form that ``thr`` uses."""
        if isinstance(thr, CpuThread) or not isinstance(self.tgsw, TGswSampleArray):
            return self
        return BootstrapKey(self.in_out_params, nvidia_transform_tgsw_samples(
            self.tgsw, device_id=thr.device_id, return_device=True))

    def __eq__(self, other: 'BootstrapKey'):
        return (
            self.__class__ == other.__class__
            and self.in_out_params == other.in_out_params
            and self.tgsw == other.tgsw)


def blind_rotate(
        thr, accum: TLweSampleArray, bk: BootstrapKey, bara, memory_pool=None):
    """Multiply the TLWE accumulator by X raised to the encrypted rotation amount."""

    _check_bootstrap_key_backend(thr, bk.tgsw)
    with _thread_device(thr), track_pooled_use(accum):
        with _borrow_nvidia_tgsw_backend(bk.tgsw.params, thr.device_id) as backend:
            backend.blind_rotate(accum.a.coeffs, bk.tgsw, bara, return_device=True)


def blind_rotate_and_extract(
        thr, result: LweSampleArray,
        v: TorusPolynomialArray, bk: BootstrapKey, ks: LweKeyswitchKey,
        barb, bara, no_keyswitch=False, memory_pool=None):
    """Extract the test polynomial at phase barb - sum(bara[i] * s[i]) modulo 2N."""

    with _thread_device(thr):
        bk_params = bk.bk_params

        if not no_keyswitch:
            extracted_result = LweSampleArray.empty(
                thr, bk.accum_params.extracted_lweparams, result.shape_info.shape, memory_pool=memory_pool)
        else:
            extracted_result = result

        accum_params = bk_params.tlwe_params
        N = accum_params.polynomial_degree

        # Rotate the test vector by -barb before applying the encrypted mask.
        with _profile_stage('test_vector_rotation', launches=1):
            testvectbis = TorusPolynomialArray.empty(
                thr, N, extracted_result.shape_info.shape, memory_pool=memory_pool)
            shift_tp_inverted_power(thr, testvectbis, barb, v)

        with _profile_stage('tlwe_accumulator_init', launches=3):
            acc = TLweSampleArray.empty(
                thr, accum_params, extracted_result.shape_info.shape, memory_pool=memory_pool)
            tlwe_noiseless_trivial(thr, acc, testvectbis)

        with _profile_stage('blind_rotation'):
            blind_rotate(
                thr, acc, bk, bara,
                memory_pool=memory_pool)

        with _profile_stage('tlwe_to_lwe_extraction', launches=1):
            tlwe_extract_lwe_samples(thr, extracted_result, acc)

        if not no_keyswitch:
            with _profile_stage('key_switch'):
                lwe_keyswitch(thr, result, ks, extracted_result)


def bootstrap(
        thr, result: LweSampleArray, bk: BootstrapKey, ks: LweKeyswitchKey,
        mu: Torus32, x: LweSampleArray,
        no_keyswitch=False, memory_pool=None):
    """Bootstrap the sign of the input phase to an encryption of mu or -mu."""
    limit = _planner().bootstrap_lane_limit(
        bk, None if no_keyswitch else ks, getattr(thr, 'device_id', None))
    if result.b.size > limit:
        with _thread_device(thr):
            for _, dest, (src,) in _lwe_batch_chunks(result, (x,), limit):
                bootstrap(thr, dest, bk, ks, mu, src, no_keyswitch, memory_pool)
        return
    bk_tgsw = getattr(bk, 'tgsw', None)
    if (
            getattr(thr, 'nvidia_backend', False)
            and is_nvidia_transformed_sample_array(bk_tgsw)
            and _direct_accumulator_enabled()):
        device_id = getattr(thr, 'device_id', None)
        if no_keyswitch:
            with (
                    _thread_device(thr),
                    track_pooled_use(x, result),
                    _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                    _profile_stage('blind_rotation')):
                backend.blind_rotate_from_lwe(
                    x.a, x.b, bk_tgsw, mu=int(mu), extract_target=result)
            return

        def run_keyswitch(ext_a, ext_b):
            with _profile_stage('key_switch'):
                lwe_keyswitch(thr, result, ks, _ExtractedLweView(ext_a, ext_b))

        with (
                _thread_device(thr),
                track_pooled_use(x),
                _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                _profile_stage('blind_rotation')):
            backend.blind_rotate_from_lwe(
                x.a, x.b, bk_tgsw, mu=int(mu), _consume_extracted=run_keyswitch)
        return

    N = bk.accum_params.polynomial_degree

    with _thread_device(thr), _pooled_phase_buffers(
            thr, memory_pool, x.b.shape, x.a.shape) as (barb, bara):
        from .nvidia.primitives import modulus_switch_phases_cuda
        with track_pooled_use(x), _profile_stage('modulus_switch_phases', launches=1):
            modulus_switch_phases_cuda(bara, barb, x.a, x.b, mspace_size=2 * N)
        _bootstrap_from_phases(
            thr, result, bk, ks, mu, barb, bara,
            no_keyswitch=no_keyswitch, memory_pool=memory_pool)


def _bootstrap_from_phases(
        thr, result, bk, ks, mu, barb, bara,
        *, no_keyswitch=False, memory_pool=None):
    N = bk.accum_params.polynomial_degree
    if (
            getattr(thr, 'nvidia_backend', False)
            and is_nvidia_transformed_sample_array(bk.tgsw)
            and _direct_accumulator_enabled()):
        with _profile_stage('bootstrap_allocations'):
            extracted_result = result if no_keyswitch else LweSampleArray.empty(
                thr,
                bk.accum_params.extracted_lweparams,
                result.shape_info.shape,
                memory_pool=memory_pool)

        def extract(accum_coeffs):
            with _profile_stage('tlwe_to_lwe_extraction', launches=1):
                _extract_lwe_coefficients(
                    extracted_result, accum_coeffs, bk.accum_params, result.shape_info.shape)

        with (
                _borrow_nvidia_tgsw_backend(bk.tgsw.params, getattr(thr, 'device_id', None)) as backend,
                track_pooled_use(extracted_result), _profile_stage('blind_rotation')):
            backend.blind_rotate_from_mu(
                mu, barb, bara, bk.tgsw, _consume=extract)
        if not no_keyswitch:
            with _profile_stage('key_switch'):
                lwe_keyswitch(thr, result, ks, extracted_result)
        return

    with _profile_stage('bootstrap_allocations'):
        testvect = TorusPolynomialArray.empty(
            thr, N, result.shape_info.shape, memory_pool=memory_pool)

    with _profile_stage('test_vector_fill', launches=1):
        testvect.coeffs.fill(mu)

    blind_rotate_and_extract(
        thr, result, testvect, bk, ks, barb, bara,
        no_keyswitch=no_keyswitch, memory_pool=memory_pool)


def bootstrap_lut(
        thr, result: LweSampleArray, bk: BootstrapKey, ks: LweKeyswitchKey,
        test_vectors, x: LweSampleArray,
        *, lut_indices=None, no_keyswitch=False, memory_pool=None):
    """Programmable bootstrap evaluating arbitrary negacyclic test polynomial(s) on ``x``."""
    limit = _planner().bootstrap_lane_limit(
        bk, None if no_keyswitch else ks, getattr(thr, 'device_id', None))
    if result.b.size > limit:
        with _thread_device(thr):
            vectors = test_vectors if hasattr(test_vectors, 'ndim') else numpy.asarray(test_vectors)
            degree = bk.accum_params.polynomial_degree
            indices = lut_indices
            if indices is not None:
                if vectors.ndim > 2:
                    raise ValueError("test_vectors with lut_indices must be 1D or 2D")
                if not hasattr(indices, 'reshape'):
                    indices = numpy.asarray(indices)
                indices = indices.reshape(result.shape)
            per_lane = indices is None and vectors.shape not in ((degree,), (1, degree))
            if per_lane:
                if vectors.shape == (result.b.size, degree):
                    vectors = vectors.reshape(result.shape + (degree,))
                elif vectors.shape != result.shape + (degree,):
                    raise ValueError("Expected one test vector per lane")
            for index, dest, (src,) in _lwe_batch_chunks(result, (x,), limit):
                bootstrap_lut(thr, dest, bk, ks, vectors[index] if per_lane else vectors, src,
                              lut_indices=None if indices is None else indices[index],
                              no_keyswitch=no_keyswitch, memory_pool=memory_pool)
        return
    bk_tgsw = getattr(bk, 'tgsw', None)
    if (
            getattr(thr, 'nvidia_backend', False)
            and is_nvidia_transformed_sample_array(bk_tgsw)
            and _direct_accumulator_enabled()):
        device_id = getattr(thr, 'device_id', None)
        if no_keyswitch:
            with (
                    _thread_device(thr),
                    track_pooled_use(x, result),
                    _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                    _profile_stage('blind_rotation')):
                backend.blind_rotate_from_lwe(
                    x.a, x.b, bk_tgsw,
                    test_vectors=test_vectors, lut_indices=lut_indices,
                    extract_target=result)
            return

        def run_keyswitch(ext_a, ext_b):
            with _profile_stage('key_switch'):
                lwe_keyswitch(thr, result, ks, _ExtractedLweView(ext_a, ext_b))

        with (
                _thread_device(thr),
                track_pooled_use(x),
                _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                _profile_stage('blind_rotation')):
            backend.blind_rotate_from_lwe(
                x.a, x.b, bk_tgsw,
                test_vectors=test_vectors, lut_indices=lut_indices,
                _consume_extracted=run_keyswitch)
        return

    N = bk.accum_params.polynomial_degree

    with _thread_device(thr), _pooled_phase_buffers(
            thr, memory_pool, x.b.shape, x.a.shape) as (barb, bara):
        from .nvidia.primitives import modulus_switch_phases_cuda
        with track_pooled_use(x), _profile_stage('modulus_switch_phases', launches=1):
            modulus_switch_phases_cuda(bara, barb, x.a, x.b, mspace_size=2 * N)
        _bootstrap_lut_from_phases(
            thr, result, bk, ks, test_vectors, barb, bara,
            lut_indices=lut_indices, no_keyswitch=no_keyswitch, memory_pool=memory_pool)


def _bootstrap_lut_from_phases(
        thr, result, bk, ks, test_vectors, barb, bara,
        *, lut_indices=None, no_keyswitch=False, memory_pool=None):
    N = bk.accum_params.polynomial_degree
    if (
            getattr(thr, 'nvidia_backend', False)
            and is_nvidia_transformed_sample_array(bk.tgsw)
            and _direct_accumulator_enabled()):
        with _profile_stage('bootstrap_allocations'):
            extracted_result = result if no_keyswitch else LweSampleArray.empty(
                thr,
                bk.accum_params.extracted_lweparams,
                result.shape_info.shape,
                memory_pool=memory_pool)

        def extract(accum_coeffs):
            with _profile_stage('tlwe_to_lwe_extraction', launches=1):
                _extract_lwe_coefficients(
                    extracted_result, accum_coeffs, bk.accum_params, result.shape_info.shape)

        with (
                _borrow_nvidia_tgsw_backend(bk.tgsw.params, getattr(thr, 'device_id', None)) as backend,
                track_pooled_use(extracted_result), _profile_stage('blind_rotation')):
            backend.blind_rotate_from_test_vector(
                test_vectors, barb, bara, bk.tgsw, lut_indices=lut_indices, _consume=extract)
        if not no_keyswitch:
            with _profile_stage('key_switch'):
                lwe_keyswitch(thr, result, ks, extracted_result)
        return

    import cupy
    shape = result.shape_info.shape
    batch_len = int(numpy.prod(shape, dtype=numpy.int64)) if shape else 1
    tv_dev = cupy.asarray(test_vectors, dtype=Torus32)
    with _profile_stage('bootstrap_allocations'):
        testvect = TorusPolynomialArray.empty(
            thr, N, shape, memory_pool=memory_pool)
    if lut_indices is not None:
        idx_dev = cupy.asarray(lut_indices, dtype=numpy.int32).reshape(batch_len)
        testvect.coeffs.reshape(batch_len, N)[...] = tv_dev.reshape(-1, N)[idx_dev]
    elif tv_dev.size == N:
        testvect.coeffs.reshape(batch_len, N)[...] = tv_dev.reshape(1, N)
    else:
        testvect.coeffs.reshape(batch_len, N)[...] = tv_dev.reshape(batch_len, N)

    blind_rotate_and_extract(
        thr, result, testvect, bk, ks, barb, bara,
        no_keyswitch=no_keyswitch, memory_pool=memory_pool)


def _direct_fused_gate_enabled(thr, bk) -> bool:
    return (
        getattr(thr, 'nvidia_backend', False)
        and is_nvidia_transformed_sample_array(getattr(bk, 'tgsw', None))
        and _direct_accumulator_enabled())


def bootstrap_fused_gate(
        thr, result, bk, ks, mu, sources, gate_constant, coefficients,
        *, no_keyswitch=False, memory_pool=None, mux_else=None, mux_const=None) -> bool:
    """Bootstrap a linear gate, optionally pairing both MUX branches along axis zero."""
    device_id = getattr(thr, 'device_id', None)
    shape = result.shape_info.shape
    if mux_else is not None and not no_keyswitch:
        if mux_const is None:
            raise ValueError("mux_const is required when key-switching a MUX batch")
        planner = _planner()
        if (2 * result.b.size > planner.bootstrap_lane_limit(bk, None, device_id)
                or result.b.size > planner.keyswitch_lane_limit(ks, device_id)):
            return False
        rotate_shape = (2,) + shape
    else:
        if result.b.size > _planner().bootstrap_lane_limit(
                bk, None if no_keyswitch else ks, device_id):
            return False
        rotate_shape = shape

    bk_tgsw = getattr(bk, 'tgsw', None)
    if _direct_fused_gate_enabled(thr, bk) and not (no_keyswitch and mux_else is not None):
        if no_keyswitch:
            with (
                    _thread_device(thr),
                    track_pooled_use(*sources, result),
                    _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                    _profile_stage('blind_rotation')):
                return backend.blind_rotate_fused_gate(
                    sources[0].a,
                    sources[0].b,
                    sources[1].a,
                    sources[1].b,
                    bk_tgsw,
                    result_shape=rotate_shape,
                    gate_constant=int(gate_constant),
                    coefficients=coefficients,
                    mu=int(mu),
                    extract_target=result)

        mux_else_arrays = (mux_else.a, mux_else.b) if mux_else is not None else None
        if mux_else is not None:
            mux_const_int = int(mux_const)

            def run_keyswitch(ext_a, ext_b):
                with _profile_stage('key_switch'):
                    _lwe_keyswitch_mux(thr, result, ks, ext_a, ext_b, mux_const_int)

            tracked = (*sources, mux_else)
        else:
            def run_keyswitch(ext_a, ext_b):
                with _profile_stage('key_switch'):
                    lwe_keyswitch(thr, result, ks, _ExtractedLweView(ext_a, ext_b))

            tracked = sources

        with (
                _thread_device(thr),
                track_pooled_use(*tracked),
                _borrow_nvidia_tgsw_backend(bk_tgsw.params, device_id) as backend,
                _profile_stage('blind_rotation')):
            return backend.blind_rotate_fused_gate(
                sources[0].a,
                sources[0].b,
                sources[1].a,
                sources[1].b,
                bk_tgsw,
                result_shape=rotate_shape,
                gate_constant=int(gate_constant),
                coefficients=coefficients,
                mu=int(mu),
                mux_else=mux_else_arrays,
                _consume_extracted=run_keyswitch)

    if mux_else is not None and not no_keyswitch:
        return False

    from .nvidia.primitives import fused_gate_phases_cuda

    N = bk.accum_params.polynomial_degree
    lwe_size = bk.in_out_params.size
    with _thread_device(thr), _pooled_phase_buffers(
            thr, memory_pool, shape, shape + (lwe_size,)) as (barb, bara):
        with track_pooled_use(*sources, mux_else), _profile_stage('fused_gate_phases', launches=1):
            fused = fused_gate_phases_cuda(
                bara,
                barb,
                sources[0].a,
                sources[0].b,
                sources[1].a,
                sources[1].b,
                result_shape=shape,
                gate_constant=int(gate_constant),
                coefficients=coefficients,
                mux_else=(mux_else.a, mux_else.b) if mux_else is not None else None,
                mspace_size=2 * N)
        if not fused:
            return False
        _bootstrap_from_phases(
            thr, result, bk, ks, mu, barb, bara,
            no_keyswitch=no_keyswitch, memory_pool=memory_pool)
        return True
