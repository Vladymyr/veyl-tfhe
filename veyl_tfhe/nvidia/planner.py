from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from importlib.util import find_spec
import math
import os
import sys

import numpy

from .._env import env_flag_enabled, env_mode_with_fallback
from .._keygen import (
    BOOTSTRAP_CHUNK_BYTES,
    KEYSWITCH_CHUNK_BYTES,
    bootstrap_chunk_row_bytes,
    keygen_chunk_size,
    keyswitch_chunk_row_bytes,
    seeded_keyswitch_enabled,
)
from ..cuda_env import ensure_cuda_path
from ..parameter_tuning import recommended_decomposition_parameters
from . import _workspace
from ._workspace import workspace_cache_budget_bytes
from .config import recommended_ring_degrees
from .ntt2048_crt import NTT2048_FIELD_CRT28, normalize_ntt2048_field
from .runtime import NvidiaDeviceInfo, NvidiaMemoryInfo, NvidiaRuntime


_DEFAULT_LWE_DIMENSION = 500
_DEFAULT_TLWE_MASK_SIZE = 1
# Matches the cooperative kernel dispatch cap in nvidia/tgsw.py.
_COOP_2048_MAX_BATCH = 8
_COOP_2048_MAX_BATCH_ENV = 'VEYL_NVIDIA_COOP_2048_MAX_BATCH'


def _coop_2048_max_batch(sm_count: int | None = None) -> int:
    """Return the degree-2048 cooperative launch batch cap.

    Preserves the default cap (8) unless ``VEYL_NVIDIA_COOP_2048_MAX_BATCH``
    explicitly opts in. Higher caps apply only on larger GPUs (>16 SMs),
    bounded by ``sm_count // 2`` and the live kernel occupancy check.
    """
    raw = os.environ.get(_COOP_2048_MAX_BATCH_ENV)
    if raw is None:
        return _COOP_2048_MAX_BATCH
    token = raw.strip().lower()
    if not token:
        return _COOP_2048_MAX_BATCH
    large_gpu_cap = (
        sm_count // 2
        if sm_count is not None and sm_count > 2 * _COOP_2048_MAX_BATCH
        else _COOP_2048_MAX_BATCH)
    if token == 'auto':
        return large_gpu_cap
    try:
        requested = int(token)
    except ValueError:
        return _COOP_2048_MAX_BATCH
    if requested < 1:
        return _COOP_2048_MAX_BATCH
    return min(requested, large_gpu_cap)

_MIB = 1024 * 1024
_INT32_BYTES = numpy.dtype(numpy.int32).itemsize
_FLOAT32_BYTES = numpy.dtype(numpy.float32).itemsize
_UINT64_BYTES = numpy.dtype(numpy.uint64).itemsize
_INT64_BYTES = numpy.dtype(numpy.int64).itemsize
_EXPECTED_GRAPH_RUNTIME_OVERHEAD_BYTES = 8 * _MIB
_KEYGEN_ALLOCATOR_HEADROOM_BYTES = _MIB


MAX_GATE_LANES = None
_INT_MAX = (1 << 31) - 1


def lane_limit(elements_per_lane):
    """Maximum lanes whose largest flattened signed CUDA count fits."""
    if elements_per_lane < 1:
        raise ValueError(f"elements_per_lane must be positive, got {elements_per_lane}")
    limit = _INT_MAX // elements_per_lane
    if limit < 1:
        raise ValueError("A single lane exceeds the CUDA kernel index capacity")
    return limit


def _lane_settings(device_id):
    value = MAX_GATE_LANES if MAX_GATE_LANES is not None else os.getenv('VEYL_MAX_GATE_LANES')
    if value is None or (isinstance(value, str) and not value.strip()):
        return workspace_cache_budget_bytes(device_id), None
    value = int(value)
    if value < 1:
        raise ValueError(f"VEYL_MAX_GATE_LANES must be positive, got {value}")
    return None, value


def _device_sms(device_id, override):
    if override is not None:
        return 1
    device = _workspace.device_info(0 if device_id is None else device_id)
    return max(1, device.multiprocessors) if device else 1


def _memory_lane_limit(elements, per_lane, budget, tile, override, sm):
    maximum = lane_limit(elements)
    if override is not None:
        return min(override, maximum)
    return _budget_lane_limit(maximum, per_lane, budget, tile, sm)


def _budget_lane_limit(maximum, per_lane, budget, tile, sm):
    # Keep the existing ceiling through 64 SMs. Scale the work per submission
    # on wider devices without reserving more workspace or relaxing index bounds.
    ceiling = max(4096, 64 * sm)
    raw = min(maximum, ceiling, max(1, (budget // 2) // per_lane))
    return raw - raw % tile if raw >= tile else raw


def linear_lane_limit(dimension, device_id=None):
    budget, override = _lane_settings(device_id)
    return _linear_limit(dimension, budget, override, _device_sms(device_id, override))


@lru_cache(maxsize=256)
def _linear_limit(dimension, budget, override, sm):
    return _memory_lane_limit(max(1, dimension), (dimension + 2) * _INT32_BYTES, budget, 1, override, sm)


def keyswitch_lane_limit(ks, device_id=None):
    if device_id is None:
        storage = getattr(ks, 'bodies', None)
        if storage is None:
            storage = getattr(getattr(ks, 'lwe', None), 'b', None)
        device_id = getattr(getattr(storage, 'device', None), 'id', None)
    budget, override = _lane_settings(device_id)
    return _keyswitch_limit(ks.input_size, ks.output_size, budget, override, _device_sms(device_id, override))


@lru_cache(maxsize=256)
def _keyswitch_limit(n, m, budget, override, sm):
    # Seeded mask launch uses ceil(B * tiles / 128) blocks. The flat kernel uses B * output_size.
    tiles = ((n + 15) // 16) * ((m + 15) // 16)
    return _memory_lane_limit(max(m, (tiles + 127) // 128), (n + m + 2) * _INT32_BYTES,
                              budget, 32, override, sm)


def _workspace_per_lane(degree, polynomials, levels, steps, monolithic):
    # Each slot owns its accumulator and rotation powers. Slot zero also owns
    # the extracted LWE mask and body. Generic slots add decomposition and NTT scratch.
    slot = (polynomials * degree + steps) * _INT32_BYTES
    if not monolithic:
        slot += polynomials * degree * (levels * (_INT32_BYTES + _UINT64_BYTES)
                                        + 2 * _UINT64_BYTES + _INT64_BYTES)
    return 2 * slot + ((polynomials - 1) * degree + 1) * _INT32_BYTES


@lru_cache(maxsize=256)
def _rotation_limit(degree, polys, levels, steps, sm, mono, budget, ks_limit, override):
    maximum = min(lane_limit(max(steps, polys * degree * levels)), ks_limit)
    if override is not None:
        return min(override, maximum)
    per_lane = _workspace_per_lane(degree, polys, levels, steps, mono)
    raw = _budget_lane_limit(maximum, per_lane, budget, 2 * sm if mono else sm, sm)
    floor = min(sm, maximum)
    limit = max(raw, floor)
    if limit >= 2 and limit % 2:
        limit += 1 if limit == floor and limit < maximum else -1
    return limit


def bootstrap_lane_limit(bk, ks=None, device_id=None):
    tlwe = bk.accum_params
    transformed = getattr(bk, 'tgsw', None)
    if device_id is None:
        storage = getattr(transformed, 'storage', None)
        device_id = getattr(getattr(storage, 'device', None), 'id', 0)
    budget, override = _lane_settings(device_id)
    degree, polys, levels = tlwe.polynomial_degree, tlwe.mask_size + 1, bk.bk_params.decomp_length
    sm, mono = 1, False
    device = _workspace.device_info(device_id) if override is None else None
    if device is not None:
        sm = max(1, device.multiprocessors)
        if transformed is None:
            mono = _device_supports_default_monolithic_blind_rotate(
                degree, polys, levels, device_id=device_id)
        else:
            # The driver may reject opt-in shared memory during initialization.
            # A live key follows its backend, including after a cache clear.
            from ..tgsw import _nvidia_tgsw_backend
            backend = _nvidia_tgsw_backend(transformed.params, device_id)
            mono = backend._use_monolithic_blind_rotate
            budget = min(budget, backend._workspace_byte_budget)
    ks_limit = _INT_MAX if ks is None else _keyswitch_limit(ks.input_size, ks.output_size, budget, override, sm)
    return _rotation_limit(degree, polys, levels, bk.in_out_params.size, sm, mono,
                           budget, ks_limit, override)


def _rotation_2048_limits(backend, field, *, key=None):
    """Return (fused, regular) cooperative limits, or None without grouped dispatch."""
    if backend._monolithic_blind_rotate_variant != '2048':
        return None
    coop = env_flag_enabled('VEYL_NVIDIA_COOP_2048')
    if field == NTT2048_FIELD_CRT28:
        if not backend._grouped_2048_crt28_available:
            return None
    else:
        if not env_flag_enabled('VEYL_NVIDIA_GROUPED_2048'):
            return None
        # Planning can precede the first launch, which loads the Goldilocks kernels.
        if coop and key is not None:
            backend._load_key_rotations(key, 1)
        if not backend._grouped_2048_available:
            return None
    if not coop:
        return 0, 0
    fused = env_mode_with_fallback(
        'VEYL_NVIDIA_FUSED_COOP_2048', 'VEYL_NVIDIA_FUSED_2048') in ('1', 'true', 'yes', 'on')
    if field == NTT2048_FIELD_CRT28:
        return (backend._coop_2048_crt28_tile_batch if fused else 0), 0
    return (getattr(backend, '_coop_2048_fused_tile_batch', 0) if fused else 0), backend._coop_2048_tile_batch


def rotation_widths(bk, device_id=None):
    """Return the lanes of one rotation step (one per SM) and of a faster cooperative launch.

    A step of 1 means that the rotation time has no known steps.
    """
    if bk.tgsw is None:
        return 1, 0
    from ..tgsw import _nvidia_tgsw_backend
    if device_id is None:
        storage = getattr(bk.tgsw, 'storage', None)
        device_id = getattr(getattr(storage, 'device', None), 'id', 0)
    backend = _nvidia_tgsw_backend(bk.tgsw.params, device_id)
    if not backend._use_monolithic_blind_rotate:
        return 1, 0
    sm = max(1, backend._sm_count)
    if bk.accum_params.polynomial_degree != 2048:
        return sm, 0
    field = normalize_ntt2048_field(getattr(bk.tgsw, 'ntt_field', None))
    limits = _rotation_2048_limits(backend, field, key=bk.tgsw)
    return sm, max(limits) if limits else 0


def batch_slices(shape, limit):
    """Yield basic slices of one full tile shape, then one remainder shape."""
    if limit < 1:
        raise ValueError(f"Lane limit must be positive, got {limit}")
    size = math.prod(shape)
    if size <= limit:
        if size:
            yield (slice(None),) * len(shape)
        return
    suffix = size
    for axis, length in enumerate(shape):
        suffix //= length
        if suffix <= limit:
            break
    step = limit // suffix
    tail = (slice(None),) * (len(shape) - axis - 1)
    # Submit all partial tiles last. Alternating full and partial workspace
    # shapes could repeatedly evict a still-running group from the size cache.
    for start in range(0, length, step):
        tile = (slice(start, min(start + step, length)),) + tail
        for prefix in numpy.ndindex(shape[:axis]):
            yield tuple(slice(i, i + 1) for i in prefix) + tile


@dataclass(frozen=True)
class CudaFullStackMemoryEstimate:
    tlwe_polynomial_degree: int
    lwe_dimension: int
    tlwe_mask_size: int
    bootstrap_decomp_length: int
    keyswitch_decomp_length: int
    bootstrap_key_bytes: int
    keyswitch_key_bytes: int
    keyswitch_temp_bytes: int
    bootstrap_temp_bytes: int
    cloud_key_resident_bytes: int
    keygen_peak_bytes: int
    gate_workspace_fixed_bytes: int
    gate_workspace_per_sample_bytes: int
    ntt_table_bytes: int
    expected_graph_runtime_overhead_bytes: int
    workspace_cache_budget_bytes: int
    coop_2048_per_sample_bytes: int = 0
    coop_2048_max_batch: int = _COOP_2048_MAX_BATCH

    def gate_workspace_bytes(self, batch_size: int) -> int:
        if batch_size < 0:
            raise ValueError(f"batch_size must be non-negative, got {batch_size}")
        per_sample = self.gate_workspace_per_sample_bytes
        if batch_size > self.coop_2048_max_batch:
            per_sample -= self.coop_2048_per_sample_bytes
        return self.gate_workspace_fixed_bytes + per_sample * batch_size

    def total_resident_bytes(self, batch_size: int) -> int:
        return (
            self.cloud_key_resident_bytes
            + self.gate_workspace_bytes(batch_size)
            + self.workspace_cache_budget_bytes
            + self.ntt_table_bytes
            + self.expected_graph_runtime_overhead_bytes)


@dataclass(frozen=True)
class CudaFullStackPlan:
    device: NvidiaDeviceInfo
    memory: NvidiaMemoryInfo
    estimate: CudaFullStackMemoryEstimate
    batch_size: int
    memory_fraction: float
    reserved_bytes: int
    usable_bytes: int
    recommended_max_batch_size: int
    can_build_keys: bool
    fits_requested_batch: bool


def _auto_uses_monolithic_blind_rotate(
        tlwe_polynomial_degree: int,
        output_polynomials: int,
        bootstrap_decomp_length: int) -> bool:
    return (
        output_polynomials == 2
        and bootstrap_decomp_length == 2
        and tlwe_polynomial_degree in (1024, 2048, 4096))


@lru_cache(maxsize=128)
def _device_supports_default_monolithic_blind_rotate(degree, polynomials, levels, *, device_id):
    try:
        if 'cupy' not in sys.modules and find_spec('cupy') is not None:
            ensure_cuda_path()
        import cupy
        attrs = cupy.cuda.Device(device_id).attributes
    except Exception:
        return False
    return _workspace.monolithic_variant(degree, polynomials, levels, attrs) is not None


def estimate_cuda_fullstack_memory(
        tlwe_polynomial_degree: int,
        *,
        lwe_dimension: int = _DEFAULT_LWE_DIMENSION,
        tlwe_mask_size: int = _DEFAULT_TLWE_MASK_SIZE,
        bootstrap_decomp_length: int | None = None,
        keyswitch_decomp_length: int | None = None,
        use_monolithic_blind_rotate: bool | None = None,
        workspace_cache_budget_bytes: int | None = None,
        coop_2048_max_batch: int | None = None) -> CudaFullStackMemoryEstimate:
    """Estimate raw dimensions, using research defaults for omitted arguments.

    Use ``plan_cuda_fullstack(parameters=...)`` to plan actual key parameters.
    """
    if tlwe_polynomial_degree < 2 or tlwe_polynomial_degree & (tlwe_polynomial_degree - 1):
        raise ValueError(
            f"tlwe_polynomial_degree must be a positive power of two, got {tlwe_polynomial_degree}")

    tuned = recommended_decomposition_parameters(tlwe_polynomial_degree)
    if bootstrap_decomp_length is None:
        bootstrap_decomp_length = tuned.bootstrap_decomp_length
    for name, value in (('lwe_dimension', lwe_dimension), ('tlwe_mask_size', tlwe_mask_size),
                        ('bootstrap_decomp_length', bootstrap_decomp_length)):
        if value < 1:
            raise ValueError(f"{name} must be positive, got {value}")
    if keyswitch_decomp_length is None:
        keyswitch_decomp_length = tuned.keyswitch_decomp_length
    if isinstance(keyswitch_decomp_length, bool) or not isinstance(keyswitch_decomp_length, int) or not (1 <= keyswitch_decomp_length <= 31):
        raise ValueError(f"keyswitch_decomp_length must be an integer in [1, 31], got {keyswitch_decomp_length!r}")
    if workspace_cache_budget_bytes is None:
        workspace_cache_budget_bytes = _workspace.workspace_cache_budget_bytes()
    if workspace_cache_budget_bytes < 0:
        raise ValueError(
            f"workspace_cache_budget_bytes must be non-negative, got {workspace_cache_budget_bytes}")
    if coop_2048_max_batch is None:
        if os.environ.get(_COOP_2048_MAX_BATCH_ENV, '').strip():
            device = _workspace.device_info(0)
            coop_2048_max_batch = _coop_2048_max_batch(getattr(device, 'multiprocessors', None))
        else:
            coop_2048_max_batch = _COOP_2048_MAX_BATCH
    elif (isinstance(coop_2048_max_batch, bool)
            or not isinstance(coop_2048_max_batch, int)
            or coop_2048_max_batch < 1):
        raise ValueError(
            f"coop_2048_max_batch must be a positive integer, got {coop_2048_max_batch!r}")

    output_polynomials = tlwe_mask_size + 1
    if use_monolithic_blind_rotate is None:
        use_monolithic_blind_rotate = _auto_uses_monolithic_blind_rotate(
            tlwe_polynomial_degree,
            output_polynomials,
            bootstrap_decomp_length)

    bootstrap_rows = lwe_dimension * output_polynomials * bootstrap_decomp_length
    bootstrap_key_coeffs = bootstrap_rows * output_polynomials * tlwe_polynomial_degree
    bootstrap_key_bytes = bootstrap_key_coeffs * _UINT64_BYTES

    extracted_dimension = tlwe_mask_size * tlwe_polynomial_degree
    keyswitch_entries = extracted_dimension * keyswitch_decomp_length
    keyswitch_key_bytes = (
        keyswitch_entries * lwe_dimension * _INT32_BYTES
        + keyswitch_entries * _INT32_BYTES
        + keyswitch_entries * _FLOAT32_BYTES)

    # The full uniform draw stays on the host. The GPU holds one chunk plus
    # the small arrays for the sampled body noise and gadget messages.
    keyswitch_samples = keyswitch_entries
    keyswitch_row_bytes = keyswitch_chunk_row_bytes(keyswitch_decomp_length, lwe_dimension)
    keyswitch_chunk_rows = keygen_chunk_size(
        extracted_dimension, keyswitch_row_bytes, KEYSWITCH_CHUNK_BYTES)
    keyswitch_setup_bytes = (
        2 * extracted_dimension + 1 + 3 * keyswitch_decomp_length
    ) * _INT64_BYTES
    keyswitch_temp_bytes = (
        keyswitch_samples * (_INT32_BYTES + _INT64_BYTES)
        + max(
            keyswitch_setup_bytes,
            lwe_dimension * _INT64_BYTES + keyswitch_chunk_rows * keyswitch_row_bytes))

    # The raw key and its variance array live through encryption and transform.
    # Encryption also holds the full noise draws and one chunk of NTT products.
    bootstrap_raw_bytes = (
        bootstrap_key_coeffs * _INT32_BYTES + bootstrap_rows * _FLOAT32_BYTES)
    bootstrap_random_bytes = bootstrap_key_coeffs * _INT32_BYTES
    bootstrap_row_bytes = bootstrap_chunk_row_bytes(tlwe_polynomial_degree, tlwe_mask_size)
    bootstrap_chunk_rows = keygen_chunk_size(
        bootstrap_rows, bootstrap_row_bytes, BOOTSTRAP_CHUNK_BYTES)
    bootstrap_message_bytes = (
        4 * lwe_dimension * bootstrap_decomp_length + lwe_dimension + bootstrap_decomp_length
    ) * _INT64_BYTES
    bootstrap_temp_bytes = bootstrap_raw_bytes + max(
        bootstrap_random_bytes + extracted_dimension * _INT64_BYTES
        + bootstrap_chunk_rows * bootstrap_row_bytes,
        bootstrap_message_bytes)

    if seeded_keyswitch_enabled():
        keyswitch_key_bytes = keyswitch_entries * _INT32_BYTES + 32
        keyswitch_temp_bytes = 0  # build_bodies adds into the Gaussian draw in place.
    cloud_key_resident_bytes = bootstrap_key_bytes + keyswitch_key_bytes
    # One bit-reversal table and four uint64 tables are shared by both NTT stages.
    # Include the extra tables that the specialized gate backend may initialize.
    ntt_table_bytes = tlwe_polynomial_degree * (_INT32_BYTES + 4 * _UINT64_BYTES)
    if output_polynomials == 2 and bootstrap_decomp_length == 2:
        if tlwe_polynomial_degree == 1024:
            ntt_table_bytes += tlwe_polynomial_degree * 6 * _UINT64_BYTES + 2048
        elif tlwe_polynomial_degree == 2048:
            # Goldilocks fused (2040 x uint64) and CRT28 1-barrier shuffle
            # (1984 x uint2 global Montgomery + 56 x uint4 constant Shoup) tables.
            ntt_table_bytes += (
                2 * 2040 * _UINT64_BYTES
                + 2 * 1984 * 2 * _INT32_BYTES
                + 2 * 56 * 4 * _INT32_BYTES)
    if not use_monolithic_blind_rotate:
        if tlwe_polynomial_degree == 4096:
            ntt_table_bytes += 4088 * 2 * _UINT64_BYTES
        elif tlwe_polynomial_degree == 8192:
            ntt_table_bytes += 8184 * 2 * _UINT64_BYTES

    secret_key_bytes = (lwe_dimension + extracted_dimension) * _INT32_BYTES
    # Bootstrap encryption, bootstrap transform and key switching are sequential.
    # The gate key changes layout in place. Allow for CuPy pool
    # alignment, scalar buffers and reduction workspace during key generation.
    keygen_peak_bytes = (
        max(
            bootstrap_temp_bytes,
            bootstrap_raw_bytes + bootstrap_key_bytes,
            bootstrap_key_bytes + keyswitch_key_bytes + keyswitch_temp_bytes)
        + secret_key_bytes + ntt_table_bytes + _KEYGEN_ALLOCATOR_HEADROOM_BYTES)

    coop_2048_per_sample_bytes = 0
    gate_workspace_per_sample_bytes = _workspace_per_lane(
        tlwe_polynomial_degree, output_polynomials, bootstrap_decomp_length,
        lwe_dimension, use_monolithic_blind_rotate)
    if use_monolithic_blind_rotate:
        gate_workspace_fixed_bytes = 2 * lwe_dimension * _INT32_BYTES
        if tlwe_polynomial_degree in (1024, 2048):
            exchange_and_barrier = 4 * tlwe_polynomial_degree * _UINT64_BYTES + 32 * _INT32_BYTES
            gate_workspace_per_sample_bytes += exchange_and_barrier
            # The fused 1024 tile depends on occupancy and has no fixed cap.
            if tlwe_polynomial_degree == 2048:
                coop_2048_per_sample_bytes = exchange_and_barrier
    else:
        # Small cooperative batches may also allocate ten padded barrier counters.
        if (
                tlwe_polynomial_degree in (4096, 8192)
                and output_polynomials == 2
                and bootstrap_decomp_length == 3):
            gate_workspace_per_sample_bytes += 10 * 32 * _INT32_BYTES

        gate_workspace_fixed_bytes = (
            2 * output_polynomials * bootstrap_decomp_length * output_polynomials
            * tlwe_polynomial_degree * _UINT64_BYTES
            + 2 * lwe_dimension * _INT32_BYTES)

    return CudaFullStackMemoryEstimate(
        tlwe_polynomial_degree=tlwe_polynomial_degree,
        lwe_dimension=lwe_dimension,
        tlwe_mask_size=tlwe_mask_size,
        bootstrap_decomp_length=bootstrap_decomp_length,
        keyswitch_decomp_length=keyswitch_decomp_length,
        bootstrap_key_bytes=bootstrap_key_bytes,
        keyswitch_key_bytes=keyswitch_key_bytes,
        keyswitch_temp_bytes=keyswitch_temp_bytes,
        bootstrap_temp_bytes=bootstrap_temp_bytes,
        cloud_key_resident_bytes=cloud_key_resident_bytes,
        keygen_peak_bytes=keygen_peak_bytes,
        gate_workspace_fixed_bytes=gate_workspace_fixed_bytes,
        gate_workspace_per_sample_bytes=gate_workspace_per_sample_bytes,
        coop_2048_per_sample_bytes=coop_2048_per_sample_bytes,
        coop_2048_max_batch=(
            coop_2048_max_batch if coop_2048_per_sample_bytes else _COOP_2048_MAX_BATCH),
        ntt_table_bytes=ntt_table_bytes,
        expected_graph_runtime_overhead_bytes=_EXPECTED_GRAPH_RUNTIME_OVERHEAD_BYTES,
        workspace_cache_budget_bytes=workspace_cache_budget_bytes,
    )


def plan_cuda_fullstack(
        tlwe_polynomial_degree: int | None = None,
        *,
        batch_size: int = 1,
        device_id: int = 0,
        memory_fraction: float = 0.8,
        reserved_bytes: int = 256 * _MIB,
        parameters=None) -> CudaFullStackPlan:
    from ..api_low_level import VeylParameters

    if parameters is None:
        parameters = VeylParameters(tlwe_polynomial_degree=tlwe_polynomial_degree)
    tlwe = parameters.tgsw_params.tlwe_params
    if tlwe_polynomial_degree is not None and tlwe_polynomial_degree != tlwe.polynomial_degree:
        raise ValueError('The ring degree conflicts with the supplied parameters')
    tlwe_polynomial_degree = tlwe.polynomial_degree
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if not (0 < memory_fraction <= 1):
        raise ValueError(f"memory_fraction must be in (0, 1], got {memory_fraction}")
    if reserved_bytes < 0:
        raise ValueError(f"reserved_bytes must be non-negative, got {reserved_bytes}")

    device = NvidiaRuntime.get_device_info(device_id)
    memory = NvidiaRuntime.get_memory_info(device_id)
    estimate = estimate_cuda_fullstack_memory(
        tlwe_polynomial_degree,
        lwe_dimension=parameters.in_out_params.size,
        tlwe_mask_size=tlwe.mask_size,
        bootstrap_decomp_length=parameters.tgsw_params.decomp_length,
        keyswitch_decomp_length=parameters.ks_decomp_length,
        use_monolithic_blind_rotate=_device_supports_default_monolithic_blind_rotate(
            tlwe_polynomial_degree,
            tlwe.mask_size + 1,
            parameters.tgsw_params.decomp_length,
            device_id=device_id),
        workspace_cache_budget_bytes=workspace_cache_budget_bytes(device_id),
        coop_2048_max_batch=_coop_2048_max_batch(getattr(device, 'multiprocessors', None)))

    usable_bytes = max(0, int(memory.free_bytes * memory_fraction) - reserved_bytes)
    can_build_keys = estimate.keygen_peak_bytes <= usable_bytes

    execution_fixed_bytes = (
        estimate.cloud_key_resident_bytes
        + estimate.workspace_cache_budget_bytes
        + estimate.ntt_table_bytes
        + estimate.expected_graph_runtime_overhead_bytes)
    available_for_execution = max(0, usable_bytes - execution_fixed_bytes)
    if estimate.gate_workspace_per_sample_bytes == 0:
        recommended_max_batch_size = 0 if not can_build_keys else batch_size
    elif available_for_execution < estimate.gate_workspace_fixed_bytes or not can_build_keys:
        recommended_max_batch_size = 0
    else:
        available = available_for_execution - estimate.gate_workspace_fixed_bytes
        recommended_max_batch_size = available // (
            estimate.gate_workspace_per_sample_bytes - estimate.coop_2048_per_sample_bytes)
        if recommended_max_batch_size <= estimate.coop_2048_max_batch:
            recommended_max_batch_size = available // estimate.gate_workspace_per_sample_bytes

    fits_requested_batch = can_build_keys and (
        estimate.total_resident_bytes(batch_size) <= usable_bytes)

    return CudaFullStackPlan(
        device=device,
        memory=memory,
        estimate=estimate,
        batch_size=batch_size,
        memory_fraction=memory_fraction,
        reserved_bytes=reserved_bytes,
        usable_bytes=usable_bytes,
        recommended_max_batch_size=int(recommended_max_batch_size),
        can_build_keys=can_build_keys,
        fits_requested_batch=fits_requested_batch,
    )


def supported_fullstack_ring_degrees(
        *,
        device_id: int = 0,
        candidate_degrees: tuple[int, ...] | None = None,
        memory_fraction: float = 0.8,
        reserved_bytes: int = 256 * _MIB) -> tuple[CudaFullStackPlan, ...]:
    """Estimate research parameter memory fit at each candidate degree."""
    from ..api_low_level import VeylParameters

    degrees = recommended_ring_degrees() if candidate_degrees is None else tuple(candidate_degrees)
    return tuple(
        plan_cuda_fullstack(
            degree,
            device_id=device_id,
            memory_fraction=memory_fraction,
            reserved_bytes=reserved_bytes,
            parameters=VeylParameters(
                security_profile=None, tlwe_polynomial_degree=degree))
        for degree in degrees)
