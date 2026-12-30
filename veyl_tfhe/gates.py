import math

import numpy

from ._env import env_flag_enabled
from ._typing import Bits, Thread
from .numeric_functions import phase_to_t32
from .lwe import (
    LweSampleArray,
    _batch_views,
    _check_lwe_params,
    _lwe_batch_chunks,
    _lwe_linear_pair,
    _planner,
    lwe_keyswitch,
    lwe_add_to,
    lwe_sub_to,
    lwe_add_mul_to,
    lwe_sub_mul_to,
    lwe_noiseless_trivial,
    lwe_noiseless_trivial_constant,
    lwe_negate,
    lwe_copy,
    )
from .api_low_level import VeylCloudKey, _check_cloud_key_loaded, bool_to_t32, _plaintext_bits
from .memory_management import GPUMemoryPool, track_pooled_use
from .bootstrap import _direct_fused_gate_enabled, bootstrap, bootstrap_fused_gate
from .nvidia.profiling import stage as _profile_stage


def get_shape(obj):
    if hasattr(obj, 'shape'):
        return obj.shape
    elif isinstance(obj, list):
        return numpy.asarray(obj).shape
    else:
        raise ValueError(f"Object of type {type(obj).__name__} is not array-like")


def result_shape(*shapes):
    if len(shapes) == 1:
        return shapes[0]
    try:
        return numpy.broadcast_shapes(*shapes)
    except ValueError as e:
        raise ValueError(f"Incompatible shapes {shapes}: {e}")


def check_shape(result, *args):
    rshape = result_shape(*[arg.shape for arg in args])
    try:
        fits = numpy.broadcast_shapes(rshape, result.shape) == tuple(result.shape)
    except ValueError:
        fits = False
    if not fits:
        _reject_shape(rshape, result)
    return rshape


def _reject_shape(shape, result):
    raise ValueError(f"Result shape {shape} cannot be broadcast to destination shape {result.shape}")


# All two-input bootstrapped gates have the same structure: compute the linear
# combination (0, gate_const) + sum(coeff_i * input_i) on LWE samples (message
# space [-1/8, 1/8], noise < 1/16), then bootstrap the result against MU=1/8.
# Each gate is fully described by its constant phase and input coefficients.

_BOOTSTRAP_MU = phase_to_t32(1, 8)
_MUX_AND_CONST = phase_to_t32(-1, 8)


def _fused_gate_phases_enabled(thr):
    return (getattr(thr, 'nvidia_backend', False)
            and env_flag_enabled('VEYL_NVIDIA_FUSED_GATE_PHASES'))


def _add_gate_terms(thr, dest, sources, coefficients):
    for coeff, source in zip(coefficients, sources):
        if coeff == 1:
            lwe_add_to(thr, dest, source)
        elif coeff == -1:
            lwe_sub_to(thr, dest, source)
        elif coeff > 0:
            lwe_add_mul_to(thr, dest, coeff, source)
        else:
            lwe_sub_mul_to(thr, dest, -coeff, source)


def _bootstrap_linear_gate(
        thr, cloud_key, result, sources, gate_const, coefficients,
        memory_pool, no_keyswitch=False):

    shape = check_shape(result, *sources)

    limit = _planner().bootstrap_lane_limit(
        cloud_key.bootstrap_key, None if no_keyswitch else cloud_key.keyswitch_key,
        getattr(thr, 'device_id', None))
    lanes = math.prod(shape)
    if not no_keyswitch and lanes <= limit and lanes < result.b.size:
        compact = LweSampleArray.empty(thr, result.params, shape, memory_pool=memory_pool)
        _bootstrap_linear_gate(thr, cloud_key, compact, sources, gate_const, coefficients, memory_pool)
        lwe_copy(thr, result, compact)
        return
    if result.b.size > limit:
        for _, dest, operands in _lwe_batch_chunks(result, sources, limit):
            _bootstrap_linear_gate(thr, cloud_key, dest, operands, gate_const, coefficients,
                                   memory_pool, no_keyswitch)
        return

    if (
            _fused_gate_phases_enabled(thr)
            and len(sources) == 2
            and len(coefficients) == 2
            and all(coeff in (-2, -1, 1, 2) for coeff in coefficients)
            and bootstrap_fused_gate(
                thr, result, cloud_key.bootstrap_key, cloud_key.keyswitch_key,
                _BOOTSTRAP_MU, sources, gate_const, coefficients,
                no_keyswitch=no_keyswitch, memory_pool=memory_pool)):
        return

    in_out_params = cloud_key.params.in_out_params
    with _profile_stage('linear_lwe_gate', launches=3 + 3 * len(sources)):
        temp_result = LweSampleArray.empty(thr, in_out_params, result.shape, memory_pool=memory_pool)
        lwe_noiseless_trivial_constant(thr, temp_result, gate_const)
        _add_gate_terms(thr, temp_result, sources, coefficients)

    # if the phase is positive, the result is 1/8, else the result is -1/8
    bootstrap(
        thr, result, cloud_key.bootstrap_key, cloud_key.keyswitch_key,
        _BOOTSTRAP_MU, temp_result, no_keyswitch=no_keyswitch, memory_pool=memory_pool)


_TWO_INPUT_GATE_DOCSTRING = """
    Homomorphic bootstrapped {name} gate.
    Applied elementwise on two encrypted arrays of bits.

    The shapes of ``a`` and ``b`` should be broadcastable to the shape of ``result``.

    :param thr: an NVIDIA ``NvidiaThread`` object.
    :param cloud_key: the cloud key.
    :param result: an empty ciphertext where the result will be stored.
    :param a: the ciphertext with the first argument.
    :param b: the ciphertext with the second argument.
    """


_TWO_INPUT_GATES = {}  # lowercase name: (gate constant, coefficients)


def _make_two_input_gate(name, const_num, coefficients, formula=''):
    gate_const = phase_to_t32(const_num, 8)
    _TWO_INPUT_GATES[name.lower()] = gate_const, coefficients

    def gate(
            thr: Thread, cloud_key: VeylCloudKey, result: LweSampleArray,
            a: LweSampleArray, b: LweSampleArray,
            memory_pool: GPUMemoryPool | None = None) -> None:
        _check_lwe_params(cloud_key.params.in_out_params, result, a, b)
        _bootstrap_linear_gate(
            thr, cloud_key, result, (a, b), gate_const, coefficients,
            memory_pool)

    gate.__name__ = 'gate_' + name.lower()
    gate.__qualname__ = gate.__name__
    gate.__doc__ = _TWO_INPUT_GATE_DOCSTRING.format(name=name + formula)
    return gate


#                                  gate const   coefficients of (a, b)
gate_nand = _make_two_input_gate('NAND', 1, (-1, -1))   # (0,1/8) - a - b
gate_or = _make_two_input_gate('OR', 1, (1, 1))         # (0,1/8) + a + b
gate_and = _make_two_input_gate('AND', -1, (1, 1))      # (0,-1/8) + a + b
gate_xor = _make_two_input_gate('XOR', 2, (2, 2))       # (0,1/4) + 2a + 2b
gate_xnor = _make_two_input_gate('XNOR', -2, (-2, -2))  # (0,-1/4) - 2a - 2b
gate_nor = _make_two_input_gate('NOR', -1, (-1, -1))    # (0,-1/8) - a - b
gate_andny = _make_two_input_gate('ANDNY', -1, (-1, 1), ' (`(not a) and b`)')
gate_andyn = _make_two_input_gate('ANDYN', -1, (1, -1), ' (`a and (not b)`)')
gate_orny = _make_two_input_gate('ORNY', 1, (-1, 1), ' (`(not a) or b`)')
gate_oryn = _make_two_input_gate('ORYN', 1, (1, -1), ' (`a or (not b)`)')


def _pack_gate_inputs(thr, inputs, batch, shapes):
    fused = _fused_gate_phases_enabled(thr)
    launches = 2 * len(batch) if fused else sum(
        3 + sum(3 if abs(p) == 1 else 6 for p in coeffs) for _, _, _, coeffs in batch)
    with _profile_stage('linear_lwe_gate', launches=launches):
        for (sources, _, const, coeffs), dest in zip(batch, _batch_views(inputs, shapes)):
            if fused:
                _lwe_linear_pair(dest, *sources, const, coeffs)
            else:
                lwe_noiseless_trivial_constant(thr, dest, const)
                _add_gate_terms(thr, dest, sources, coeffs)


def _bootstrap_gate_batch(thr, cloud_key, batch, lanes, memory_pool):
    """Combine independent gates using only public shapes, retaining the caller's order."""
    params = cloud_key.params.in_out_params
    if len(batch) == 1:
        sources, shape, const, coeffs = batch[0]
        result = LweSampleArray.empty(thr, params, shape, memory_pool=memory_pool)
        _bootstrap_linear_gate(thr, cloud_key, result, sources, const, coeffs, memory_pool)
        return [result]

    shapes = [shape for _, shape, _, _ in batch]
    inputs = LweSampleArray.empty(thr, params, (lanes,), memory_pool=memory_pool)
    _pack_gate_inputs(thr, inputs, batch, shapes)
    outputs = LweSampleArray.empty(thr, params, (lanes,), memory_pool=memory_pool)
    bootstrap(
        thr, outputs, cloud_key.bootstrap_key, cloud_key.keyswitch_key,
        _BOOTSTRAP_MU, inputs, memory_pool=memory_pool)
    # Release the packed input before allocating independently owned results.
    del inputs
    results = [LweSampleArray.empty(thr, params, shape, memory_pool=memory_pool) for shape in shapes]
    with track_pooled_use(outputs, *results):
        for result, view in zip(results, _batch_views(outputs, shapes)):
            result.a[...] = view.a
            result.b[...] = view.b
            result.current_variances[...] = view.current_variances
    return results


def _gate_many(thr, cloud_key, operations, memory_pool=None):
    """Pack consecutive gates into the current device's bootstrap lane limit."""
    if not operations:
        return []
    limit = _planner().bootstrap_lane_limit(
        cloud_key.bootstrap_key, cloud_key.keyswitch_key, getattr(thr, 'device_id', None))
    results, batch, lanes = [], [], 0
    for (name, a, b), shape in operations:
        size = math.prod(shape)
        if batch and (not size or not lanes or lanes + size > limit):
            results.extend(_bootstrap_gate_batch(thr, cloud_key, batch, lanes, memory_pool))
            batch, lanes = [], 0
        batch.append(((a, b), shape, *_TWO_INPUT_GATES[name]))
        lanes += size
    results.extend(_bootstrap_gate_batch(thr, cloud_key, batch, lanes, memory_pool))
    return results


def gate_not(
        thr: Thread, cloud_key: VeylCloudKey, result: LweSampleArray, a: LweSampleArray,
        memory_pool: GPUMemoryPool | None = None) -> None:
    """
    Homomorphic NOT gate.
    Applied elementwise on an encrypted array of bits.

    Not bootstrapped.

    The shape of ``a`` should be broadcastable to the shape of ``result``.

    :param thr: an NVIDIA ``NvidiaThread`` object.
    :param cloud_key: the cloud key.
    :param result: an empty ciphertext where the result will be stored.
    :param a: the source ciphertext.
    """
    _check_cloud_key_loaded(cloud_key)
    _check_lwe_params(cloud_key.params.in_out_params, result, a)
    check_shape(result, a)
    lwe_negate(thr, result, a)


def gate_copy(
        thr: Thread, cloud_key: VeylCloudKey, result: LweSampleArray, a: LweSampleArray,
        memory_pool: GPUMemoryPool | None = None) -> None:
    """
    Copy the contents of the ciphertext ``a`` to ``result``.

    Not bootstrapped.

    The shape of ``a`` should be broadcastable to the shape of ``result``.

    :param thr: an NVIDIA ``NvidiaThread`` object.
    :param cloud_key: the cloud key.
    :param result: an empty ciphertext where the result will be stored.
    :param a: the source ciphertext.
    """
    _check_cloud_key_loaded(cloud_key)
    _check_lwe_params(cloud_key.params.in_out_params, result, a)
    check_shape(result, a)
    lwe_copy(thr, result, a)


def gate_constant(
        thr: Thread, cloud_key: VeylCloudKey, result: LweSampleArray, vals: Bits,
        memory_pool: GPUMemoryPool | None = None) -> None:
    """
    Fill each bit of the ciphertext ``result`` with the trivial encryption
    of the plaintext values from ``vals`` (which will be converted to ``bool``).

    A scalar fills the entire result. An array, tuple or list must match
    the trailing dimensions of ``result``.

    .. note::

        "Trivial encryption" means that the result of this gate does not require
        a secret key for decryption, and cannot be used to implement public key encryption.
        Its intended purpose is to initialize constants in bootstrapped circuits.

    Not bootstrapped.

    :param thr: an NVIDIA ``NvidiaThread`` object.
    :param cloud_key: the cloud key.
    :param result: an empty ciphertext where the result will be stored.
    :param vals: a ``numpy.bool`` array (or anything castable to it) used to fill the ciphertext.
    """
    _fill_constant(thr, cloud_key, result, _constant_phases(vals))


def _constant_phases(vals):
    return bool_to_t32(_plaintext_bits(vals))


def _fill_constant(thr, cloud_key, result, vals):
    _check_cloud_key_loaded(cloud_key)
    _check_lwe_params(cloud_key.params.in_out_params, result)
    if vals.ndim > len(result.shape) or vals.shape != result.shape[len(result.shape) - vals.ndim:]:
        _reject_shape(vals.shape, result)

    if vals.ndim == 0:
        lwe_noiseless_trivial_constant(thr, result, vals)
    else:
        lwe_noiseless_trivial(thr, result, thr.to_device(vals))


def _bootstrap_mux_branches(
        thr, cloud_key, branches, a, b, c, memory_pool, *, try_fused=True):
    bk, ks = cloud_key.bootstrap_key, cloud_key.keyswitch_key
    if try_fused and _fused_gate_phases_enabled(thr) and bootstrap_fused_gate(
            thr, branches, bk, ks, _BOOTSTRAP_MU, (a, b), _MUX_AND_CONST, (1, 1),
            mux_else=c, no_keyswitch=True, memory_pool=memory_pool):
        return

    # Strided inputs and disabled fusion use the same two branches in one LWE batch.
    with _profile_stage('linear_lwe_gate', launches=15):
        inputs = LweSampleArray.empty(
            thr, cloud_key.params.in_out_params, branches.shape, memory_pool=memory_pool)
        lwe_noiseless_trivial_constant(thr, inputs, _MUX_AND_CONST)
        then_branch, else_branch = inputs[0, ...], inputs[1, ...]
        lwe_add_to(thr, then_branch, a)
        lwe_add_to(thr, then_branch, b)
        lwe_sub_to(thr, else_branch, a)
        lwe_add_to(thr, else_branch, c)
    bootstrap(thr, branches, bk, ks, _BOOTSTRAP_MU, inputs, no_keyswitch=True, memory_pool=memory_pool)


def _bootstrap_separate_mux_branches(
        thr, cloud_key, then_branch, else_branch, a, b, c, memory_pool):
    _bootstrap_linear_gate(thr, cloud_key, then_branch, (a, b), _MUX_AND_CONST, (1, 1),
                           memory_pool, no_keyswitch=True)
    _bootstrap_linear_gate(thr, cloud_key, else_branch, (a, c), _MUX_AND_CONST, (-1, 1),
                           memory_pool, no_keyswitch=True)


def _combine_mux_branches(thr, cloud_key, result, then_branch, else_branch, memory_pool):
    """Add the branches with broadcasting, then key-switch the sum."""
    combined = LweSampleArray.empty(
        thr, then_branch.params, result.shape, memory_pool=memory_pool)
    lwe_noiseless_trivial_constant(thr, combined, _BOOTSTRAP_MU)
    lwe_add_to(thr, combined, then_branch)
    lwe_add_to(thr, combined, else_branch)
    lwe_keyswitch(thr, result, cloud_key.keyswitch_key, combined)


def _split_mux_shapes(thr, cloud_key, result, a, b, c, rotation_limit, tile_limit):
    """Return the shapes of both MUX branches if separate rotations save enough time, else ``None``."""
    shapes = result_shape(a.shape, b.shape), result_shape(a.shape, c.shape)
    sizes = [math.prod(shape) for shape in shapes]
    joint_size = 2 * result.b.size
    branch_lanes = sum(sizes)
    if branch_lanes >= joint_size or min(sizes) > rotation_limit // 2:
        return None
    if branch_lanes > rotation_limit and max(sizes) != result.b.size:
        return None
    step, _ = _planner().rotation_widths(cloud_key.bootstrap_key, getattr(thr, 'device_id', None))
    if step == 1 or (branch_lanes > rotation_limit and tile_limit < step):
        return None
    # Separate branches add launches, so require one third fewer rotation steps.
    steps = sum(-(-size // step) for size in sizes)
    return shapes if 3 * steps <= 2 * -(-joint_size // step) else None


def _stream_mux(thr, cloud_key, result, a, b, c, shapes, limit, memory_pool):
    """Keep the smaller branch and rotate one tile of the other branch at a time."""
    params = cloud_key.params.tgsw_params.tlwe_params.extracted_lweparams
    if math.prod(shapes[0]) < math.prod(shapes[1]):
        small, large, sign, shape = b, c, 1, shapes[0]
    else:
        small, large, sign, shape = c, b, -1, shapes[1]
    cached = LweSampleArray.empty(thr, params, shape, memory_pool=memory_pool)
    _bootstrap_linear_gate(thr, cloud_key, cached, (a, small), _MUX_AND_CONST, (sign, 1),
                           memory_pool, no_keyswitch=True)
    for _, dest, (selector, value, saved) in _lwe_batch_chunks(result, (a, large, cached), limit):
        tile = LweSampleArray.empty(thr, params, dest.shape, memory_pool=memory_pool)
        _bootstrap_linear_gate(thr, cloud_key, tile, (selector, value), _MUX_AND_CONST, (-sign, 1),
                               memory_pool, no_keyswitch=True)
        # Only the cached branch is needed after this key switch.
        lwe_add_to(thr, tile, saved)
        with track_pooled_use(tile):
            tile.b += _BOOTSTRAP_MU
        lwe_keyswitch(thr, dest, cloud_key.keyswitch_key, tile)
        del tile


def gate_mux(
        thr: Thread,
        cloud_key: VeylCloudKey, result: LweSampleArray,
        a: LweSampleArray, b: LweSampleArray, c: LweSampleArray,
        memory_pool: GPUMemoryPool | None = None) -> None:
    """
    Homomorphic bootstrapped MUX (`b if a else c`, or, equivalently,
    `(a and b) or ((not a) and c)`) gate.
    Applied elementwise on three encrypted arrays of bits.

    The shapes of ``a``, ``b`` and ``c`` should be broadcastable to the shape of ``result``.

    :param thr: an NVIDIA ``NvidiaThread`` object.
    :param cloud_key: the cloud key.
    :param result: an empty ciphertext where the result will be stored.
    :param a: the ciphertext with the first argument.
    :param b: the ciphertext with the second argument.
    :param c: the ciphertext with the third argument.
    """

    _check_lwe_params(cloud_key.params.in_out_params, result, a, b, c)
    shape = check_shape(result, a, b, c)

    device_id = getattr(thr, 'device_id', None)
    planner = _planner()
    rotation_limit = planner.bootstrap_lane_limit(cloud_key.bootstrap_key, device_id=device_id)
    ks_limit = planner.keyswitch_lane_limit(cloud_key.keyswitch_key, device_id)
    limit = min(max(1, rotation_limit // 2), ks_limit)
    lanes = math.prod(shape)
    if lanes <= limit and lanes < result.b.size:
        compact = LweSampleArray.empty(thr, result.params, shape, memory_pool=memory_pool)
        gate_mux(thr, cloud_key, compact, a, b, c, memory_pool)
        lwe_copy(thr, result, compact)
        return
    extracted_params = cloud_key.params.tgsw_params.tlwe_params.extracted_lweparams
    split_shapes = _split_mux_shapes(thr, cloud_key, result, a, b, c, rotation_limit, limit)
    if split_shapes is not None:
        if sum(map(math.prod, split_shapes)) > rotation_limit:
            _stream_mux(thr, cloud_key, result, a, b, c, split_shapes, limit, memory_pool)
            return
        then_branch, else_branch = (
            LweSampleArray.empty(thr, extracted_params, shape, memory_pool=memory_pool)
            for shape in split_shapes)
        _bootstrap_separate_mux_branches(
            thr, cloud_key, then_branch, else_branch, a, b, c, memory_pool)
        # Both inputs have been read. Reuse the rotations across output tiles,
        # even when the destination aliases an original operand.
        if result.b.size > limit:
            for _, dest, branches in _lwe_batch_chunks(result, (then_branch, else_branch), limit):
                _combine_mux_branches(thr, cloud_key, dest, *branches, memory_pool)
        else:
            _combine_mux_branches(thr, cloud_key, result, then_branch, else_branch, memory_pool)
        return

    if result.b.size > limit:
        for _, dest, operands in _lwe_batch_chunks(result, (a, b, c), limit):
            gate_mux(thr, cloud_key, dest, *operands, memory_pool=memory_pool)
        return

    tried_direct_mux = (
        rotation_limit > 1
        and _fused_gate_phases_enabled(thr)
        and _direct_fused_gate_enabled(thr, cloud_key.bootstrap_key))
    if tried_direct_mux and bootstrap_fused_gate(
            thr, result, cloud_key.bootstrap_key, cloud_key.keyswitch_key,
            _BOOTSTRAP_MU, (a, b), _MUX_AND_CONST, (1, 1),
            mux_else=c, mux_const=_BOOTSTRAP_MU, memory_pool=memory_pool):
        return

    branches = LweSampleArray.empty(
        thr, extracted_params, (2,) + result.shape, memory_pool=memory_pool)
    if rotation_limit == 1:
        _bootstrap_separate_mux_branches(
            thr, cloud_key, branches[0, ...], branches[1, ...], a, b, c, memory_pool)
    elif tried_direct_mux:
        _bootstrap_mux_branches(
            thr, cloud_key, branches, a, b, c, memory_pool, try_fused=False)
    else:
        _bootstrap_mux_branches(thr, cloud_key, branches, a, b, c, memory_pool)

    _combine_mux_branches(
        thr, cloud_key, result, branches[0, ...], branches[1, ...], memory_pool)
