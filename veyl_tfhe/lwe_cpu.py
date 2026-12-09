import numpy

from .numeric_functions import Torus32


def vec_mul_mat(a, b):
    return (a * b).sum(-1, dtype=Torus32)


def _validate_keyswitch_decomp(decomp_length: int) -> int:
    if isinstance(decomp_length, bool) or not isinstance(decomp_length, (int, numpy.integer)):
        raise ValueError(f"Keyswitch decomp_length must be an integer, got {decomp_length!r}")
    decomp_length = int(decomp_length)
    if decomp_length < 1 or decomp_length >= 32:
        raise ValueError(
            f"Keyswitch decomp_length ({decomp_length}) must be in [1, 31]")
    return decomp_length


def round_half_even_div2(values):
    """Exact round-to-nearest-even of ``values / 2`` for signed int64 integers."""
    vals = numpy.asarray(values, dtype=numpy.int64)
    return (vals + ((vals >> 1) & 1)) >> 1


def keyswitch_residuals(source_a, decomp_length: int):
    """Exact base-2 rounding residuals r_j in [-M/2, M/2 - 1] with a_j == a_hat_j + r_j (mod 2^32)."""
    decomp_length = _validate_keyswitch_decomp(decomp_length)
    src = numpy.asarray(source_a, dtype=Torus32).view(numpy.uint32).astype(numpy.uint64)
    round_offset = 1 << (31 - decomp_length)
    rem_mask = (1 << (32 - decomp_length)) - 1
    tmp = (src + round_offset) & 0xFFFFFFFF
    return (tmp & rem_mask).astype(numpy.int64) - round_offset


def centered_naf_masks(rounded_x):
    """Return branchless centered-NAF ``(pos_mask, neg_mask)`` uint32 bitmasks for int32 ``rounded_x``.

    For ``x`` in ``[-2^(l-1), 2^(l-1))`` with ``1 <= l <= 31``, ``pos_mask`` and
    ``neg_mask`` are disjoint uint32 masks with all set bits in ``[0, l-1]``, no
    adjacent nonzero bits, at most ``ceil(l/2)`` nonzero bits, and
    ``int(pos_mask) - int(neg_mask) == int(x)``.
    """
    x = numpy.asarray(rounded_x, dtype=numpy.int32)
    with numpy.errstate(over='ignore'):
        neg_sign = (x >> numpy.int32(31)).view(numpy.uint32)
        x_u = x.view(numpy.uint32)
        m = (x_u ^ neg_sign) - neg_sign
        xh = m >> numpy.uint32(1)
        x3 = m + xh
        c = xh ^ x3
        pos_u = x3 & c
        neg_u = xh & c
        diff = (pos_u ^ neg_u) & neg_sign
        pos = pos_u ^ diff
        neg = neg_u ^ diff
    return pos, neg


def naf_digit_decompose(source_a, decomp_length: int):
    """Return centered-NAF digits d in {-1, 0, +1} (level k = l - 1 - p) and residuals r_j."""
    decomp_length = _validate_keyswitch_decomp(decomp_length)
    shift = 32 - decomp_length
    round_offset = 1 << (31 - decomp_length)
    rem_mask = (1 << shift) - 1
    src = numpy.asarray(source_a, dtype=Torus32).view(numpy.uint32).astype(numpy.uint64)
    tmp_u64 = (src + round_offset) & 0xFFFFFFFF
    tmp_u32 = tmp_u64.astype(numpy.uint32)
    x = tmp_u32.view(numpy.int32) >> numpy.int32(shift)
    pos, neg = centered_naf_masks(x)
    bit_positions = numpy.arange(decomp_length - 1, -1, -1, dtype=numpy.uint32)
    pos_bits = ((pos[..., None] >> bit_positions) & numpy.uint32(1)).astype(numpy.int32)
    neg_bits = ((neg[..., None] >> bit_positions) & numpy.uint32(1)).astype(numpy.int32)
    digits = pos_bits - neg_bits
    residuals = (tmp_u64 & rem_mask).astype(numpy.int64) - round_offset
    return digits, residuals


def MakeLweKeyswitchKeyReference(
        input_size: int, output_size: int, decomp_length: int, noise: float):
    decomp_length = _validate_keyswitch_decomp(decomp_length)

    def _kernel(ks_a, ks_b, ks_cv, in_key, out_key, noises_a, noises_b):
        js = numpy.arange(decomp_length, dtype=numpy.int64)
        messages = (
            numpy.asarray(in_key, dtype=numpy.int64)[:, None]
            * (2**(31 - js[None, :])))

        ks_a[...] = noises_a
        b_vals = (
            messages
            + numpy.asarray(noises_b, dtype=numpy.int64)
            + (numpy.asarray(noises_a, dtype=numpy.int64)
               * numpy.asarray(out_key, dtype=numpy.int64)[None, None, :]).sum(axis=-1))
        ks_b[...] = b_vals.astype(numpy.uint32).view(Torus32)
        ks_cv[...] = noise**2

    return _kernel


def LweKeyswitchReference(
        shape_info, input_size: int, output_size: int, decomp_length: int):
    decomp_length = _validate_keyswitch_decomp(decomp_length)

    def _kernel(result_a, result_b, result_cv, ks_a, ks_b, ks_cv, source_a, source_b):
        digits, residuals = naf_digit_decompose(source_a, decomp_length)
        d64 = digits.astype(numpy.int64)
        batch_shape = source_b.shape
        a_acc = numpy.zeros(batch_shape + (output_size,), dtype=numpy.int64)
        b_acc = numpy.zeros(batch_shape, dtype=numpy.int64)
        cv_acc = numpy.zeros(batch_shape, dtype=numpy.float64)
        ks_a64 = numpy.asarray(ks_a, dtype=numpy.int64)
        ks_b64 = numpy.asarray(ks_b, dtype=numpy.int64)
        ks_cv32 = numpy.asarray(ks_cv, dtype=numpy.float32)

        for j in range(input_size):
            for k in range(decomp_length):
                d = d64[..., j, k]
                a_acc += d[..., None] * ks_a64[j, k]
                b_acc += d * ks_b64[j, k]
                cv_acc += (d * d).astype(numpy.float64) * float(ks_cv32[j, k])

        delta = round_half_even_div2(residuals.sum(axis=-1))
        b_acc += delta

        result_a[...] = (-a_acc).astype(numpy.uint32).view(Torus32)
        result_b[...] = (
            numpy.asarray(source_b, dtype=numpy.int64) - b_acc
            ).astype(numpy.uint32).view(Torus32)
        result_cv[...] = cv_acc.astype(numpy.float32)

    return _kernel


def LweEncryptReference(shape, lwe_size: int, noise: float):

    def _kernel(result_a, result_b, result_cv, messages, key, noises_a, noises_b):
        numpy.copyto(result_b, noises_b + messages)
        numpy.copyto(result_a, noises_a)
        result_b += vec_mul_mat(result_a, key)
        result_cv.fill(noise**2)

    return _kernel


def LweDecryptReference(shape, lwe_size: int):

    def _kernel(result, lwe_a, lwe_b, key):
        numpy.copyto(result, lwe_b - vec_mul_mat(lwe_a, key))

    return _kernel


def LweLinearReference(result_shape_info, source_shape_info, add_result=False):

    def _kernel(result_a, result_b, result_cv, source_a, source_b, source_cv, p):
        p = Torus32(p)
        numpy.copyto(result_a, (result_a if add_result else 0) + p * source_a)
        numpy.copyto(result_b, (result_b if add_result else 0) + p * source_b)
        numpy.copyto(result_cv, (result_cv if add_result else 0) + p**2 * source_cv)

    return _kernel


def LweNoiselessTrivialReference(result_shape_info, source_shape):

    def _kernel(result_a, result_b, result_cv, mus):
        result_a.fill(0)
        numpy.copyto(result_b, mus)
        result_cv.fill(0)

    return _kernel


def LweNoiselessTrivialConstantReference(result_shape_info):

    def _kernel(result_a, result_b, result_cv, mu):
        result_a.fill(0)
        result_b.fill(mu)
        result_cv.fill(0)

    return _kernel
