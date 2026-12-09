import numpy

from .numeric_functions import Torus32, Int32


def modulus_switch_phases_reference(a, b, mspace_size: int):
    """Exact integer reference for mean-compensated modulus switching to ``[0, mspace_size)``."""
    if mspace_size < 2 or (mspace_size & (mspace_size - 1)) != 0:
        raise ValueError(f"mspace_size must be a power of two >= 2, got {mspace_size}")
    interval = 2**32 // mspace_size
    half_interval = interval // 2
    a_u64 = numpy.asarray(a, dtype=Torus32).view(numpy.uint32).astype(numpy.uint64)
    b_u64 = numpy.asarray(b, dtype=Torus32).view(numpy.uint32).astype(numpy.uint64)
    a_shifted = (a_u64 + half_interval) & 0xFFFFFFFF
    bara = (a_shifted // interval).astype(Int32)

    # Exact integer residuals e_i = ((a_i + interval/2) mod interval) - interval/2 in [-interval/2, interval/2 - 1].
    # Single-rounding barb = round((b - sum(e_i)/2) / interval) mod mspace_size
    # via (2*b - sum(e_i) + interval) mod 2^33 divided by 2*interval.
    e_a = (a_shifted % interval).astype(numpy.int64) - half_interval
    e_sum = e_a.sum(axis=-1)
    num = ((b_u64 << 1).astype(numpy.int64) - e_sum + interval) & ((1 << 33) - 1)
    barb = (num // (2 * interval)).astype(Int32)
    return bara, barb
