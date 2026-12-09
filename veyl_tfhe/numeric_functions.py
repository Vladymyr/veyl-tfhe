import numpy

Torus32 = numpy.int32
Int32 = numpy.int32
ErrorFloat = numpy.float32


# Pre-compute common divisors and cache them
_MSPACE_DIVISORS = {}

# Approximate the phase to the nearest message possible in the message space.
# The constant `mspace_size` indicates on which message space we are working
# (how many messages possible).
def phase_to_t32(phase: int, mspace_size: int):
    # Cache division factor for common message space sizes
    if mspace_size not in _MSPACE_DIVISORS:
        _MSPACE_DIVISORS[mspace_size] = 2**32 // mspace_size

    divisor = _MSPACE_DIVISORS[mspace_size]

    # Optimize for power-of-2 message spaces (common case)
    if mspace_size & (mspace_size - 1) == 0:  # Check if power of 2
        # Use bitwise operations instead of modulo
        phase_mod = phase & (mspace_size - 1)
        u = phase_mod * divisor
    else:
        u = (phase % mspace_size) * divisor

    # Direct conversion without intermediate variable
    return Torus32(numpy.uint32(u).view(numpy.int32))
