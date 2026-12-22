import sys

import numpy


def array_module(array):
    """Return the module, NumPy or CuPy, that owns ``array``."""
    return numpy if isinstance(array, (numpy.ndarray, numpy.generic)) else sys.modules['cupy']


def host_array(array):
    """Return ``array`` in main memory and in C order."""
    return numpy.asarray(array if isinstance(array, numpy.ndarray) else array.get(), order='C')


def check_same_memory(key, array):
    if array_module(key) is not array_module(array):
        raise ValueError(
            "The secret key and the data are not both in GPU memory or both in main memory; "
            "load them with the same context")


def arrays_equal(arr1, arr2):
    """
    Returns ``True`` if two integer arrays are equal.
    """

    # Equality checks are outside the gate hot path. Compare on the host.

    if not isinstance(arr1, numpy.ndarray):
        arr1 = arr1.get()

    if not isinstance(arr2, numpy.ndarray):
        arr2 = arr2.get()

    return numpy.array_equal(arr1, arr2)
