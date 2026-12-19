import numpy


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
