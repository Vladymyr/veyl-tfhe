"""Loading of keys and ciphertexts without executing code from the file.

The files are consecutive pickles of parameter objects, tuples and NumPy arrays.
"""

import copyreg
import io
import os
import pickle

import numpy


_PARAMETER_TYPES = {
    ('veyl_tfhe.api_low_level', 'VeylParameters'),
    ('veyl_tfhe.lwe', 'LweParams'),
    ('veyl_tfhe.tgsw', 'TGswParams'),
    ('veyl_tfhe.tlwe', 'TLweParams'),
}


def _new_array(*_):
    # NumPy allocates the requested shape without initializing it.
    # The array state that follows in the file sets the real shape and data.
    return numpy.empty(0, dtype=numpy.int8)


def _array_from_buffer(buffer, dtype, shape, order):
    return numpy.frombuffer(buffer, dtype=dtype).reshape(shape, order=order)


def _scalar(dtype, data):
    return numpy.frombuffer(data, dtype=dtype, count=1)[0]


class _ArrayType:
    """Stands for ``numpy.ndarray``, which could otherwise be called from the file."""


_NUMPY_GLOBALS = {('numpy', 'dtype'): numpy.dtype, ('numpy', 'ndarray'): _ArrayType}
for _core in ('numpy.core', 'numpy._core'):  # NumPy 1 and NumPy 2
    _NUMPY_GLOBALS[_core + '.multiarray', '_reconstruct'] = _new_array
    _NUMPY_GLOBALS[_core + '.multiarray', 'scalar'] = _scalar
    _NUMPY_GLOBALS[_core + '.numeric', '_frombuffer'] = _array_from_buffer


class _Unpickler(pickle.Unpickler):

    def find_class(self, module, name):
        if (module, name) in _PARAMETER_TYPES:
            return super().find_class(module, name)
        try:
            return _NUMPY_GLOBALS[module, name]
        except KeyError:
            raise pickle.UnpicklingError(
                f"Unexpected type {module}.{name} in a key or ciphertext file") from None


def open_source(source):
    """Return a readable file for a binary file object or for bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return io.BytesIO(source)
    if isinstance(source, (str, os.PathLike)):
        raise TypeError(
            f"Expected bytes or an open binary file, got {type(source).__name__}; "
            "open the path first with open(path, 'rb')")
    return source


def load_object(file_obj):
    """Read the next object. Only parameters, arrays and plain Python values are allowed."""
    # Cached extension codes would bypass find_class.
    copyreg.clear_extension_cache()
    return _Unpickler(file_obj).load()


def load_array(file_obj, dtype, ndim=None):
    """Read the next object and require a NumPy array of ``dtype``."""
    array = load_object(file_obj)
    if (not isinstance(array, numpy.ndarray) or array.dtype != dtype
            or (ndim is not None and array.ndim != ndim)):
        found = (f"{array.dtype} array with {array.ndim} axes"
                 if isinstance(array, numpy.ndarray) else type(array).__name__)
        raise ValueError(f"Expected a {numpy.dtype(dtype)} array in the file, got {found}")
    return array
