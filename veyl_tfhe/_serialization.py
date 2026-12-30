"""Saving of keys and ciphertexts, and loading without executing code from the file.

The files are consecutive pickles of parameter objects, tuples and NumPy arrays.
The unpickler creates only records of what the file describes. Arrays and
parameter objects are built from these records afterwards, from checked values.
"""

import io
import math
import operator
import os
import pickle
import re
import struct
import sys

import numpy


_MAX_VALUES = 500  # The parameters of a cloud key have about 60 values.
_MAX_DEPTH = 32  # Stop cycles before reaching Python's recursion limit.
HEADER_BYTES = 64 * 1024
DEFAULT_MAX_BYTES = 2 << 30
_PIECE_BYTES = 256 * 1024


class _Record:
    """The arguments and the state that a file gives to a class or function."""

    __slots__ = ('arguments', 'state')

    def __new__(cls, *arguments):
        record = super().__new__(cls)
        record.arguments = arguments
        record.state = None
        return record

    def __setstate__(self, state):
        self.state = state


def _build_dtype(record):
    # NumPy trusts the flags in the state of a dtype. A wrong flag makes it use
    # the array data as addresses, so only the name and the byte order are read.
    if type(record) is not _Dtype:
        raise ValueError("Expected an array type in the file")
    name = record.arguments[0]
    order = record.state[1] if record.state is not None else '='
    if not isinstance(name, str) or not re.fullmatch('[biuf][1248]', name) or order not in ('<', '>', '=', '|'):
        raise ValueError(f"Unexpected array type {name!r} in a key or ciphertext file")
    return numpy.dtype(name).newbyteorder(order)


def _build_array(data, dtype, shape, fortran):
    if (type(shape) is not tuple or not isinstance(data, (bytes, bytearray))
            or not all(type(n) is int and n >= 0 for n in shape)):
        raise ValueError("Invalid array in a key or ciphertext file")
    if len(data) != math.prod(shape) * dtype.itemsize:
        raise ValueError("The array data in the file does not match its shape")
    if not data:
        return numpy.empty(shape, dtype)
    # Arrays from bytes are read-only.
    array = numpy.frombuffer(data if isinstance(data, bytearray) else bytearray(data), dtype)
    return array.reshape(shape, order='F' if fortran else 'C')


class _Dtype(_Record):
    __slots__ = ()


class _Array(_Record):
    __slots__ = ()

    def build(self, plain):
        _, shape, dtype, fortran, data = self.state
        return _build_array(data, _build_dtype(dtype), shape, fortran)


class _BufferArray(_Record):
    __slots__ = ()

    def build(self, plain):
        data, dtype, shape, order = self.arguments
        return _build_array(data, _build_dtype(dtype), shape, order == 'F')


class _Scalar(_Record):
    __slots__ = ()

    def build(self, plain):
        dtype, data = self.arguments
        return _build_array(data, _build_dtype(dtype), (), False)[()]


def _is_size(value):
    return type(value) is int and 0 < value < 2**31


def _is_noise(value):
    return isinstance(value, (float, numpy.floating)) and 0 <= value <= 1


class _Parameters(_Record):
    """Base class for records of parameter objects. ``fields`` has a check or a type for each field."""

    __slots__ = ()
    derived = frozenset()

    def build(self, plain):
        cls = self.parameter_type()
        if type(self.state) is not dict or self.state.keys() - self.fields.keys() - self.derived:
            raise ValueError(f"Invalid fields for {cls.__name__} in a key or ciphertext file")
        values = {}
        for name, check in self.fields.items():
            value = plain(self.state.get(name))
            if not (type(value).__name__ == check if isinstance(check, str) else check(value)):
                raise ValueError(f"Invalid {cls.__name__} in a key or ciphertext file: {name}")
            values[name] = value
        return self.construct(cls, values)

    def construct(self, cls, values):
        params = object.__new__(cls)
        params.__dict__.update(values)
        return params


class _LweParams(_Parameters):
    __slots__ = ()
    fields = {'size': _is_size, 'min_noise': _is_noise, 'max_noise': _is_noise}

    @staticmethod
    def parameter_type():
        from .lwe import LweParams
        return LweParams


class _TLweParams(_Parameters):
    __slots__ = ()
    fields = {
        'polynomial_degree': _is_size, 'mask_size': _is_size, 'min_noise': _is_noise,
        'max_noise': _is_noise, 'extracted_lweparams': 'LweParams', 'transform_type': 'str'}

    @staticmethod
    def parameter_type():
        from .tlwe import TLweParams
        return TLweParams


class _TGswParams(_Parameters):
    __slots__ = ()
    derived = {'offset'}
    fields = {
        'tlwe_params': 'TLweParams', 'decomp_length': _is_size, 'bs_log2_base': _is_size,
        'base_powers': 'ndarray'}

    @staticmethod
    def parameter_type():
        from .tgsw import TGswParams
        return TGswParams

    def construct(self, cls, values):
        # TGswParams computes powers of these values.
        powers = values['base_powers']
        if (values['decomp_length'] * values['bs_log2_base'] > 32
                or powers.dtype.kind != 'i' or powers.dtype.itemsize != 4
                or powers.shape != (values['decomp_length'],)):
            raise ValueError("Invalid TGswParams in a key or ciphertext file")
        values['base_powers'] = powers.astype(numpy.int32, copy=False)
        # Keep the stored powers for the cloud key consistency check.
        params = super().construct(cls, values)
        params._set_offset()
        return params


class _VeylParameters(_Parameters):
    __slots__ = ()
    fields = {
        'in_out_params': 'LweParams', 'tgsw_params': 'TGswParams', 'ks_decomp_length': _is_size}

    @staticmethod
    def parameter_type():
        from .api_low_level import VeylParameters
        return VeylParameters


_RECORDS = {
    ('veyl_tfhe.api_low_level', 'VeylParameters'): _VeylParameters,
    ('veyl_tfhe.lwe', 'LweParams'): _LweParams,
    ('veyl_tfhe.tgsw', 'TGswParams'): _TGswParams,
    ('veyl_tfhe.tlwe', 'TLweParams'): _TLweParams,
    ('numpy', 'dtype'): _Dtype,
    ('numpy', 'ndarray'): 'numpy.ndarray',  # only an argument of _reconstruct
}
for _core in ('numpy.core', 'numpy._core'):  # NumPy 1 and NumPy 2
    _RECORDS[_core + '.multiarray', '_reconstruct'] = _Array
    _RECORDS[_core + '.multiarray', 'scalar'] = _Scalar
    _RECORDS[_core + '.numeric', '_frombuffer'] = _BufferArray


def _bounded_readline(read):
    line = bytearray()
    while True:
        char = read(1)
        line += char
        if char in (b'', b'\n'):
            return bytes(line)


class _Reader:
    """Reads in pieces, so that a false size in the file cannot reserve memory."""

    def __init__(self, file_obj, limit=None):
        self._bounded = file_obj if isinstance(file_obj, BoundedReader) else None
        self._read = file_obj.read
        self._remaining = limit
        if limit is None:
            self.readline = file_obj.readline

    def readline(self):
        return _bounded_readline(self.read)

    def read(self, size):
        if self._remaining is not None:
            if size < 0 or size > self._remaining:
                raise ValueError("File header exceeds the byte limit")
            self._remaining -= size
        if self._bounded is not None:
            self._bounded.check(size)  # Reject a false size before the first piece.
        data = self._read(min(size, _PIECE_BYTES))
        if len(data) == size or not data:
            return data
        # An array uses this buffer as its memory.
        data = bytearray(data)
        while len(data) < size:
            piece = self._read(min(size - len(data), _PIECE_BYTES))
            if not piece:
                break
            data += piece
        return data


class BudgetError(ValueError):
    """The input needs more bytes than ``max_bytes``."""


class BoundedReader:
    """Reads at most ``limit`` bytes from a file, counted over all objects of one key or ciphertext."""

    def __init__(self, file_obj, limit):
        self._file_obj = file_obj
        self.limit = self._remaining = limit

    def check(self, size):
        if not 0 <= size <= self._remaining:
            raise BudgetError(
                f"Input budget exceeded: the file needs more than max_bytes={self.limit}. "
                "Pass a larger max_bytes for a trusted file")

    def read(self, size):
        self.check(size)
        data = self._file_obj.read(size)
        self._remaining -= len(data)
        return data

    def readline(self):
        return _bounded_readline(self.read)


class Writer:
    """
    Writes data in pieces and repeats the part that a raw file or a pipe did not accept.

    The pieces are copies. The pickler would give the file a view of the live array.
    """

    def __init__(self, file_obj):
        self._file_obj = file_obj

    def write(self, data):
        view = pickle.PickleBuffer(data).raw()
        for start in range(0, len(view), _PIECE_BYTES):
            self._write_piece(bytes(view[start:start + _PIECE_BYTES]))

    def _write_piece(self, piece):
        while piece:
            count = self._file_obj.write(piece)
            if count is None and isinstance(self._file_obj, io.RawIOBase):
                count = 0  # The file would block.
            if isinstance(count, (bool, numpy.bool_)):
                count = len(piece) if count else 0
            if count is None:
                return
            try:
                count = operator.index(count)
            except TypeError:
                return  # Not a count. As for None, the file accepted everything.
            if not 0 < count <= len(piece):
                raise OSError(f"The output file accepted {count} of {len(piece)} bytes")
            piece = piece[count:]


class _Unpickler(pickle._Unpickler):
    dispatch = dict(pickle._Unpickler.dispatch)

    def load_bytearray8(self):
        # The base class allocates the size from the file before it reads the data.
        size, = struct.unpack('<Q', self.read(8))
        data = self.read(size)
        self.append(data if isinstance(data, bytearray) else bytearray(data))

    dispatch[pickle.BYTEARRAY8[0]] = load_bytearray8

    # Only the Python implementation lets us reject EXT opcodes before they
    # consult the process-wide cache, which other threads can populate.
    def get_extension(self, code):
        raise pickle.UnpicklingError("Unexpected type extension in a key or ciphertext file")

    def find_class(self, module, name):
        try:
            return _RECORDS[module, name]
        except KeyError:
            raise pickle.UnpicklingError(
                f"Unexpected type {module}.{name} in a key or ciphertext file") from None


def _build(loaded):
    """Replace the records in a loaded object with arrays and parameter objects."""
    count = 0

    def plain(value, depth=0):
        nonlocal count
        count += 1
        if depth > _MAX_DEPTH:
            raise ValueError("Too many nested levels in a key or ciphertext file")
        if count > _MAX_VALUES:
            raise ValueError("Too many values in a key or ciphertext file")
        if value is None or type(value) in (bool, int, float, str, bytes):
            return value
        if type(value) in (tuple, list):
            return type(value)([plain(item, depth + 1) for item in value])
        if isinstance(value, _Record) and hasattr(value, 'build'):
            return value.build(lambda field: plain(field, depth + 1))
        raise ValueError(f"Unexpected {type(value).__name__} in a key or ciphertext file")

    return plain(loaded)


def check_max_bytes(max_bytes):
    max_bytes = operator.index(max_bytes)
    if not 0 < max_bytes <= sys.maxsize:
        raise ValueError("max_bytes must be a positive byte count")
    return max_bytes


def limit_reads(file_obj, max_bytes):
    """Apply an explicit ``max_bytes`` to everything that is read from ``file_obj``."""
    return file_obj if max_bytes is None else BoundedReader(file_obj, check_max_bytes(max_bytes))


def open_bytes(data, max_bytes=None):
    """Return a readable file for bytes. The size is checked before a possible copy."""
    if max_bytes is not None:
        max_bytes = check_max_bytes(max_bytes)
        size = memoryview(data).nbytes
        if size > max_bytes:
            raise BudgetError(
                f"Input budget exceeded: got {size} bytes, max_bytes={max_bytes}. "
                "Pass a larger max_bytes for a trusted file")
    return io.BytesIO(data)


def open_source(source, max_bytes=None):
    """Return a readable file for a binary file object or for bytes."""
    if isinstance(source, (bytes, bytearray, memoryview)):
        return open_bytes(source, max_bytes)
    if isinstance(source, (str, os.PathLike)):
        raise TypeError(
            f"Expected bytes or an open binary file, got {type(source).__name__}; "
            "open the path first with open(path, 'rb')")
    return source


def expected_axes(shape):
    """Return a caller's expected shape as a tuple of integers. ``None`` accepts every shape."""
    return None if shape is None else tuple(operator.index(n) for n in shape)


def check_expected(name, expected, found):
    if expected != found:
        raise ValueError(f"Expected {name} {expected}, but the file has {found}")


def dump_object(value, file_obj):
    """Write one object. Arrays need no second copy of their data in memory."""
    if isinstance(value, numpy.ndarray):
        # Version 0.7.0 loads the data of a read-only array with one copy less.
        value = value.view()
        value.flags.writeable = False
        pickle.dump(value, Writer(file_obj), 5)
    else:
        pickle.dump(value, Writer(file_obj))


def load_object(file_obj, *, limit=None):
    """Read the next object. Only parameters, arrays and plain Python values are allowed."""
    unpickler = _Unpickler(_Reader(file_obj, limit))
    try:
        return _build(unpickler.load())
    except EOFError as error:  # The pickle module gives no message.
        raise EOFError("Incomplete key or ciphertext file") from error
    except (AttributeError, LookupError, OverflowError, TypeError, struct.error) as error:
        raise ValueError("Invalid key or ciphertext file") from error


def load_array(file_obj, dtype, ndim=None):
    """Read the next object and require a NumPy array of ``dtype``."""
    array = load_object(file_obj)
    if (not isinstance(array, numpy.ndarray) or array.dtype != dtype
            or (ndim is not None and array.ndim != ndim)):
        found = (f"{array.dtype} array with {array.ndim} axes"
                 if isinstance(array, numpy.ndarray) else type(array).__name__)
        raise ValueError(f"Expected a {numpy.dtype(dtype)} array in the file, got {found}")
    if ndim is not None and not array.size:
        # The caller allocates from some of the axes. An empty array can declare any size for them.
        raise ValueError("Expected an array with data in the file")
    return array
