"""Types for the annotations of the public API. They need no CUDA packages."""

from __future__ import annotations

from typing import Any, Protocol, Sequence, Union

import numpy
from numpy.typing import NDArray


Shape = tuple[int, ...]


_Integer = Union[int, numpy.integer[Any], NDArray[numpy.integer[Any]]]
_Number = Union[
    complex, numpy.bool_, numpy.number[Any], NDArray[Union[numpy.bool_, numpy.number[Any]]]]

# A recursive type would accept text, because the elements of a string are strings.
# Lists for more than three axes work, but only arrays have a type for them.

# One public integer or an array of them. The width and the range are checked at run time.
Integers = Union[
    _Integer, Sequence[_Integer], Sequence[Sequence[_Integer]],
    Sequence[Sequence[Sequence[_Integer]]]]
# Plaintext bits. Each number other than zero is 1.
Bits = Union[
    _Number, Sequence[_Number], Sequence[Sequence[_Number]], Sequence[Sequence[Sequence[_Number]]]]


class Thread(Protocol):
    """An ``NvidiaThread`` or a :py:class:`~veyl_tfhe.CpuThread`."""

    nvidia_backend: bool

    def array(self, shape: Shape, dtype: Any) -> Any: ...
    def to_device(self, array: Any) -> Any: ...
    def synchronize(self) -> None: ...
    def wait_current_stream(self) -> None: ...


class ReadableFile(Protocol):
    """A file open for reading in binary mode."""

    def read(self, size: int, /) -> bytes: ...
    def readline(self) -> bytes: ...


class WritableFile(Protocol):
    """
    A file open for writing in binary mode. ``write`` returns the number of accepted bytes.
    ``None`` means that it accepted everything, except for a raw file, which would block.
    """

    def write(self, data: bytes, /) -> object: ...


Source = Union[ReadableFile, bytes, bytearray, memoryview]
