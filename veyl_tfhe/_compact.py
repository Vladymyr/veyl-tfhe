"""Compact transport of fresh samples and 13-bit decrypt-only results."""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import math
from os import getpid
import sys
from typing import Any

import numpy
from numpy.typing import NDArray

from . import _seeded, random_numbers
from .api_low_level import VeylCloudKey, _canonical_parameters
from .bootstrap import BootstrapKey
from .cpu_client import CpuThread, binary_key_multiplier
from .lwe import LweKey, LweKeyswitchKey, LweParams, LweSampleArray, _mask_key_product
from .random_numbers import SecureRNG, _rand_gaussian_torus32
from .tgsw import TGswKey, TGswSampleArray, _borrow_nvidia_tgsw_backend
from .utils import host_array
from ._keygen import BOOTSTRAP_LOAD_CHUNK_BYTES, keygen_chunk_size
from ._serialization import (
    HEADER_BYTES, _Reader, Writer, check_expected, check_max_bytes, dump_object, limit_reads,
    load_object, open_source)
from ._typing import ReadableFile, Shape, Source


def _scratch(rows, width):
    # At most two workers, including the state, saved nonce, indices and ufunc temporaries.
    return 160 * min(rows * ((width + 15) // 16), 2 * _seeded._BLOCKS)


def input_sizes(shape, width, gpu):
    if (type(shape) is not tuple or len(shape) > 31
            or any(type(n) is not int or not 0 <= n < 2**31 for n in shape)
            or math.prod(max(1, n) for n in shape) * width * 4 > sys.maxsize):
        raise ValueError("Invalid compact ciphertext shape")
    rows = math.prod(shape)
    blocks = _seeded.check_layout(0, rows, 1, width)
    payload = 32 + 4 * rows
    output = 4 * rows * (width + 2)
    # Include the source, the reader's growing buffer and native conversion.
    host = 2 * HEADER_BYTES + 4 * payload
    if not gpu:
        host += output + 64 * rows * blocks + _scratch(rows, width)
    return 2 * HEADER_BYTES + payload, host, output + 32 if gpu else 0


def cloud_sizes(params, gpu):
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    k, degree = tlwe.mask_size, tlwe.polynomial_degree
    n, levels = params.in_out_params.size, params.ks_decomp_length
    parts = (k + 1) * tgsw.decomp_length
    rows = n * parts
    switches = k * degree * levels
    _seeded.check_layout(0, rows, parts, k * degree)
    _seeded.check_layout(0, switches, levels, n)
    row_bytes = 4 * parts * (k + 1) * degree
    if (tlwe.transform_type != 'NTT' or degree > 65536
            or max(n * row_bytes // 4, switches * n) >= 2**31):
        raise ValueError("Unsupported compact cloud key transform or index range")
    chunk = keygen_chunk_size(n, row_bytes, BOOTSTRAP_LOAD_CHUNK_BYTES)
    payload = 64 + 4 * (rows * degree + switches)
    host = HEADER_BYTES + 4 * payload
    switch_bytes = 4 * switches * (n + 2)
    if gpu:
        # Keep room for the chunk, body upload, transform scratch and device seeds.
        device = 2 * n * row_bytes + switch_bytes + 4 * chunk * row_bytes + 64
    else:
        device = 0
        # CPU inspection defers the switch masks. Budget for materialization on first use.
        host += n * row_bytes + 4 * rows + switch_bytes
        host += max(2 * chunk * row_bytes + _scratch(chunk * parts, k * degree),
                    64 * switches * ((n + 15) // 16) + _scratch(switches, n))
    return HEADER_BYTES + payload, host, device


def check_budget(sizes, max_bytes, *, available=None):
    max_bytes = check_max_bytes(max_bytes)
    for name, size in zip(('input', 'host', 'device'), sizes):
        if size > max_bytes:
            raise ValueError(
                f"Compact {name} budget exceeded: need {size} bytes, max_bytes={max_bytes}. "
                "Pass a larger max_bytes for a trusted file")
    if sizes[2]:
        if available is None:
            import cupy
            available = cupy.cuda.runtime.memGetInfo()[0]
            pool = cupy.get_default_memory_pool()
            if cupy.cuda.get_allocator() == pool.malloc:
                available += pool.free_bytes()  # CuPy reuses or releases its idle blocks
                if pool.get_limit():
                    available = min(available, pool.get_limit() - pool.used_bytes())
        if sizes[2] > available:
            raise ValueError(
                f"Compact expansion exceeds available device memory: need {sizes[2]} bytes, "
                f"{available} are free")


_CLOUD = 'veyl-tfhe-compact-cloud-chacha20'
_BITS = 'veyl-tfhe-compact-lwe-chacha20'
_INTEGER = 'veyl-tfhe-compact-integer-chacha20'
_DECRYPT_BITS = 'veyl-tfhe-decrypt-only-lwe'
_DECRYPT_INTEGER = 'veyl-tfhe-decrypt-only-integer'
_DECRYPT_MASK_BITS = 13
_DECRYPT_CHUNK_BYTES = 8 * 1024**2
_PACK_CHUNK_BYTES = 1024**2  # Fits the CPU cache.


def require_secure(rng):
    if type(rng) is not SecureRNG:
        raise ValueError("Compact output requires SecureRNG")


def check_process(pid):
    if getpid() != pid:
        raise RuntimeError("Process changed during compact generation")


def _seed():
    return numpy.frombuffer(random_numbers.urandom(32), '<u4')


def _check_remaining(file_obj, size):
    if isinstance(file_obj, (io.BytesIO, io.BufferedReader, io.FileIO)) and file_obj.seekable():
        pos = file_obj.tell()
        try:
            end = file_obj.seek(0, io.SEEK_END)
        finally:
            file_obj.seek(pos)
        if end - pos < size:
            raise ValueError("Incomplete compact payload")


def _read(file_obj, size):
    data = _Reader(file_obj).read(size)
    if len(data) != size:
        raise ValueError("Incomplete compact payload")
    return data


def _words(data, dtype, shape):
    return numpy.frombuffer(data, '<' + dtype).reshape(shape).astype(dtype, copy=False)


def _write(file_obj, seed, bodies):
    writer = Writer(file_obj)
    writer.write(seed.astype('<u4', copy=False).tobytes())
    writer.write(bodies.astype('<i4', copy=False).tobytes())


def _check_shapes(stored, expected):
    if (type(stored) is not tuple or any(type(n) is not int for n in stored)
            or stored != expected):
        raise ValueError("Incorrect compact body shape")


def _cloud_shapes(params):
    tgsw = params.tgsw_params
    tlwe = tgsw.tlwe_params
    k, degree = tlwe.mask_size, tlwe.polynomial_degree
    return ((params.in_out_params.size, k + 1, tgsw.decomp_length, degree),
            (k * degree, params.ks_decomp_length))


def _add_products(bodies, seed, domain, parts, key):
    flat = bodies.reshape(-1)
    width = key.params.size
    step = max(1, 2 * _seeded._BLOCKS // ((width + 15) // 16))
    for start in range(0, flat.size, step):
        chunk = flat[start:start + step]
        mask = _seeded.expand(seed, domain, start, chunk.size, parts, width)
        chunk += _mask_key_product(mask, key)


def _bootstrap_bodies(rng, key, ring, shape, seed):
    _, polynomials, levels, degree = shape
    k = polynomials - 1
    secret = ring.tlwe_key.key.coeffs
    multiply = binary_key_multiplier(secret)
    bodies = _rand_gaussian_torus32(rng, 0, ring.params.tlwe_params.min_noise, shape)
    flat = bodies.reshape(-1, degree)
    step = max(1, 32 * _seeded._BLOCKS // (k * degree))
    for start in range(0, len(flat), step):
        chunk = flat[start:start + step]
        masks = _seeded.expand(seed, _seeded.BOOTSTRAP, start, len(chunk), polynomials * levels, k * degree)
        products = multiply(masks.reshape(len(chunk), k, degree))
        for i in range(k):
            chunk += products[:, i]
    # Moving the gadget from mask i to the body subtracts the same multiple of secret i.
    on = numpy.flatnonzero(key.key)
    for level, power in enumerate(ring.params.base_powers):
        for i in range(k):
            bodies[on, i, level] -= secret[i] * power
        bodies[on, k, level, 0] += power
    return bodies


def cloud_bytes(rng, secret):
    require_secure(rng)
    pid = getpid()
    params = secret.params
    cloud_sizes(params, False)
    bs, ks = _cloud_shapes(params)
    key = LweKey(params.in_out_params, host_array(secret.lwe_key.key))
    ring = TGswKey.from_rng(CpuThread(), params.tgsw_params, rng)
    stream = io.BytesIO()
    dump_object((_CLOUD, 1, params, bs, ks), stream)
    seed = _seed()
    _write(stream, seed, _bootstrap_bodies(rng, key, ring, bs, seed))
    seed = _seed()
    bodies = _rand_gaussian_torus32(rng, 0, key.params.min_noise, ks)
    powers = (1 << numpy.arange(31, 31 - ks[1], -1, dtype=numpy.int64)).astype(numpy.int32)
    bodies += ring.tlwe_key.key.coeffs.reshape(-1, 1) * powers
    _add_products(bodies, seed, _seeded.KEYSWITCH, ks[1], key)
    _write(stream, seed, bodies)
    check_process(pid)
    return stream.getvalue()


def _expand_lwe(thr, params, seed, bodies, domain, parts):
    width, shape = params.size, bodies.shape
    if thr.nvidia_backend:
        import cupy
        masks = cupy.empty(shape + (width,), numpy.int32)
        _seeded.expand_cuda(masks, cupy.asarray(seed), domain, 0, parts, width, width)
        b = cupy.asarray(bodies)
        variance = cupy.full(shape, params.min_noise**2, numpy.float32)
    else:
        masks = numpy.ascontiguousarray(
            _seeded.expand(seed, domain, 0, bodies.size, parts, width)).reshape(shape + (width,))
        b = bodies.copy()
        variance = numpy.full(shape, params.min_noise**2, numpy.float32)
    return LweSampleArray(params, masks, b, variance)


@dataclass(frozen=True, slots=True)
class DeferredSwitch:
    """Immutable CPU snapshot until the switch key is first accessed or serialized."""

    params: tuple[int, float, float]
    shape: tuple[int, int]
    data: bytes = field(repr=False)

    def expand(self):
        return _switch(CpuThread(), LweParams(*self.params), self.shape, self.data)


def _switch(thr, params, shape, data):
    seed = _words(data[:32], 'u4', (8,))
    bodies = _words(memoryview(data)[32:], 'i4', shape)
    return LweKeyswitchKey(_expand_lwe(thr, params, seed, bodies, _seeded.KEYSWITCH, shape[1]))


def _bootstrap(thr, params, seed, bodies):
    n, polynomials, levels, degree = bodies.shape
    parts = polynomials * levels
    width, stride = (polynomials - 1) * degree, polynomials * degree
    if thr.nvidia_backend:
        import cupy
        device_seed = cupy.asarray(seed)

        def load_rows(start, stop):
            out = cupy.empty((stop - start, polynomials, levels, polynomials, degree), numpy.int32)
            _seeded.expand_cuda(out, device_seed, _seeded.BOOTSTRAP, start * parts, parts, width, stride)
            out[..., -1, :] = cupy.asarray(bodies[start:stop])
            return out

        with _borrow_nvidia_tgsw_backend(params, thr.device_id) as backend:
            return backend.transform_rows(n, load_rows)

    result = TGswSampleArray.empty(thr, params, (n,))
    result.samples.current_variances.fill(params.tlwe_params.min_noise**2)
    result.storage[..., -1, :] = bodies
    step = keygen_chunk_size(n, 4 * parts * stride, BOOTSTRAP_LOAD_CHUNK_BYTES)
    for start in range(0, n, step):
        dest = result.storage[start:start + step, ..., :-1, :]
        dest[...] = _seeded.expand(
            seed, _seeded.BOOTSTRAP, start * parts, len(dest) * parts, parts, width).reshape(dest.shape)
    return result


def load_cloud(header, file_obj, thr, max_bytes):
    if (len(header) != 5 or type(header[0]) is not str or header[0] != _CLOUD
            or type(header[1]) is not int or header[1] != 1):
        raise ValueError("Unsupported compact cloud key format")
    stored = header[2]
    params = _canonical_parameters(stored)
    old, new = stored.tgsw_params, params.tgsw_params
    if (stored.in_out_params != params.in_out_params or old != new
            or old.tlwe_params.extracted_lweparams != new.tlwe_params.extracted_lweparams
            or not numpy.array_equal(old.base_powers, new.base_powers)):
        raise ValueError("Inconsistent compact cloud key parameters")
    bs, ks = _cloud_shapes(params)
    _check_shapes(header[3], bs)
    _check_shapes(header[4], ks)
    check_budget(cloud_sizes(params, thr.nvidia_backend), max_bytes)
    _check_remaining(file_obj, 64 + 4 * (math.prod(bs) + math.prod(ks)))
    seed = _words(_read(file_obj, 32), 'u4', (8,))
    bodies = _words(_read(file_obj, 4 * math.prod(bs)), 'i4', bs)
    data = _read(file_obj, 32 + 4 * math.prod(ks))
    lwe = params.in_out_params
    bootstrap = BootstrapKey(lwe, _bootstrap(thr, new, seed, bodies))
    if thr.nvidia_backend:
        switch = _switch(thr, lwe, ks, data)
    else:
        switch = DeferredSwitch((lwe.size, lwe.min_noise, lwe.max_noise), ks, bytes(data))
    return VeylCloudKey(params, bootstrap, switch)


def input_bytes(rng, secret, encoded, *, signed=None):
    from .integer import _BIT_ARRAY_TAG

    require_secure(rng)
    pid = getpid()
    params = secret.params.in_out_params
    input_sizes(encoded.shape, params.size, False)
    stream = io.BytesIO()
    if signed is not None:
        dump_object((_BIT_ARRAY_TAG, 2, 'signed', 1, encoded.shape[-1], bool(signed), 'seeded'), stream)
    dump_object((_BITS if signed is None else _INTEGER, 1, params, encoded.shape), stream)
    seed = _seed()
    bodies = numpy.asarray(_rand_gaussian_torus32(rng, 0, params.min_noise, encoded.shape))
    bodies += encoded
    key = LweKey(params, host_array(secret.lwe_key.key))
    _add_products(bodies, seed, _seeded.CIPHERTEXT, 1, key)
    _write(stream, seed, bodies)
    check_process(pid)
    return stream.getvalue()


def load_input(header, file_obj, thr, max_bytes, *, bit_width=None, expected_shape=None):
    tag = _BITS if bit_width is None else _INTEGER
    if (type(header) is not tuple or len(header) != 4 or type(header[0]) is not str
            or header[0] != tag or type(header[1]) is not int or header[1] != 1):
        raise ValueError("Unsupported compact ciphertext format")
    params, shape = header[2:]
    if (type(params) is not LweParams or not 0 < params.min_noise <= params.max_noise <= 1):
        raise ValueError("Invalid compact LWE parameters")
    sizes = input_sizes(shape, params.size, thr.nvidia_backend)
    if bit_width is not None and (not shape or shape[-1] != bit_width):
        raise ValueError("Compact integer shape does not match bit_width")
    if expected_shape is not None:
        check_expected("shape", expected_shape, shape)
    check_budget(sizes, max_bytes)
    _check_remaining(file_obj, 32 + 4 * math.prod(shape))
    seed = _words(_read(file_obj, 32), 'u4', (8,))
    bodies = _words(_read(file_obj, 4 * math.prod(shape)), 'i4', shape)
    return _expand_lwe(thr, params, seed, bodies, _seeded.CIPHERTEXT, 1)


def _row_bytes_13(width: int) -> int:
    return (width * _DECRYPT_MASK_BITS + 7) // 8


def _decrypt_only_header(
        params: LweParams, shape: Shape,
        integer_meta: tuple[int | None, bool] | None) -> tuple[Any, ...]:
    if integer_meta is None:
        return (_DECRYPT_BITS, 1, params, shape, _DECRYPT_MASK_BITS)
    bit_width, signed = integer_meta
    return (_DECRYPT_INTEGER, 1, params, shape, bit_width, bool(signed), _DECRYPT_MASK_BITS)


def decrypt_only_sizes(shape: Any, width: Any) -> tuple[int, int, int]:
    if type(width) is not int or not 0 < width < 2**31:
        raise ValueError("Invalid decrypt-only LWE dimension")
    row_bytes = _row_bytes_13(width)
    if (type(shape) is not tuple or len(shape) > 31
            or any(type(n) is not int or not 0 <= n < 2**31 for n in shape)
            or math.prod(max(1, n) for n in shape) * (4 + row_bytes) > sys.maxsize
            or math.prod(max(1, n) for n in shape) * width > sys.maxsize):
        raise ValueError("Invalid decrypt-only ciphertext shape")
    rows = math.prod(shape)
    payload = rows * (4 + row_bytes)
    chunk = min(rows, max(1, _DECRYPT_CHUNK_BYTES // max(1, 4 * width))) if rows else 0
    # Include the reader buffer, canonical snapshot copy, and bounded unpack scratch.
    host = HEADER_BYTES + 3 * payload + chunk * (4 * width + row_bytes)
    return HEADER_BYTES + payload, host, 0


def _pack_13_cpu(
        q: NDArray[numpy.uint32], width: int, row_bytes: int) -> NDArray[numpy.uint8]:
    rows = q.shape[0]
    if rows == 0:
        return numpy.empty((0, row_bytes), numpy.uint8)
    num_groups = (width + 7) // 8
    padded = q.astype(numpy.uint16, copy=False)
    if num_groups * 8 != width:
        padded = numpy.pad(padded, ((0, 0), (0, num_groups * 8 - width)))
    g = padded.reshape(rows, num_groups, 8)
    v0, v1, v2, v3, v4, v5, v6, v7 = (g[:, :, i] for i in range(8))
    out = numpy.empty((rows, num_groups, 13), numpy.uint8)
    out[:, :, 0] = v0 & 0xFF
    out[:, :, 1] = (v0 >> 8) | ((v1 & 0x07) << 5)
    out[:, :, 2] = (v1 >> 3) & 0xFF
    out[:, :, 3] = (v1 >> 11) | ((v2 & 0x3F) << 2)
    out[:, :, 4] = (v2 >> 6) | ((v3 & 0x01) << 7)
    out[:, :, 5] = (v3 >> 1) & 0xFF
    out[:, :, 6] = (v3 >> 9) | ((v4 & 0x0F) << 4)
    out[:, :, 7] = (v4 >> 4) & 0xFF
    out[:, :, 8] = (v4 >> 12) | ((v5 & 0x7F) << 1)
    out[:, :, 9] = (v5 >> 7) | ((v6 & 0x03) << 6)
    out[:, :, 10] = (v6 >> 2) & 0xFF
    out[:, :, 11] = (v6 >> 10) | ((v7 & 0x1F) << 3)
    out[:, :, 12] = v7 >> 5
    flat = out.reshape(rows, num_groups * 13)
    return flat[:, :row_bytes].copy() if flat.shape[1] != row_bytes else flat


def _round_pack_13_cpu(
        a: NDArray[numpy.int32], b: NDArray[numpy.int32]
) -> tuple[NDArray[numpy.int32], NDArray[numpy.uint8]]:
    width = a.shape[-1]
    rows = b.size
    row_bytes = _row_bytes_13(width)
    a2 = numpy.ascontiguousarray(a, dtype=numpy.int32).reshape(rows, width)
    b1 = numpy.ascontiguousarray(b, dtype=numpy.int32).reshape(rows)
    out_b = numpy.empty(rows, numpy.int32)
    out_packed = numpy.empty((rows, row_bytes), numpy.uint8)
    step = max(1, _PACK_CHUNK_BYTES // max(1, 4 * width))
    with numpy.errstate(over='ignore'):
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            u = a2[start:stop].view(numpy.uint32)
            q = (u + numpy.uint32(0x3FFFF) + ((u >> numpy.uint32(19)) & numpy.uint32(1))) >> numpy.uint32(19)
            r = ((q << numpy.uint32(19)) - u).view(numpy.int32)
            total_r = r.sum(axis=-1, dtype=numpy.int64)
            comp = (total_r + ((total_r >> 1) & 1)) >> 1
            out_b[start:stop] = (
                b1[start:stop].view(numpy.uint32) + comp.astype(numpy.uint64).astype(numpy.uint32)
            ).view(numpy.int32)
            out_packed[start:stop] = _pack_13_cpu(q, width, row_bytes)
    return out_b, out_packed


def decrypt_only_bytes(
        sample: LweSampleArray, *,
        integer_meta: tuple[int | None, bool] | None = None) -> tuple[bytes, int]:
    params, shape = sample.params, sample.shape
    width = params.size
    row_bytes = _row_bytes_13(width)
    decrypt_only_sizes(shape, width)
    stream = io.BytesIO()
    dump_object(_decrypt_only_header(params, shape, integer_meta), stream)
    payload_offset = stream.tell()
    rows = math.prod(shape)
    if rows:
        if isinstance(sample.a, numpy.ndarray):
            out_b, out_packed = _round_pack_13_cpu(sample.a, sample.b)
        else:
            import cupy
            from .memory_management import track_pooled_use
            from .nvidia.primitives import round_pack_lwe_13_cuda
            device_id = sample.a.device.id
            with cupy.cuda.Device(device_id), track_pooled_use(sample):
                dev_packed = cupy.empty((rows, row_bytes), numpy.uint8)
                dev_b = cupy.empty((rows,), numpy.int32)
                round_pack_lwe_13_cuda(dev_packed, dev_b, sample.a, sample.b, device_id=device_id)
                out_b = dev_b.get()
                out_packed = dev_packed.get()
        writer = Writer(stream)
        writer.write(out_b.astype('<i4', copy=False))
        writer.write(out_packed)
    return stream.getvalue(), payload_offset


def load_decrypt_only(
        file_obj: ReadableFile, max_bytes: int, *,
        expect_integer: bool, data: bytes | None = None,
) -> tuple[bytes, int, LweParams, Shape, int | None, bool]:
    # ``data`` holds the complete immutable contents of ``file_obj``, if they are in memory.
    header = load_object(limit_reads(file_obj, max_bytes), limit=HEADER_BYTES)
    tag = _DECRYPT_INTEGER if expect_integer else _DECRYPT_BITS
    other = _DECRYPT_BITS if expect_integer else _DECRYPT_INTEGER
    if type(header) is tuple and header[:1] == (other,):
        hint = "load_decrypt_only_ciphertext" if expect_integer else "load_decrypt_only_integer"
        raise ValueError(f"Wrong decrypt-only result type; use Context.{hint}")
    expected_len = 7 if expect_integer else 5
    if (type(header) is not tuple or len(header) != expected_len or type(header[0]) is not str
            or header[0] != tag or type(header[1]) is not int or header[1] != 1):
        raise ValueError(f"Unsupported decrypt-only {'integer' if expect_integer else 'ciphertext'} format")
    if expect_integer:
        params, shape, bit_width, signed, bits = header[2:]
        if (not (bit_width is None or type(bit_width) is int and 1 <= bit_width <= 64)
                or type(signed) is not bool or (signed and bit_width is None)):
            raise ValueError("Invalid decrypt-only integer metadata")
    else:
        params, shape, bits = header[2:]
        bit_width, signed = None, False
    if (type(params) is not LweParams or type(params.size) is not int or not 0 < params.size < 2**31
            or not 0 < params.min_noise <= params.max_noise <= 1
            or type(bits) is not int or bits != _DECRYPT_MASK_BITS):
        raise ValueError("Invalid decrypt-only LWE parameters")
    sizes = decrypt_only_sizes(shape, params.size)
    if bit_width is not None and (not shape or shape[-1] != bit_width):
        raise ValueError("Decrypt-only integer shape does not match bit_width")
    check_budget(sizes, max_bytes)
    rows = math.prod(shape)
    row_bytes = _row_bytes_13(params.size)
    payload_len = rows * (4 + row_bytes)
    _check_remaining(file_obj, payload_len)
    start = 0
    payload: bytes | bytearray | memoryview
    if data is None or not isinstance(file_obj, io.BytesIO):
        payload = _read(file_obj, payload_len) if payload_len else b''
    else:
        start = file_obj.tell()
        payload = memoryview(data)[start:start + payload_len]
        file_obj.seek(start + payload_len)
    used_bits = (params.size * _DECRYPT_MASK_BITS) % 8
    if rows and used_bits:
        packed_view = numpy.frombuffer(
            memoryview(payload)[4 * rows:], numpy.uint8).reshape(rows, row_bytes)
        pad_mask = (~((1 << used_bits) - 1)) & 0xFF
        if numpy.any(packed_view[:, -1] & pad_mask):
            raise ValueError("Invalid padding bits in decrypt-only ciphertext")
    stream = io.BytesIO()
    meta = (bit_width, signed) if expect_integer else None
    dump_object(_decrypt_only_header(params, shape, meta), stream)
    payload_offset = stream.tell()
    if (data is not None and start == payload_offset and len(data) == start + payload_len
            and data.startswith(stream.getvalue())):
        return data, payload_offset, params, shape, bit_width, signed
    if payload:
        stream.write(payload)
    return stream.getvalue(), payload_offset, params, shape, bit_width, signed


def load_decrypt_only_source(
        source: Source, max_bytes: int, *,
        expect_integer: bool) -> tuple[bytes, int, LweParams, Shape, int | None, bool]:
    if isinstance(source, (bytes, bytearray, memoryview)):
        limit = check_max_bytes(max_bytes)
        size = memoryview(source).nbytes
        if size > limit:
            raise ValueError(
                f"Compact input budget exceeded: need {size} bytes, max_bytes={limit}. "
                "Pass a larger max_bytes for a trusted file")
        stream = io.BytesIO(source)
        result = load_decrypt_only(
            stream, limit, expect_integer=expect_integer,
            data=source if type(source) is bytes else None)
        if stream.tell() != size:
            raise ValueError("Trailing data after decrypt-only record")
        return result
    return load_decrypt_only(open_source(source), max_bytes, expect_integer=expect_integer)


def decrypt_only_phases(
        data: bytes, payload_offset: int, params: LweParams, shape: Shape,
        key: LweKey) -> NDArray[numpy.int32]:
    if key.params != params:
        raise ValueError(
            "Mismatched LWE parameters: the keys and ciphertexts use different profiles")
    rows = math.prod(shape)
    if rows == 0:
        return numpy.empty(shape, numpy.int32)
    width = params.size
    row_bytes = _row_bytes_13(width)
    num_groups = (width + 7) // 8
    padded_bytes = num_groups * 13
    view = memoryview(data)[payload_offset:]
    bodies = numpy.frombuffer(view[:4 * rows], '<i4').astype(numpy.int32, copy=False)
    packed = numpy.frombuffer(view[4 * rows:], numpy.uint8).reshape(rows, row_bytes)
    key_u32 = host_array(key.key).astype(numpy.int32, copy=False).view(numpy.uint32)
    k_pad = numpy.pad(key_u32, (0, num_groups * 8 - width)) if num_groups * 8 != width else key_u32
    k8 = numpy.ascontiguousarray(k_pad.reshape(num_groups, 8).T)

    def dot(values, part):
        # Keep raw key arrays out of the function arguments shown in tracebacks.
        return numpy.einsum('ij,j->i', values, k8[part], dtype=numpy.uint32)

    phases = numpy.empty(rows, numpy.int32)
    step = max(1, min(256, _DECRYPT_CHUNK_BYTES // max(1, 4 * width)))
    with numpy.errstate(over='ignore'):
        for start in range(0, rows, step):
            stop = min(rows, start + step)
            chunk = packed[start:stop]
            if padded_bytes != row_bytes:
                chunk = numpy.pad(chunk, ((0, 0), (0, padded_bytes - row_bytes)))
            b = numpy.ascontiguousarray(
                chunk.reshape(stop - start, num_groups, 13).transpose(2, 0, 1), dtype=numpy.uint16)
            b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12 = b
            acc = dot(b0 | ((b1 & 0x1F) << 8), 0)
            acc += dot((b1 >> 5) | (b2 << 3) | ((b3 & 0x03) << 11), 1)
            acc += dot((b3 >> 2) | ((b4 & 0x7F) << 6), 2)
            acc += dot((b4 >> 7) | (b5 << 1) | ((b6 & 0x0F) << 9), 3)
            acc += dot((b6 >> 4) | (b7 << 4) | ((b8 & 0x01) << 12), 4)
            acc += dot((b8 >> 1) | ((b9 & 0x3F) << 7), 5)
            acc += dot((b9 >> 6) | (b10 << 2) | ((b11 & 0x07) << 10), 6)
            acc += dot((b11 >> 3) | (b12 << 5), 7)
            phases[start:stop] = (bodies[start:stop].view(numpy.uint32) - (acc << 19)).view(numpy.int32)
    return phases.reshape(shape)


def decrypt_only_bits(
        data: bytes, payload_offset: int, params: LweParams, shape: Shape,
        key: LweKey) -> NDArray[numpy.bool_]:
    return numpy.asarray(
        numpy.greater(decrypt_only_phases(data, payload_offset, params, shape, key), 0),
        dtype=numpy.bool_)
