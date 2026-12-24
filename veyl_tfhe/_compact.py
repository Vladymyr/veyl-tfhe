"""Exact transport of fresh samples. Check sizes before reading the raw little-endian payload."""

from dataclasses import dataclass, field
import io
import math
import operator
from os import getpid
import sys

import numpy

from . import _seeded, random_numbers
from .api_low_level import VeylCloudKey, _canonical_parameters
from .bootstrap import BootstrapKey
from .cpu_client import CpuThread, binary_key_multiplier
from .lwe import LweKey, LweKeyswitchKey, LweParams, LweSampleArray, _mask_key_product
from .random_numbers import SecureRNG, _rand_gaussian_torus32
from .tgsw import TGswKey, TGswSampleArray, _borrow_nvidia_tgsw_backend
from .utils import host_array
from ._keygen import BOOTSTRAP_LOAD_CHUNK_BYTES, keygen_chunk_size
from ._serialization import HEADER_BYTES, _Reader, Writer, dump_object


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
    max_bytes = operator.index(max_bytes)
    if not 0 < max_bytes <= sys.maxsize:
        raise ValueError("max_bytes must be a positive byte count")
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


def load_input(header, file_obj, thr, max_bytes, *, bit_width=None):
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
    check_budget(sizes, max_bytes)
    _check_remaining(file_obj, 32 + 4 * math.prod(shape))
    seed = _words(_read(file_obj, 32), 'u4', (8,))
    bodies = _words(_read(file_obj, 4 * math.prod(shape)), 'i4', shape)
    return _expand_lwe(thr, params, seed, bodies, _seeded.CIPHERTEXT, 1)
