import copyreg
import io
import operator
import os
import pickle
import struct
import tracemalloc
from types import SimpleNamespace

import numpy
import pytest

from veyl_tfhe import Context, VeylCloudKey, VeylParameters, VeylSecretKey, _compact, api_low_level, integer, lwe
from veyl_tfhe._serialization import (
    HEADER_BYTES, BoundedReader, Writer, dump_object, load_array, load_object)
from veyl_tfhe.api_high_level import VirtualMachine
from veyl_tfhe.api_low_level import _check_cloud_key
from veyl_tfhe.integer import BitArray
from veyl_tfhe.lwe import LweParams, LweSampleArray
from veyl_tfhe.tgsw import TGswSampleArray
from utils import HostThread


class _Call:
    """Pickles to a call of ``function`` during loading."""

    def __init__(self, function, *args):
        self.call = function, args

    def __reduce__(self):
        return self.call


def _stream(*objects, protocol=None):
    return io.BytesIO(b''.join(pickle.dumps(item, protocol) for item in objects))


@pytest.mark.parametrize('loader', [VeylSecretKey, VeylCloudKey, LweSampleArray])
@pytest.mark.parametrize('position', [0, 1])
def test_file_cannot_call_functions(loader, position, tmp_path):
    target = tmp_path / 'created'
    params = VeylParameters(security_profile=None)
    header = params.in_out_params if loader is LweSampleArray else params
    objects = [header] * position + [_Call(open, str(target), 'w')]
    with pytest.raises(pickle.UnpicklingError, match='Unexpected type'):
        loader.load(_stream(*objects), HostThread())
    assert not target.exists()


@pytest.mark.parametrize('code', [240, 256, 65536])
def test_cached_pickle_extension_is_rejected(code):
    copyreg.add_extension(os.getcwd.__module__, 'getcwd', code)
    try:
        data = pickle.dumps(os.getcwd)
        assert pickle.loads(data) is os.getcwd  # fills the cache
        with pytest.raises(pickle.UnpicklingError, match='Unexpected type'):
            load_object(io.BytesIO(data))
        assert copyreg._extension_cache[code] is os.getcwd
    finally:
        copyreg.remove_extension(os.getcwd.__module__, 'getcwd', code)


def test_numpy_noise_values():
    params = VeylParameters(security_profile=None, lwe_noise_stddev=numpy.float32(1e-5))
    key = numpy.zeros(params.in_out_params.size, numpy.int32)
    assert VeylSecretKey.load(_stream(params, params.in_out_params, key), HostThread()).params == params


@pytest.mark.parametrize('protocol', range(3, pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize('array', [
    numpy.arange(12, dtype=numpy.int32).reshape(3, 4),
    numpy.asfortranarray(numpy.arange(12, dtype=numpy.uint64).reshape(3, 4)),
    numpy.arange(12, dtype=numpy.float32).reshape(3, 4)[:, ::2],
    numpy.empty((0, 4), numpy.int32),
    numpy.array(7, numpy.int32),
])
def test_array_round_trip(array, protocol):
    loaded = load_array(_stream(array, protocol=protocol), array.dtype)
    numpy.testing.assert_array_equal(loaded, array)
    assert loaded.dtype == array.dtype and loaded.shape == array.shape


_LARGE = numpy.arange(2**20, dtype=numpy.int32).reshape(1024, 1024)  # 4 MiB


class _Stream:
    """A file with only the methods that the library needs. Reads return up to ``limit`` bytes."""

    def __init__(self, data=b'', limit=None):
        self.file, self.limit = io.BytesIO(data), limit

    def read(self, size):
        return self.file.read(size if self.limit is None else min(size, self.limit))

    def readline(self):
        return self.file.readline()

    def write(self, data):
        assert type(data) is bytes
        self.file.write(data)


class _StreamWithUnsupportedReadinto(_Stream):
    def readinto(self, buffer):
        raise io.UnsupportedOperation('readinto')


@pytest.mark.parametrize('array', [
    _LARGE, numpy.asfortranarray(_LARGE), _LARGE[:, ::2], _LARGE[:0], _LARGE[0, 0:3], numpy.array(7, numpy.int32)])
def test_dump_object_round_trip(array):
    stream = _Stream()
    dump_object(array, stream)
    dump_object((1, 'next'), stream)
    stream.file.seek(0)
    loaded = load_array(stream, numpy.int32)
    numpy.testing.assert_array_equal(loaded, array)
    assert loaded.shape == array.shape and loaded.flags.writeable and array.flags.writeable
    assert load_object(stream) == (1, 'next')


@pytest.mark.parametrize('protocol', range(3, pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize('stream_type', [_Stream, _StreamWithUnsupportedReadinto])
@pytest.mark.parametrize('limit', [None, 300_001])
def test_streams_keep_their_position(protocol, stream_type, limit):
    stream = stream_type(_stream(_LARGE, 7, _LARGE[:2], protocol=protocol).getvalue() + b'rest', limit)
    numpy.testing.assert_array_equal(load_array(stream, numpy.int32), _LARGE)
    assert load_object(stream) == 7
    numpy.testing.assert_array_equal(load_array(stream, numpy.int32), _LARGE[:2])
    assert stream.read(100) == b'rest'


def test_stream_with_very_short_reads():
    stream = _Stream(_stream(_LARGE[:2], 7).getvalue(), limit=3)
    numpy.testing.assert_array_equal(load_array(stream, numpy.int32), _LARGE[:2])
    assert load_object(stream) == 7


@pytest.mark.parametrize('protocol', range(3, pickle.HIGHEST_PROTOCOL + 1))
@pytest.mark.parametrize('kept', [0, 1, 15, 100, 2**20, _LARGE.nbytes, -1])
def test_truncated_file(protocol, kept):
    data = pickle.dumps(_LARGE, protocol)[:kept]
    with pytest.raises((EOFError, ValueError, pickle.UnpicklingError)):
        load_array(io.BytesIO(data), numpy.int32)


def test_no_data_is_an_eof_error_with_text():
    with pytest.raises(EOFError, match='Incomplete key or ciphertext file'):
        load_object(io.BytesIO())


class _ShortWrites(io.RawIOBase):
    """A raw file that accepts ``limit`` bytes per call and returns ``result(count, size)``."""

    def __init__(self, limit, result=lambda count, size: count):
        self.data, self.limit, self.result = bytearray(), limit, result

    def writable(self):
        return True

    def write(self, data):
        self.data += data[:self.limit]
        return self.result(min(len(data), self.limit), len(data))


def test_writes_to_unusual_files():
    with Context(api='CPU') as ctx:
        secret_key = ctx.make_secret_key(
            security_profile=None, lwe_dimension=17, tlwe_polynomial_degree=64)
        for value in (secret_key, ctx.encrypt(secret_key, [True] * 100),
                      ctx.encrypt(secret_key, [True] * 100, compact=True)):
            loads = ctx.load_secret_key if value is secret_key else ctx.load_ciphertext
            for stream in (_ShortWrites(64), _ShortWrites(64, lambda count, size: numpy.int64(count)),
                           _ShortWrites(2**20, lambda count, size: True),
                           _ShortWrites(2**20, lambda count, size: numpy.True_),
                           _ShortWrites(2**20, lambda count, size: 'done')):
                value.dump(stream)
                assert loads(bytes(stream.data)) == loads(value.dumps())
            for result in (0, None, False, numpy.False_, -1, 2**20):
                with pytest.raises(OSError, match='The output file accepted'):
                    value.dump(_ShortWrites(1, lambda count, size: result))


def test_none_from_other_files_means_everything():
    results = [3, None, None]
    data = bytearray()

    def write(piece):
        result = results.pop(0)
        data.extend(piece[:result])
        return result

    writer = Writer(SimpleNamespace(write=write))
    writer.write(b'one piece')
    writer.write(b' and more')
    assert data == b'one piece and more'


def _peak_memory(function):
    tracemalloc.start()
    try:
        function()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize('opcode', [pickle.BINBYTES8, pickle.BYTEARRAY8, pickle.BINUNICODE8, pickle.FRAME])
def test_declared_size_is_not_allocated(opcode, tmp_path):
    path = tmp_path / 'file'
    path.write_bytes(pickle.PROTO + b'\5' + opcode + struct.pack('<Q', 2**30) + bytes(1000))

    def load():
        with open(path, 'rb') as stream, pytest.raises((EOFError, ValueError, pickle.UnpicklingError)):
            load_object(stream)

    assert _peak_memory(load) < 2**21


def test_memory_peak_of_save_and_load(tmp_path):
    path = tmp_path / 'file'

    def save():
        with open(path, 'wb') as stream:
            dump_object(_LARGE, stream)

    def load():
        with open(path, 'rb') as stream:
            load_array(stream, numpy.int32)

    load_object(_stream(_LARGE[:1]))  # imports
    assert _peak_memory(save) < _LARGE.nbytes / 4
    assert _peak_memory(load) < _LARGE.nbytes * 1.4
    path.write_bytes(pickle.dumps(_LARGE.copy(), 5))  # writable arrays use another opcode
    assert _peak_memory(load) < _LARGE.nbytes * 1.4


def test_array_without_data_is_not_allocated():
    # NumPy would return uninitialized host memory for these calls.
    reconstruct = numpy.empty(1).__reduce__()[0]
    with pytest.raises(ValueError):
        load_object(_stream(_Call(reconstruct, numpy.ndarray, (1024,), 'i4')))
    with pytest.raises(ValueError, match='Expected a int32 array'):
        load_array(_stream(numpy.ndarray), numpy.int32)
    with pytest.raises(ValueError):
        load_object(_stream(_Call(numpy.ndarray, (1024,), 'i4')))


@pytest.mark.parametrize('value', [
    [1, 2], numpy.zeros(3, numpy.int64), numpy.array([1, None]), numpy.zeros(2, 'i4,f4'),
    numpy.zeros(2, 'U4'), numpy.zeros(2, 'm8[s]')])
def test_reject_other_arrays(value):
    with pytest.raises(ValueError, match='Expected a int32 array|Unexpected array type'):
        load_array(_stream(value), numpy.int32)


class _State(_Call):
    """Pickles to a call of ``function`` followed by setting ``state``."""

    def __init__(self, function, arguments, state):
        self.call = function, arguments, state


def _dtype(name, flags):
    return _State(numpy.dtype, (name, False, True), (3, '|', None, None, None, -1, -1, flags))


def _array(dtype, shape, data):
    reconstruct = numpy.empty(1).__reduce__()[0]
    return _State(reconstruct, (numpy.ndarray, (0,), b'b'), (1, shape, dtype, False, data))


def test_array_type_flags_in_a_file_are_ignored():
    # NumPy used the data of the first array as addresses of Python objects.
    with pytest.raises(ValueError, match='Unexpected array type'):
        load_object(_stream(_array(_dtype('O', 0), (1,), bytes(8))))
    loaded = load_object(_stream(_array(_dtype('i4', 63), (2,), bytes(8))))
    assert loaded.dtype == numpy.int32 and loaded.dtype.flags == numpy.dtype('i4').flags


@pytest.mark.parametrize('shape,data', [
    ((3,), bytes(8)), ((1,), bytes(8)), ((-2,), bytes(8)), ((2.0,), bytes(8)), ((2,), [0, 0]),
    ((2,), 'text'), (2, bytes(8)), ((0, 2**70), b''), ((1,) * 100, bytes(4)), (None, None)])
def test_reject_inconsistent_arrays(shape, data):
    with pytest.raises(ValueError):
        load_object(_stream(_array(numpy.dtype('i4'), shape, data)))


@pytest.mark.parametrize('cls', [LweParams, VeylParameters, numpy.dtype])
@pytest.mark.parametrize('state', [{'__eq__': None}, (None, {'__eq__': None})])
def test_file_cannot_change_classes(cls, state):
    before = dict(vars(cls))
    with pytest.raises(ValueError):
        # BUILD applies the state to the class itself.
        load_object(io.BytesIO(
            f'c{cls.__module__}\n{cls.__name__}\n'.encode() + pickle.dumps(state, 0)[:-1] + b'b.'))
    assert dict(vars(cls)) == before


def test_reject_excessive_values():
    cycle = []
    cycle.append(cycle)
    nested = ()
    for _ in range(30):
        nested = (nested, nested)
    deep = 1
    for _ in range(64):
        deep = (deep,)
    for value in (cycle, nested, deep, tuple(range(1000)), {'a': 1}, {1}):
        with pytest.raises(ValueError, match='key or ciphertext file'):
            load_object(_stream(value))
    params = VeylParameters(security_profile=None).tgsw_params
    params.bs_log2_base = 10**9  # 2**bs_log2_base must not be calculated
    with pytest.raises(ValueError, match='Invalid TGswParams'):
        load_object(_stream(params))


@pytest.mark.parametrize('owner,field', [
    ('', 'in_out_params'), ('', 'tgsw_params'), ('', 'ks_decomp_length'), ('in_out_params', 'size'),
    ('tgsw_params', 'tlwe_params'), ('tgsw_params', 'base_powers'),
    ('tgsw_params.tlwe_params', 'max_noise'), ('tgsw_params.tlwe_params', 'extracted_lweparams')])
def test_reject_missing_fields(owner, field):
    params = VeylParameters(security_profile=None)
    delattr(operator.attrgetter(owner)(params) if owner else params, field)
    with pytest.raises(ValueError, match=f'Invalid .*: {field}'):
        load_object(_stream(params))


@pytest.mark.parametrize('name', ['unexpected', '__setstate__', '_effective_values'])
def test_reject_extra_parameter_fields(name):
    params = VeylParameters()
    setattr(params, name, 1)
    with pytest.raises(ValueError, match='VeylParameters'):
        load_object(_stream(params))


@pytest.mark.parametrize('value', [None, False, '2', (2,), 0, -1])
def test_check_decomposition_before_arithmetic(value):
    params = VeylParameters().tgsw_params
    params.decomp_length = value
    with pytest.raises(ValueError, match='Invalid TGswParams'):
        load_object(_stream(params))


@pytest.mark.parametrize('powers', [numpy.zeros(2, numpy.float64), numpy.zeros((2, 1), numpy.int32)])
def test_reject_invalid_base_powers(powers):
    params = VeylParameters().tgsw_params
    params.base_powers = powers
    with pytest.raises(ValueError, match='Invalid TGswParams'):
        load_object(_stream(params))


_DATA = os.path.join(os.path.dirname(__file__), 'data')


def _file(name):
    with open(os.path.join(_DATA, name), 'rb') as stream:
        return stream.read()


@pytest.mark.parametrize('numpy_core', [b'numpy._core', b'numpy.core'])
def test_numpy_1_and_2_names(numpy_core):
    data = pickle.dumps(numpy.arange(3), 3).replace(b'numpy._core', numpy_core).replace(
        b'numpy.core', numpy_core)
    assert numpy_core in data
    numpy.testing.assert_array_equal(load_object(io.BytesIO(data)), [0, 1, 2])


@pytest.mark.parametrize('api', ['CPU', pytest.param('NVIDIA', marks=pytest.mark.gpu)])
def test_files_of_earlier_versions(api):
    """The files have the names of the versions that wrote them. Later versions write equal files."""
    with Context(api=api) as ctx:
        secret_key = ctx.load_secret_key(_file('0.1.0-secret.bin'))
        bits = ctx.load_ciphertext(_file('0.1.0-bits.bin'))
        assert ctx.decrypt(secret_key, bits).tolist() == [True, False, True]
        integers = ctx.load_integer(_file('0.4.0-integer.bin'))
        assert ctx.decrypt_integer(secret_key, integers).tolist() == [5, 250]
        from_cpu = ctx.load_cloud_key(_file('0.5.0-cloud-cpu.bin'))
        assert from_cpu.params == secret_key.params
        if api == 'NVIDIA':  # both files come from the same random numbers
            assert ctx.load_cloud_key(_file('0.1.0-cloud.bin')) == from_cpu


@pytest.mark.parametrize('change', [
    lambda p: setattr(p, 'ks_decomp_length', 40),
    lambda p: setattr(p, 'tgsw_params', None),
    lambda p: setattr(p.in_out_params, 'size', '500'),
    lambda p: setattr(p.in_out_params, 'min_noise', float('nan')),
    lambda p: setattr(p.tgsw_params.tlwe_params, 'polynomial_degree', 1000),
])
def test_reject_changed_parameters(change):
    params = VeylParameters(security_profile=None)
    change(params)
    with pytest.raises(ValueError):
        VeylSecretKey.load(_stream(params), HostThread())


@pytest.mark.parametrize('params', [
    LweParams(0, 0.1, 0.1), LweParams(True, 0.1, 0.1), LweParams(4, 'x', 0.1), LweParams(4, 1e300, 0.1),
    LweParams(4, 0.1, float('nan')), VeylParameters()])
def test_reject_ciphertext_parameters(params):
    arrays = [numpy.zeros((2, 4), numpy.int32), numpy.zeros(2, numpy.int32), numpy.zeros(2, numpy.float32)]
    with pytest.raises(ValueError, match='LweParams'):
        LweSampleArray.load(_stream(params, *arrays), HostThread())


def test_stored_derived_values_are_ignored():
    params = VeylParameters(security_profile=None)
    expected = params.tgsw_params.base_powers.copy()
    params.tgsw_params.base_powers[:] = 0
    key = numpy.zeros(params.in_out_params.size, numpy.int32)
    loaded = VeylSecretKey.load(_stream(params, params.in_out_params, key), HostThread())
    numpy.testing.assert_array_equal(loaded.params.tgsw_params.base_powers, expected)


@pytest.mark.parametrize('part', ['bootstrap', 'keyswitch'])
def test_reject_mismatched_cloud_key(part):
    params = VeylParameters(security_profile=None)
    tgsw, tlwe = params.tgsw_params, params.tgsw_params.tlwe_params
    size = tlwe.mask_size + 1
    shape = [params.in_out_params.size, size, tgsw.decomp_length, size, tlwe.polynomial_degree]
    keyswitch = SimpleNamespace(
        params=params.in_out_params,
        input_size=tlwe.polynomial_degree * tlwe.mask_size,
        decomp_length=params.ks_decomp_length, output_size=params.in_out_params.size)
    bootstrap = SimpleNamespace(
        in_out_params=params.in_out_params,
        tgsw=SimpleNamespace(params=tgsw, storage=SimpleNamespace(shape=shape)))
    _check_cloud_key(params, bootstrap, keyswitch)
    if part == 'bootstrap':
        shape[0] -= 1
    else:
        keyswitch.input_size -= 1
    with pytest.raises(ValueError, match='does not match'):
        _check_cloud_key(params, bootstrap, keyswitch)


@pytest.mark.gpu
def test_swapped_files(context_and_key_pair):
    context, secret_key, cloud_key = context_and_key_pair
    ciphertext = context.encrypt(secret_key, [True])
    for load, data in [
            (context.load_secret_key, cloud_key.dumps()),
            (context.load_cloud_key, secret_key.dumps()),
            (context.load_ciphertext, secret_key.dumps()),
            (context.load_secret_key, ciphertext.dumps())]:
        with pytest.raises(ValueError):
            load(data)


def test_compact_budget_boundaries(monkeypatch):
    from veyl_tfhe import _compact
    from veyl_tfhe.cpu_client import CpuThread

    def unexpected(*args, **kwargs):
        pytest.fail("allocated or transferred before checking the compact size")

    cpu = CpuThread()
    params = VeylParameters()
    monkeypatch.setattr(numpy, 'empty', unexpected)
    monkeypatch.setattr(cpu, 'to_device', unexpected)
    for gpu in (False, True):
        for sizes in (_compact.cloud_sizes(params, gpu), _compact.input_sizes((2, 3), 17, gpu)):
            limit = max(sizes)
            _compact.check_budget(sizes, limit, available=limit)
            with pytest.raises(ValueError, match='budget'):
                _compact.check_budget(sizes, limit - 1, available=limit)
            if gpu:
                with pytest.raises(ValueError, match='device'):
                    _compact.check_budget(sizes, limit, available=sizes[2] - 1)
    with pytest.raises(ValueError, match='budget'):
        _compact.check_budget(_compact.input_sizes((2,), 2**31 - 1, False), 2 << 30)
    for shape in [(2**31,), (2**30, 8), (True,), (-1,), (0, 2**30, 2**30)]:
        with pytest.raises(ValueError):
            _compact.input_sizes(shape, 992, False)


def test_compact_header_checks_precede_payload_and_transfer(monkeypatch):
    from veyl_tfhe import _compact, _seeded
    from veyl_tfhe.integer import BitArray, _BIT_ARRAY_TAG

    def unexpected(*args, **kwargs):
        pytest.fail("read, allocated or transferred before checking compact metadata")

    thr = SimpleNamespace(nvidia_backend=True, to_device=unexpected)
    params = VeylParameters()
    bs, ks = _compact._cloud_shapes(params)
    tag = _compact._CLOUD
    bits = _compact._BITS
    lwe = params.in_out_params
    monkeypatch.setattr(_compact, '_read', unexpected)
    monkeypatch.setattr(_seeded, 'expand_cuda', unexpected)
    monkeypatch.setattr(numpy, 'empty', unexpected)
    for header in [(tag, 1, params, bs), (tag, True, params, bs, ks), (tag, 1., params, bs, ks),
                   (tag, 1, params, bs[:-1], ks), (tag, 1, params, bs, (ks[0], ks[1] + 1))]:
        with pytest.raises(ValueError):
            VeylCloudKey.load(_stream(header), thr)
    with pytest.raises(ValueError, match='budget'):
        VeylCloudKey.load(_stream((tag, 1, params, bs, ks)), thr, max_bytes=1024)
    for change in [lambda p: p.tgsw_params.base_powers.fill(0),
                   lambda p: setattr(p.tgsw_params.tlwe_params.extracted_lweparams, 'size', 1),
                   lambda p: setattr(p.tgsw_params.tlwe_params, 'transform_type', 'FFT')]:
        changed = VeylParameters()
        change(changed)
        with pytest.raises(ValueError):
            VeylCloudKey.load(_stream((tag, 1, changed, bs, ks)), thr)
    for header in [(bits, 1, lwe, (2,), 0), (bits, 1.0, lwe, (2,)), (bits, 1, lwe, (True,)),
                   (bits, 1, LweParams(2, 0., 1.), (1,)), (bits, 1, LweParams(2, .5, .4), (1,))]:
        with pytest.raises(ValueError):
            LweSampleArray.load(_stream(header), thr)
    with pytest.raises(ValueError, match='budget'):
        LweSampleArray.load(_stream((bits, 1, LweParams(2**31 - 1, .01, .1), (2,))), thr)
    for fields in [('boolean', 1, 4), ('signed', 2, 4), ('signed', 1, 65), ('signed', 1, 3)]:
        header = (_BIT_ARRAY_TAG, 2, *fields, False, 'seeded')
        with pytest.raises(ValueError):
            BitArray.load(_stream(header, (_compact._INTEGER, 1, lwe, (4,))), thr)


def test_compact_little_endian_and_stream_boundaries():
    from veyl_tfhe import _compact

    words = numpy.arange(8, dtype='>u4')
    bodies = numpy.array([1, -2, 2**31 - 1], dtype='>i4')
    stream = io.BytesIO()
    _compact._write(stream, words, bodies)
    assert stream.getvalue() == struct.pack('<8I3i', *words, *bodies)
    with Context(api='CPU') as ctx:
        key, cloud = ctx.make_key_pair(
            security_profile=None, lwe_dimension=17, tlwe_polynomial_degree=64, compact=True)
        stream = io.BytesIO(cloud.dumps())
        tag, version, params, bs, ks = load_object(stream)
        params.tgsw_params.base_powers = params.tgsw_params.base_powers.astype('>i4')
        first = pickle.dumps((tag, version, params, bs, ks)) + stream.read()
        second = ctx.encrypt(key, [True], compact=True)
        source = _Stream(first + second.dumps(), limit=7)
        assert ctx.load_cloud_key(source) == cloud.expand(ctx)
        assert ctx.load_ciphertext(source) == second.expand(ctx)


def test_decrypt_only_budget_and_header_checks(monkeypatch):
    from veyl_tfhe import DecryptOnlyCiphertext, DecryptOnlyInteger, _compact

    def unexpected(*args, **kwargs):
        pytest.fail("read or allocated before checking decrypt-only metadata and budget")

    params = VeylParameters().in_out_params
    sizes = _compact.decrypt_only_sizes((2, 3), 17)
    limit = max(sizes)
    _compact.check_budget(sizes, limit)
    with pytest.raises(ValueError, match='budget'):
        _compact.check_budget(sizes, limit - 1)
    with pytest.raises(ValueError, match='budget'):
        _compact.check_budget(_compact.decrypt_only_sizes((2**30, 8), 992), 2 << 30)
    for bad_shape in [(2**31,), (2**30, 2**30), (True,), (-1,), (0, 2**30, 2**30)]:
        with pytest.raises(ValueError):
            _compact.decrypt_only_sizes(bad_shape, 992)

    monkeypatch.setattr(_compact, '_read', unexpected)
    monkeypatch.setattr(numpy, 'empty', unexpected)
    btag, itag = _compact._DECRYPT_BITS, _compact._DECRYPT_INTEGER
    for header in [
            (btag, 1, params, (2,)), (btag, True, params, (2,), 13), (btag, 2, params, (2,), 13),
            (btag, 1, params, (2,), 12), (btag, 1, params, (2,), 16),
            (btag, 1, LweParams(2, 0., 1.), (1,), 13), (btag, 1, LweParams(2, .5, .4), (1,), 13)]:
        with pytest.raises(ValueError):
            DecryptOnlyCiphertext.load(_stream(header))
    with pytest.raises(ValueError, match='budget'):
        DecryptOnlyCiphertext.load(_stream((btag, 1, LweParams(2**31 - 1, .01, .1), (2,), 13)))
    for header in [
            (itag, 1, params, (4,), 4, False), (itag, 1, params, (4,), 4, 1, 13),
            (itag, 1, params, (65,), 65, True, 13), (itag, 1, params, (65,), 65, False, 13),
            (itag, 1, params, (0, 2**30), 2**30, False, 13),
            (itag, 1, params, (4,), 3, False, 13),
            (itag, 1, params, (4,), None, True, 13), (itag, 1, params, (4,), 4, False, 12)]:
        with pytest.raises(ValueError):
            DecryptOnlyInteger.load(_stream(header))
    with pytest.raises(ValueError, match='budget'):
        DecryptOnlyInteger.load(_stream((itag, 1, params, (1000, 8), 8, False, 13)), max_bytes=1024)


def test_decrypt_only_padding_truncation_trailing_and_streams(monkeypatch):
    from veyl_tfhe import DecryptOnlyCiphertext, DecryptOnlyInteger

    with Context(api='CPU') as ctx:
        key = ctx.make_secret_key(security_profile=None, lwe_dimension=17, tlwe_polynomial_degree=64)
        first = ctx.encrypt(key, [True, False]).to_decrypt_only()
        second = ctx.encrypt_integer(key, [5], 4, allow_unaudited_params=True).to_decrypt_only()
        raw = bytearray(first.dumps())
        with pytest.raises(ValueError, match='payload'):
            DecryptOnlyCiphertext.loads(bytes(raw[:-1]))
        # lwe_dimension=17 uses 17*13=221 bits -> 28 bytes with top 3 padding bits.
        raw[-1] |= 0x80
        with pytest.raises(ValueError, match='padding'):
            DecryptOnlyCiphertext.loads(bytes(raw))
        # Trailing bytes and concatenated records are rejected for bytes-like inputs.
        for data, loaders in (
                (first.dumps(), (DecryptOnlyCiphertext.loads, ctx.load_decrypt_only_ciphertext)),
                (second.dumps(), (DecryptOnlyInteger.loads, ctx.load_decrypt_only_integer))):
            for loader in loaders:
                for bad in (data + b'x', bytearray(data + b'x'), memoryview(data + data)):
                    with pytest.raises(ValueError, match='Trailing'):
                        loader(bad)
        # Bytes-like size is checked before io.BytesIO copies the buffer.
        big = bytearray(2048)
        monkeypatch.setattr(io, 'BytesIO', lambda *args: pytest.fail('copied bytes before budget check'))
        for loader in (DecryptOnlyCiphertext.loads, DecryptOnlyInteger.loads,
                       ctx.load_decrypt_only_ciphertext, ctx.load_decrypt_only_integer):
            with pytest.raises(ValueError, match='budget'):
                loader(big, max_bytes=1024)
        monkeypatch.undo()
        # File streams keep reading one record at a time.
        stream = _Stream(first.dumps() + second.dumps(), limit=7)
        assert ctx.load_decrypt_only_ciphertext(stream) == first
        assert ctx.load_decrypt_only_integer(stream) == second


@pytest.fixture(scope='module')
def small_files():
    """Full and compact files of small CPU keys and ciphertexts, by loader name."""
    options = dict(security_profile=None, lwe_dimension=17, tlwe_polynomial_degree=64)
    with Context(api='CPU') as ctx:
        key = ctx.make_secret_key(**options)
        integers = [ctx.encrypt_integer(key, [[-1, 2, 3]], 4, signed=True, allow_unaudited_params=True,
                                        compact=compact) for compact in (False, True)]
        flags = BitArray.from_boolean_ciphertext(ctx.encrypt(key, [True, False]), l1_norm=1)
        return SimpleNamespace(
            secret=key.dumps(),
            cloud=[ctx.make_cloud_key(key, compact=compact).dumps() for compact in (False, True)],
            bits=[ctx.encrypt(key, [[True, False, True]], compact=compact).dumps() for compact in (False, True)],
            integers=[item.dumps() for item in integers],
            flags=flags.dumps(),
            small_bits=ctx.encrypt(key, [True, False]).to_decrypt_only().dumps(),
            small_integers=integers[0].to_decrypt_only().dumps(),
            small_flags=flags.to_decrypt_only().dumps())


def _full_loaders(files):
    return [('load_secret_key', VeylSecretKey, files.secret), ('load_cloud_key', VeylCloudKey, files.cloud[0]),
            ('load_ciphertext', LweSampleArray, files.bits[0]), ('load_integer', BitArray, files.integers[0])]


def test_max_bytes_covers_all_parts_of_full_files(small_files):
    with Context(api='CPU') as ctx:
        for name, cls, data in _full_loaders(small_files):
            size, load = len(data), getattr(ctx, name)
            expected = load(data)
            # The limit is exact, and the next record in the stream does not count.
            stream = _Stream(data + b'rest', limit=1000)
            assert load(stream, max_bytes=size) == expected
            assert stream.read(100) == b'rest'
            assert load(data, max_bytes=size) == cls.loads(data, ctx.thread, max_bytes=size) == expected
            assert load(data, max_bytes=None) == expected
            for limit in (1, size // 2, size - 1):
                for call in (lambda: load(data, max_bytes=limit), lambda: load(io.BytesIO(data), max_bytes=limit),
                             lambda: cls.loads(data, ctx.thread, max_bytes=limit),
                             lambda: cls.load(io.BytesIO(data), ctx.thread, max_bytes=limit)):
                    with pytest.raises(ValueError, match='^Input budget exceeded'):
                        call()
            for limit in (0, -1, 2**70):
                with pytest.raises(ValueError, match='positive byte count'):
                    load(io.BytesIO(data), max_bytes=limit)
            with pytest.raises(TypeError):
                load(data, max_bytes='1000')


def test_default_limit_is_only_for_compact_files(small_files, monkeypatch):
    for module in (api_low_level, integer, lwe):
        monkeypatch.setattr(module, 'DEFAULT_MAX_BYTES', 1)
    with Context(api='CPU') as ctx:
        for name, _, data in _full_loaders(small_files):
            getattr(ctx, name)(data)
        for name, data in [('load_cloud_key', small_files.cloud[1]), ('load_ciphertext', small_files.bits[1]),
                           ('load_integer', small_files.integers[1])]:
            with pytest.raises(ValueError, match='Compact input budget'):
                getattr(ctx, name)(data)
            getattr(ctx, name)(data, max_bytes=2**30)
            with pytest.raises(ValueError, match='Compact .* budget'):
                getattr(ctx, name)(data, max_bytes=len(data))


def test_size_is_checked_before_bytes_are_copied(monkeypatch):
    monkeypatch.setattr(io, 'BytesIO', lambda *args: pytest.fail('copied bytes before the size check'))
    big = memoryview(bytearray(2048)).cast('I')  # 512 items
    with Context(api='CPU') as ctx:
        for name, cls in [('load_secret_key', VeylSecretKey), ('load_cloud_key', VeylCloudKey),
                          ('load_ciphertext', LweSampleArray), ('load_integer', BitArray)]:
            for call in (lambda: getattr(ctx, name)(big, max_bytes=1024),
                         lambda: cls.loads(big, ctx.thread, max_bytes=1024)):
                with pytest.raises(ValueError, match='got 2048 bytes'):
                    call()


@pytest.mark.parametrize('limit', [None, HEADER_BYTES])
def test_false_size_is_rejected_before_reading_data(limit):
    data = pickle.PROTO + b'\5' + pickle.BINBYTES8 + struct.pack('<Q', 2**20) + bytes(2**20)
    stream = io.BytesIO(data)
    with pytest.raises(ValueError, match='limit' if limit else 'budget'):
        load_object(BoundedReader(stream, 2**19), limit=limit)
    assert stream.tell() < 100


def test_line_without_end_stays_in_the_budget():
    stream = io.BytesIO(pickle.INT + b'1' * 10_000)
    with pytest.raises(ValueError, match='budget'):
        load_object(BoundedReader(stream, 100))
    assert stream.tell() == 100


def test_empty_bootstrap_array_is_rejected():
    # The loader makes an array from the first axes, which hold no data here.
    params = VeylParameters(security_profile=None).tgsw_params
    array = numpy.empty((2**20, 2**10, 2**10, 1, 0), numpy.int32)
    with pytest.raises(ValueError, match='array with data'):
        TGswSampleArray.load(_stream(params, array))


def test_expected_ciphertext_shape(small_files):
    with Context(api='CPU') as ctx:
        vm = VirtualMachine(ctx.thread, ctx.load_cloud_key(small_files.cloud[0]))
        loaders = [(load, data) for data in small_files.bits for load in (
            ctx.load_ciphertext, vm.load_ciphertext,
            lambda data, **options: LweSampleArray.loads(data, ctx.thread, **options),
            lambda data, **options: LweSampleArray.load(io.BytesIO(data), ctx.thread, **options))]
        for load, data in loaders:
            for shape in ((1, 3), [1, numpy.int64(3)], None):
                assert load(data, expected_shape=shape).shape == (1, 3)
            for shape in ((), (3,), (3, 1), (1, 3, 17), (1, -1)):
                with pytest.raises(ValueError, match='^Expected shape'):
                    load(data, expected_shape=shape)
        assert ctx.load_decrypt_only_ciphertext(small_files.small_bits, expected_shape=[2]).shape == (2,)
        with pytest.raises(ValueError, match='^Expected shape'):
            ctx.load_decrypt_only_ciphertext(small_files.small_bits, expected_shape=(3,))


def test_expected_integer_type(small_files):
    right = dict(expected_batch_shape=(1, 3), expected_bit_width=4, expected_signed=True)
    flag = dict(expected_batch_shape=(2,), expected_bit_width=None, expected_signed=False)
    with Context(api='CPU') as ctx:
        loaders = [(ctx.load_integer, *small_files.integers, small_files.flags),
                   (lambda data, **options: BitArray.loads(data, ctx.thread, **options),
                    *small_files.integers, small_files.flags),
                   (ctx.load_decrypt_only_integer, small_files.small_integers, small_files.small_flags)]
        for load, *integers, flags in loaders:
            for data in integers:
                assert load(data, **right).batch_shape == (1, 3)
                for wrong in (dict(expected_batch_shape=(1, 3, 4)), dict(expected_batch_shape=(3,)),
                              dict(expected_bit_width=8), dict(expected_bit_width=None),
                              dict(expected_signed=False)):
                    with pytest.raises(ValueError, match='^Expected '):
                        load(data, **{**right, **wrong})
                    with pytest.raises(ValueError, match='^Expected '):
                        load(data, **wrong)
            loaded = load(flags, **flag)
            assert loaded.bit_width is None and loaded.batch_shape == (2,)
            for wrong in (dict(expected_batch_shape=()), dict(expected_bit_width=2), dict(expected_signed=True)):
                with pytest.raises(ValueError, match='^Expected '):
                    load(flags, **wrong)
            for bad in (dict(expected_signed='no'), dict(expected_bit_width='4'), dict(expected_batch_shape='13')):
                with pytest.raises(TypeError):
                    load(integers[0], **bad)


def test_expected_values_are_checked_before_expansion_or_upload(small_files, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail('expanded or uploaded before the check')

    monkeypatch.setattr(_compact, '_read', unexpected)
    monkeypatch.setattr(_compact, '_expand_lwe', unexpected)
    thr = SimpleNamespace(nvidia_backend=False, to_device=unexpected)
    for data in small_files.bits:
        with pytest.raises(ValueError, match='^Expected shape'):
            LweSampleArray.loads(data, thr, expected_shape=(2,))
    for data in small_files.integers:
        for wrong in (dict(expected_batch_shape=(2,)), dict(expected_bit_width=5), dict(expected_signed=False)):
            with pytest.raises(ValueError, match='^Expected '):
                BitArray.loads(data, thr, **wrong)


def test_decrypt_only_stream_budget_includes_header(small_files):
    with Context(api='CPU') as ctx:
        stream = io.BytesIO(small_files.small_bits)
        with pytest.raises(ValueError, match='budget'):
            ctx.load_decrypt_only_ciphertext(stream, max_bytes=1)
        assert stream.tell() <= 1


def test_full_cloud_key_budget_covers_device_expansion(small_files, monkeypatch):
    thread = HostThread()
    thread.nvidia_backend = True
    data = small_files.cloud[0]
    monkeypatch.setattr(api_low_level.BootstrapKey, 'to_thread', lambda *args: pytest.fail('transformed key'))
    with pytest.raises(ValueError, match='device budget'):
        VeylCloudKey.loads(data, thread, max_bytes=len(data))
