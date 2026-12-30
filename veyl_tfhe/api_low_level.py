import contextlib
import io
import os
import sys
import warnings
from numbers import Number
from threading import Lock
from typing import Any, Literal

import numpy
from numpy.typing import NDArray

from ._serialization import (
    DEFAULT_MAX_BYTES, HEADER_BYTES, BudgetError, dump_object, limit_reads, load_object, open_bytes)
from ._typing import Bits, ReadableFile, Thread, WritableFile
from .cpu_client import CpuThread
from .numeric_functions import phase_to_t32
from .parameter_tuning import recommended_decomposition_parameters, SECURITY_PROFILES
from .lwe import (
    DecryptOnlyCiphertext, DecryptOnlyInteger, LweParams, LweKey, LweSampleArray,
    _Ciphertext, _Transport, _transport_error, lwe_encrypt, lwe_decrypt, LweKeyswitchKey)
from .memory_management import GPUMemoryPool
from .random_numbers import DeterministicRNG, InsecureRNGWarning, SecureRNG
from .tgsw import TGswParams, TGswKey, TGswSampleArray
from .tlwe import TLweParams
from .bootstrap import BootstrapKey
from .utils import check_same_memory


def _check_keygen_backend(thr, params):
    if not isinstance(thr, CpuThread) and not getattr(thr, 'nvidia_backend', False):
        raise ValueError("Key generation needs an NvidiaThread or a CpuThread")
    if params.tgsw_params.tlwe_params.transform_type != 'NTT':
        raise ValueError(
            "Full FHE key generation requires transform_type='NTT'; "
            "FFT is available only for polynomial primitives and CPU references")


class VeylParameters:
    """
    Parameters of the FHE scheme.

    :param transform_type: Internal ``'NTT'`` or ``'FFT'`` arithmetic. The default
        security profile requires NTT.
    :param security_profile: Use the default ``'balanced-128'`` for Boolean gates,
        ``'conservative-128'`` for Boolean gates with a larger LWE dimension, or
        ``'integer-128'`` for integer arithmetic and Boolean gates on the same keys.
        All three profiles use NTT at degree 2048. Set this argument to ``None``
        for research or custom parameters. Conflicting profile overrides raise
        :py:class:`ValueError`. FHE key generation requires NTT.

    .. note::

        Security estimates depend on the attack model and estimator version.
        See ``docs/security.md`` for parameter evidence and current limits.
    """

    def __init__(
            self,
            transform_type: Literal['NTT', 'FFT'] = 'NTT',
            tlwe_mask_size: int | None = None,
            tlwe_polynomial_degree: int | None = None,
            bootstrap_decomp_length: int | None = None,
            bootstrap_log2_base: int | None = None,
            keyswitch_decomp_length: int | None = None,
            *,
            security_profile: str | None = 'balanced-128',
            lwe_dimension: int | None = None,
            lwe_noise_stddev: float | None = None,
            tlwe_noise_stddev: float | None = None):

        values = dict(
            lwe_dimension=lwe_dimension, tlwe_mask_size=tlwe_mask_size,
            tlwe_polynomial_degree=tlwe_polynomial_degree,
            lwe_noise_stddev=lwe_noise_stddev, tlwe_noise_stddev=tlwe_noise_stddev,
            bootstrap_decomp_length=bootstrap_decomp_length,
            bootstrap_log2_base=bootstrap_log2_base,
            keyswitch_decomp_length=keyswitch_decomp_length)
        if security_profile is not None:
            if not isinstance(security_profile, str) or security_profile not in SECURITY_PROFILES:
                expected_profiles = ', '.join(repr(name) for name in SECURITY_PROFILES)
                raise ValueError(
                    f'Unknown security_profile {security_profile!r}; '
                    f'expected {expected_profiles}, or None')
            if transform_type != 'NTT':
                raise ValueError(
                    f"security_profile={security_profile!r} requires transform_type='NTT'; "
                    'use security_profile=None for FFT parameter metadata only; '
                    'FFT FHE key generation is unsupported')
            profile = SECURITY_PROFILES[security_profile]
            for name, expected in profile.items():
                if values[name] is not None and values[name] != expected:
                    raise ValueError(
                        f'{name}={values[name]!r} conflicts with '
                        f'security_profile={security_profile!r} (requires {expected!r}); '
                        'use security_profile=None for research/custom parameters')
                if isinstance(expected, int) and values[name] is not None and (
                        not isinstance(values[name], int) or isinstance(values[name], bool)):
                    raise ValueError(f'{name} must be an integer')
            values.update(profile)
        tlwe_mask_size = values['tlwe_mask_size'] if values['tlwe_mask_size'] is not None else 1
        tlwe_polynomial_degree = (values['tlwe_polynomial_degree']
                                  if values['tlwe_polynomial_degree'] is not None else 1024)
        lwe_dimension = values['lwe_dimension'] if values['lwe_dimension'] is not None else 500
        bootstrap_decomp_length = values['bootstrap_decomp_length']
        bootstrap_log2_base = values['bootstrap_log2_base']
        keyswitch_decomp_length = values['keyswitch_decomp_length']

        if transform_type not in ('FFT', 'NTT'):
            raise ValueError("transform_type must be FFT or NTT")
        if not isinstance(tlwe_mask_size, int) or isinstance(tlwe_mask_size, bool) or tlwe_mask_size < 1:
            raise ValueError("tlwe_mask_size must be a positive integer")
        if (not isinstance(tlwe_polynomial_degree, int) or tlwe_polynomial_degree < 2
                or tlwe_polynomial_degree & (tlwe_polynomial_degree - 1)):
            raise ValueError("tlwe_polynomial_degree must be a power of two >= 2")

        if not isinstance(lwe_dimension, int) or isinstance(lwe_dimension, bool) or lwe_dimension < 1:
            raise ValueError(f'lwe_dimension must be a positive integer, got {lwe_dimension!r}')

        recommended = recommended_decomposition_parameters(tlwe_polynomial_degree)
        if bootstrap_decomp_length is None:
            bootstrap_decomp_length = recommended.bootstrap_decomp_length
        if bootstrap_log2_base is None:
            bootstrap_log2_base = recommended.bootstrap_log2_base
        if keyswitch_decomp_length is None:
            keyswitch_decomp_length = recommended.keyswitch_decomp_length

        coeff = (2 / numpy.pi)**0.5
        ks_stdev = 1/2**15 * coeff # keyswitch minimal standard deviation
        bs_stdev = 9e-9 * coeff # bootstrap minimal standard deviation
        max_stdev = 1/2**4 / 4 * coeff # max standard deviation for a 1/4 msg space

        ks_stdev = values['lwe_noise_stddev'] if values['lwe_noise_stddev'] is not None else ks_stdev
        bs_stdev = values['tlwe_noise_stddev'] if values['tlwe_noise_stddev'] is not None else bs_stdev
        if not (numpy.isfinite(ks_stdev) and 0 < ks_stdev <= max_stdev
                and numpy.isfinite(bs_stdev) and 0 < bs_stdev <= max_stdev):
            raise ValueError(
                f'Noise standard deviations must be finite, positive, and within max_noise ({max_stdev}), '
                f'got lwe={ks_stdev!r}, tlwe={bs_stdev!r}')
        if not (isinstance(bootstrap_decomp_length, int) and not isinstance(bootstrap_decomp_length, bool)
                and isinstance(bootstrap_log2_base, int) and not isinstance(bootstrap_log2_base, bool)
                and bootstrap_decomp_length > 0 and bootstrap_log2_base > 0
                and bootstrap_decomp_length * bootstrap_log2_base <= 32):
            raise ValueError(
                'Decomposition length and base log must be positive with product at most 32, '
                f'got decomp_length={bootstrap_decomp_length!r}, log2_base={bootstrap_log2_base!r}')
        # Each signed external-product coefficient must fit below half the Goldilocks prime.
        terms = (tlwe_mask_size + 1) * bootstrap_decomp_length * tlwe_polynomial_degree
        bound = terms * (1 << (bootstrap_log2_base - 1)) * (1 << 31)
        if bootstrap_log2_base > 31 or 2 * bound >= 2**64 - 2**32 + 1:
            raise ValueError("Bootstrap decomposition exceeds int32 mask or Goldilocks NTT bounds")
        if not (isinstance(keyswitch_decomp_length, int) and not isinstance(keyswitch_decomp_length, bool)
                and 1 <= keyswitch_decomp_length <= 31):
            raise ValueError(
                f'keyswitch_decomp_length must be an integer in [1, 31], got {keyswitch_decomp_length!r}')

        params_in = LweParams(lwe_dimension, ks_stdev, max_stdev)
        params_accum = TLweParams(
            tlwe_polynomial_degree, tlwe_mask_size, bs_stdev, max_stdev, transform_type)
        params_bs = TGswParams(params_accum, bootstrap_decomp_length, bootstrap_log2_base)

        self.ks_decomp_length = keyswitch_decomp_length
        self.in_out_params = params_in
        self.tgsw_params = params_bs

    def _effective_values(self):
        # Compare the parameters key generation actually reads, so mutating a
        # public attribute cannot keep an object equal to a named profile.
        tgsw = self.tgsw_params
        tlwe = tgsw.tlwe_params
        return (
            tlwe.transform_type, tlwe.mask_size, tlwe.polynomial_degree,
            tgsw.decomp_length, tgsw.bs_log2_base, self.ks_decomp_length,
            self.in_out_params.size, self.in_out_params.min_noise, tlwe.min_noise)

    def __hash__(self):
        return hash((self.__class__, self._effective_values()))

    def __eq__(self, other: object) -> bool:
        return (
            self.__class__ == other.__class__
            and self._effective_values() == other._effective_values())


_NAMED_SECURITY_PROFILES = {
    VeylParameters(security_profile=name): name
    for name in SECURITY_PROFILES
}
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _external_stacklevel(default: int = 3) -> int:
    frame = sys._getframe(1) if hasattr(sys, '_getframe') else None
    if frame is None:
        return default
    try:
        level = 1
        while frame is not None:
            filename = frame.f_code.co_filename
            if filename.startswith('<') or not os.path.abspath(filename).startswith(_PACKAGE_DIR):
                return level
            frame = frame.f_back
            level += 1
        return default
    finally:
        del frame


def _warn_insecure_rng(rng: object, params: object, operation: str) -> None:
    if not isinstance(rng, DeterministicRNG) or not isinstance(params, VeylParameters):
        return
    profile = _NAMED_SECURITY_PROFILES.get(params)
    if profile is not None:
        warnings.warn(
            f"DeterministicRNG is not cryptographically secure for {operation} "
            f"with security_profile={profile!r}; use SecureRNG outside tests and benchmarks",
            InsecureRNGWarning,
            stacklevel=_external_stacklevel(),
        )


def _load_parameters(file_obj):
    return _canonical_parameters(load_object(file_obj))


def _canonical_parameters(params):
    if not isinstance(params, VeylParameters):
        raise ValueError(f"Expected VeylParameters for a key, got {type(params).__name__}")
    try:
        (transform_type, mask_size, degree, bs_length, bs_log2_base, ks_length,
         lwe_dimension, lwe_noise, tlwe_noise) = params._effective_values()
        # The constructor checks values that unpickling accepts as they are.
        return VeylParameters(
            transform_type, mask_size, degree, bs_length, bs_log2_base, ks_length,
            security_profile=None, lwe_dimension=lwe_dimension,
            lwe_noise_stddev=lwe_noise, tlwe_noise_stddev=tlwe_noise)
    except (AttributeError, TypeError) as error:
        raise ValueError("Invalid VeylParameters in the key") from error


def _check_cloud_key(params, bootstrap_key, keyswitch_key):
    # Kernels index both keys with sizes from the parameters.
    tgsw_params = params.tgsw_params
    tlwe_params = tgsw_params.tlwe_params
    polynomials = tlwe_params.mask_size + 1
    tgsw_shape = (params.in_out_params.size, polynomials, tgsw_params.decomp_length,
                  polynomials, tlwe_params.polynomial_degree)
    if (bootstrap_key.in_out_params != params.in_out_params
            or bootstrap_key.tgsw.params != tgsw_params
            or not numpy.array_equal(bootstrap_key.tgsw.params.base_powers, tgsw_params.base_powers)
            or tuple(bootstrap_key.tgsw.storage.shape) != tgsw_shape):
        raise ValueError("The bootstrap key does not match the cloud key parameters")
    if keyswitch_key.params != params.in_out_params or (
            (keyswitch_key.input_size, keyswitch_key.decomp_length, keyswitch_key.output_size)
            != (tlwe_params.extracted_lweparams.size, params.ks_decomp_length, params.in_out_params.size)):
        raise ValueError("The key-switch key does not match the cloud key parameters")


def _describe(params):
    degree = params.tgsw_params.tlwe_params.polynomial_degree
    return f"lwe_dimension={params.in_out_params.size}, polynomial_degree={degree}"


def _check_cloud_key_loaded(cloud_key):
    if isinstance(cloud_key, VeylCloudKey):
        cloud_key._check_loaded()


def _require_key(key, attribute, expected):
    _check_cloud_key_loaded(key)
    if not hasattr(key, attribute):
        raise TypeError(f"Expected a {expected}, got {type(key).__name__}")


class VeylSecretKey:
    """
    A secret key for the FHE scheme.

        .. py:attribute:: params

            A :py:class:`~veyl_tfhe.VeylParameters` object.
    """

    def __init__(self, params: VeylParameters, lwe_key: LweKey):
        """__init__()""" # hide the signature from Sphinx
        self.params = params
        self.lwe_key = lwe_key

    def __repr__(self):
        return f"VeylSecretKey({_describe(self.params)})"

    @classmethod
    def from_rng(
            cls, thr: Thread, params: VeylParameters,
            rng: SecureRNG | DeterministicRNG) -> 'VeylSecretKey':
        """
        Generate a new secret key.

        :param thr: an ``NvidiaThread`` or :py:class:`~veyl_tfhe.CpuThread` object.
        :param params: FHE scheme parameters.
        :param rng: an RNG object, one of :ref:`random-number-generators`.
        """
        _check_keygen_backend(thr, params)
        _warn_insecure_rng(rng, params, 'secret key generation')
        lwe_key = LweKey.from_rng(thr, params.in_out_params, rng)
        return cls(params, lwe_key)

    def dump(self, file_obj: WritableFile) -> None:
        """
        Serialize into the given ``file_obj``, a writeable file-like object.
        """
        dump_object(self.params, file_obj)
        self.lwe_key.dump(file_obj)

    def save_private(self, path: str | os.PathLike[str]) -> None:
        """
        Serialize into a new file at ``path`` created exclusively with mode ``0600``.

        Opens and creates ``path`` in a single call and refuses to overwrite an
        existing file. If writing fails, the created file is removed before
        re-raising.

        The file is not encrypted; store it only in a trusted, owner-private
        directory and protect it at rest with OS or key-store controls. On
        non-POSIX platforms (such as Windows), ``0600`` does not set owner-only
        ACLs, and on POSIX it relies on the filesystem enforcing mode bits and
        the parent directory being trusted.
        """
        target = os.fspath(path)
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, 'O_NOFOLLOW'):
            flags |= os.O_NOFOLLOW
        if hasattr(os, 'O_BINARY'):
            flags |= os.O_BINARY
        fd = os.open(target, flags, 0o600)
        try:
            try:
                stream = os.fdopen(fd, 'wb')
            except BaseException:
                os.close(fd)
                raise
            with stream:
                self.dump(stream)
        except BaseException:
            try:
                os.unlink(target)
            except OSError:
                pass
            raise

    def dumps(self) -> bytes:
        """
        Serialize into a bytestring.
        """
        file_obj = io.BytesIO()
        self.dump(file_obj)
        return file_obj.getvalue()

    @classmethod
    def load(cls, file_obj: ReadableFile, thr: Thread, *, max_bytes: int | None = None) -> 'VeylSecretKey':
        """
        Deserialize from the given ``file_obj``, a readable file-like object,
        using the thread ``thr`` to store arrays.

        :param max_bytes: limit for the bytes read from the file. By default there is no limit.
        """
        file_obj = limit_reads(file_obj, max_bytes)
        params = _load_parameters(file_obj)
        try:
            lwe_key = LweKey.load(file_obj, thr)
        except BudgetError:
            raise
        except ValueError as error:
            raise ValueError(f"The file does not contain a valid secret key: {error}") from None
        if lwe_key.params != params.in_out_params:
            raise ValueError("Mismatched LWE parameters in secret key")
        return cls(params, lwe_key)

    @classmethod
    def loads(cls, s: bytes, thr: Thread, *, max_bytes: int | None = None) -> 'VeylSecretKey':
        """
        Deserialize from the given bytestring
        using the thread ``thr`` to store arrays.

        :param max_bytes: limit for the size of ``s``. By default there is no limit.
        """
        return cls.load(open_bytes(s, max_bytes), thr, max_bytes=max_bytes)

    def __eq__(self, other: object) -> bool:
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and self.lwe_key == other.lwe_key)


# One lock for all keys keeps them copyable.
_EXPAND_LOCK = Lock()


class VeylCloudKey:
    """
    A cloud key for the FHE scheme.

        .. py:attribute:: params

            A :py:class:`~veyl_tfhe.VeylParameters` object.
    """

    _unloaded = False
    _unloaded_by = None

    def __init__(
            self, params: VeylParameters,
            bootstrap_key: BootstrapKey, keyswitch_key: LweKeyswitchKey):
        """__init__()""" # hide the signature from Sphinx
        self.params = params
        self._bootstrap_key = bootstrap_key
        self._keyswitch_key = keyswitch_key

    def _check_loaded(self) -> None:
        if self._unloaded:
            raise RuntimeError("Cloud key has been unloaded")

    @property
    def bootstrap_key(self) -> BootstrapKey:
        self._check_loaded()
        return self._bootstrap_key

    @bootstrap_key.setter
    def bootstrap_key(self, value: BootstrapKey) -> None:
        self._bootstrap_key = value

    @property
    def keyswitch_key(self) -> LweKeyswitchKey:
        self._check_loaded()
        from ._compact import DeferredSwitch
        key = self._keyswitch_key
        if isinstance(key, DeferredSwitch):
            with _EXPAND_LOCK:
                key = self._keyswitch_key
                if isinstance(key, DeferredSwitch):
                    key = self._keyswitch_key = key.expand()
        return key

    @keyswitch_key.setter
    def keyswitch_key(self, value: LweKeyswitchKey) -> None:
        self._keyswitch_key = value

    def __getstate__(self):
        self._check_loaded()
        return self.__dict__

    def __setstate__(self, state):
        if 'bootstrap_key' in state and '_bootstrap_key' not in state:
            state = dict(state)
            state['_bootstrap_key'] = state.pop('bootstrap_key')
        self.__dict__.update(state)

    def __repr__(self):
        return f"VeylCloudKey({_describe(self.params)})"

    @classmethod
    def from_rng(
            cls, thr: Thread, params: VeylParameters,
            rng: SecureRNG | DeterministicRNG, secret_key: VeylSecretKey) -> 'VeylCloudKey':
        """
        Generate a new cloud key based on the given secret key.

        :param thr: an ``NvidiaThread`` or :py:class:`~veyl_tfhe.CpuThread` object.
        :param params: FHE scheme parameters.
        :param rng: an RNG object, one of :ref:`random-number-generators`.
        :param secret_key: the secret key object.
        """

        _check_keygen_backend(thr, params)
        _require_key(secret_key, 'lwe_key', 'VeylSecretKey')
        _warn_insecure_rng(rng, params, 'cloud key generation')
        tgsw_key = TGswKey.from_rng(thr, params.tgsw_params, rng)
        check_same_memory(secret_key.lwe_key.key, tgsw_key.tlwe_key.key.coeffs)
        bk = BootstrapKey.from_rng(thr, rng, secret_key.lwe_key, tgsw_key)
        ks = LweKeyswitchKey.from_tgsw_key(
            thr, rng, params.ks_decomp_length,
            secret_key.lwe_key, tgsw_key)
        return cls(params, bk, ks)

    def dump(self, file_obj: WritableFile) -> None:
        """
        Serialize into the given ``file_obj``, a writeable file-like object.
        """
        self._check_loaded()
        dump_object(self.params, file_obj)
        self.bootstrap_key.dump(file_obj)
        self.keyswitch_key.dump(file_obj)

    def dumps(self) -> bytes:
        """
        Serialize into a bytestring.
        """
        file_obj = io.BytesIO()
        self.dump(file_obj)
        return file_obj.getvalue()

    @classmethod
    def load(cls, file_obj: ReadableFile, thr: Thread, *, max_bytes: int | None = None) -> 'VeylCloudKey':
        """
        Deserialize from the given ``file_obj``, a readable file-like object,
        using the thread ``thr`` to store arrays.

        :param max_bytes: with a value, the limit for the bytes read from the file, and for a
            compact file also for the expanded arrays. For a full CPU key loaded on a GPU,
            the device arrays must fit the limit too. By default compact files have a limit
            of 2 GiB, and full files have no limit.
        """
        reader = limit_reads(file_obj, max_bytes)
        header = load_object(reader, limit=HEADER_BYTES)
        device_id = getattr(thr, 'device_id', None)
        if device_id is None:
            device = contextlib.nullcontext()
        else:
            import cupy
            device = cupy.cuda.Device(device_id)
        with device:  # allocate both halves on the thread's device, not the current one
            if type(header) is tuple:
                from ._compact import load_cloud
                return load_cloud(
                    header, file_obj, thr, DEFAULT_MAX_BYTES if max_bytes is None else max_bytes)
            params = _canonical_parameters(header)
            bootstrap_key = BootstrapKey.load(reader, thr)
            keyswitch_key = LweKeyswitchKey.load(reader, thr)
            _check_cloud_key(params, bootstrap_key, keyswitch_key)
            if (max_bytes is not None and getattr(thr, 'nvidia_backend', False)
                    and isinstance(bootstrap_key.tgsw, TGswSampleArray)):
                # A full CPU key expands its int32 coefficients to uint64 on the GPU.
                if isinstance(keyswitch_key, LweKeyswitchKey):
                    lwe = keyswitch_key.lwe
                    switch_bytes = lwe.a.nbytes + lwe.b.nbytes + lwe.current_variances.nbytes
                else:
                    switch_bytes = keyswitch_key.seed.nbytes + keyswitch_key.bodies.nbytes
                device_bytes = bootstrap_key.tgsw.storage.size * 8 + switch_bytes
                if device_bytes > reader.limit:
                    raise BudgetError(
                        f"Cloud key device budget exceeded: need {device_bytes} bytes, "
                        f"max_bytes={reader.limit}")
            bootstrap_key = bootstrap_key.to_thread(thr)
        return cls(params, bootstrap_key, keyswitch_key)

    @classmethod
    def loads(cls, s: bytes, thr: Thread, *, max_bytes: int | None = None) -> 'VeylCloudKey':
        """
        Deserialize from the given bytestring
        using the thread ``thr`` to store arrays. ``max_bytes`` has the same meaning
        as in :py:meth:`load` and also limits the size of ``s``.
        """
        return cls.load(open_bytes(s, max_bytes), thr, max_bytes=max_bytes)

    def __eq__(self, other: object) -> bool:
        return (
            self.__class__ == other.__class__
            and self.params == other.params
            and self.bootstrap_key == other.bootstrap_key
            and self.keyswitch_key == other.keyswitch_key)


def _check_context_open(context, thread):
    if context is not None:
        context._check_open()
    elif getattr(thread, '_closed', False):
        raise RuntimeError("Thread is closed")


def make_key_pair(
        thr: Thread, rng: SecureRNG | DeterministicRNG,
        **params: Any) -> tuple[VeylSecretKey, VeylCloudKey]:
    """
    Creates a pair of :py:class:`VeylSecretKey` and :py:class:`VeylCloudKey`
    corresponding to :py:class:`~veyl_tfhe.VeylParameters` created with keywords ``params``.
    """
    veyl_params = VeylParameters(**params)
    secret_key = VeylSecretKey.from_rng(thr, veyl_params, rng)
    cloud_key = VeylCloudKey.from_rng(thr, veyl_params, rng, secret_key)
    return secret_key, cloud_key


_1s8 = phase_to_t32(1, 8)


def bool_to_t32(bit):
    return numpy.where(bit, _1s8, -_1s8)


def t32_to_bool(mu):
    return numpy.asarray(numpy.greater(mu, 0))


def _validate_plaintext(vals: object) -> None:
    def validate(value: object) -> None:
        if isinstance(value, _Transport):
            raise _transport_error(value)
        if (isinstance(value, _Ciphertext)
                or hasattr(value, '__cuda_array_interface__')):
            raise TypeError(
                f"Expected plaintext values on the host, got {type(value).__name__}")
        if isinstance(value, numpy.ndarray) and value.dtype.kind == 'O':
            for item in value.flat:
                validate(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                validate(item)

    validate(vals)


def _plaintext_bits(vals):
    """Convert booleans or numbers to a boolean array. Text and other objects are errors."""
    _validate_plaintext(vals)
    bits = numpy.asarray(vals)
    if bits.dtype.kind not in 'biufc' and not (
            bits.dtype.kind == 'O'
            and all(isinstance(x, (Number, numpy.bool_)) and not isinstance(x, numpy.timedelta64)
                    for x in bits.flat)):
        raise TypeError(f"Expected plaintext booleans, got {type(vals).__name__} of {bits.dtype}")
    return bits.astype(numpy.bool_)


def encrypt(
        thr: Thread, rng: SecureRNG | DeterministicRNG, key: VeylSecretKey, message: Bits,
        memory_pool: GPUMemoryPool | None = None) -> LweSampleArray:
    """
    Encrypts a message.

    :param rng: an RNG object, one of :ref:`random-number-generators`.
    :param key: the secret key.
    :param message: a ``numpy`` array of bit values to encrypt;
        numbers are converted to ``numpy.bool``.
    :returns: an :py:class:`LweSampleArray` object with the same `shape` as the given array.
    """
    _require_key(key, 'lwe_key', 'VeylSecretKey')
    message = _plaintext_bits(message)
    _warn_insecure_rng(rng, key.params, 'encryption')
    result = empty_ciphertext(thr, key.params, message.shape, memory_pool=memory_pool)
    mus = thr.to_device(bool_to_t32(message))
    noise = key.params.in_out_params.min_noise
    lwe_encrypt(thr, rng, result, mus, noise, key.lwe_key)
    return result


def decrypt(
        thr: Thread, key: VeylSecretKey,
        ciphertext: LweSampleArray | DecryptOnlyCiphertext) -> NDArray[numpy.bool_]:
    """
    Decrypts a message.

    :param key: the secret key.
    :param ciphertext: an encrypted message (or a :py:class:`~veyl_tfhe.DecryptOnlyCiphertext`).
    :returns: a ``numpy.ndarray`` object of the type ``numpy.bool``
        and the same `shape` as ``ciphertext``.
    """
    _require_key(key, 'lwe_key', 'VeylSecretKey')
    if isinstance(ciphertext, DecryptOnlyInteger):
        if ciphertext.bit_width is None:
            raise ValueError(
                "Use Context.decrypt or integer.decrypt_signed_bits for decrypt-only comparison bits")
        raise ValueError("Expected encrypted bits; use decrypt_integer for DecryptOnlyInteger")
    if isinstance(ciphertext, DecryptOnlyCiphertext):
        from ._compact import decrypt_only_bits
        return decrypt_only_bits(
            ciphertext._data, ciphertext._payload_offset, ciphertext._params,
            ciphertext.shape, key.lwe_key)
    mus = lwe_decrypt(thr, ciphertext, key.lwe_key)
    return t32_to_bool(mus)


def empty_ciphertext(
        thr: Thread, params: VeylParameters, shape: tuple[int, ...],
        memory_pool: GPUMemoryPool | None = None) -> LweSampleArray:
    """
    Creates an uninitialized :py:class:`LweSampleArray` with the shape ``shape``.
    """
    return LweSampleArray.empty(thr, params.in_out_params, shape, memory_pool=memory_pool)
