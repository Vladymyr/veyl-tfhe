from typing import TYPE_CHECKING

from .api_low_level import (
    make_key_pair,
    encrypt,
    decrypt,
    empty_ciphertext,
    VeylParameters,
    VeylSecretKey,
    VeylCloudKey,
    )

from .lwe import LweSampleArray

from .gates import (
    gate_nand,
    gate_or,
    gate_and,
    gate_xor,
    gate_xnor,
    gate_not,
    gate_copy,
    gate_constant,
    gate_nor,
    gate_andny,
    gate_andyn,
    gate_orny,
    gate_oryn,
    gate_mux,
    )


from .cpu_client import CpuThread
from .random_numbers import DeterministicRNG, InsecureRNGWarning, SecureRNG

from .tgsw import clear_nvidia_caches, nvidia_cache_diagnostics

from .api_high_level import (
    CompactCiphertext, CompactCloudKey, CompactInteger,
    DecryptOnlyCiphertext, DecryptOnlyInteger,
    concatenate,
    find_devices,
    Context,
    )

from . import integer

__all__ = [
    'CompactCiphertext',
    'CompactCloudKey',
    'CompactInteger',
    'Context',
    'CpuThread',
    'DecryptOnlyCiphertext',
    'DecryptOnlyInteger',
    'DeterministicRNG',
    'InsecureRNGWarning',
    'LweSampleArray',
    'SecureRNG',
    'VeylCloudKey',
    'VeylParameters',
    'VeylSecretKey',
    'clear_nvidia_caches',
    'concatenate',
    'decrypt',
    'empty_ciphertext',
    'encrypt',
    'find_devices',
    'gate_and',
    'gate_andny',
    'gate_andyn',
    'gate_constant',
    'gate_copy',
    'gate_mux',
    'gate_nand',
    'gate_nor',
    'gate_not',
    'gate_or',
    'gate_orny',
    'gate_oryn',
    'gate_xnor',
    'gate_xor',
    'integer',
    'make_key_pair',
    'nvidia_cache_diagnostics',
]

__version__: str

if not TYPE_CHECKING:  # Type checkers accept every name of a module that has __getattr__.
    def __getattr__(name):
        if name != '__version__':
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        from importlib.metadata import PackageNotFoundError, version  # takes about 20 ms
        try:
            return version('veyl-tfhe')
        except PackageNotFoundError:  # a source tree that is not installed
            return 'unknown'
