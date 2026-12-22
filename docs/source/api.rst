-------------
API reference
-------------

.. module:: veyl_tfhe


High-level API
~~~~~~~~~~~~~~

.. autoclass:: Context
    :members:

.. autoclass:: CpuThread

.. autofunction:: find_devices

.. autoclass:: veyl_tfhe.api_high_level.NvidiaDeviceID

.. autoclass:: veyl_tfhe.api_high_level.VirtualMachine
    :members:


Parameters and keys
~~~~~~~~~~~~~~~~~~~

.. autoclass:: VeylParameters
    :members:

.. autoclass:: VeylSecretKey
    :members:

.. autoclass:: VeylCloudKey
    :members:

.. autofunction:: make_key_pair


.. _random-number-generators:

Random number generators
~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: DeterministicRNG

.. autoclass:: SecureRNG


Encryption/decryption
~~~~~~~~~~~~~~~~~~~~~

.. autofunction:: encrypt

.. autofunction:: decrypt

.. autofunction:: empty_ciphertext

.. autoclass:: LweSampleArray
    :members:
    :special-members: __getitem__

.. autofunction:: concatenate

.. _logical-gates:

Logical gates
~~~~~~~~~~~~~

Unary gates
-----------

.. autofunction:: gate_constant

.. autofunction:: gate_copy

.. autofunction:: gate_not

Binary gates
------------

.. autofunction:: gate_and

.. autofunction:: gate_or

.. autofunction:: gate_xor

.. autofunction:: gate_nand

.. autofunction:: gate_nor

.. autofunction:: gate_xnor

.. autofunction:: gate_andny

.. autofunction:: gate_andyn

.. autofunction:: gate_orny

.. autofunction:: gate_oryn

Ternary gates
-------------

.. autofunction:: gate_mux


Utility functions
~~~~~~~~~~~~~~~~~

.. autofunction:: clear_nvidia_caches

.. autofunction:: nvidia_cache_diagnostics


Signed-bit integers
~~~~~~~~~~~~~~~~~~~

.. autoclass:: veyl_tfhe.integer.Encoding
    :members:

.. autoclass:: veyl_tfhe.integer.BitArray
    :members:

.. autoclass:: veyl_tfhe.integer.SignedIntegerEvaluator
    :members:

.. autoclass:: veyl_tfhe.integer.PlaintextSignedEvaluator
    :members:

Use :py:meth:`~veyl_tfhe.Context.encrypt_integer`,
:py:meth:`~veyl_tfhe.Context.decrypt_integer` and
:py:meth:`~veyl_tfhe.Context.decrypt` with a context. The functions below take a
thread and select the encoding.

.. autofunction:: veyl_tfhe.integer.encrypt_signed_bits

.. autofunction:: veyl_tfhe.integer.decrypt_signed_bits

.. autofunction:: veyl_tfhe.integer.encrypt_signed_uint

.. autofunction:: veyl_tfhe.integer.decrypt_signed_uint

.. autofunction:: veyl_tfhe.integer.add_uint

.. autofunction:: veyl_tfhe.integer.sub_uint

.. autofunction:: veyl_tfhe.integer.lt_uint

.. autofunction:: veyl_tfhe.integer.le_uint

.. autofunction:: veyl_tfhe.integer.eq_uint

.. autofunction:: veyl_tfhe.integer.mul_uint

.. autofunction:: veyl_tfhe.integer.min_uint

.. autofunction:: veyl_tfhe.integer.max_uint

.. autofunction:: veyl_tfhe.integer.select

.. autofunction:: veyl_tfhe.integer.constant_uint

.. autofunction:: veyl_tfhe.integer.bitwise_gate

.. autofunction:: veyl_tfhe.integer.bitwise_not

.. autofunction:: veyl_tfhe.integer.to_encoding
