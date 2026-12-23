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

.. autofunction:: veyl_tfhe.integer.encrypt_integer

.. autofunction:: veyl_tfhe.integer.decrypt_integer

.. autofunction:: veyl_tfhe.integer.encrypt_signed_uint

.. autofunction:: veyl_tfhe.integer.decrypt_signed_uint

The following functions read the type of the operands. Both must be signed or both
unsigned, with the same width. A public operand takes the type of the ciphertext.
:py:func:`~veyl_tfhe.integer.cast` converts between types.

.. autofunction:: veyl_tfhe.integer.add

.. autofunction:: veyl_tfhe.integer.sub

.. autofunction:: veyl_tfhe.integer.mul

.. autofunction:: veyl_tfhe.integer.lt

.. autofunction:: veyl_tfhe.integer.le

.. autofunction:: veyl_tfhe.integer.eq

.. autofunction:: veyl_tfhe.integer.minimum

.. autofunction:: veyl_tfhe.integer.maximum

.. autofunction:: veyl_tfhe.integer.negative

.. autofunction:: veyl_tfhe.integer.absolute

Totals, scores with public weights, and counts reduce a batch axis, a list or the bits of
each integer. They need fewer waves than repeated calls of
:py:func:`~veyl_tfhe.integer.add`.

.. autofunction:: veyl_tfhe.integer.sum_of

.. autofunction:: veyl_tfhe.integer.weighted_sum

.. autofunction:: veyl_tfhe.integer.count_ones

.. autofunction:: veyl_tfhe.integer.any_of

.. autofunction:: veyl_tfhe.integer.all_of

These functions need no bootstraps:

.. autofunction:: veyl_tfhe.integer.cast

.. autofunction:: veyl_tfhe.integer.shift_left

.. autofunction:: veyl_tfhe.integer.shift_right

.. autofunction:: veyl_tfhe.integer.rotate_left

.. autofunction:: veyl_tfhe.integer.rotate_right

.. autofunction:: veyl_tfhe.integer.concatenate

The ``*_uint`` functions are equal to the functions above for unsigned integers and
raise ``ValueError`` for signed integers.

.. autofunction:: veyl_tfhe.integer.add_uint

.. autofunction:: veyl_tfhe.integer.sub_uint

.. autofunction:: veyl_tfhe.integer.lt_uint

.. autofunction:: veyl_tfhe.integer.le_uint

.. autofunction:: veyl_tfhe.integer.eq_uint

.. autofunction:: veyl_tfhe.integer.mul_uint

.. autofunction:: veyl_tfhe.integer.min_uint

.. autofunction:: veyl_tfhe.integer.max_uint

.. autofunction:: veyl_tfhe.integer.select

.. autofunction:: veyl_tfhe.integer.constant

.. autofunction:: veyl_tfhe.integer.constant_uint

.. autofunction:: veyl_tfhe.integer.bitwise_gate

.. autofunction:: veyl_tfhe.integer.bitwise_not

.. autofunction:: veyl_tfhe.integer.to_encoding
