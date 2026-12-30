-------------
API reference
-------------

.. module:: veyl_tfhe

.. py:data:: __version__
    :type: str

    The version of the installed package, or ``'unknown'`` for a source tree that is not
    installed.


High-level API
~~~~~~~~~~~~~~

.. autoclass:: Context
    :members:

.. autoclass:: CpuThread

.. autofunction:: find_devices

.. autoclass:: veyl_tfhe.api_high_level.NvidiaDeviceID

.. autoclass:: veyl_tfhe.api_high_level.VirtualMachine
    :members:

.. autoclass:: veyl_tfhe.nvidia.planner.CudaFullStackPlan


Compact transport
~~~~~~~~~~~~~~~~~

Pass ``compact=True`` to `Context.make_key_pair`, `Context.make_cloud_key`,
`Context.encrypt` or `Context.encrypt_integer`. The secret key always keeps
its usual type. Creation uses the CPU and requires `SecureRNG`. Call
``expand(context)`` before evaluation, or send the bytes to the usual load
method. The optional ``max_bytes`` argument to expansion and loading defaults
to 2 GiB for each compact input, host and device budget. See the public
seed assumption in ``docs/security.md``.

.. autoclass:: CompactCloudKey
    :members: dump, dumps, expand

.. autoclass:: CompactCiphertext
    :members: dump, dumps, expand

.. autoclass:: CompactInteger
    :members: dump, dumps, expand


Decrypt-only results
~~~~~~~~~~~~~~~~~~~~

Call :py:meth:`LweSampleArray.to_decrypt_only` or
:py:meth:`BitArray.to_decrypt_only <veyl_tfhe.integer.BitArray.to_decrypt_only>`
on a finished result to round each mask coefficient to 13 bits (round-half-to-even
with mean compensation on the body) for smaller downloads. Use
:py:meth:`Context.load_decrypt_only_integer` for every
:py:class:`~veyl_tfhe.integer.BitArray`, including comparison flags; decrypt a
flag with :py:meth:`Context.decrypt` and an integer with
:py:meth:`Context.decrypt_integer`. A gate result of type
:py:class:`LweSampleArray` uses :py:meth:`Context.load_decrypt_only_ciphertext`
and :py:meth:`Context.decrypt` (works with ``api='CPU'`` without CuPy).
Decrypt-only results cannot be used in gates, integer operations or batches. See
``docs/security.md`` for the covered result forms and download trust limits.

.. autoclass:: DecryptOnlyCiphertext
    :members: dump, dumps, load, loads

.. autoclass:: DecryptOnlyInteger
    :members: dump, dumps, load, loads, batch_shape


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

.. autoexception:: InsecureRNGWarning

.. autoclass:: DeterministicRNG
    :members:

.. autoclass:: SecureRNG
    :members:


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

.. automethod:: veyl_tfhe.integer.PlaintextSignedEvaluator.close

.. autoclass:: veyl_tfhe.integer_batch.Batch
    :members: run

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

The operations take an evaluator as ``ev`` and return a new
:py:class:`~veyl_tfhe.integer.BitArray`, or two for :py:func:`~veyl_tfhe.integer.divide`.
An operand is a :py:class:`~veyl_tfhe.integer.BitArray`, one public integer, or an array
or nested list of them, but at least one operand must be encrypted. Batch shapes follow
NumPy broadcasting rules. Addition, subtraction, multiplication, comparisons, minimum,
maximum, bitwise operations and ``select`` raise ``ValueError`` if two encrypted integers
have different widths or types, or if a public operand does not fit the type of the
encrypted one. Python ``==`` and ``!=`` compare representation structurally and return a
host ``bool``; use :py:func:`~veyl_tfhe.integer.eq` or :py:func:`~veyl_tfhe.integer.ne`
to compare encrypted integers, and :py:func:`~veyl_tfhe.integer.bitwise_xnor` or
:py:func:`~veyl_tfhe.integer.bitwise_xor` to compare encrypted single-bit flags.

The following functions read the type of the operands. Both must be signed or both
unsigned, with the same width. A public operand takes the type of the ciphertext.
:py:func:`~veyl_tfhe.integer.cast` converts between types.
With ``output_encoding='boolean'``, Boolean gates accept the result of
``flag.to_lwe(require_boolean=True)`` (see :py:meth:`~veyl_tfhe.integer.BitArray.to_lwe`).

.. autofunction:: veyl_tfhe.integer.add

.. autofunction:: veyl_tfhe.integer.sub

.. autofunction:: veyl_tfhe.integer.mul

.. autofunction:: veyl_tfhe.integer.lt

.. autofunction:: veyl_tfhe.integer.le

.. autofunction:: veyl_tfhe.integer.gt

.. autofunction:: veyl_tfhe.integer.ge

.. autofunction:: veyl_tfhe.integer.eq

.. autofunction:: veyl_tfhe.integer.ne

.. autofunction:: veyl_tfhe.integer.minimum

.. autofunction:: veyl_tfhe.integer.maximum

.. autofunction:: veyl_tfhe.integer.negative

.. autofunction:: veyl_tfhe.integer.absolute

Totals, scores with public weights, extrema, and counts reduce a batch axis, a list or
the bits of each integer. Lists reduce at ``axis=0`` and broadcast their batch shapes.
Extrema reductions require matching widths and signedness across list entries; wrap
public entries explicitly with :py:func:`~veyl_tfhe.integer.constant`. With three or
more integers reductions can need fewer waves than repeated binary calls.

.. autofunction:: veyl_tfhe.integer.sum_of

.. autofunction:: veyl_tfhe.integer.weighted_sum

.. autofunction:: veyl_tfhe.integer.min_of

.. autofunction:: veyl_tfhe.integer.max_of

.. autofunction:: veyl_tfhe.integer.min_with_index

.. autofunction:: veyl_tfhe.integer.max_with_index

.. autofunction:: veyl_tfhe.integer.argmin

.. autofunction:: veyl_tfhe.integer.argmax

.. autofunction:: veyl_tfhe.integer.count_ones

.. autofunction:: veyl_tfhe.integer.any_of

.. autofunction:: veyl_tfhe.integer.all_of

Division and tables accept public or encrypted divisors, tables and indices (at least one
operand must be encrypted):

.. autofunction:: veyl_tfhe.integer.divide

.. autofunction:: veyl_tfhe.integer.floor_divide

.. autofunction:: veyl_tfhe.integer.lookup

Type changes and concatenation need no bootstraps. Shifts or rotations by a public
amount also need no bootstraps when ``output_encoding`` matches the input encoding.
Shifts and rotations take an encrypted ``x`` and a public or encrypted unsigned
``amount`` (which may have a different width):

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

.. autofunction:: veyl_tfhe.integer.constant_bit

.. autofunction:: veyl_tfhe.integer.constant_uint

Bitwise functions accept integers of any type, and encrypted bits such as comparison
results. A public operand of encrypted bits must be boolean.

.. autofunction:: veyl_tfhe.integer.bitwise_not

.. autofunction:: veyl_tfhe.integer.bitwise_and

.. autofunction:: veyl_tfhe.integer.bitwise_or

.. autofunction:: veyl_tfhe.integer.bitwise_xor

.. autofunction:: veyl_tfhe.integer.bitwise_nand

.. autofunction:: veyl_tfhe.integer.bitwise_nor

.. autofunction:: veyl_tfhe.integer.bitwise_xnor

.. autofunction:: veyl_tfhe.integer.bitwise_andny

.. autofunction:: veyl_tfhe.integer.bitwise_andyn

.. autofunction:: veyl_tfhe.integer.bitwise_orny

.. autofunction:: veyl_tfhe.integer.bitwise_oryn

.. autofunction:: veyl_tfhe.integer.bitwise_and3

.. autofunction:: veyl_tfhe.integer.bitwise_or3

.. autofunction:: veyl_tfhe.integer.bitwise_gate

.. py:data:: veyl_tfhe.integer.ALL_TWO_INPUT_GATES

    The gate names that :py:func:`~veyl_tfhe.integer.bitwise_gate` accepts.

.. autoexception:: veyl_tfhe.integer.NoiseBudgetExceededError


Encodings and phases
--------------------

Tests and noise measurements use these names. Programs that only compute with encrypted
integers do not need them.

.. autofunction:: veyl_tfhe.integer.to_encoding

.. autofunction:: veyl_tfhe.integer.encoding_amplitude

.. autofunction:: veyl_tfhe.integer.split_uint_to_bits

.. autofunction:: veyl_tfhe.integer.combine_bits_to_uint

.. autofunction:: veyl_tfhe.integer.encode_bits_t32

.. autofunction:: veyl_tfhe.integer.decode_bits_t32

.. autofunction:: veyl_tfhe.integer.decrypt_signed_phases

.. autofunction:: veyl_tfhe.integer.phase_error_signed_torus

.. autofunction:: veyl_tfhe.integer.signed_input_radius

.. autofunction:: veyl_tfhe.integer.signed_sign_lut

.. autofunction:: veyl_tfhe.integer.signed_parity_lut

.. py:data:: veyl_tfhe.integer.BOOLEAN_MU

    The Torus32 amplitude of ``Encoding.BOOLEAN``, 1/8.

.. py:data:: veyl_tfhe.integer.SIGNED_THETA

    The Torus32 amplitude of ``Encoding.SIGNED``, about 1/12.

.. py:data:: veyl_tfhe.integer.DEFAULT_MAX_SIGNED_GAIN

    The default limit of an evaluator on noise growth before a bootstrap, 9.
