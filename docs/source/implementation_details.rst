.. _implementation-details:

Polynomial multiplication
=========================

Bootstrapping multiplies polynomials in the ring
:math:`(\mathbb{Z}/2^{32}\mathbb{Z})[x]/(x^N+1)`.
Since :math:`x^N=-1`, a term that wraps past degree :math:`N-1` changes sign.
For example, :math:`x^{N-1}\cdot x=-1`. This is a negacyclic convolution.
The FHE kernels use exact number theoretic transforms (NTTs). A separate
polynomial primitive uses the fast Fourier transform (FFT).

Exact NTT
---------

Choose a prime :math:`p` such that :math:`2N` divides :math:`p-1`, and a
primitive :math:`2N`-th root of unity :math:`w` in that field. Twist each
coefficient by :math:`w^j` before an ordinary length-:math:`N` NTT with
root :math:`w^2`. Multiply pointwise, invert the NTT, and undo the twist:

.. math::

    A = \mathrm{NTT}((a_j w^j)_j), \qquad
    B = \mathrm{NTT}((b_j w^j)_j), \qquad
    c_j = w^{-j}\,\mathrm{INTT}(A \circ B)_j.

The twist supplies the sign on wraparound because :math:`w^N=-1`.
The transform modulus must allow recovery of each signed coefficient of the
product before reducing it modulo :math:`2^{32}`. See Pollard [1]_ and
Longa and Naehrig [2]_ for the finite-field transform and twist.

CUDA kernels use the Goldilocks prime :math:`2^{64}-2^{32}+1` or, for
eligible degree-2048 bootstrap keys, the primes 268361729 and 268369921.
The latter kernels combine the two residues with the Chinese remainder theorem.
The product of the primes determines how large a signed coefficient they can
recover. The backend checks the decomposition bound when selecting the field.
See the `architecture guide <https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/architecture.md>`_ for kernel dispatch.

FFT polynomial primitive
------------------------

The CUDA primitive zero-pads each input to :math:`2N`, takes the FFT,
multiplies pointwise, and applies the normalized inverse transform. If
:math:`t` is the resulting linear convolution, the negacyclic coefficient is
:math:`c_j=t_j-t_{j+N}`. The primitive rounds this difference to an integer.
Its precision check uses the input bound
:math:`N\max_j|a_j|\max_j|b_j|` and the selected floating-point type.

The CPU reference also implements a packed, length-:math:`N/2` transform for
real torus coefficients. It packs :math:`a_j-i a_{j+N/2}`, multiplies by
:math:`\exp(-\pi i j/N)`, and takes the FFT. Conjugate symmetry and
antiperiodicity allow this shorter representation. See Bernstein [3]_.

References
----------

.. [1] J. M. Pollard, `The Fast Fourier Transform in a Finite Field <https://doi.org/10.2307/2004932>`_ (1971).

.. [2] P. Longa and M. Naehrig, `Speeding up the Number Theoretic Transform for Faster Ideal Lattice-Based Cryptography <https://www.microsoft.com/en-us/research/publication/speeding-up-the-number-theoretic-transform-for-faster-ideal-lattice-based-cryptography/>`_.

.. [3] D. J. Bernstein, `The Tangent FFT <https://doi.org/10.1007/978-3-540-77224-8_34>`_ (2007).
