veyl-tfhe
=========

Use a context to create keys, encrypt inputs and decrypt results. A virtual
machine evaluates Boolean gates with the cloud key. For integers,
create an integer evaluator with the same context and an ``integer-128`` key pair.
Evaluation needs an NVIDIA GPU. With ``Context(api='CPU')``, a client can create
keys, encrypt and decrypt without one.

* `Install and run your first gate <https://github.com/Vladymyr/veyl-tfhe/blob/main/README.md>`_
* `Copy a recipe for encrypted integers <https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/recipes.md>`_
* `Run the examples <https://github.com/Vladymyr/veyl-tfhe/blob/main/examples/README.md>`_
* `Choose a parameter profile <https://github.com/Vladymyr/veyl-tfhe/blob/main/docs/security.md>`_

.. toctree::
   :maxdepth: 2

   api
   implementation_details

Background
----------

* `TFHE reference implementation <https://github.com/tfhe/tfhe>`_
* `Gentry, Sahai, and Waters (2013) <https://link.springer.com/chapter/10.1007/978-3-642-40041-4_5>`_
* `Ducas and Micciancio (2015) <https://link.springer.com/chapter/10.1007/978-3-662-46800-5_24>`_
* `Chillotti et al. (2016) <https://link.springer.com/chapter/10.1007/978-3-662-53887-6_1>`_
