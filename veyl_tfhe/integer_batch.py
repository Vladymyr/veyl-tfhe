"""Record integer operations and run them together in shared bootstrapping waves.

A :py:class:`Batch` takes the place of the evaluator in the functions of
``veyl_tfhe.integer``. Recording builds a circuit without reading encrypted data.
Direct and recorded calls can use different circuits and produce different
ciphertexts for the same value. Each recorded value refers only to its inputs.
Values that nothing refers to, such as those of a failed operation, disappear
without a trace.
"""

from __future__ import annotations

from collections import defaultdict
import copy
from dataclasses import replace
import itertools
import math
import sys
from typing import Sequence

import numpy

from . import integer
from .cuda_env import thread_device
from .integer import (
    BitArray, Encoding, NoiseBudgetExceededError, _LinearExpr, _RECORDED_ERROR,
    _fill_rotation_steps, _validate_pre_pbs_budget, encode_bits_t32)
from .lwe import _check_transport


def _operation() -> str:
    """Return the name of the function of this module or ``integer`` that the user called."""
    name, frame = '', sys._getframe(1)
    while frame is not None and frame.f_globals.get('__name__') in (__name__, integer.__name__):
        name, frame = frame.f_code.co_name, frame.f_back
    return name


class _Pending:
    """Take the place of ``BitArray.data`` until ``Batch.run``.

    ``compute(evaluator, *inputs)`` returns the data. It is ``None`` for a bootstrap with ``lut``.
    ``depth`` is the least number of waves that the value needs. The inputs of a value with
    ``packed`` are the bits along its last axis.
    """

    __slots__ = ('batch', 'shape', 'inputs', 'compute', 'lut', 'packed', 'depth', 'order', 'operation')

    def __init__(self, batch, shape, inputs, compute, *, lut=None, packed=False):
        self.batch, self.shape, self.inputs, self.compute = batch, tuple(shape), tuple(inputs), compute
        self.lut, self.packed = lut, packed
        self.depth = (lut is not None) + max(
            (x.data.depth for x in self.inputs if isinstance(x.data, _Pending)), default=0)
        self.order, self.operation = next(batch._order), _operation()

    def __getitem__(self, index):
        return self.batch._index(self, index)

    def __array__(self, *args, **kwargs):
        raise TypeError(_RECORDED_ERROR)

    def __getattr__(self, name):
        raise AttributeError(_RECORDED_ERROR)


class Batch:
    """Record integer operations of one evaluator, then compute them in shared waves.

    Create it with ``evaluator.batch()`` and pass it to the functions of
    ``veyl_tfhe.integer`` in place of the evaluator::

        batch = evaluator.batch()
        total = integer.add(batch, a, b)
        small = integer.lt(batch, total, limit)
        total, small = batch.run(total, small)

    Recording checks types, shapes and the noise budget, but uses no GPU memory and submits no
    work. Recorded results can be operands, indexed and joined. They cannot be decrypted, saved
    or used with another batch or evaluator before :py:meth:`run`.

    Do not change the inputs from recording until the GPU finishes :py:meth:`run`. Use a batch
    from one host thread at a time.
    """

    def __init__(self, evaluator):
        self._evaluator = evaluator
        self.signed_radius, self.max_gain = evaluator.signed_radius, evaluator.max_gain
        self._order = itertools.count()

    # Recording: the methods that the circuits call on an evaluator

    def _rotation_widths(self):
        return 1, 0  # run() orders the bootstraps, not the circuit

    def _bit_capacity(self):
        return self._evaluator._bit_capacity()

    def _check_open(self):
        getattr(self._evaluator, '_check_open', lambda: None)()

    def _check(self, *operands):
        self._check_open()
        for x in operands:
            if isinstance(x.data, _Pending):
                if x.data.batch is not self:
                    raise ValueError(f"{_operation()}: the operand was recorded in another batch")
            elif hasattr(self._evaluator, '_ciphertext'):
                self._evaluator._ciphertext(x)
            elif (isinstance(self._evaluator, integer.PlaintextSignedEvaluator)
                  and isinstance(x.data, integer.LweSampleArray)):
                raise TypeError(
                    "PlaintextSignedEvaluator cannot evaluate LweSampleArray ciphertexts; "
                    "use Context.make_integer_evaluator on a GPU")

    def _pack(self, bits: Sequence[BitArray]) -> _Pending:
        return _Pending(self, bits[0].shape + (len(bits),), bits,
                        lambda ev, *bits: ev.pack_bits(bits).data, packed=True)

    def _index(self, data, index) -> _Pending:
        if (isinstance(data, _Pending) and data.packed and isinstance(index, tuple)
                and index and isinstance(index[-1], slice) and index[-1] == slice(None)):
            return self._pack([replace(bit, data=self._index(bit.data, index[:-1]))
                               for bit in data.inputs])
        shape = numpy.broadcast_to(False, data.shape)[index].shape
        index = copy.deepcopy(index)
        return _Pending(self, shape, [BitArray(data, Encoding.SIGNED)], lambda ev, x: x[index].data)

    def _concatenate(self, arrays: Sequence[BitArray], axis: int):
        """Join the data of arrays that :py:func:`integer.concatenate` checked."""
        self._check(*arrays)
        if arrays[0].bit_width is not None:
            return self._pack([replace(bits[0], data=self._concatenate(bits, axis))
                               for bits in zip(*map(self.unpack_bits, arrays))])
        shape = list(arrays[0].shape)
        shape[axis] = sum(x.shape[axis] for x in arrays)
        return _Pending(self, shape, arrays, lambda ev, *xs: integer.concatenate(xs, axis).data)

    def unpack_bits(self, arr: BitArray) -> list[BitArray]:
        _check_transport(arr)
        if arr.bit_width is None:
            raise ValueError("Cannot unpack a scalar BitArray without bit_width")
        self._check(arr)
        if not isinstance(arr.data, _Pending):
            return self._evaluator.unpack_bits(arr)  # views on the GPU
        if arr.data.packed:
            data = [bit.data for bit in arr.data.inputs]
        else:
            data = [arr.data[..., k] for k in range(arr.bit_width)]
        return [BitArray(x, arr.encoding, l1_norm=arr.l1_norm) for x in data]

    def pack_bits(self, bits: Sequence[BitArray], *, signed: bool = False) -> BitArray:
        if not bits:
            raise ValueError("Cannot pack an empty sequence of bits")
        enc = bits[0].encoding
        if any(b.encoding is not enc for b in bits):
            raise ValueError("All bits packed into an integer must share one encoding")
        if any(b.shape != bits[0].shape for b in bits):
            raise ValueError("All bits packed into an integer must have the same shape")
        self._check(*bits)
        return BitArray(self._pack(bits), enc, l1_norm=max(b.l1_norm for b in bits),
                        bit_width=len(bits), signed=signed)

    def copy_bit(self, arr: BitArray, shape: tuple[int, ...] | None = None) -> BitArray:
        self._check(arr)
        shape = arr.shape if shape is None else tuple(shape)
        if numpy.broadcast_shapes(arr.shape, shape) != shape:
            raise ValueError(f"{_operation()}: cannot broadcast shape {arr.shape} to {shape}")
        if isinstance(arr.data, _Pending) and arr.data.packed and shape[-1] == arr.shape[-1]:
            data = self._pack([self.copy_bit(bit, shape[:-1]) for bit in arr.data.inputs])
        else:
            data = _Pending(self, shape, [arr], lambda ev, x: ev.copy_bit(x, shape).data)
        return replace(arr, data=data)

    def negate_bit(self, arr: BitArray) -> BitArray:
        self._check(arr)
        if isinstance(arr.data, _Pending) and arr.data.packed:
            data = self._pack([self.negate_bit(bit) for bit in arr.data.inputs])
        else:
            data = _Pending(self, arr.shape, [arr], lambda ev, x: ev.negate_bit(x).data)
        return replace(arr, data=data)

    def trivial_constant(
            self, value, shape: tuple[int, ...], *, encoding: Encoding | str = Encoding.SIGNED,
            bit_width: int | None = None, signed: bool = False) -> BitArray:
        self._check_open()
        enc = integer._as_encoding(encoding)
        value = numpy.array(value)  # the caller can change its array before run()
        numpy.broadcast_to(encode_bits_t32(value, enc), shape)
        data = _Pending(
            self, shape, (), lambda ev: ev.trivial_constant(value, shape, encoding=enc).data)
        return BitArray(data, enc, l1_norm=0, bit_width=bit_width, signed=signed)

    def linear_comb(
            self, terms: Sequence[tuple[int, BitArray]], *, constant_t32: int = 0,
            decision_radius: float | None = None) -> _LinearExpr:
        if not terms:
            raise ValueError("linear_comb requires at least one term")
        coefficients, sources = [int(c) for c, _ in terms], [x for _, x in terms]
        self._check(*sources)
        radius = self.signed_radius if decision_radius is None else float(decision_radius)
        data = _Pending(
            self, numpy.broadcast_shapes(*(x.shape for x in sources)), sources,
            lambda ev, *xs: ev.linear_comb(
                list(zip(coefficients, xs)), constant_t32=constant_t32).data)
        l1 = sum(abs(c) * x.l1_norm for c, x in zip(coefficients, sources))
        return _LinearExpr(data, l1_norm=l1, decision_radius=radius)

    def pbs_wave(self, items: Sequence[tuple[_LinearExpr, str]]) -> list[BitArray]:
        self._check_open()
        for expr, lut_name in items:
            if isinstance(expr.data, _Pending) and expr.data.batch is not self:
                raise ValueError(f"{_operation()}: the expression was recorded in another batch")
            try:
                _validate_pre_pbs_budget(
                    expr, lut_name, signed_radius=self.signed_radius, max_gain=self.max_gain)
            except NoiseBudgetExceededError as exc:
                raise NoiseBudgetExceededError(f"{_operation()}: {exc}") from None
        return [
            BitArray(_Pending(self, expr.shape, [expr], None, lut=name),
                     Encoding.BOOLEAN if name.endswith('_b') else Encoding.SIGNED)
            for expr, name in items]

    # Execution

    def run(self, *outputs: BitArray) -> list[BitArray]:
        """Compute ``outputs`` on the current CUDA stream and return them in a list.

        Recorded operations that no output needs do not run. Each result is an independent
        copy. The recorded values stay valid. Another call computes them again, so use the
        returned arrays in later operations.

        Independent bootstraps can share a wave even when their batch shapes differ on the GPU.
        Large waves are split by the memory plan of the device. The statistics of the evaluator
        count each part as a wave.
        """
        if not all(isinstance(x, BitArray) for x in outputs):
            raise TypeError("Batch.run takes the BitArray results of recorded operations")
        self._check(*outputs)
        if self._evaluator.max_gain != self.max_gain:
            raise ValueError("max_gain of the evaluator changed after this batch was created")
        finals = [self._independent(x) for x in outputs]
        with thread_device(getattr(self._evaluator, 'thr', None)):
            data = _Run(self._evaluator, finals).results()
        return [replace(x, data=d) for x, d in zip(outputs, data)]

    def _independent(self, arr: BitArray) -> _Pending:
        """Return a new value for one output, which shares no memory with other values."""
        if not isinstance(arr.data, _Pending):
            return self.copy_bit(arr).data
        packed = arr.data.packed
        final = self._pack(arr.data.inputs) if packed else self.copy_bit(arr).data
        final.operation = arr.data.operation
        return final


class _Run:
    """The state of one ``Batch.run``: the live values and the number of their later uses."""

    def __init__(self, evaluator, finals: Sequence[_Pending]):
        self.evaluator, self.finals = evaluator, finals
        self.values, self.uses = {}, defaultdict(int)
        needed, stack = set(finals), list(finals)
        while stack:
            for x in stack.pop().inputs:
                if isinstance(x.data, _Pending):
                    self.uses[x.data] += 1
                    if x.data not in needed:
                        needed.add(x.data)
                        stack.append(x.data)
        waves = [[] for _ in range(max((x.depth for x in finals), default=0))]
        shapes, sources = set(), {}
        for x in sorted(needed, key=lambda x: x.order):
            before = set()  # the bootstraps that x waits for
            for y in x.inputs:
                if isinstance(y.data, _Pending):
                    if y.data.lut is None:
                        before.update(sources[y.data])
                    else:
                        before.add(y.data)
            if x.lut is None:
                sources[x] = before
            else:
                shapes.add(x.shape)
                waves[x.depth - 1].append((tuple(before), (x,)))
        if len(shapes) == 1:
            waves = _fill_rotation_steps(waves, math.prod(*shapes), *evaluator._rotation_widths())
        self.waves = [[x for _, (x,) in wave] for wave in waves]
        # Final copies can run as soon as their last bootstrap finishes. Use
        # the rescheduled wave numbers, since a task may move past its depth.
        scheduled = {x: i for i, wave in enumerate(self.waves, 1) for x in wave}
        self.outputs = defaultdict(list)
        for final in finals:
            last = max((scheduled[x] for x in sources[final]), default=0)
            self.outputs[last].append(final)

    def results(self) -> list:
        try:
            self._finish(0)
            for number, wave in enumerate(self.waves, 1):
                groups = defaultdict(list)
                for x in wave:
                    groups[x.shape].append(x)
                batches = groups.values()
                if len(groups) > 1 and isinstance(self.evaluator, integer.SignedIntegerEvaluator):
                    batches = [[x for group in batches for x in group]]
                for group in batches:
                    for part in integer._wave_slices(self.evaluator, [x.shape for x in group]):
                        self._step(number, self._bootstrap, group[part])
                self._finish(number)
            return [self.values[x] for x in self.finals]
        finally:
            self.values.clear()

    def _finish(self, number):
        """Compute ready outputs so their inputs become free."""
        for final in self.outputs.get(number, ()):
            self._step(number, self._evaluate, [final])

    def _step(self, number, function, values):
        try:
            function(values)
        except Exception as exc:
            names = ', '.join(dict.fromkeys(x.operation for x in values))
            # A MemoryError allows a retry. After other errors the state of the GPU is unknown.
            kind = MemoryError if isinstance(exc, MemoryError) else RuntimeError
            raise kind(f"Batch.run failed in {names} (wave {number} of {len(self.waves)}): {exc}") from exc

    def _bootstrap(self, group):
        self._evaluate([x.inputs[0].data for x in group])
        outputs = self.evaluator.pbs_wave([(self._real(x.inputs[0]), x.lut) for x in group])
        for x, output in zip(group, outputs):
            self.values[x] = output.data
            self._release(x)

    def _evaluate(self, targets):
        """Compute the values between the finished bootstraps and ``targets``."""
        missing, stack = set(), list(targets)
        while stack:
            x = stack.pop()
            if x not in self.values and x not in missing:
                missing.add(x)
                stack.extend(y.data for y in x.inputs if isinstance(y.data, _Pending))
        for x in sorted(missing, key=lambda x: x.order):
            self.values[x] = x.compute(self.evaluator, *map(self._real, x.inputs))
            self._release(x)

    def _real(self, x):
        return replace(x, data=self.values[x.data]) if isinstance(x.data, _Pending) else x

    def _release(self, consumer):
        for x in consumer.inputs:
            if isinstance(x.data, _Pending):
                self.uses[x.data] -= 1
                if not self.uses[x.data]:
                    del self.values[x.data]


__all__ = ['Batch']
