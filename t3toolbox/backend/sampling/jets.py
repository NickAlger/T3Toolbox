# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Jets of the sampling outputs: the dual jet, derivative data and the input jets.

A **jet** here is what a sampling function returns with a jet shape ``order = (n_1, ..., n_m)``: the Taylor
coefficients of its output as a polynomial in the jet variables ``s_1 ... s_m``, on the box ``F = (n_1 + 1, ...,
n_m + 1)``, the coefficient of ``s_1^k_1 ... s_m^k_m`` at the multi-index ``k`` of ``m`` leading jet axes. With no
jets, ``order = ()``, there are no jet axes, ``F = ()``. The jet shape is a tuple, always: an integer is not one and
raises. An object "of the type of ``z``" is one output of a sampling kind: for ``'probe'`` a ``len=d`` tuple or list,
one array of shape ``F + W + C + (Ni,)`` per mode; for ``'apply'`` one array of shape ``F + W + C``; for
``'entries'``, which has no jets, one array of shape ``W + C`` (``C`` the model's stack of base points, ``()`` for an
unstacked model). The data ``y`` of a fit, the residual ``r = z - y`` and the full weight follow that type.

**The kind is in the name** of every function whose computation, or the check of its arguments, depends on it: the
data metrics, the dual-jet converters, the derivative converters and the preparation of derivative data are
``probe_*`` and ``apply_*`` functions (and :py:func:`entries_data_metric`); no function takes a ``kind``. A
``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe values
packed for the uniform layout) raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`,
and the frontend's ``PackedVectors`` is told its ``.unpack()``, except in :py:func:`probe_data_metric` and
:py:func:`probe_flip_jet_axes`, which also take one packed array, ``(d,) + F + ... + (N,)``, and return that form.
An ``apply_*`` function takes one array whose leading axes are the jet axes; a tuple, a list or a ``PackedVectors``
(one array per mode: probe data) raises a ``TypeError`` naming its ``probe_*`` twin. The entries kind has data and
no jets: it has a metric and no converter, and its data are given to a fit as they are.

Five groups of functions:

- **The data metric** ``M: Y* -> Y``, ``gamma * block_weight**2 * full_weight**2 * r``: what a transpose is applied
  to for the gradient of a weighted fit. :py:func:`probe_data_metric`, :py:func:`apply_data_metric`,
  :py:func:`entries_data_metric`; a batch has the metric of its kind as its method ``data_metric``.
- **The flip** of every jet axis, ``Y -> Y flipped``, with no metric: how an element of ``Y`` is handed to the
  engine as a seed (a transpose's ``c``). :py:func:`probe_flip_jet_axes`, :py:func:`apply_flip_jet_axes`; each is its
  own inverse. The entries kind has no jet axes, so nothing to flip.
- **The dual jet,** the engine's form of an element of ``Y``: the data metric at ``gamma = 1``, then the flip of
  every jet axis (:py:func:`probe_jet_to_dual_jet`, :py:func:`apply_jet_to_dual_jet`), and its inverse
  (:py:func:`probe_dual_jet_to_jet`, :py:func:`apply_dual_jet_to_jet`). They are for the engine's ``w_tilde`` and
  its held tilde variables, never for a transpose. The entries kind has nothing to flip: its dual jet is
  :py:func:`entries_data_metric` with no scale.
- **Derivative data.** The library works in Taylor coefficients, everywhere. A user whose data are derivatives
  converts them before fitting: :py:func:`probe_derivatives_to_taylor`, :py:func:`apply_derivatives_to_taylor`,
  their reverses :py:func:`probe_taylor_to_derivatives`, :py:func:`apply_taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and :py:func:`prepare_probe_derivative_data` /
  :py:func:`prepare_apply_derivative_data`, which do the data, the validation data and the block weight in one
  call. The mixed derivative ``d^k / ds^k`` of ``s^k`` is ``k_1! ... k_m!``, the factor of slot ``k``. No fitting
  function, oracle or sampling method has a keyword for derivative data.
- **The input jets.** A sampling function with a jet shape takes input jets, the Taylor coefficients of its input
  vectors as polynomials in the jet variables. :py:func:`affine_jet` makes the input jet of a point moved along
  directions, ``w + s_1 p_1 + ... + s_m p_m`` (the line ``w + s p`` with one), and :py:func:`index_to_one_hot` the
  one-hot vectors of a grid point, the apply kind's sample of an entry.

The checkers of a sample and its data are :py:mod:`~t3toolbox.backend.sampling.packing`'s (``check_vectors``,
``check_index``, ``check_<kind>_data``, ``check_<kind>_full_weight``), which take the ragged form; a batch is checked
by its :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check`.

**The two weights.** The measurement space is a direct sum of **blocks**: one per mode and jet slot (probe), one per
slot (apply), one in all (entries). The data metric weighs it with two weights, which multiply,
``M = gamma * block_weight**2 * full_weight**2``:

- the **block weight**, one number per block, of the block shape exactly: ``(d,) + F`` (probe), ``F`` (apply),
  ``()`` (entries). It is the same array on both layouts, and it sits on the leading axes of what it weighs (the mode
  and the jet axes), whatever follows them. An equalizing weight, a noise level per mode, a weight per slot and the
  ``k!`` of derivative data are block weights.
- the **full weight**, one number per measured number, of ``z``'s shape, where an axis of the stacks ``W`` (the
  samples) or ``C`` (the base points) may be 1, meaning the same for every sample, or for every model of a stack. A
  weight per coordinate of a mode, the same for every sample, is ``F + (1,)*len(W) + (1,)*len(C) + (N_i,)``.

A size of 1 is allowed on the stack axes only: the mode, the jet slots and the mode edge are the parts of one
measurement, and a size of 1 there is refused. The data ``y`` are exactly ``z``'s shape, but for ``C`` axes of 1
(data shared by a stack). **With no weight (``None``) every factor is one**: weights of 1.0 in the natural coordinates
of the data, the plain sum of squares of the Taylor coefficient residuals. The two multiply: a relative full weight
computed on the Taylor data, ``1 / abs(y_taylor)``, passed beside the ``k!`` table that
:py:func:`prepare_apply_derivative_data` returns for no weight, weighs slot ``k`` by ``k_1! ... k_m!`` more than the
relative misfit; computed on the derivative data, ``1 / abs(y_derivatives)``, it gives the derivatives' relative misfit
exactly.

**The data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted once, at the
boundary, data and block weight together (:py:func:`prepare_probe_derivative_data`,
:py:func:`prepare_apply_derivative_data`); a weight computed from the data is computed after the data are converted
(the recipe is in :py:func:`prepare_probe_derivative_data`).

Examples
--------
Derivative data. The example uses the apply kind with one jet variable, whose data have the shape ``F + W``.

>>> import numpy as np
>>> import t3toolbox.backend.sampling.jets as jets
>>> order = (3,)

The derivatives of ``1 / (1 - s)`` at ``s = 0`` are ``0!, 1!, 2!, 3!``. Its Taylor coefficients are all 1.

>>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])              # shape F + W, with W = (1,)
>>> print(jets.apply_derivatives_to_taylor(order, y_derivatives)[:, 0].tolist())
[1.0, 1.0, 1.0, 1.0]
>>> y_back = jets.apply_taylor_to_derivatives(order, jets.apply_derivatives_to_taylor(order, y_derivatives))
>>> print(y_back[:, 0].tolist())
[1.0, 1.0, 2.0, 6.0]

Case 1. Taylor data. Nothing to do: the fit uses the data and the weights as given, and no weight means ones.

Case 2. Derivative data and a block weight chosen for derivatives, here one per slot (``F``). One call prepares
both:

>>> block_derivatives = np.array([1.0, 10.0, 10.0, 10.0])
>>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives, block_derivatives)
>>> print(y[:, 0].tolist())
[1.0, 1.0, 1.0, 1.0]
>>> print(block.tolist())
[1.0, 10.0, 20.0, 60.0]

The data are divided by ``t!`` and the block weight is multiplied by it: a weight goes the opposite way.

Case 3. Derivative data and NO weight. The trap: ones on the DERIVATIVES are not ones on the Taylor
coefficients. The same call returns the block weight ``t!``, which you then pass to the fit:

>>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives)
>>> print(block.shape, block.tolist())
(4,) [1.0, 1.0, 2.0, 6.0]

Validation data given to the same call are converted like the data:

>>> _, _, validation = jets.prepare_apply_derivative_data(order, y_derivatives, validation=2.0 * y_derivatives)
>>> print(validation[:, 0].tolist())
[2.0, 2.0, 2.0, 2.0]

In every case the objective is the one you wrote down. For a model whose Taylor coefficients are ``z``:

>>> z = np.array([[1.0], [0.9], [1.2], [0.8]])
>>> objective = lambda block, prediction, data: 0.5 * float(np.sum((block[:, None] * (prediction - data)) ** 2))
>>> in_derivatives = objective(block_derivatives, jets.apply_taylor_to_derivatives(order, z), y_derivatives)
>>> y, block, _ = jets.prepare_apply_derivative_data(order, y_derivatives, block_derivatives)
>>> print(bool(np.isclose(in_derivatives, objective(block, z, y))))
True

A full weight is not converted: a full weight chosen for the derivative residuals is passed as it is, since the
factorials are constant on a block and the block weight returned carries them.

Derivative data passed to a fit unconverted are read as Taylor coefficients, which is a different problem: the
order-3 target would be 6 where it should be 1. The library cannot detect this.

In two jet variables, at the jet shape ``(1, 2)``, slot ``(k_1, k_2)`` is divided by ``k_1! k_2!``: the mixed
derivative of ``s_1^k_1 s_2^k_2``. With no weight, every slot gets that factor:

>>> y_derivatives = np.ones((2, 3, 5))                                  # apply: F + W = (2, 3) + (5,)
>>> y, block, _ = jets.prepare_apply_derivative_data((1, 2), y_derivatives)
>>> print(y[:, :, 0].tolist())
[[1.0, 1.0, 0.5], [1.0, 1.0, 0.5]]
>>> print(block.tolist())
[[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]]

The probe kind has one array per mode, ``F + W + (Ni,)``, and a block weight ``(d,) + F``, one number per mode and
slot. With no weight the block weight returned is the factorials in every mode:

>>> np.random.seed(0)
>>> y_derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]          # d = 2 modes, F = (4,), W = (5,)
>>> y, block, _ = jets.prepare_probe_derivative_data((3,), y_derivatives)
>>> print([y_i.shape for y_i in y], block.shape)
[(4, 5, 6), (4, 5, 7)] (2, 4)
>>> print(block.tolist())
[[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]]
>>> print(bool(np.allclose(y[1][3], y_derivatives[1][3] / 6.0)))        # mode 1, slot 3: divided by 3!
True

A block weight per mode and slot, chosen for derivatives, is converted slot by slot:

>>> blocks = np.array([[1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 2.0]])
>>> _, block, _ = jets.prepare_probe_derivative_data((3,), y_derivatives, blocks)
>>> print(block.tolist())
[[1.0, 1.0, 2.0, 6.0], [2.0, 2.0, 4.0, 12.0]]
"""
import itertools
import math
import numbers
from typing import Annotated, Any, List, Optional, Sequence, Sized, Tuple, Union

import numpy as np

import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    # The data metric
    'probe_data_metric',
    'apply_data_metric',
    'entries_data_metric',
    # The flip
    'probe_flip_jet_axes',
    'apply_flip_jet_axes',
    # The dual jet
    'probe_jet_to_dual_jet',
    'apply_jet_to_dual_jet',
    'probe_dual_jet_to_jet',
    'apply_dual_jet_to_jet',
    # Derivative data
    'probe_derivatives_to_taylor',
    'apply_derivatives_to_taylor',
    'probe_taylor_to_derivatives',
    'apply_taylor_to_derivatives',
    'derivative_block_weight_to_taylor',
    'prepare_probe_derivative_data',
    'prepare_apply_derivative_data',
    # The input jets
    'affine_jet',
    'index_to_one_hot',
]

#########################################
########    Private helpers    ##########
#########################################

def _lowest_precision_dtype(
        xnp,                        # numpy or jax.numpy: the module the result will be made in
        *arrays: Any,
) -> Optional[np.dtype]:
    '''The floating dtype of lowest precision among ``arrays`` (the absorbing rule: a result is no more precise
    than its inputs), or None if none of them is a floating array. Objects without a dtype do not count. On jax
    the result is no more precise than jax's own floating dtype either (float32 unless x64 is on), so a numpy
    float64 array that meets a jax array is never asked of jax in a dtype jax does not have.'''
    dtypes = [np.dtype(a.dtype) for a in arrays
              if hasattr(a, 'dtype') and np.issubdtype(np.dtype(a.dtype), np.floating)]
    if dtypes and xnp is not np:
        dtypes.append(np.dtype(xnp.result_type(float)))
    return min(dtypes, key=lambda dtype: dtype.itemsize) if dtypes else None


def _is_packed_vectors(
        value: Any,  # anything a caller passed
) -> bool:                                  # True for the frontend's PackedVectors
    '''The frontend's ``PackedVectors``, recognised by its type's name: the backend does not import the frontend (as
    ``packing._ragged_refusal_end`` does).'''
    return type(value).__name__ == 'PackedVectors'


def _require_ragged(
        value:  Any,  # a per-mode argument, as given
        name:   str,  # the public function, for the message
        what:   str,  # the parameter, for the message
) -> None:
    '''A per-mode argument of a function that takes the ragged form only: a tuple or a list of ``d >= 1`` arrays. A
    ``TypeError`` for any other container (one packed array is told ``packing.unpack_vectors``, the frontend's
    ``PackedVectors`` its ``.unpack()``); a ``ValueError`` for no mode.'''
    if packing._form(value) != 'ragged':
        raise TypeError('%s: %s is a tuple or a list of d arrays, one per mode%s'
                        % (name, what, packing._ragged_refusal_end(value)))
    if len(value) == 0:
        raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(value).__name__))


def _require_sample_members(
        sample:  Sequence[Any],  # a ragged sample, its container already read (_require_ragged)
        name:    str,            # the public function, for the messages
) -> None:
    '''Each member of a ragged sample by the layer's rule (``packing._is_member``): an array, else a ``TypeError``;
    a number is an array of shape (), with no mode edge to read, a ``ValueError``.'''
    for i, w_PWo in enumerate(sample):
        if not packing._is_member(w_PWo):
            raise TypeError('%s: sample (mode %d) is one array (numpy or jax) of shape F_in_i+W+(N_i,); got a %s'
                            % (name, i, type(w_PWo).__name__))
        if np.ndim(w_PWo) == 0:
            raise ValueError('%s: sample (mode %d) has shape (); an input jet has at least one axis, its mode edge last'
                             % (name, i))


def _require_same_count(
        name:   str,                          # the public function, for the message
        named:  Sequence[Tuple[str, Sized]],  # (parameter, its per-mode sequence: only its len is
                                              #   read); the first is the one the others are read against
) -> None:
    '''Per-mode arguments that a function pairs mode by mode have one count: a ``ValueError`` naming the first that
    disagrees with the first argument, and both counts (a short one would otherwise be paired with the wrong modes, or
    drop modes, silently).'''
    first, n = named[0][0], len(named[0][1])
    for what, value in named[1:]:
        if len(value) != n:
            raise ValueError('%s: %s has %d arrays (modes) but %s has %d; they are paired mode by mode'
                             % (name, what, len(value), first, n))


def _require_modes(
        d:     int,  # the number of modes, from the parse
        who:   str,  # the function, for the message
        name:  str,  # the argument, for the message
) -> None:
    '''A per-mode object has at least one mode: a ``ValueError`` otherwise.'''
    if d == 0:
        raise ValueError('%s: %s has no mode' % (who, name))


def _by_mode(
        r:             Any,   # a probe object, parsed: ragged or packed
        block_weight:  Any,   # its block weight, or None
        full_weight:   Any,   # its full weight, in its form, or None
        ragged:        bool,  # True: one triple per mode; False: the packed arrays whole
) -> List[Tuple[Any, Any, Any]]:  # (array, block part, full part)
    '''The arrays a metric pairs: mode ``i`` with ``block_weight[i]`` and ``full_weight[i]``, or the packed array with
    the whole table and the packed full weight.'''
    if not ragged:
        return [(r, block_weight, full_weight)]
    return [(r[i], None if block_weight is None else block_weight[i], None if full_weight is None else full_weight[i])
            for i in range(len(r))]


def _ragged_notes(**values: Any) -> dict:   # argument -> as given: the way out for those given packed
    return {name: note for name, note in ((name, packing._ragged_note(v)) for name, v in values.items()) if note}


def _either_form_notes(**values: Any) -> dict:   # argument -> as given: the way out for a PackedVectors
    return {name: 'A PackedVectors: its .unpack() is the ragged form, its .array the packed one.'
            for name, value in values.items() if _is_packed_vectors(value)}


def _one_array_notes(
        who:       str,  # the public function of the apply or entries kind
        **values:  Any,  # argument -> as given
) -> dict:  # the way out for one array per mode, which is probe data
    twin = who.replace('apply', 'probe', 1).replace('entries', 'probe', 1)
    return {name: 'One array per mode is probe data: call %s%s.' % (twin, ' on its .unpack()' if _is_packed_vectors(v)
                                                                    else '')
            for name, v in values.items() if isinstance(v, (tuple, list)) or _is_packed_vectors(v)}


_F_NOTE = 'Each array leads with the jet axes F = tuple(n+1 for n in order), exactly.'
_BLOCK_NOTE = {'probe': 'The block weight has exactly the block shape (d,)+F: one number per mode and slot.',
               'apply': 'The block weight has exactly the block shape F: one number per slot.',
               'entries': 'The block weight of the entries kind is one number.'}
_FULL_NOTE = ("The full weight has the data's rank, the jet axes and the edge exact, each other axis 1 or the data's "
              'size.')


def _rules(
        notes:  dict,  # the ways out, by argument
        kind:   str,   # 'probe' | 'apply' | 'entries'
        *data:  str,   # the arguments that lead with the jet axes F
) -> dict:             # a note for each argument: its way out, else the rule it breaks
    return {**{name: _F_NOTE for name in data}, 'block_weight': _BLOCK_NOTE[kind], 'full_weight': _FULL_NOTE, **notes}


_DIRECTION = 'ragged or uniform, len=d, elm_shape=X[i]'     # a direction of affine_jet: ww's form and shapes


def _factorials(
        order: Tuple[int, ...],  # the jet shape
) -> np.ndarray:  # HOST float64, shape=F: slot k holds k_1! ... k_m!
    '''The factor of slot ``k`` between a mixed derivative and a Taylor coefficient: ``d^k / ds^k`` of ``s^k`` is
    ``k_1! ... k_m!``. A 0-dimensional one with no jets.'''
    factors = np.ones(tuple(n + 1 for n in order))
    for j, n in enumerate(order):
        along_j = np.array([float(math.factorial(t)) for t in range(n + 1)])
        factors = factors * along_j.reshape((1,) * j + (n + 1,) + (1,) * (len(order) - j - 1))
    return factors


def _taylor_block_weight(
        block_weight:  Union[NDArray, float],  # a block table: (d,)+F or F, checked by the caller
        order:         Tuple[int, ...],
        lead:          int,                    # 1 for a probe table (its mode axis first), else 0
        xnp,
) -> NDArray:                                       # a new array: slot k times k_1! ... k_m!; with no jets a copy
    '''The Taylor block weight of a block table chosen for derivative residuals: slot ``k`` of its jet axes (after
    ``lead`` mode axes) multiplied by ``k_1! ... k_m!``. A new array in the table's floating precision (the default
    float for an integer table), also with no jets, so that a caller who writes into it (a zero on a block) never
    writes into its own table.'''
    dtype = _lowest_precision_dtype(xnp, block_weight)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    table = xnp.array(block_weight, dtype=dtype)            # a copy, on numpy and on jax
    if not order:
        return table
    factors_F = xnp.asarray(_factorials(order), dtype=dtype)
    return table * factors_F.reshape((1,) * lead + factors_F.shape)


def _flipped(
        array_FX:  NDArray,  # m jet axes, after lead axes
        m:         int,
        lead:      int = 0,  # 1 for a packed probe array (the mode axis first), else 0
) -> NDArray:                       # every jet axis flipped: slot k and slot order - k change places
    return array_FX[(slice(None),) * lead + (slice(None, None, -1),) * m]


def _flipped_held(
        c:      Any,            # as given: a transpose's or a second-order transpose's c, any container
        order:  Any,            # the jet shape as given (the engine checks it)
        lead:   Optional[int],  # None: a tuple or a list of arrays (ragged probe); else one array, its jet axes
                                #   after lead axes (1: packed probe; 0: apply)
) -> Any:                       # c flipped where its form is the expected one; anything else as given
    '''The flip of every jet axis of a ``c`` the wrappers hold as the engine's seed, with no check: the engine reads
    every held container on entry and is the one place that refuses a malformed one, so a ``c`` of another form is
    handed on untouched for it to refuse in its words. :py:func:`probe_flip_jet_axes` and
    :py:func:`apply_flip_jet_axes` are the checked public flips.'''
    m = len(order) if isinstance(order, tuple) else 0     # another jet shape is the engine's to refuse
    flippable = lambda a: is_ndarray(a) and a.ndim >= (lead or 0) + m
    if m == 0:
        return c
    if lead is None:
        if isinstance(c, (tuple, list)) and all(flippable(a) for a in c):
            return tuple(_flipped(a, m) for a in c)
        return c
    return _flipped(c, m, lead) if flippable(c) else c


_BLOCKS = {'probe': 'a mode at a slot', 'apply': 'a slot', 'entries': 'all of the data'}


def _read_block_weight(
        block_weight:  Optional[Union[NDArray, float]],
        expected:      Tuple[int, ...],                  # the block shape: probe (d,)+F; apply F; entries ()
        kind:          str,
        order:         Tuple[int, ...],                  # the jet shape; F = tuple(n+1 for n in order)

        name: str,  # the public function, for the message
) -> None:
    '''The block weight is one array of exactly the block shape: a ``TypeError`` for a tuple or a list, a
    ``ValueError`` for another shape. ``None`` passes.'''
    if block_weight is None:
        return
    if isinstance(block_weight, (tuple, list)) or _is_packed_vectors(block_weight):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '
                        'both layouts, never a tuple or a list; got a %s'
                        % (name, expected, type(block_weight).__name__))
    got = tuple(np.shape(block_weight))
    if got != tuple(expected):
        where = '' if kind == 'entries' else ' at the jet shape %s' % (order,)       # the entries kind has no jets
        raise ValueError('%s: the block weight has shape %s; the block weight of the %s kind%s has exactly the block '
                         'shape %s (a block is %s)' % (name, got, kind, where, tuple(expected), _BLOCKS[kind]))


def _flipped_back(
        dual_X:   NDArray,            # one array of a dual jet, flipped
        block_X:  Optional[NDArray],  # its part of the block weight
        full_X:   Optional[NDArray],  # its full weight
        m:        int,                # the number of jet axes
        use_jax:  bool,               # read once, over all the inputs of the call
) -> NDArray:                               # every jet axis flipped back, divided by block_X**2 * full_X**2
    '''The inverse of the dual jet for one array: the metric's dtype rule, the flip back, then the division by the
    diagonal of the metric, :py:func:`_metric` of ones (a zero there divides by zero, silently).'''
    xnp, _, _ = get_backend(False, use_jax)
    dtype = _lowest_precision_dtype(xnp, dual_X, block_X, full_X)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    jet_X = _flipped(xnp.asarray(dual_X, dtype=dtype), m)
    if block_X is None and full_X is None:
        return xnp.asarray(jet_X)
    diagonal = _metric(xnp.ones((1,) * jet_X.ndim, dtype=dtype), block_X, full_X, None, xnp)    # the diagonal of M
    if use_jax:
        return xnp.asarray(jet_X / diagonal)
    with np.errstate(divide='ignore', invalid='ignore'):        # a zero divisor: inf or nan, silently, as on jax
        return xnp.asarray(jet_X / diagonal)                    # a 0-d quotient is an array, not a numpy scalar


def _prepare_derivative_data(
        kind:   str,              # 'probe' | 'apply'
        order:  Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        y:             Union[Sequence[NDArray], NDArray],            # parsed by the caller
        block_weight:  Optional[NDArray],                            # parsed by the caller
        validation:    Optional[Union[Sequence[NDArray], NDArray]],  # parsed by the caller
) -> Tuple[
        Union[Tuple[NDArray, ...], NDArray],             # y in Taylor coordinates, in y's form
        NDArray,                                         # the Taylor block weight
        Optional[Union[Tuple[NDArray, ...], NDArray]],   # validation in Taylor coordinates, or None
]:
    '''The body of :py:func:`prepare_probe_derivative_data` and :py:func:`prepare_apply_derivative_data`, after their
    parses.'''
    F, m = tuple(n + 1 for n in order), len(order)
    d = (len(y),) if kind == 'probe' else ()
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block_weight, validation)))   # once, over all the inputs
    taylor = lambda value: (tuple(_factorial_scaled(value_X, order, True, xnp) for value_X in value)
                            if kind == 'probe' else _factorial_scaled(value, order, True, xnp))
    y_taylor = taylor(y)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *(y_taylor if kind == 'probe' else [y_taylor]))
        dtype = np.dtype(xnp.result_type(float)) if dtype is None else dtype
        table_F = xnp.asarray(_factorials(order), dtype=dtype)
        block_taylor = table_F * xnp.ones(d + (1,) * m, dtype=dtype) if kind == 'probe' else table_F   # a new array
    else:
        block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)
    validation_taylor = None if validation is None else taylor(validation)
    return y_taylor, block_taylor, validation_taylor


##############################
########    The flip    ######
##############################

def probe_flip_jet_axes(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        c: Annotated[RaggedOrUniform, Spec(space='Y', len='d', elm_shape='F+X+(N[i],)')],  # X: W+K+C, or any
) -> Annotated[RaggedOrUniform, Spec(space='Y flipped', len='d', elm_shape='F+X+(N[i],)')]:  # in c's form, a view of c
    """Flip every jet axis of a probe object: slot ``k`` and slot ``order - k`` change places.

    **Its type is** ``Y -> Y flipped`` (and back: it is its own inverse), a change of representation with no metric.
    It is how an element ``c`` of ``Y`` is handed to
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables` as a seed: the transposes hold
    ``probe_flip_jet_axes(order, c)`` as ``JtJp_seed``, and the second-order transposes as ``w_tilde``. For a
    measurement (``r``, in ``Y*``) pass it through the data metric first (:py:func:`probe_data_metric`), or use
    :py:func:`probe_jet_to_dual_jet`, which does both.

    **The forms** are :py:func:`probe_data_metric`'s: one array per mode, a tuple or a list of ``d`` (a tuple back),
    or one packed array ``(d,) + F + ... + (N,)`` (one array back, its mode axis kept first). Each array leads (after
    a packed array's mode axis) with the jet axes ``F`` exactly, and has a mode edge. Each array comes back an array of
    numpy or jax, as given; nothing is cast or copied: the result may be a view of ``c``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``c`` is the frontend's ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, ``c`` has no mode, or an array of ``c`` does not lead with ``F``.

    See Also
    --------
    apply_flip_jet_axes
    probe_jet_to_dual_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> from t3toolbox.backend.sampling.packing import pack_vectors
    >>> c = [np.arange(3.0)[:, None, None] * np.ones((3, 2, N)) for N in (4, 5)]    # F = (3,), W = (2,)
    >>> print(jets.probe_flip_jet_axes((2,), c)[1][:, 0, 0].tolist())             # mode 1: slots 2, 1, 0
    [2.0, 1.0, 0.0]
    >>> packed = jets.probe_flip_jet_axes((2,), pack_vectors(c))                    # packed in, packed out
    >>> print(packed.shape, bool(np.array_equal(packed, pack_vectors(jets.probe_flip_jet_axes((2,), c)))))
    (2, 3, 2, 5) True
    """
    s = match_types(probe_flip_jet_axes, locals(), given={'F': packing._box(order, 'probe_flip_jet_axes')},
                    notes=_rules(_either_form_notes(c=c), 'probe', 'c'))
    _require_modes(s['d'], 'probe_flip_jet_axes', 'c')
    m = len(s['F'])
    xnp, _, _ = get_backend(False, tree_contains_jax(c))
    if s['form'] == 'ragged':
        return tuple(xnp.asarray(_flipped(xnp.asarray(c_X), m)) for c_X in c)
    return xnp.asarray(_flipped(xnp.asarray(c), m, lead=1))



def apply_flip_jet_axes(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        c: Annotated[Union[NDArray, float], Spec(space='Y', shape='F+X')],  # X: W+K+C, or any
) -> Annotated[NDArray, Spec(space='Y flipped', shape='F+X')]:  # may be a view of c
    """Flip every jet axis of an apply object: slot ``k`` and slot ``order - k`` change places.

    As :py:func:`probe_flip_jet_axes`, for the apply kind's one array, its leading axes the jet axes: ``Y -> Y
    flipped`` and back, no metric. The transposes hold ``apply_flip_jet_axes(order, c)`` as ``JtJp_seed``, the
    second-order transposes as ``w_tilde``. A tuple, a list or a ``PackedVectors`` (probe data) is a ``TypeError``
    naming :py:func:`probe_flip_jet_axes`. The entries kind has no jet axes: its ``c`` is its own flip. The result is
    an array of numpy or jax, as given (a number becomes a 0-d array); nothing is cast or copied: it may be a view of
    ``c``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``c`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``c`` does not lead with ``F``.

    See Also
    --------
    probe_flip_jet_axes
    apply_jet_to_dual_jet

    Examples
    --------
    In two jet variables both jet axes are reversed:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> c = np.arange(6.0).reshape(2, 3, 1)                                 # F + W = (2, 3) + (1,)
    >>> print(jets.apply_flip_jet_axes((1, 2), c)[:, :, 0].tolist())
    [[5.0, 4.0, 3.0], [2.0, 1.0, 0.0]]
    """
    s = match_types(apply_flip_jet_axes, locals(), given={'F': packing._box(order, 'apply_flip_jet_axes')},
                    notes=_rules(_one_array_notes('apply_flip_jet_axes', c=c), 'apply', 'c'))
    xnp, _, _ = get_backend(False, tree_contains_jax(c))
    return xnp.asarray(_flipped(xnp.asarray(c), len(s['F'])))      # a 0-d one too: indexing by () gives a scalar



####################################
########    The dual jet    ########
####################################

def probe_jet_to_dual_jet(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jet:           Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]],                                # None = ones

        full_weight: Optional[Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~X+(N[i],)')]],  # None = ones
) -> Annotated[Tuple[NDArray, ...], Spec(space='Y flipped', len='d', elm_shape='F+X+(N[i],)')]:
    """Make a probe jet into a dual jet: the data metric at ``gamma = 1``, then the flip of every jet axis.

    **Its type is** ``Y* -> Y`` **in the engine's flipped coordinates**: ``flip(probe_data_metric(order, jet, b, f,
    None))``, mode by mode. With no weights it reads as the flip alone, ``Y -> Y`` flipped: an element of ``Y`` in slot
    coordinates (what :py:func:`probe_data_metric` returns) into the engine's form, as
    :py:func:`probe_flip_jet_axes` is. **It is for**
    :py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`' ``w_tilde`` **and its held tilde variables,
    never for a transpose**: a transpose takes an element of ``Y`` in slot coordinates, unflipped, and flips it itself.

    A residual ``r`` is a jet, in forward order. The engine's adjoint sweeps are seeded by a dual jet, the functional
    ``a -> sum_k M[k] * r[k] * a[k]`` on jets, ``M = block_weight**2 * full_weight**2`` (``k`` a multi-index of the box
    ``F``, the sum also over the samples and the mode edge). It is stored flipped,

        ``dual_jet[k] = M[order - k] * jet[order - k]``,

    so that its pairing with a jet ``a`` is the coefficient of the corner ``s_1^n_1 ... s_m^n_m`` of the product of
    the two as polynomials in ``s``: ``sum_k dual_jet[order - k] * a[k]``. The box keeps this property, which a
    truncation by total degree would not. The weights are applied before the flip: slot ``k`` of the dual jet carries
    the weights of slot ``order - k``.

    **The jet is one array per mode**, a tuple or a list of ``d``, and the result is a tuple. A single array (a jet
    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: the converters work on the ragged form, and packing comes last. **The weights** are
    :py:func:`probe_data_metric`'s and are checked as it checks them: the block
    weight of shape ``(d,) + F`` exactly, row ``i`` on the jet axes of mode ``i``; the full weight a tuple or a list of
    ``d`` arrays, each of its mode's rank, ``F`` and the edge exact and each axis between them 1 or the jet's size. So
    a jet with a stack of directions ``K`` takes the block weight as it is and a full weight with an axis of 1 for
    ``K``. The dtype is :py:func:`probe_data_metric`'s. With nothing to apply (no weight, a floating jet), the result
    may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is flipped, and the dual jet is the metric.
    jet: tuple or list of NDArray
        ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``.
    block_weight: NDArray or None
        ``shape=(d,)+F``, one number per mode and slot. ``None`` is ones. Required: pass ``None`` for none.
    full_weight: tuple or list of NDArray, or None
        ``len=d``, each of its mode's rank, ``F`` and the edge exact, each other axis 1 or the jet's size. ``None`` is
        ones. Required: pass ``None`` for none.

    Returns
    -------
    tuple of NDArray
        The dual jet, one array per mode, with the shapes of ``jet``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``jet`` is a single array, the block weight is a tuple or a list, or
        the full weight is a single array.
    ValueError
        If a jet shape entry is negative, ``jet`` has no mode or an array that does not lead with ``F``, the block
        weight is not of shape ``(d,) + F``, or the full weight has another count of arrays or an array of another
        rank, another jet axis or edge, or an axis neither 1 nor the jet's size.

    See Also
    --------
    probe_dual_jet_to_jet
    apply_jet_to_dual_jet
    probe_data_metric

    Examples
    --------
    One number per mode and slot; mode 1, slot 2 weighs 3, and the flip puts it at slot 0:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> np.random.seed(0)
    >>> r = [np.random.randn(3, 4, N) for N in (5, 6)]                  # d = 2, F = (3,), W = (4,)
    >>> block = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])            # (d,) + F
    >>> dual = jets.probe_jet_to_dual_jet((2,), r, block, None)
    >>> print(type(dual).__name__, [dual_i.shape for dual_i in dual])
    tuple [(3, 4, 5), (3, 4, 6)]
    >>> print(bool(np.allclose(dual[1][0], 9.0 * r[1][2])))            # mode 1: slot 0 holds slot 2, weight 3
    True

    The pairing with a jet ``a`` is the corner coefficient of the product, and equals the weighted inner product:

    >>> a = [np.random.randn(3, 4, N) for N in (5, 6)]
    >>> corner = sum(np.sum(dual[i][2 - t] * a[i][t]) for i in range(2) for t in range(3))
    >>> weighted = sum(np.sum(block[i, t] ** 2 * r[i][t] * a[i][t]) for i in range(2) for t in range(3))
    >>> print(bool(np.isclose(corner, weighted)))
    True

    A jet packed for the uniform layout is refused (unpack it first):

    >>> from t3toolbox.backend.sampling.packing import pack_vectors
    >>> jets.probe_jet_to_dual_jet((2,), pack_vectors(r), block, None)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: probe_jet_to_dual_jet: jet must be a tuple or a list (one member per mode); got one array ...
    """
    s = match_types(probe_jet_to_dual_jet, locals(), given={'F': packing._box(order, 'probe_jet_to_dual_jet')},
                    notes=_rules(_ragged_notes(jet=jet, full_weight=full_weight), 'probe', 'jet'))
    _require_modes(s['d'], 'probe_jet_to_dual_jet', 'jet')
    xnp, _, _ = get_backend(False, tree_contains_jax((jet, block_weight, full_weight)))     # once, over all the inputs
    return tuple(xnp.asarray(_flipped(_metric(jet_X, block_X, full_X, None, xnp), len(s['F'])))
                 for jet_X, block_X, full_X in _by_mode(jet, block_weight, full_weight, True))



def apply_jet_to_dual_jet(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jet:           Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+X')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='F')]],                    # None = ones
        full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='F+~X')]],   # None = ones
) -> Annotated[NDArray, Spec(space='Y flipped', shape='F+X')]:
    """Make an apply jet into a dual jet: the data metric at ``gamma = 1``, then the flip of every jet axis.

    As :py:func:`probe_jet_to_dual_jet`, for the apply kind's jet: one array ``F + W + [K] + C``, its leading axes the
    jet axes, ``dual_jet[k] = block_weight[order - k]**2 * full_weight[order - k]**2 * jet[order - k]``. The weights
    are :py:func:`apply_data_metric`'s, checked as it checks them: the block weight of shape ``F`` exactly; the full
    weight of the jet's rank, ``F`` exact and each other axis 1 or the jet's size (an axis of 1 for a stack of
    directions ``K``). A ``TypeError`` for a jet or a weight given as a tuple or a list. The entries kind has no jets,
    so nothing to flip: its dual jet is :py:func:`entries_data_metric` with no scale. With nothing to apply (no
    weight, a floating jet), the result may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is flipped, and the dual jet is the metric.
    jet: NDArray
        ``shape=F+W+[K]+C``.
    block_weight: NDArray or None
        ``shape=F``, one number per slot. ``None`` is ones. Required: pass ``None`` for none.
    full_weight: NDArray or None
        The jet's rank, ``F`` exact, each other axis 1 or the jet's size. ``None`` is ones. Required: pass ``None``
        for none.

    Returns
    -------
    NDArray
        The dual jet, with the shape of ``jet``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or the jet or a weight is a tuple or a list.
    ValueError
        If a jet shape entry is negative, the jet does not lead with ``F``, the block weight is not of shape ``F``, or
        the full weight has another rank or another jet axis, or an axis neither 1 nor the jet's size.

    See Also
    --------
    apply_dual_jet_to_jet
    probe_jet_to_dual_jet
    apply_data_metric

    Examples
    --------
    One sample at the jet shape ``(2,)``, so the jet has shape ``F + W = (3, 1)``, with one number per slot:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> r = np.array([[1.0], [2.0], [3.0]])
    >>> block = np.array([1.0, 2.0, 10.0])                                # F
    >>> dual = jets.apply_jet_to_dual_jet((2,), r, block, None)
    >>> print(dual[:, 0].tolist())                                      # block**2 * r is (1, 8, 300); then flipped
    [300.0, 8.0, 1.0]

    The pairing with a jet ``a`` is the corner coefficient of the product, and equals the weighted inner product:

    >>> a = np.array([[0.5], [-1.0], [2.0]])
    >>> corner = sum(dual[2 - t] * a[t] for t in range(3))
    >>> print(bool(np.allclose(corner, np.sum(block[:, None] ** 2 * r * a, axis=0))))
    True

    In two jet variables the flip reverses both jet axes, and the pairing is the corner ``s_1^1 s_2^2`` of the product,
    a sum over the slots ``k`` of the box; here a full weight, one number per entry:

    >>> np.random.seed(0)
    >>> r, a, full = np.random.randn(2, 3, 4), np.random.randn(2, 3, 4), 0.5 + np.random.rand(2, 3, 4)
    >>> dual = jets.apply_jet_to_dual_jet((1, 2), r, None, full)            # F + W = (2, 3) + (4,)
    >>> print(bool(np.allclose(dual[0, 0], full[1, 2] ** 2 * r[1, 2])))    # slot (0, 0) holds the corner
    True
    >>> corner = sum(dual[1 - k1, 2 - k2] * a[k1, k2] for k1 in range(2) for k2 in range(3))
    >>> print(bool(np.allclose(corner, np.sum(full ** 2 * r * a, axis=(0, 1)))))
    True
    """
    s = match_types(apply_jet_to_dual_jet, locals(), given={'F': packing._box(order, 'apply_jet_to_dual_jet')},
                    notes=_rules(_one_array_notes('apply_jet_to_dual_jet', jet=jet, full_weight=full_weight),
                                 'apply', 'jet'))
    xnp, _, _ = get_backend(False, tree_contains_jax((jet, block_weight, full_weight)))     # once, over all the inputs
    return xnp.asarray(_flipped(_metric(jet, block_weight, full_weight, None, xnp), len(s['F'])))



def probe_dual_jet_to_jet(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        dual_jet:      Annotated[Sequence[NDArray], Spec(space='Y flipped', len='d', elm_shape='F+X+(N[i],)')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]],                             # None = ones

        full_weight: Optional[Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~X+(N[i],)')]],  # None = ones
) -> Annotated[Tuple[NDArray, ...], Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')]:  # divided by the weights
    """Make a probe dual jet into a jet: the inverse of :py:func:`probe_jet_to_dual_jet`.

    **Its type is** ``Y -> Y*`` **from the engine's flipped coordinates**, the inverse of the data metric at
    ``gamma = 1`` after the flip back; with no weights it is the flip back alone, the engine's form of an element of
    ``Y`` into slot coordinates. Like :py:func:`probe_jet_to_dual_jet` it is for the engine's ``w_tilde`` and its held
    tilde variables, never for a transpose.

    Every jet axis is flipped back and each entry is divided by the metric's diagonal at its slot:

        ``jet[k] = dual_jet[order - k] / (block_weight[k]**2 * full_weight[k]**2)``.

    The dual jet and the weights are taken and checked as :py:func:`probe_jet_to_dual_jet` takes them: one array per
    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`
    (the frontend's ``PackedVectors`` its ``.unpack()``; on a packed array the padding of a full weight would divide
    by zero). **Where a weight is zero this divides by
    zero**: the result is ``inf`` or ``nan`` there, and nothing is raised or warned, on numpy and on jax alike. The
    dual jet of a zero weight keeps nothing of the jet, so there is nothing to give back. The divisor is formed as the
    metric forms it, in the lowest floating precision of the dual jet's array and the weights given, so a weight whose
    square underflows there divides by zero too. With nothing to apply (no weight, a floating dual jet), the result
    may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    dual_jet: tuple or list of NDArray
        ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``, flipped.
    block_weight: NDArray or None
        As :py:func:`probe_jet_to_dual_jet`'s. Required: pass ``None`` for none.
    full_weight: tuple or list of NDArray, or None
        As :py:func:`probe_jet_to_dual_jet`'s. Required: pass ``None`` for none.

    Returns
    -------
    tuple of NDArray
        The jet, one array per mode, with the shapes of ``dual_jet``.

    Raises
    ------
    TypeError, ValueError
        As :py:func:`probe_jet_to_dual_jet`.

    See Also
    --------
    probe_jet_to_dual_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> np.random.seed(0)
    >>> r = [np.random.randn(3, 4, N) for N in (5, 6)]                  # d = 2, F = (3,), W = (4,)
    >>> block = 0.5 + np.random.rand(2, 3)                              # (d,) + F
    >>> full = [0.5 + np.random.rand(3, 1, N) for N in (5, 6)]          # per slot and coordinate, W of 1
    >>> dual = jets.probe_jet_to_dual_jet((2,), r, block, full)
    >>> back = jets.probe_dual_jet_to_jet((2,), dual, block, full)
    >>> print(all(np.allclose(b, r_i) for b, r_i in zip(back, r)))
    True
    """
    s = match_types(probe_dual_jet_to_jet, locals(), given={'F': packing._box(order, 'probe_dual_jet_to_jet')},
                    notes=_rules(_ragged_notes(dual_jet=dual_jet, full_weight=full_weight), 'probe', 'dual_jet'))
    _require_modes(s['d'], 'probe_dual_jet_to_jet', 'dual_jet')
    use_jax = tree_contains_jax((dual_jet, block_weight, full_weight))                     # once, over all the inputs
    return tuple(_flipped_back(dual_X, block_X, full_X, len(s['F']), use_jax)
                 for dual_X, block_X, full_X in _by_mode(dual_jet, block_weight, full_weight, True))



def apply_dual_jet_to_jet(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        dual_jet:      Annotated[Union[NDArray, float], Spec(space='Y flipped', shape='F+X')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='F')]],                           # None = ones
        full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='F+~X')]],          # None = ones
) -> Annotated[NDArray, Spec(space='Y*', shape='F+X')]:  # divided by the weights
    """Make an apply dual jet into a jet: the inverse of :py:func:`apply_jet_to_dual_jet`.

    As :py:func:`probe_dual_jet_to_jet`, for the apply kind's dual jet, one array ``F + W + [K] + C``, and the
    weights of :py:func:`apply_jet_to_dual_jet`: ``jet[k] = dual_jet[order - k] / (block_weight[k]**2 *
    full_weight[k]**2)``. **Where a weight is zero this divides by zero**, silently, as there. With nothing to apply
    (no weight, a floating dual jet), the result may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    dual_jet: NDArray
        ``shape=F+W+[K]+C``, flipped.
    block_weight: NDArray or None
        As :py:func:`apply_jet_to_dual_jet`'s. Required: pass ``None`` for none.
    full_weight: NDArray or None
        As :py:func:`apply_jet_to_dual_jet`'s. Required: pass ``None`` for none.

    Returns
    -------
    NDArray
        The jet, with the shape of ``dual_jet``.

    Raises
    ------
    TypeError, ValueError
        As :py:func:`apply_jet_to_dual_jet`.

    See Also
    --------
    apply_jet_to_dual_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> np.random.seed(0)
    >>> r = np.random.randn(3, 4)                                       # F + W = (3,) + (4,)
    >>> block = np.array([1.0, 2.0, 10.0])                              # one number per slot
    >>> dual = jets.apply_jet_to_dual_jet((2,), r, block, None)
    >>> print(bool(np.allclose(jets.apply_dual_jet_to_jet((2,), dual, block, None), r)))
    True

    A zero weight divides by zero, without an error:

    >>> back = jets.apply_dual_jet_to_jet((2,), dual, np.array([1.0, 0.0, 10.0]), None)
    >>> print(np.isfinite(back).all(axis=1).tolist())                   # slot 1 is lost
    [True, False, True]
    """
    s = match_types(apply_dual_jet_to_jet, locals(), given={'F': packing._box(order, 'apply_dual_jet_to_jet')},
                    notes=_rules(_one_array_notes('apply_dual_jet_to_jet', dual_jet=dual_jet,
                                                  full_weight=full_weight), 'apply', 'dual_jet'))
    use_jax = tree_contains_jax((dual_jet, block_weight, full_weight))                     # once, over all the inputs
    return _flipped_back(dual_jet, block_weight, full_weight, len(s['F']), use_jax)



######################################
########    The data metric    #######
######################################

def _metric(                                                # the data metric's one formula
        r_X:      NDArray,                          # one array of r: a mode F+W+[K]+C+(Ni,); packed
                                                    #   (d,)+F+W+[K]+C+(N,); apply F+W+[K]+C; entries W+[K]+C
        block_X:  Optional[Union[NDArray, float]],  # on r_X's leading axes: F | (d,)+F | (); None = ones
        full_X:   Optional[NDArray],                # r_X's rank, each axis 1 or r_X's size; None = ones
        gamma:    Optional[Union[float, NDArray]],  # a number or a 0-d array; None = 1
        xnp,
) -> NDArray:                                               # gamma * (block_X**2 * full_X**2) * r_X: r_X's shape
    '''``gamma * (block_X**2 * full_X**2) * r_X`` for one array of ``r``: the data metric's one formula, the only
    place in the library where the weights are squared and multiplied (the dense reference, which must share no
    code with what it checks, reads them by its own). ``block_X`` is the block weight's part for
    ``r_X`` (a mode's row ``F``, the whole table ``(d,) + F`` against a packed ``r_X``, the table ``F`` for apply, the
    number for entries), reshaped here onto ``r_X``'s leading axes (left-aligned: its axes are the first of
    ``r_X``'s, every axis after them 1); ``full_X`` has ``r_X``'s rank, each axis 1 or ``r_X``'s size, and is read
    by position. **The dtype:** the result's dtype is the lowest floating precision of ``r_X`` and every weight
    given (the absorbing rule; the default float when none is floating; on jax, capped at jax's own float); ``r_X``
    and each given weight are cast to it, and each square is formed in it; the product ``block**2 * full**2`` only
    when both are given; then ``* r_X``; ``gamma`` last, cast to that dtype (it does not raise it). ``None`` is ones
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics
    and the dual-jet converters of this module, the converters' divisor being ``_metric`` of ones, the diagonal of
    ``M``; the oracle's two sums of the data). Values in a packed ``r_X``'s padding come back multiplied by the
    weights; masking them is the caller's (the engine's and the oracle's).'''
    dtype = _lowest_precision_dtype(xnp, r_X, block_X, full_X)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    r_X = xnp.asarray(r_X, dtype=dtype)
    squared = None
    if block_X is not None:
        block_X = xnp.asarray(block_X, dtype=dtype)
        squared = xnp.reshape(block_X * block_X, block_X.shape + (1,) * (r_X.ndim - block_X.ndim))
    if full_X is not None:
        full_X = xnp.asarray(full_X, dtype=dtype)
        squared = full_X * full_X if squared is None else squared * (full_X * full_X)
    if squared is not None:
        r_X = squared * r_X
    if gamma is not None:
        r_X = xnp.asarray(gamma, dtype=dtype) * r_X
    return xnp.asarray(r_X)                         # a 0-d product is an array, not a numpy scalar


def probe_data_metric(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        r:             Annotated[RaggedOrUniform, Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]],                              # None = ones

        full_weight: Optional[Annotated[RaggedOrUniform, Spec(len='d', elm_shape='F+~X+(N[i],)')]],  # r's form; None: 1

        minibatch_scale: Optional[Annotated[Union[float, NDArray], Spec(shape='()')]],  # gamma; None = 1
) -> Annotated[RaggedOrUniform, Spec(space='Y', len='d', elm_shape='F+X+(N[i],)')]:  # M r, in r's form
    """The data metric ``M: Y* -> Y`` of the probe kind: ``gamma * block_weight**2 * full_weight**2 * r``.

    The misfit of a least-squares fit is ``f = 1/2 <M r, r>`` with ``r = z - y``, and its gradient is ``J^T (M r)``.
    ``r`` is a measurement, of the type of ``z`` (an element of ``Y*``); ``M r`` is an element of ``Y``, the space the
    transposes take, paired with ``z`` slot by slot. So the gradient of a weighted fit is a transpose applied to this
    function's result, ``t3_probe_corewise_transpose(x, ww, probe_data_metric(order, r, b, f, gamma), order)``; a
    transpose applies no weight of its own.

    **The two weights** (the module docstring): ``block_weight``, one number per mode and slot, of shape ``(d,) + F``
    exactly, sits on the leading axes of ``r`` (row ``i`` on the jet axes of mode ``i``); ``full_weight``, in ``r``'s
    form and of ``r``'s rank, has the mode, the jet axes and the edge exact (``d`` arrays, or a packed first axis of
    ``d``; ``F``; the last axis) and each axis between them 1 or ``r``'s size. ``minibatch_scale`` is the scale
    ``gamma`` of a drawn batch, the number of samples of the full batch over the number drawn. All three are
    required: ``None`` written out means ones, or a scale of 1.

    **Its forms.** ``r`` is a tuple or a list of ``d`` arrays (one per mode), ``F + W + [K] + C + (N_i,)``, or one array
    packed for the uniform layout, ``(d,) + F + W + [K] + C + (N,)``; the full weight is in the same form, and so is
    the result (a tuple for a tuple or a list). The function is told nothing of the axes between ``F`` and the edge,
    so a stack of directions ``K`` after ``W`` needs nothing for the block weight, and a full weight has an axis of 1
    for it. It holds no masks: it computes on the padded slots like any others.

    **What raises** (structural, so also under ``jax.jit``): a jet shape that is not a tuple of nonnegative integers (a
    ``TypeError``; a negative entry, a ``ValueError``); an ``r`` with no mode, or an array of ``r`` that does not lead
    with ``F`` exactly and then have an edge (packed: the mode axis, ``F``, the edge), since the block weight would
    broadcast a size-1 slot axis of ``r``; a block weight of another shape than ``(d,) + F``; a full weight of another
    rank than ``r``'s, with the mode, a jet axis or the edge other than ``r``'s, or an axis between them neither 1 nor
    ``r``'s size; a scale that is not one number. A ``TypeError`` for a container of the wrong kind: a block weight
    given as a tuple or a list, or a full weight in the other form than ``r``'s.

    **Coordinates.** Data are Taylor coefficients, everywhere: data given as derivatives are converted once, with their
    block weight, by :py:func:`prepare_probe_derivative_data`. A weight computed from the data is computed after the
    conversion, on the Taylor data, for instance ``equalizing_weight(probe_data_block_norms(order, y))``, a block
    weight, passed as it is.

    **The dtype**, of each array of the result, is the lowest floating precision of ``r``'s array and the weights
    given (the default float when none is floating; on jax, no more than jax's own float); the scale is cast to it and
    does not raise it. The result is on jax if any input is. The other metrics and the dual-jet converters of this
    module follow the same rule. With nothing to apply (no weight and no scale, a floating ``r``), the result may be
    the input itself or a view of it; copy before writing into it.

    Examples
    --------
    One value per mode and slot; mode 1, slot 2 weighs 3, so its metric is 9 times ``r`` there:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> rng = np.random.default_rng(0)
    >>> r = [rng.standard_normal((3, 4, N)) for N in (5, 6)]          # d = 2, F + W + (Ni,), F = (3,), W = (4,)
    >>> block = np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])          # (d,) + F
    >>> c = jets.probe_data_metric((2,), r, block, None, None)
    >>> print(type(c).__name__, bool(np.allclose(c[1][2], 9.0 * r[1][2])))
    tuple True

    The trap of a metric that does not know the kind, refused: a weight per slot, ``(n+1,)``, against a probe ``r``
    with ``d = n+1`` modes would be read per mode.

    >>> r1 = [rng.standard_normal((2, 4, N)) for N in (5, 6)]         # order (1,): F = (2,), and d = 2
    >>> jets.probe_data_metric((1,), r1, np.array([1.0, 2.0]), None, None)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: probe_data_metric: block_weight and given disagree on the number of axes of F. ...

    The packed form, its full weight packed too. The mode axis is exact: a full weight with a mode axis of 1 would weigh
    every mode with mode 0's numbers.

    >>> from t3toolbox.backend.sampling.packing import pack_vectors
    >>> packed = pack_vectors(r)                                      # (d,) + F + W + (N,), N = 6, zero padding
    >>> full = 0.5 + rng.random((2, 3, 1, 6))                         # the mode, F and the edge exact; W of 1
    >>> print(jets.probe_data_metric((2,), packed, block, full, None).shape)
    (2, 3, 4, 6)
    >>> jets.probe_data_metric((2,), packed, block, full[:1], None)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: probe_data_metric: full_weight and r disagree on d. ...
    """
    s = match_types(probe_data_metric, locals(), given={'F': packing._box(order, 'probe_data_metric')},
                    notes=_rules(_either_form_notes(r=r, full_weight=full_weight), 'probe', 'r'))
    _require_modes(s['d'], 'probe_data_metric', 'r')
    ragged = s['form'] == 'ragged'
    if not ragged and full_weight is not None and s.pads['full_weight']['N'] != s.pads['r']['N']:
        raise ValueError('probe_data_metric: the full weight has shape %s, against %s: its edge, the packed width N, '
                         "is r's" % (tuple(np.shape(full_weight)), tuple(np.shape(r))))
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    out = [_metric(r_X, block_X, full_X, minibatch_scale, xnp)
           for r_X, block_X, full_X in _by_mode(r, block_weight, full_weight, ragged)]
    return tuple(out) if ragged else out[0]



def apply_data_metric(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        r:             Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+X')],
        block_weight:  Optional[Annotated[NDArray, Spec(shape='F')]],                    # None = ones
        full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='F+~X')]],   # None = ones

        minibatch_scale: Optional[Annotated[Union[float, NDArray], Spec(shape='()')]],  # gamma; None = 1
) -> Annotated[NDArray, Spec(space='Y', shape='F+X')]:  # M r
    """The data metric ``M: Y* -> Y`` of the apply kind: ``gamma * block_weight**2 * full_weight**2 * r``.

    As :py:func:`probe_data_metric`, for the apply kind's ``r``: one array ``F + W + [K] + C`` (one number per sample
    and slot); the block weight one number per slot, of shape ``F`` exactly, on the leading axes; the full weight of
    ``r``'s rank, ``F`` exact and each other axis 1 or ``r``'s size. The block weight, the full weight and
    ``minibatch_scale`` are all required (``None`` written out). The gradient of a weighted fit is a transpose applied
    to the result, ``t3_apply_corewise_transpose(x, ww, apply_data_metric(order, r, b, f, gamma), order)``.

    **What raises** (structural, also under ``jax.jit``): a jet shape that is not a tuple of nonnegative integers; an
    ``r`` whose leading axes are not ``F`` exactly; a block weight of another shape than ``F``; a full weight of
    another rank than ``r``'s, with a jet axis other than ``r``'s, or another axis neither 1 nor ``r``'s size; a
    scale that is not one number. A ``TypeError`` for an ``r``, a block weight or a full weight given as a tuple or a
    list. The dtype is :py:func:`probe_data_metric`'s. With nothing to apply (no weight and no scale, a floating
    ``r``), the result may be the input itself or a view of it; copy before writing into it.

    Examples
    --------
    The gradient of a weighted fit, a full weight per sample: a transpose applied to the result.

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> import t3toolbox.backend.sampling.apply as apply
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in (4, 5, 6)]                # W = (7,), no jets
    >>> y = np.random.randn(7)
    >>> weight = np.random.rand(7)                                      # one full weight per sample
    >>> r = apply.t3_apply(x, ww) - y
    >>> g = apply.t3_apply_corewise_transpose(x, ww, jets.apply_data_metric((), r, None, weight, None))
    >>> dx = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> f = lambda t: 0.5 * float(np.sum(weight**2 * (apply.t3_apply((tuple(a + t * b for a, b in zip(x[0], dx[0])),
    ...                                                                  tuple(a + t * b for a, b in zip(x[1], dx[1]))),
    ...                                                                 ww) - y)**2))
    >>> slope = sum(float(np.sum(gi * di)) for gs, ds in zip(g, dx) for gi, di in zip(gs, ds))
    >>> print(bool(np.isclose(slope, (f(1e-6) - f(-1e-6)) / 2e-6, rtol=1e-6)))
    True

    A block weight per slot multiplies its slot's data by its square; a zero leaves the slot out of the fit:

    >>> r3 = np.random.randn(3, 7)                                      # order (2,): F + W = (3,) + (7,)
    >>> c = jets.apply_data_metric((2,), r3, np.array([1.0, 2.0, 0.0]), None, None)
    >>> print(bool(np.allclose(c, [r3[0], 4.0 * r3[1], 0.0 * r3[2]])))
    True
    """
    match_types(apply_data_metric, locals(), given={'F': packing._box(order, 'apply_data_metric')},
                notes=_rules(_one_array_notes('apply_data_metric', r=r, full_weight=full_weight), 'apply', 'r'))
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    return _metric(r, block_weight, full_weight, minibatch_scale, xnp)



def entries_data_metric(
        r:             Annotated[Union[NDArray, float], Spec(space='Y*', shape='X')],
        block_weight:  Optional[Annotated[Union[NDArray, float], Spec(shape='()')]],   # None = 1
        full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='~X')]],   # None = ones

        minibatch_scale: Optional[Annotated[Union[float, NDArray], Spec(shape='()')]],  # gamma; None = 1
) -> Annotated[NDArray, Spec(space='Y', shape='X')]:  # M r
    """The data metric ``M: Y* -> Y`` of the entries kind, which has data and no jets: :py:func:`apply_data_metric`
    at ``order = ()``, with its own name in its messages. ``r`` is one number per grid point, ``W + [K] + C``; the
    block weight one number (the entries kind has one block, all of its data), a scalar or a 0-d array; the full
    weight of ``r``'s rank, each axis 1 or ``r``'s size; ``minibatch_scale`` the scale ``gamma``. All three are
    required (``None`` written out). What raises and the dtype are :py:func:`apply_data_metric`'s. With nothing to
    apply (no weight and no scale, a floating ``r``), the result may be the input itself or a view of it; copy before
    writing into it.

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> r = np.array([1.0, 2.0, 0.5])                                   # W = (3,)
    >>> print(jets.entries_data_metric(r, 2.0, np.array([1.0, 0.0, 1.0]), None).tolist())   # 4 * full**2 * r
    [4.0, 0.0, 2.0]
    """
    match_types(entries_data_metric, locals(),
                notes=_rules(_one_array_notes('entries_data_metric', r=r, full_weight=full_weight), 'entries'))
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    return _metric(r, block_weight, full_weight, minibatch_scale, xnp)



#######################################
########    Derivative data    ########
#######################################

def _factorial_scaled(
        jet_FX:  NDArray,          # F+X: the jet axes lead (a number at order (): a 0-d array)
        order:   Tuple[int, ...],  # the jet shape, read
        divide:  bool,             # True: slot k divided by k_1! ... k_m!; False: multiplied
        xnp,                       # numpy or jax.numpy, chosen once over all the inputs of the call
) -> NDArray:  # F+X: slot k divided (multiplied) by k_1! ... k_m!; no jets: as given
    '''Slot ``k`` of the jet axes of one array divided or multiplied by ``k_1! ... k_m!``, in the array's floating
    precision (the default float for an integer array): the array-level core of the four converters and of the
    preparation of derivative data. Nothing with no jets.'''
    jet_FX = xnp.asarray(jet_FX)
    if order:
        factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, jet_FX))
        factors_F = factors_F.reshape(factors_F.shape + (1,) * (jet_FX.ndim - len(order)))
        jet_FX = xnp.asarray(jet_FX / factors_F if divide else jet_FX * factors_F)
    return jet_FX


def probe_derivatives_to_taylor(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jets: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+X+(N[i],)')],  # Y* as derivatives, or Y
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='F+X+(N[i],)')]:  # Taylor coefficients
    """Derivatives to Taylor coefficients, for the probe kind: slot ``k`` of the jet axes of every mode divided by
    ``k_1! ... k_m!``.

    The library holds a jet as Taylor coefficients, the coefficient of ``s_1^k_1 ... s_m^k_m`` in slot ``k``. The
    mixed derivative ``d^k / ds^k`` at ``s = 0`` is ``k_1! ... k_m!`` times it. Probe data measured as derivatives are
    converted with this function before they are given to a fit, or with :py:func:`prepare_probe_derivative_data`,
    which also converts the block weight and the validation data.

    This converts a measurement, an element of ``Y*`` (data, a residual, an output). An element of ``Y`` (what a data
    metric returns, what a transpose takes) converts the contragredient way: its pairing with a measurement must not
    change, so slot ``k`` is multiplied where a measurement's is divided, and the conversion of an element of ``Y``
    from derivative to Taylor coordinates is :py:func:`probe_taylor_to_derivatives`.

    ``jets`` is one array per mode, a tuple or a list of ``d`` arrays, each leading with the jet axes ``F`` exactly and
    ending with the mode axis; the axes between them are carried along. A tuple is returned. A single array (probe
    values packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, and the frontend's ``PackedVectors`` is told its
    ``.unpack()``: convert the data ragged, then pack. Each array keeps its floating precision (an integer array
    becomes one of the default float); the result is on jax if any array is. With no jets nothing changes, and the
    arrays returned may be the inputs themselves: copy before writing into them.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: tuple or list of NDArray
        Derivatives: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` any axes after the jet axes (``W + C`` for the data
        of a fit).

    Returns
    -------
    tuple of NDArray
        Taylor coefficients, one array per mode, with the shapes of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``jets`` has no mode, or an array of it does not lead with ``F`` exactly and
        then have a mode axis.

    See Also
    --------
    probe_taylor_to_derivatives
    apply_derivatives_to_taylor
    prepare_probe_derivative_data

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> np.random.seed(0)
    >>> derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]    # d = 2, F = (4,), W = (5,)
    >>> taylor = jets.probe_derivatives_to_taylor((3,), derivatives)
    >>> print(type(taylor).__name__, [t_i.shape for t_i in taylor])
    tuple [(4, 5, 6), (4, 5, 7)]
    >>> print(bool(np.allclose(taylor[1][3], derivatives[1][3] / 6.0)))    # mode 1, slot 3: divided by 3!
    True

    Probe values packed for the uniform layout are converted ragged, then packed:

    >>> import t3toolbox.backend.sampling.packing as packing
    >>> jets.probe_derivatives_to_taylor((3,), packing.pack_vectors(derivatives))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: probe_derivatives_to_taylor: jets must be a tuple or a list (one member per mode); got one array ...
    """
    s = match_types(probe_derivatives_to_taylor, locals(),
                    given={'F': packing._box(order, 'probe_derivatives_to_taylor')},
                    notes=_rules(_ragged_notes(jets=jets), 'probe', 'jets'))
    _require_modes(s['d'], 'probe_derivatives_to_taylor', 'jets')
    order = tuple(n - 1 for n in s['F'])
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return tuple(_factorial_scaled(jet_FX, order, True, xnp) for jet_FX in jets)



def apply_derivatives_to_taylor(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jets: Annotated[Union[NDArray, float], Spec(shape='F+X')],  # Y* as derivatives, or Y
) -> Annotated[NDArray, Spec(shape='F+X')]:  # Taylor coefficients
    """Derivatives to Taylor coefficients, for the apply kind: slot ``k`` of the jet axes divided by ``k_1! ... k_m!``.

    As :py:func:`probe_derivatives_to_taylor`, for the apply kind's one array, whose leading axes are the jet axes
    ``F`` exactly; the axes after them are carried along. A tuple, a list or the frontend's ``PackedVectors`` (one
    array per mode: probe data) raises a ``TypeError`` naming :py:func:`probe_derivatives_to_taylor`. The entries kind
    has no jets, so nothing to convert: its data are given to a fit as they are. The precision, jax and what comes
    back with no jets are :py:func:`probe_derivatives_to_taylor`'s, for one array.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: NDArray
        Derivatives: ``shape=F+X``, ``X`` any axes after the jet axes (``W + C`` for the data of a fit).

    Returns
    -------
    NDArray
        Taylor coefficients, with the shape of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``jets`` does not lead with ``F`` exactly.

    See Also
    --------
    apply_taylor_to_derivatives
    probe_derivatives_to_taylor
    prepare_apply_derivative_data

    Examples
    --------
    The derivatives of ``exp(2 s)`` at ``s = 0`` are ``1, 2, 4, 8``; its Taylor coefficients are ``2**t / t!``:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> derivatives = np.array([[1.0], [2.0], [4.0], [8.0]])        # F + W = (4, 1)
    >>> taylor = jets.apply_derivatives_to_taylor((3,), derivatives)
    >>> print(bool(np.allclose(taylor[:, 0], [1.0, 2.0, 2.0, 8.0 / 6.0])))
    True

    In two variables: the mixed derivatives of ``exp(2 s_1 + 3 s_2)`` are ``2**k_1 3**k_2``, its Taylor
    coefficients ``2**k_1 3**k_2 / (k_1! k_2!)``:

    >>> derivatives = np.array([[2.0 ** k1 * 3.0 ** k2 for k2 in range(3)] for k1 in range(2)])  # F = (2, 3)
    >>> taylor = jets.apply_derivatives_to_taylor((1, 2), derivatives)
    >>> print(bool(np.allclose(taylor[1, 2], 2.0 * 9.0 / 2.0)))
    True

    A jet axis of size 1 where the jet shape says 4 is refused (it would broadcast against the factorials):

    >>> jets.apply_derivatives_to_taylor((3,), np.ones((1, 5)))     # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: apply_derivatives_to_taylor: jets and given disagree on F. ...
    """
    s = match_types(apply_derivatives_to_taylor, locals(),
                    given={'F': packing._box(order, 'apply_derivatives_to_taylor')},
                    notes=_rules(_one_array_notes('apply_derivatives_to_taylor', jets=jets), 'apply', 'jets'))
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _factorial_scaled(jets, tuple(n - 1 for n in s['F']), True, xnp)



def probe_taylor_to_derivatives(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jets: Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+X+(N[i],)')],  # Y* in Taylor coefficients, or Y
) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='F+X+(N[i],)')]:  # as derivatives
    """Taylor coefficients to derivatives, for the probe kind: slot ``k`` of the jet axes of every mode multiplied by
    ``k_1! ... k_m!``.

    The reverse of :py:func:`probe_derivatives_to_taylor`, for a user who wants an output of the library (which is
    always in Taylor coefficients) as mixed derivatives. On an element of ``Y`` (the dual side, what a data metric
    returns) it is the conversion the other way, from derivative to Taylor coordinates (see
    :py:func:`probe_derivatives_to_taylor`). ``jets``, what is returned, what raises, the precision and jax are
    :py:func:`probe_derivatives_to_taylor`'s.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: tuple or list of NDArray
        Taylor coefficients: ``len=d``, ``elm_shape=F+X+(Ni,)``, ``X`` any axes after the jet axes (``W + C`` for the
        data of a fit).

    Returns
    -------
    tuple of NDArray
        Derivatives, one array per mode, with the shapes of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is not a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``jets`` has no mode, or an array of it does not lead with ``F`` exactly and
        then have a mode axis.

    See Also
    --------
    probe_derivatives_to_taylor
    apply_taylor_to_derivatives

    Examples
    --------
    The probe outputs of a tensor along the line ``ww + s pp``, as derivatives in ``s``:

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> import t3toolbox.backend.sampling.probing as probing
    >>> np.random.seed(0)
    >>> T = np.random.randn(4, 5, 6)
    >>> ww, pp = ([np.random.randn(7, N) for N in T.shape] for _ in range(2))
    >>> taylor = probing.dense_probe(T, jets.affine_jet(ww, pp), (2,))     # F + W + (Ni,) per mode
    >>> derivatives = jets.probe_taylor_to_derivatives((2,), taylor)
    >>> print(bool(np.allclose(derivatives[0][2], 2.0 * taylor[0][2])))  # slot 2 times 2!
    True
    """
    s = match_types(probe_taylor_to_derivatives, locals(),
                    given={'F': packing._box(order, 'probe_taylor_to_derivatives')},
                    notes=_rules(_ragged_notes(jets=jets), 'probe', 'jets'))
    _require_modes(s['d'], 'probe_taylor_to_derivatives', 'jets')
    order = tuple(n - 1 for n in s['F'])
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return tuple(_factorial_scaled(jet_FX, order, False, xnp) for jet_FX in jets)



def apply_taylor_to_derivatives(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        jets: Annotated[Union[NDArray, float], Spec(shape='F+X')],  # Y* in Taylor coefficients, or Y
) -> Annotated[NDArray, Spec(shape='F+X')]:  # as derivatives
    """Taylor coefficients to derivatives, for the apply kind: slot ``k`` of the jet axes multiplied by
    ``k_1! ... k_m!``.

    The reverse of :py:func:`apply_derivatives_to_taylor`; ``jets``, what is returned, what raises, the precision and
    jax are its.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets.
    jets: NDArray
        Taylor coefficients: ``shape=F+X``, ``X`` any axes after the jet axes (``W + C`` for the data of a fit).

    Returns
    -------
    NDArray
        Derivatives, with the shape of ``jets``.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``jets`` is a tuple, a list or a ``PackedVectors``.
    ValueError
        If a jet shape entry is negative, or ``jets`` does not lead with ``F`` exactly.

    See Also
    --------
    apply_derivatives_to_taylor
    probe_taylor_to_derivatives

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> taylor = np.ones((4, 1))                                    # 1 / (1 - s): every coefficient is 1
    >>> print(jets.apply_taylor_to_derivatives((3,), taylor)[:, 0].tolist())
    [1.0, 1.0, 2.0, 6.0]
    """
    s = match_types(apply_taylor_to_derivatives, locals(),
                    given={'F': packing._box(order, 'apply_taylor_to_derivatives')},
                    notes=_rules(_one_array_notes('apply_taylor_to_derivatives', jets=jets), 'apply', 'jets'))
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _factorial_scaled(jets, tuple(n - 1 for n in s['F']), False, xnp)



def derivative_block_weight_to_taylor(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        block_weight: Annotated[NDArray, Spec(shape='D+F')],  # for derivatives; D: probe (d,), apply ()
) -> Annotated[NDArray, Spec(shape='D+F')]:  # slot k times k_1! ... k_m!
    """The Taylor block weight that gives the misfit of a block weight chosen for derivative residuals: slot ``k``
    times ``k_1! ... k_m!``.

    A derivative residual is ``k_1! ... k_m!`` times the Taylor residual, so ``b[k] * (derivative residual)`` equals
    ``(b[k] * k_1! ... k_m!) * (Taylor residual)``. The weight goes the opposite way to the data, which are divided by
    the factorials, and it is the weight itself that is multiplied, not its square. Only the block weight carries the
    factorials: they are constant on a block, so a full weight chosen for the derivative residuals is passed as it is.

    One function for both kinds: the table's trailing axes are the jet axes, ``(d,) + F`` (probe) or ``F`` (apply), and
    the factorials multiply them alike. It checks shapes only: its rank is ``m`` or ``m + 1`` and its trailing ``m``
    axes are ``F`` exactly, else a ``ValueError`` (a tuple or a list is a ``TypeError``). So a weight of the type of
    ``z`` is refused by its rank or its trailing axes, but where its sizes coincide with a table's it cannot be told
    apart (an apply weight ``F + W`` with ``W = (n + 1,)`` at one jet variable reads as a probe table, the factorials
    then on its sample axis): the caller says which table it is by passing a block weight. With no jets nothing changes.
    The result is a new array, also with no jets, in the table's floating precision (the default float for an integer
    table), and on jax if the table is.

    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> print(jets.derivative_block_weight_to_taylor((3,), np.array([1.0, 10.0, 10.0, 10.0])).tolist())   # apply, F
    [1.0, 10.0, 20.0, 60.0]
    >>> print(jets.derivative_block_weight_to_taylor((3,), np.ones((2, 4))).tolist())                     # probe
    [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]]
    >>> print(jets.derivative_block_weight_to_taylor((1, 2), np.ones((2, 3))).tolist())                   # k_1! k_2!
    [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]]

    A weight of the type of ``z`` (here one per slot, ``F + (1,)`` for ``W``), refused by its trailing axis:

    >>> jets.derivative_block_weight_to_taylor((3,), np.ones((4, 1)))    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: derivative_block_weight_to_taylor: block_weight and given disagree on F. ...
    """
    s = match_types(derivative_block_weight_to_taylor, locals(),
                    given={'F': packing._box(order, 'derivative_block_weight_to_taylor')},
                    notes={'block_weight': 'It converts a block weight chosen for derivative residuals; with no '
                                           'weight, '
                                           'prepare_probe_derivative_data and prepare_apply_derivative_data return the '
                                           'k! table.'})
    if len(s['D']) > 1:
        raise ValueError('derivative_block_weight_to_taylor: the block weight has shape %s; at the jet shape %s it is '
                         'a table whose trailing axes are F = %s exactly, (d,)+F (probe) or F (apply)'
                         % (tuple(np.shape(block_weight)), order, s['F']))
    xnp, _, _ = get_backend(False, tree_contains_jax(block_weight))
    return _taylor_block_weight(block_weight, tuple(n - 1 for n in s['F']), len(s['D']), xnp)



def prepare_probe_derivative_data(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        y:             Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')],  # derivatives
        block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]] = None,                         # None: ones

        validation: Optional[
            Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+X_v+(N[i],)')]
        ] = None,  # as derivatives, in the form of y
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='y', space='Y*', len='d', elm_shape='F+X+(N[i],)')],
    Annotated[NDArray, Spec(name='block_weight', shape='(d,)+F')],
    Optional[Annotated[Tuple[NDArray, ...], Spec(name='validation', space='Y*', len='d', elm_shape='F+X_v+(N[i],)')]],
]:  # in Taylor coordinates; the block weight k! b, or the k! table
    """Prepare probe derivative data for a fit: the data, the validation data and the block weight, in one call.

    **The library's data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted
    once, at the boundary, data and block weight together, by this function, and every stored copy (the data, the
    validation data, anything compared with a model's output) stays in Taylor coordinates. The outputs of the fitted
    tensor are Taylor coefficients too; :py:func:`probe_taylor_to_derivatives` converts them back.

    **The block weight**, one number per mode and slot (``(d,) + F``, checked), chosen for the derivative residuals,
    becomes the Taylor block weight that gives the same misfit (:py:func:`derivative_block_weight_to_taylor`: slot ``k``
    times ``k_1! ... k_m!``). With ``block_weight=None`` the default is ones in the data's own coordinates, the
    derivatives, so the block weight returned is the ``k_1! ... k_m!`` table, the same in every mode: pass it to the
    fit. That default is rarely what data with decaying jets want: their high slots then dominate. **A full weight is
    not an argument**: a full weight chosen for the derivative residuals is passed to the fit as it is (the factorials
    are constant on a block), where it multiplies the block weight returned.

    **The recipe for a weight computed from the data** (an equalizing weight, say): convert the data first, then
    compute the weight from the Taylor data; it then needs no conversion::

        y_taylor, _, _ = prepare_probe_derivative_data(order, y_derivatives)
        block_weight = equalizing_weight(probe_data_block_norms(order, y_taylor))

    Taylor coordinates widen the spread across slots by up to ``n!`` against derivatives, so an equalizing weight's
    relative floor depends on the coordinates; rescale the direction first, then equalize.

    **The data are one array per mode**, a tuple or a list of ``d`` arrays ``F + W + C + (N_i,)``, and so are the
    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, and the frontend's ``PackedVectors``
    is told its ``.unpack()``: prepare the data ragged, then pack. Each array leads with ``F`` exactly and ends with its mode's
    edge; the validation data have the data's modes and widths, and samples of their own. The block weight returned is a new
    array, in the block weight's floating precision, or with none given in the lowest floating precision of the data
    (the default float for integer data). The result is on jax if any array given is a jax array. With nothing to
    apply to the data (no jets), the data and the validation data returned may be the input itself or a view of it;
    copy before writing into them.

    Parameters
    ----------
    order: tuple of int
        The jet shape. With no jets, ``()``, there is nothing to convert and the block weight returned is ones,
        ``shape=(d,)``.
    y: tuple or list of NDArray
        The data, as derivatives: ``len=d``, ``elm_shape=F+W+C+(Ni,)``.
    block_weight: NDArray or None
        Chosen for the derivative residuals: ``shape=(d,)+F``. ``None`` is ones on the derivatives.
    validation: tuple or list of NDArray, or None
        Validation data, as derivatives, in the form of ``y``: ``len=d``, each leading with ``F``.

    Returns
    -------
    y_taylor: tuple of NDArray
        The data in Taylor coefficients, one array per mode.
    block_weight_taylor: NDArray
        The block weight on Taylor coefficient residuals, ``shape=(d,)+F``.
    validation_taylor: tuple of NDArray, or None
        The validation data in Taylor coefficients, or ``None`` if none were given.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, ``y`` or ``validation`` is a single array, or the block weight is a
        tuple or a list.
    ValueError
        If a jet shape entry is negative, an array of ``y`` or ``validation`` does not lead with ``F``, ``validation``
        has another count of arrays or other widths than ``y``, or the block weight is not of shape ``(d,) + F``.

    See Also
    --------
    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    probe_derivatives_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> np.random.seed(0)
    >>> y_derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]          # d = 2, F = (4,), W = (5,)
    >>> y, block, validation = jets.prepare_probe_derivative_data((3,), y_derivatives)
    >>> print([y_i.shape for y_i in y], block.tolist(), validation)
    [(4, 5, 6), (4, 5, 7)] [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables.
    """
    s = match_types(prepare_probe_derivative_data, locals(),
                    given={'F': packing._box(order, 'prepare_probe_derivative_data')},
                    notes=_rules(_ragged_notes(y=y, validation=validation), 'probe', 'y', 'validation'))
    _require_modes(s['d'], 'prepare_probe_derivative_data', 'y')
    return _prepare_derivative_data('probe', tuple(n - 1 for n in s['F']), y, block_weight, validation)



def prepare_apply_derivative_data(
        order: Tuple[int, ...],  # the jet shape; F = tuple(n+1 for n in order)

        y:             Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+X')],                     # derivatives
        block_weight:  Optional[Annotated[NDArray, Spec(shape='F')]] = None,                                # None: ones
        validation:    Optional[Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+X_v')]] = None,
) -> Tuple[
    Annotated[NDArray, Spec(name='y', space='Y*', shape='F+X')],
    Annotated[NDArray, Spec(name='block_weight', shape='F')],
    Optional[Annotated[NDArray, Spec(name='validation', space='Y*', shape='F+X_v')]],
]:  # in Taylor coordinates; the block weight k! b, or the k! table
    """Prepare apply derivative data for a fit: the data, the validation data and the block weight, in one call.

    As :py:func:`prepare_probe_derivative_data`, for the apply kind: the data and the validation data are one array
    ``F + W + C`` each (a tuple or a list raises a ``TypeError``), and the block weight is one number per slot,
    ``shape=F``. With ``block_weight=None`` the block weight returned is the ``k_1! ... k_m!`` table, ``shape=F``
    (``()`` with no jets: a 0-d array of one). A full weight is not an argument: a full weight chosen for the derivative
    residuals is passed as it is. The recipe for a weight computed from the data, the precision of the block weight
    returned, what raises and what comes back as given with no jets are :py:func:`prepare_probe_derivative_data`'s,
    for one array.

    Parameters
    ----------
    order: tuple of int
        The jet shape. With no jets, ``()``, there is nothing to convert and the block weight returned is one.
    y: NDArray
        The data, as derivatives: ``shape=F+W+C``.
    block_weight: NDArray or None
        Chosen for the derivative residuals: ``shape=F``. ``None`` is ones on the derivatives.
    validation: NDArray or None
        Validation data, as derivatives, leading with ``F``.

    Returns
    -------
    y_taylor: NDArray
        The data in Taylor coefficients.
    block_weight_taylor: NDArray
        The block weight on Taylor coefficient residuals, ``shape=F``.
    validation_taylor: NDArray or None
        The validation data in Taylor coefficients, or ``None`` if none were given.

    Raises
    ------
    TypeError
        If ``order`` is not a tuple of integers, or ``y``, ``validation`` or the block weight is a tuple or a list.
    ValueError
        If a jet shape entry is negative, ``y`` or ``validation`` does not lead with ``F``, or the block weight is not
        of shape ``F``.

    See Also
    --------
    prepare_probe_derivative_data
    derivative_block_weight_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.sampling.jets as jets
    >>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])            # F + W = (4,) + (1,)
    >>> y, block, validation = jets.prepare_apply_derivative_data((3,), y_derivatives)
    >>> print(y[:, 0].tolist(), block.tolist(), validation)
    [1.0, 1.0, 1.0, 1.0] [1.0, 1.0, 2.0, 6.0] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables, and the probe kind.
    """
    s = match_types(prepare_apply_derivative_data, locals(),
                    given={'F': packing._box(order, 'prepare_apply_derivative_data')},
                    notes=_rules(_one_array_notes('prepare_apply_derivative_data', y=y, validation=validation),
                                 'apply', 'y', 'validation'))
    return _prepare_derivative_data('apply', tuple(n - 1 for n in s['F']), y, block_weight, validation)



#############################################
########    The input jets    ###############
#############################################

def _affine_jet_of_one_array(
        w:           NDArray,            # the point: shape=X
        directions:  Sequence[NDArray],  # m of them, each shape=X
        axis:        int,                # where the m jet axes go
        xnp,
) -> NDArray:                                   # shape=X[:axis]+(2,)*m+X[axis:]
    m = len(directions)
    dtype = xnp.result_type(w, *directions)
    zero = xnp.zeros(w.shape, dtype=dtype)      # zeros made, not 0 * w: a slot of no term is exactly zero
    slots = []
    for k in itertools.product(range(2), repeat=m):                 # the multi-indices of the box, row-major
        slots.append(w if sum(k) == 0 else (directions[k.index(1)] if sum(k) == 1 else zero))
    stacked = xnp.stack([xnp.asarray(slot, dtype=dtype) for slot in slots], axis=axis)
    return xnp.reshape(stacked, w.shape[:axis] + (2,) * m + w.shape[axis:])


def affine_jet(
        ww:           Annotated[RaggedOrUniform, Spec(len='d', elm_shape='X[i]')],  # W+(N[i],); or packed
        *directions:  RaggedOrUniform,                                              # p_1 ... p_m: ww's form and shapes
) -> Annotated[RaggedOrUniform, Spec(len='d', elm_shape='P+X[i]')]:  # input jets; P = (2,)*m, after the modes
    """The input jet of the point ``ww`` moved along ``m`` directions: ``w + s_1 p_1 + ... + s_m p_m``.

    A sampling function with a jet shape ``order`` takes input jets: per mode an array whose ``m = len(order)``
    leading jet axes hold the Taylor coefficients of the input vector as a polynomial in ``s_1 ... s_m``. The input
    of degree at most one in each variable, ``w + s_1 p_1 + ... + s_m p_m``, has two slots per jet axis: slot
    ``(0, ..., 0)`` is ``w``, slot ``e_j`` (one in axis ``j``, zero elsewhere) is ``p_j``, and every other slot is
    zero (with two directions, slot ``(1, 1)``, the coefficient of ``s_1 s_2``). The line ``w + s p`` is
    ``affine_jet(ww, pp)``, of jet sizes ``(2,)``, used with a jet shape ``(n,)``. An input jet of another kind (a
    curve, with more slots) is built directly; nothing else is needed.

    It returns the form it is given: for a tuple or a list, a tuple, one array per mode; for vectors packed for the
    uniform layout, one array ``(d,) + W + (N,)``, the packed array ``(d,) + (2,) * m + W + (N,)``. With no
    direction it returns ``ww``'s arrays as they are (``m = 0``: no jets): a tuple of them, or the packed array
    itself. The dtype is the one the point and the directions promote to. It checks only what it needs to stack: the arrays
    of ``ww`` have one number of axes, and each direction has the form and the shapes of ``ww``.

    It holds no masks: it computes on the padded slots like any others.

    Parameters
    ----------
    ww: RaggedOrUniform
        The point. len=d, elm_shape=W+(Ni,); or packed, shape=(d,)+W+(N,)
    *directions: RaggedOrUniform
        The directions ``p_1 ... p_m``, each of the form and the shapes of ``ww``.

    Returns
    -------
    RaggedOrUniform
        The input jet. len=d, elm_shape=(2,)*m+W+(Ni,); or packed, shape=(d,)+(2,)*m+W+(N,)

    Raises
    ------
    TypeError
        If a direction is not in the form of ``ww`` (a sequence where ``ww`` is one array, or the reverse), or a mode
        of ``ww`` or of a direction is neither an array nor a number (a number is a 0-d array).
    ValueError
        If a direction has another number of arrays than ``ww``, or another shape in some mode.

    See Also
    --------
    index_to_one_hot
    t3toolbox.backend.sampling.probing.dense_probe

    Examples
    --------
    A line in one variable: two slots, the point and the direction.

    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> ww = [np.random.randn(5, N) for N in (3, 4)]          # d = 2, W = (5,)
    >>> pp = [np.random.randn(5, N) for N in (3, 4)]
    >>> line = affine_jet(ww, pp)
    >>> print([x.shape for x in line])                        # (2,) + W + (Ni,)
    [(2, 5, 3), (2, 5, 4)]
    >>> print(bool(np.array_equal(line[1][0], ww[1])), bool(np.array_equal(line[1][1], pp[1])))
    True True

    Two directions: jet sizes ``(2, 2)``, and the slot of ``s_1 s_2`` is zero.

    >>> qq = [np.random.randn(5, N) for N in (3, 4)]
    >>> plane = affine_jet(ww, pp, qq)
    >>> print(plane[0].shape)
    (2, 2, 5, 3)
    >>> print(bool(np.array_equal(plane[0][0, 1], qq[0])), bool(np.all(plane[0][1, 1] == 0)))
    True True

    Packed vectors give a packed jet, the jet axes after the mode axis:

    >>> packed = np.stack([np.random.randn(5, 3) for _ in range(2)])     # (d,) + W + (N,)
    >>> print(affine_jet(packed, packed).shape)
    (2, 2, 5, 3)
    """
    s = match_types(affine_jet, locals(),
                    notes=_either_form_notes(ww=ww, **{'directions[%d]' % j: p for j, p in enumerate(directions)}),
                    **{'directions[%d]' % j: (p, _DIRECTION) for j, p in enumerate(directions)})
    m = len(directions)
    if m == 0:
        return ww if s['form'] == 'uniform' else tuple(ww)
    xnp, _, _ = get_backend(True, tree_contains_jax((ww, directions)))
    if s['form'] == 'uniform':
        return _affine_jet_of_one_array(ww, directions, 1, xnp)
    array = lambda a: a if is_ndarray(a) else np.asarray(a)                 # a number: a 0-d array
    return tuple(_affine_jet_of_one_array(array(ww[i]), [array(p[i]) for p in directions], 0, xnp)
                 for i in range(s['d']))



def index_to_one_hot(
        index: Annotated[
            Sequence[Union[NDArray, int, Sequence]], Spec(space='index^d', tags='int', len='d', elm_shape='W')
        ],  # a member an integer array, an integer or a nested list of integers
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
) -> Annotated[Tuple[NDArray, ...], Spec(name='e_index', space='V_i', len='d', elm_shape='W+(N[i],)')]:  # default float
    """The one-hot vectors of a grid point: ``e_index[i]`` in each mode ``i``.

    ``entries`` at ``index`` is ``apply`` at these vectors. The entries kind has no jets; the jets of a tensor
    along a curve of input vectors that starts at the grid point are the apply kind's at an input jet whose slot
    ``0`` is these vectors, for example ``affine_jet(index_to_one_hot(index, shape), pp)`` for the line
    ``e_index + s pp``. It is also the sample of a tensor with some discrete modes beside continuous ones. The index is
    a tuple or a list of ``d`` members (a tuple of them is numpy's multi-index): one array of shape ``(d,) + W`` is
    refused, ``tuple(index)`` makes it one.

    The vectors are numpy when every member is numpy (or a Python integer or list), and jax when a member is or holds a
    jax array (a traced one, or a list of traced scalars, included), in the library's default floating dtype (float64 on
    numpy; on jax float32 unless x64 is on); there is no ``dtype`` argument, and the sampling functions lower it to the
    cores' precision. Index semantics are numpy's indexing, as in :py:func:`~t3toolbox.backend.sampling.entries.dense_entries`:
    an index in ``[-N_i, 0)`` wraps, and a numpy index outside ``[-N_i, N_i)`` raises an ``IndexError``. A jax index (a
    traced one included) cannot be checked, and an out-of-range one gives a zero vector.

    Parameters
    ----------
    index: Sequence[NDArray]
        The grid points as numpy's multi-index: ``d`` integer arrays of one shape ``W`` (a member may be a Python
        integer or a list), ``index[i]`` the coordinates in mode ``i``. len=d, elm_shape=W
    shape: Sequence[int]
        The mode sizes ``N_i``. len=d

    Returns
    -------
    Tuple[NDArray, ...]
        The one-hot vectors. len=d, elm_shape=W+(Ni,)

    Raises
    ------
    TypeError
        If ``index`` is one array (of shape ``(d,) + W``: pass ``tuple(index)``) or not a tuple or a list.
    ValueError
        If ``index`` has not one member per mode, a member is not of an integer dtype (a bool included), or the members'
        shapes differ.
    IndexError
        If ``index`` is numpy and an index of mode ``i`` is outside ``[-N_i, N_i)``.

    See Also
    --------
    affine_jet
    t3toolbox.backend.sampling.entries.dense_entries

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.sampling.jets import index_to_one_hot
    >>> index = ([0, 2], [1, -1])                             # d = 2 arrays, each of shape W = (2,)
    >>> e = index_to_one_hot(index, (3, 4))
    >>> print([x.shape for x in e], e[0].dtype)
    [(2, 3), (2, 4)] float64
    >>> print(e[0].tolist(), e[1].tolist())
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    An index outside the grid has no one-hot vector (structural gotcha):

    >>> index_to_one_hot(([0, 3], [1, 0]), (3, 4))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    IndexError: index_to_one_hot: mode 0 has the index or indices [3], outside [-3, 3)
    """
    s = match_types(index_to_one_hot, locals(), notes=packing._index_notes(index))
    index = packing._require_index_members(index, 'index_to_one_hot: ')    # as arrays
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    if not use_jax:                             # a concrete numpy index: checked as numpy's indexing checks it
        for i, N in enumerate(s['N']):
            outside = (index[i] < -N) | (index[i] >= N)
            if outside.any():
                raise IndexError('index_to_one_hot: mode %d has the index or indices %s, outside [%d, %d)'
                                 % (i, sorted(set(index[i][outside].tolist()))[:5], -N, N))
    default_float = xnp.zeros(()).dtype
    vectors = []
    for i, N in enumerate(s['N']):
        index_i = xnp.where(index[i] < 0, index[i] + N, index[i])
        vectors.append((index_i[..., None] == xnp.arange(N)).astype(default_float))
    return tuple(vectors)

