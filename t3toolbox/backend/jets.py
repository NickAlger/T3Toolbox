# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Jets of the sampling outputs: the dual jet, derivative data, the input jets, and the checkers of a sample, its data
and its weight.

A **jet** here is what a sampling function returns with a jet shape ``order = (n_1, ..., n_m)``: the Taylor
coefficients of its output as a polynomial in the jet variables ``s_1 ... s_m``, on the box ``F = (n_1 + 1, ...,
n_m + 1)``, the coefficient of ``s_1^k_1 ... s_m^k_m`` at the multi-index ``k`` of ``m`` leading jet axes. With no
jets, ``order = ()``, there are no jet axes, ``F = ()``. The jet shape is a tuple, always: an integer is not one and
raises. An object "of the type of ``z``" is one output of a sampling kind: for ``'probe'`` a ``len=d`` tuple or list,
one array of shape ``F + W + C + (Ni,)`` per mode; for ``'apply'`` one array of shape ``F + W + C``; for
``'entries'``, which has no jets, one array of shape ``W + C`` (``C`` the model's stack of base points, ``()`` for an
unstacked model). The data ``y`` of a fit, the residual ``r = z - y`` and the full weight follow that type.

**The kind is in the name** of each function of the two weights whose computation, or the check of its arguments,
depends on it: the data metrics, the dual-jet converters and the preparation of derivative data are ``probe_*`` and
``apply_*`` functions (and :py:func:`entries_data_metric`); the other functions that depend on it still take ``kind``
(below). A ``probe_*`` function takes one array per mode, a tuple or a list, and returns a tuple; a single array (probe
values packed for the uniform layout) raises a ``TypeError`` naming
:py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`, except in :py:func:`probe_data_metric`, which also takes
one packed array, ``(d,) + F + ... + (N,)``, and returns that form. An ``apply_*`` function takes one array whose
leading axes are the jet axes. The entries kind has data and no jets: it has a metric and no converter.

**``kind`` says which type an object is of**, in every function that takes it; the object itself is never
looked at to decide it. For ``'probe'`` the functions that compute (:py:func:`derivatives_to_taylor`,
:py:func:`taylor_to_derivatives`,
:py:func:`prepare_derivative_data`) go over the modes along the first axis of the object and return a tuple, one
array per mode. So a tuple, a list, and an array packed for the uniform layout, ``(d,) + F + W + ... + (N,)``,
are all taken mode by mode, and the packed array gives what ``tuple(packed)`` gives (``xnp.stack`` packs the
result again). For ``'apply'`` and ``'entries'`` the object is one array whose leading axes are the jet axes. An
object of the other type than ``kind`` says is not guarded against: a tuple given with ``kind='apply'`` is made
into one array, which fails where the modes differ in size and otherwise reads the mode axis as a jet axis. The
entries kind takes ``order = ()`` only (its sample, an integer index, cannot carry jets): any other jet shape
raises, and with ``()`` these functions return its data as they are.

Five groups of functions:

- **The data metric** ``M: Y* -> Y``, ``gamma * block_weight**2 * full_weight**2 * r``: what a transpose is applied
  to for the gradient of a weighted fit. :py:func:`probe_data_metric`, :py:func:`apply_data_metric`,
  :py:func:`entries_data_metric`; :py:func:`data_metric` is the metric of the batch's one weight (below).
- **The dual jet,** the engine's form of an element of ``Y``: the data metric at ``gamma = 1``, then the turn, a
  flip of every jet axis (:py:func:`probe_jet_to_dual_jet`, :py:func:`apply_jet_to_dual_jet`), and its inverse
  (:py:func:`probe_dual_jet_to_jet`, :py:func:`apply_dual_jet_to_jet`). They are for the engine's ``w_tilde`` and
  its held tilde variables, never for a transpose. The entries kind has nothing to turn: its dual jet is
  :py:func:`entries_data_metric` with no scale.
- **Derivative data.** The library works in Taylor coefficients, everywhere. A user whose data are derivatives
  converts them before fitting: :py:func:`derivatives_to_taylor`, :py:func:`taylor_to_derivatives`,
  :py:func:`derivative_block_weight_to_taylor`, and :py:func:`prepare_probe_derivative_data` /
  :py:func:`prepare_apply_derivative_data`, which do the data, the validation data and the block weight in one
  call. The mixed derivative ``d^k / ds^k`` of ``s^k`` is ``k_1! ... k_m!``, the factor of slot ``k``. No fitting
  function, oracle or sampling method has a keyword for derivative data.
- **The input jets.** A sampling function with a jet shape takes input jets, the Taylor coefficients of its input
  vectors as polynomials in the jet variables. :py:func:`affine_jet` makes the input jet of a point moved along
  directions, ``w + s_1 p_1 + ... + s_m p_m`` (the line ``w + s p`` with one), and :py:func:`index_to_one_hot` the
  one-hot vectors of a grid point, the apply kind's sample of an entry.
- **Checkers.** :py:func:`check_sample`, :py:func:`check_data` and :py:func:`check_weight` raise a ``ValueError``
  that names what is wrong with the form or the shape of a sample, its data or its weight. They are checkers, not
  guarantees: no backend function calls them but :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`,
  itself a checker. A backend function given a wrong shape computes a wrong answer or fails deep inside; call the
  checker first if you want the error. Shapes are static, so every checker also runs under ``jax.jit``.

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

**The batch's one weight.** A :py:class:`~t3toolbox.backend.fitting.LeastSquaresBatch` carries one weight, of the type
of ``z`` with each axis 1 or ``z``'s size, which the oracle passes to the engine as the full weight (so a size-1 mode,
jet or edge axis is refused there). The functions of that weight are :py:func:`data_metric` (its metric,
``gamma * weight**2 * r`` elementwise, with no ``kind``) and, taking ``kind``, :py:func:`blocks_to_weight` (a weight
from one value per block), :py:func:`derivative_weight_to_taylor_weight`, :py:func:`prepare_derivative_data` and
:py:func:`check_weight`. **Until the batch takes the two weights, a block weight reaches a fit only as that one
weight**: placed by :py:func:`blocks_to_weight` for the apply and entries kinds, and written out to ``z``'s shape for
probe (``blocks_to_weight``'s probe weight has an edge of 1, which the engine refuses).

**The data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted once, at the
boundary, data and block weight together (:py:func:`prepare_probe_derivative_data`,
:py:func:`prepare_apply_derivative_data`); a weight computed from the data is computed after the data are converted
(the recipe is in :py:func:`prepare_probe_derivative_data`).

Examples
--------
Derivative data. The example uses the apply kind with one jet variable, whose data have the shape ``F + W``.

>>> import numpy as np
>>> import t3toolbox.backend.jets as jets
>>> order = (3,)

The derivatives of ``1 / (1 - s)`` at ``s = 0`` are ``0!, 1!, 2!, 3!``. Its Taylor coefficients are all 1.

>>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])              # shape F + W, with W = (1,)
>>> print(jets.derivatives_to_taylor('apply', order, y_derivatives)[:, 0].tolist())
[1.0, 1.0, 1.0, 1.0]
>>> y_back = jets.taylor_to_derivatives('apply', order, jets.derivatives_to_taylor('apply', order, y_derivatives))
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
>>> in_derivatives = objective(block_derivatives, jets.taylor_to_derivatives('apply', order, z), y_derivatives)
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
import typing as typ

import numpy as np

import t3toolbox.backend.contractions as contractions
from t3toolbox.backend.common import *

__all__ = [
    # The data metric
    'probe_data_metric',
    'apply_data_metric',
    'entries_data_metric',
    'data_metric',
    'blocks_to_weight',
    # The dual jet
    'probe_jet_to_dual_jet',
    'apply_jet_to_dual_jet',
    'probe_dual_jet_to_jet',
    'apply_dual_jet_to_jet',
    # Derivative data
    'derivatives_to_taylor',
    'taylor_to_derivatives',
    'derivative_block_weight_to_taylor',
    'prepare_probe_derivative_data',
    'prepare_apply_derivative_data',
    'derivative_weight_to_taylor_weight',
    'prepare_derivative_data',
    # The input jets
    'affine_jet',
    'index_to_one_hot',
    # The checkers of a sample, its data and its weight
    'check_sample',
    'check_data',
    'check_weight',
]

_KINDS = ('probe', 'apply', 'entries')


#########################################
########    Private helpers    ##########
#########################################

def _require_kind(kind: str) -> None:
    if kind not in _KINDS:
        raise ValueError("unknown sampling kind %r: expected 'probe', 'apply' or 'entries'" % (kind,))


def _kind_and_order(
        kind:   str,
        order:  typ.Any,                # the jet shape as given
        name:   str,                    # the public function, for the messages
) -> typ.Tuple[int, ...]:               # the jet shape, read: a tuple of Python ints
    '''The kind checked, and the jet shape read by the library's one reader (``contractions._read_order``: a tuple
    only, of nonnegative integers). The entries kind has no jets: any jet shape but ``()`` raises.'''
    _require_kind(kind)
    order = contractions._read_order(order, name)
    if kind == 'entries' and order != ():
        raise ValueError("%s: the entries kind has no jets: its order is (), got %r" % (name, order))
    return order


def _lowest_precision_dtype(
        xnp,                        # numpy or jax.numpy: the module the result will be made in
        *arrays: typ.Any,
) -> typ.Optional[np.dtype]:
    '''The floating dtype of lowest precision among ``arrays`` (the absorbing rule: a result is no more precise
    than its inputs), or None if none of them is a floating array. Objects without a dtype do not count. On jax
    the result is no more precise than jax's own floating dtype either (float32 unless x64 is on), so a numpy
    float64 array that meets a jax array is never asked of jax in a dtype jax does not have.'''
    dtypes = [np.dtype(a.dtype) for a in arrays
              if hasattr(a, 'dtype') and np.issubdtype(np.dtype(a.dtype), np.floating)]
    if dtypes and xnp is not np:
        dtypes.append(np.dtype(xnp.result_type(float)))
    return min(dtypes, key=lambda dtype: dtype.itemsize) if dtypes else None


def _arrays(kind: str, value: typ.Any) -> typ.List[typ.Any]:
    '''The arrays of an object of the type of ``z``, as ``kind`` says: for ``'probe'`` one per mode, taken along
    the first axis of the object (the elements of a tuple or a list, or the slices of a packed array); for
    ``'apply'`` and ``'entries'`` the object itself, one array.'''
    return [value[i] for i in range(len(value))] if kind == 'probe' else [value]


def _of_type_of_z(kind: str, arrays: typ.List[typ.Any]) -> typ.Any:
    '''The inverse of :py:func:`_arrays`: a tuple, one array per mode, for ``'probe'``; the one array otherwise.'''
    return tuple(arrays) if kind == 'probe' else arrays[0]


def _factorials(
        order:  typ.Tuple[int, ...],    # the jet shape
) -> np.ndarray:                        # HOST float64, shape=F: slot k holds k_1! ... k_m!
    '''The factor of slot ``k`` between a mixed derivative and a Taylor coefficient: ``d^k / ds^k`` of ``s^k`` is
    ``k_1! ... k_m!``. A 0-dimensional one with no jets.'''
    factors = np.ones(tuple(n + 1 for n in order))
    for j, n in enumerate(order):
        along_j = np.array([float(math.factorial(t)) for t in range(n + 1)])
        factors = factors * along_j.reshape((1,) * j + (n + 1,) + (1,) * (len(order) - j - 1))
    return factors


def _scale_slots(
        kind:     str,              # 'probe' | 'apply' | 'entries'
        jets:     typ.Any,          # of the type of z: probe one array F+X per mode; apply F+X; entries X
        order:    typ.Tuple[int, ...],
        divide:   bool,             # True: slot k divided by k_1! ... k_m!; False: multiplied
        xnp,                        # numpy or jax.numpy, chosen once over all the inputs of the call
) -> typ.Any:                       # of the type of z, same shapes (probe: a tuple)
    '''Slot ``k`` of the jet axes of every array divided or multiplied by ``k_1! ... k_m!``. Nothing with no jets.'''
    out = []
    for jet_FX in _arrays(kind, jets):
        jet_FX = xnp.asarray(jet_FX)
        if order:
            factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, jet_FX))
            factors_F = factors_F.reshape(factors_F.shape + (1,) * (jet_FX.ndim - len(order)))
            jet_FX = xnp.asarray(jet_FX / factors_F if divide else jet_FX * factors_F)
        out.append(jet_FX)
    return _of_type_of_z(kind, out)


def _taylor_weight(
        weight:  typ.Any,           # one array of a weight of the type of z: jet axes after `lead` axes, each 1 or F's
        order:   typ.Tuple[int, ...],
        lead:    int,               # 1 for a mode-leading probe array, else 0
        xnp,
) -> NDArray:                       # slot k of the jet axes multiplied by k_1! ... k_m!; a size-1 jet axis comes back full
    weight_X = xnp.asarray(weight)
    if not order:
        return weight_X
    m = len(order)
    if weight_X.ndim < lead + m:
        raise ValueError('derivative_weight_to_taylor_weight: a weight of rank %d has no %d jet axes after its %d '
                         'leading axes; it is of the type of z, its jet axes first (after the mode axis of a '
                         'mode-leading probe array)' % (weight_X.ndim, m, lead))
    factors_F = xnp.asarray(_factorials(order), dtype=_lowest_precision_dtype(xnp, weight_X))
    return weight_X * factors_F.reshape((1,) * lead + factors_F.shape + (1,) * (weight_X.ndim - lead - m))


def _taylor_block_weight(
        block_weight:  typ.Any,             # a block table: (d,)+F or F, checked by the caller
        order:         typ.Tuple[int, ...],
        lead:          int,                 # 1 for a probe table (its mode axis first), else 0
        xnp,
) -> NDArray:                               # a new array: slot k times k_1! ... k_m!; with no jets a copy
    '''The Taylor block weight of a block table chosen for derivative residuals: a new array in the table's floating
    precision (the default float for an integer table), also with no jets, so that a caller who writes into it (a
    zero on a block) never writes into its own table. With jets, :py:func:`_taylor_weight` on that copy.'''
    dtype = _lowest_precision_dtype(xnp, block_weight)
    if dtype is None:
        dtype = np.dtype(xnp.result_type(float))
    table = xnp.array(block_weight, dtype=dtype)            # a copy, on numpy and on jax
    return _taylor_weight(table, order, lead, xnp) if order else table


def _flipped(
        array_FX:  NDArray,         # m leading jet axes
        m:         int,
) -> NDArray:                       # every jet axis flipped: slot k and slot order - k change places
    return array_FX[(slice(None, None, -1),) * m]


def _mode_weights(
        kind:    str,                       # 'probe' | 'apply' | 'entries'
        weight:  typ.Optional[typ.Any],     # omega, of the type of z: probe len=d or a mode-leading array; else one array
        d:       int,                       # the number of arrays of the value it weighs (the modes for probe, else 1)
        name:    str,                       # the public function, for the messages
) -> typ.List[typ.Optional[typ.Any]]:       # one weight array (or None) per array of the value
    '''The weight's array for each array of a value of the type of ``z``, read as :py:func:`data_metric` reads a ragged
    pair: for ``'probe'`` a tuple or a list of exactly ``d`` arrays, or one array whose first axis is the mode, of
    length exactly ``d`` (a mode axis of 1 is not broadcast); for ``'apply'`` and ``'entries'`` one array.'''
    if weight is None:
        return [None] * d
    if kind != 'probe':
        if isinstance(weight, (tuple, list)):
            raise ValueError('%s: the weight of the %s kind is one array, of the type of z; got a %s'
                             % (name, kind, type(weight).__name__))
        return [weight]
    if isinstance(weight, (tuple, list)):
        if len(weight) != d:
            raise ValueError('%s: the value has %d arrays (modes) but the weight has %d' % (name, d, len(weight)))
        return list(weight)
    if np.ndim(weight) < 1 or np.shape(weight)[0] != d:
        raise ValueError('%s: a weight of the probe kind given as one array has the modes along its first axis, '
                         'exactly %d of them (a mode axis of 1 is not broadcast), got shape %s'
                         % (name, d, tuple(np.shape(weight))))
    return [weight[i] for i in range(d)]


_BLOCKS = {'probe': 'a mode at a slot', 'apply': 'a slot', 'entries': 'all of the data'}


def _read_scale(
        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],
        name:             str,              # the public function, for the message
) -> None:
    '''The minibatch scale is one number, a scalar or a 0-d array: a ``ValueError`` otherwise.'''
    if minibatch_scale is not None and np.ndim(minibatch_scale) != 0:
        raise ValueError('%s: the minibatch scale is one number (a scalar or a 0-d array), got shape %s; a weight per '
                         'sample or per stack element belongs in the full weight' % (name, np.shape(minibatch_scale)))


def _read_block_weight(
        block_weight:  typ.Optional[typ.Union[NDArray, float]],
        expected:      typ.Tuple[int, ...],     # the block shape: probe (d,)+F; apply F; entries ()
        kind:          str,
        order:         typ.Tuple[int, ...],     # read
        name:          str,                     # the public function, for the message
) -> None:
    '''The block weight is one array of exactly the block shape: a ``TypeError`` for a tuple or a list, a
    ``ValueError`` for another shape. ``None`` passes.'''
    if block_weight is None:
        return
    if isinstance(block_weight, (tuple, list)):
        raise TypeError('%s: the block weight is one array of the block shape %s (a number for entries), the same on '
                        'both layouts, never a tuple or a list; got a %s'
                        % (name, expected, type(block_weight).__name__))
    got = tuple(np.shape(block_weight))
    if got != tuple(expected):
        where = '' if kind == 'entries' else ' at the jet shape %s' % (order,)       # the entries kind has no jets
        raise ValueError('%s: the block weight has shape %s; the block weight of the %s kind%s has exactly the block '
                         'shape %s (a block is %s)' % (name, got, kind, where, tuple(expected), _BLOCKS[kind]))


def _read_jet_axes(
        array:  typ.Any,
        F:      typ.Tuple[int, ...],        # the box
        lead:   int,                        # 1 for a packed probe array (the mode axis first), else 0
        edge:   int,                        # 1 for a probe array (the mode edge last), else 0
        name:   str,                        # the public function, for the message
        what:   str,                        # which array, for the message
) -> None:
    '''An array of a data-space object leads (after the mode axis of a packed one) with the jet axes ``F`` exactly,
    and has room for the edge after them: a ``ValueError`` otherwise. Its own ``F`` is checked whatever the weights:
    the block weight, left-aligned, would broadcast a size-1 slot axis into a larger result.'''
    shape = tuple(np.shape(array))
    if len(shape) < lead + len(F) + edge or shape[lead:lead + len(F)] != F:
        raise ValueError('%s: %s has shape %s; it leads with %sthe jet axes F = %s exactly%s'
                         % (name, what, shape, 'the mode axis, then ' if lead else '', F,
                            ', then has a mode edge' if edge else ''))


def _read_full_weight(
        r_X:         typ.Any,               # one array of r
        full_X:      typ.Any,               # its full weight
        exact_lead:  int,                   # the leading axes that are exact: the jet axes (after a packed mode axis)
        edge:        bool,                  # True: the last axis (the mode edge) is exact too
        name:        str,                   # the public function, for the message
        where:       str,                   # which mode, for the message
) -> None:
    '''The full weight of one array: ``r``'s rank, the leading ``exact_lead`` axes and (probe) the edge exact, each
    axis between them 1 or ``r``'s size (the function is not told which of them are ``W``, ``K`` or ``C``).'''
    r_shape, full_shape = tuple(np.shape(r_X)), tuple(np.shape(full_X))
    if len(full_shape) != len(r_shape) or any(
            a != b and (k < exact_lead or (edge and k == len(r_shape) - 1) or a != 1)
            for k, (a, b) in enumerate(zip(full_shape, r_shape))):
        if edge:                                            # probe: packed (no mode named), or one mode's array
            exact = 'the mode axis, the jet axes and the edge' if not where else 'the jet axes and the edge'
        else:                                               # apply; entries has no jets, so nothing but the rank
            exact = 'the jet axes' if exact_lead else ''
        raise ValueError('%s: the full weight%s has shape %s, against %s: it has their rank, %s' % (
            name, where, full_shape, r_shape, ('%s exact, and each axis between them 1 or their size' % exact) if exact
            else 'and each axis 1 or their size'))


def _probe_pairs(
        order:          typ.Any,            # the jet shape as given
        r:              typ.Any,            # probe: len=d, or packed (d,)+F+...+(N,)
        block_weight:   typ.Optional[NDArray],
        full_weight:    typ.Any,            # in r's form, or None
        name:           str,                # the public function, for the messages
        ragged_only:    bool,               # True: a single array is refused (a TypeError naming unpack_vectors)
        what:           str,                # r's role, for the messages
) -> typ.Tuple[typ.Tuple[int, ...], typ.List[typ.Tuple[typ.Any, typ.Any, typ.Any]], bool]:   # order, (array, block
                                                                                            #   part, full part), ragged
    '''The structural checks of the probe metric and its converters (the design note's §4.4 and §4.5), and the
    arrays they pair: mode ``i`` with ``block_weight[i]`` and ``full_weight[i]`` for a tuple or a list, the packed
    array with the whole table and the packed full weight.'''
    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    unpack = ('a single array (packed for the uniform layout) is refused: unpack it with '
              'ut3_operations.unpack_vectors(packed, mode_sizes)')
    if isinstance(r, (tuple, list)):
        d = len(r)
        if d == 0:
            raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(r).__name__))
        for i, r_X in enumerate(r):
            _read_jet_axes(r_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        _read_block_weight(block_weight, (d,) + F, 'probe', order, name)
        if full_weight is not None:
            if not isinstance(full_weight, (tuple, list)):
                raise TypeError('%s: the full weight is in the form of %s, a tuple or a list of d = %d arrays; %s'
                                % (name, what, d, unpack if ragged_only else 'pack both, or neither'))
            if len(full_weight) != d:
                raise ValueError('%s: %s has %d arrays (modes) but the full weight has %d'
                                 % (name, what, d, len(full_weight)))
            for i in range(d):
                _read_full_weight(r[i], full_weight[i], m, True, name, ' (mode %d)' % i)
        return order, [(r[i], None if block_weight is None else block_weight[i],
                        None if full_weight is None else full_weight[i]) for i in range(d)], True
    if ragged_only:
        raise TypeError('%s: %s is one array per mode, a tuple or a list of d; %s' % (name, what, unpack))
    _read_jet_axes(r, F, 1, 1, name, what)
    _read_block_weight(block_weight, (int(np.shape(r)[0]),) + F, 'probe', order, name)
    if full_weight is not None:
        if isinstance(full_weight, (tuple, list)):
            raise TypeError('%s: the full weight is in the form of %s, one packed array; got a %s (pack both, or '
                            'neither)' % (name, what, type(full_weight).__name__))
        _read_full_weight(r, full_weight, 1 + m, True, name, '')
    return order, [(r, block_weight, full_weight)], False


def _apply_pair(
        kind:           str,                # 'apply' | 'entries': for the block shape and the messages
        order:          typ.Any,            # the jet shape as given; entries: ()
        r:              typ.Any,            # one array: apply F+W+[K]+C; entries W+[K]+C
        block_weight:   typ.Optional[typ.Union[NDArray, float]],
        full_weight:    typ.Optional[NDArray],
        name:           str,                # the public function, for the messages
        what:           str,                # r's role, for the messages
) -> typ.Tuple[int, ...]:                   # the jet shape, read
    '''The structural checks of the apply and entries metrics and of the apply converters (the design note's §4.4
    and §4.5): one array, leading with ``F``; the block weight of shape ``F``; the full weight of its rank, ``F``
    exact, each other axis 1 or its size. A tuple or a list is a ``TypeError``.'''
    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    for role, value in ((what, r), ('the full weight', full_weight)):
        if isinstance(value, (tuple, list)):
            raise TypeError('%s: %s of the %s kind is one array, never a tuple or a list; got a %s'
                            % (name, role, kind, type(value).__name__))
    _read_jet_axes(r, F, 0, 0, name, what)
    _read_block_weight(block_weight, F, kind, order, name)
    if full_weight is not None:
        _read_full_weight(r, full_weight, m, False, name, '')
    return order


def _turned_back(
        dual_X:   typ.Any,                  # one array of a dual jet, turned
        block_X:  typ.Optional[typ.Any],    # its part of the block weight
        full_X:   typ.Optional[typ.Any],    # its full weight
        m:        int,                      # the number of jet axes
        use_jax:  bool,                     # read once, over all the inputs of the call
) -> NDArray:                               # every jet axis flipped back, divided by block_X**2 * full_X**2
    '''The inverse of the dual jet for one array: the metric's dtype rule, the turn back, then the division by the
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
        kind:          str,                 # 'probe' | 'apply'
        order:         typ.Any,             # the jet shape as given
        y:             typ.Any,             # probe len=d, elm_shape=F+W+C+(Ni,); apply F+W+C
        block_weight:  typ.Optional[NDArray],
        validation:    typ.Any,             # y's form, or None
        name:          str,                 # the public function, for the messages
) -> typ.Tuple[typ.Any, NDArray, typ.Any]:  # y and validation in Taylor coordinates, the Taylor block weight
    '''The body of :py:func:`prepare_probe_derivative_data` and :py:func:`prepare_apply_derivative_data`.'''
    order = contractions._read_order(order, name)
    F, m = tuple(n + 1 for n in order), len(order)
    for what, value in (('y', y), ('validation', validation)):
        if value is None and what == 'validation':
            continue
        if kind == 'probe':
            if not isinstance(value, (tuple, list)):
                raise TypeError('%s: %s is one array per mode, a tuple or a list of d; a single array (packed for the '
                                'uniform layout) is refused: unpack it with ut3_operations.unpack_vectors(packed, '
                                'mode_sizes)' % (name, what))
            if len(value) == 0:
                raise ValueError('%s: %s has no mode (an empty %s)' % (name, what, type(value).__name__))
            for i, value_X in enumerate(value):
                _read_jet_axes(value_X, F, 0, 1, name, '%s (mode %d)' % (what, i))
        else:
            if isinstance(value, (tuple, list)):
                raise TypeError('%s: %s of the apply kind is one array, never a tuple or a list; got a %s'
                                % (name, what, type(value).__name__))
            _read_jet_axes(value, F, 0, 0, name, what)
    if kind == 'probe' and validation is not None and len(validation) != len(y):
        raise ValueError('%s: validation has %d arrays (modes) but y has %d' % (name, len(validation), len(y)))
    d = (len(y),) if kind == 'probe' else ()
    _read_block_weight(block_weight, d + F, kind, order, name)
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block_weight, validation)))   # once, over all the inputs
    y_taylor = _scale_slots(kind, y, order, True, xnp)
    if block_weight is None:
        dtype = _lowest_precision_dtype(xnp, *_arrays(kind, y_taylor))
        dtype = np.dtype(xnp.result_type(float)) if dtype is None else dtype
        table_F = xnp.asarray(_factorials(order), dtype=dtype)
        block_taylor = table_F * xnp.ones(d + (1,) * m, dtype=dtype) if kind == 'probe' else table_F   # a new array
    else:
        block_taylor = _taylor_block_weight(block_weight, order, len(d), xnp)
    validation_taylor = None if validation is None else _scale_slots(kind, validation, order, True, xnp)
    return y_taylor, block_taylor, validation_taylor


####################################
########    The dual jet    ########
####################################

def probe_jet_to_dual_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        jet:           typ.Sequence[NDArray],   # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,)
        block_weight:  typ.Optional[NDArray],   # shape=(d,)+F exactly; None = ones

        full_weight:   typ.Optional[typ.Sequence[NDArray]],    # len=d, as probe_data_metric's; None = ones
) -> typ.Tuple[NDArray, ...]:                   # Y, turned: the metric at gamma = 1, every jet axis flipped;
                                                #   len=d, elm_shape=F+W+[K]+C+(Ni,)
    """Make a probe jet into a dual jet: the data metric at ``gamma = 1``, then the turn, a flip of every jet axis.

    **Its type is** ``Y* -> Y`` **in the engine's turned coordinates**: ``flip(probe_data_metric(order, jet, b, f,
    None))``, mode by mode. With no weights it reads as the turn alone, ``Y -> Y`` turned: an element of ``Y`` in slot
    coordinates (what :py:func:`probe_data_metric` returns) into the engine's form. **It is for**
    :py:func:`~t3toolbox.backend.sampling_variables.sampling_variables`' ``w_tilde`` **and its held tilde variables,
    never for a transpose**: a transpose takes an element of ``Y`` in slot coordinates, unturned, and turns it itself.

    A residual ``r`` is a jet, in forward order. The engine's adjoint sweeps are seeded by a dual jet, the functional
    ``a -> sum_k M[k] * r[k] * a[k]`` on jets, ``M = block_weight**2 * full_weight**2`` (``k`` a multi-index of the box
    ``F``, the sum also over the samples and the mode edge). It is stored turned,

        ``dual_jet[k] = M[order - k] * jet[order - k]``,

    so that its pairing with a jet ``a`` is the coefficient of the corner ``s_1^n_1 ... s_m^n_m`` of the product of
    the two as polynomials in ``s``: ``sum_k dual_jet[order - k] * a[k]``. The box keeps this property, which a
    truncation by total degree would not. The weights are applied before the turn: slot ``k`` of the dual jet carries
    the weights of slot ``order - k``.

    **The jet is one array per mode**, a tuple or a list of ``d``, and the result is a tuple. A single array (a jet
    packed for the uniform layout) raises a ``TypeError`` naming
    :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`: the converters work on the ragged form, and packing
    comes last. **The weights** are :py:func:`probe_data_metric`'s and are checked as it checks them: the block
    weight of shape ``(d,) + F`` exactly, row ``i`` on the jet axes of mode ``i``; the full weight a tuple or a list of
    ``d`` arrays, each of its mode's rank, ``F`` and the edge exact and each axis between them 1 or the jet's size. So
    a jet with a stack of directions ``K`` takes the block weight as it is and a full weight with an axis of 1 for
    ``K``. The dtype is :py:func:`probe_data_metric`'s. With nothing to apply (no weight, a floating jet), the result
    may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is turned, and the dual jet is the metric.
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
    One number per mode and slot; mode 1, slot 2 weighs 3, and the turn puts it at slot 0:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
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

    >>> from t3toolbox.backend.ut3_operations import pack_vectors
    >>> jets.probe_jet_to_dual_jet((2,), pack_vectors(r), block, None)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: probe_jet_to_dual_jet: the jet is one array per mode, a tuple or a list of d; a single array (packed ...
    """
    order, pairs, _ = _probe_pairs(order, jet, block_weight, full_weight, 'probe_jet_to_dual_jet', True, 'the jet')
    xnp, _, _ = get_backend(False, tree_contains_jax((jet, block_weight, full_weight)))     # once, over all the inputs
    return tuple(xnp.asarray(_flipped(_metric(jet_X, block_X, full_X, None, xnp), len(order)))
                 for jet_X, block_X, full_X in pairs)


def apply_jet_to_dual_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        jet:           NDArray,                 # Y*: shape=F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # shape=F exactly; None = ones
        full_weight:   typ.Optional[NDArray],   # as apply_data_metric's; None = ones
) -> NDArray:                                   # Y, turned: the metric at gamma = 1, every jet axis flipped;
                                                #   the jet's shape
    """Make an apply jet into a dual jet: the data metric at ``gamma = 1``, then the turn, a flip of every jet axis.

    As :py:func:`probe_jet_to_dual_jet`, for the apply kind's jet: one array ``F + W + [K] + C``, its leading axes the
    jet axes, ``dual_jet[k] = block_weight[order - k]**2 * full_weight[order - k]**2 * jet[order - k]``. The weights
    are :py:func:`apply_data_metric`'s, checked as it checks them: the block weight of shape ``F`` exactly; the full
    weight of the jet's rank, ``F`` exact and each other axis 1 or the jet's size (an axis of 1 for a stack of
    directions ``K``). A ``TypeError`` for a jet or a weight given as a tuple or a list. The entries kind has no jets,
    so nothing to turn: its dual jet is :py:func:`entries_data_metric` with no scale. With nothing to apply (no
    weight, a floating jet), the result may be the input itself or a view of it; copy before writing into it.

    Parameters
    ----------
    order: tuple of int
        The jet shape. ``()`` for no jets: nothing is turned, and the dual jet is the metric.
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
    >>> import t3toolbox.backend.jets as jets
    >>> r = np.array([[1.0], [2.0], [3.0]])
    >>> block = np.array([1.0, 2.0, 10.0])                                # F
    >>> dual = jets.apply_jet_to_dual_jet((2,), r, block, None)
    >>> print(dual[:, 0].tolist())                                      # block**2 * r is (1, 8, 300); then turned
    [300.0, 8.0, 1.0]

    The pairing with a jet ``a`` is the corner coefficient of the product, and equals the weighted inner product:

    >>> a = np.array([[0.5], [-1.0], [2.0]])
    >>> corner = sum(dual[2 - t] * a[t] for t in range(3))
    >>> print(bool(np.allclose(corner, np.sum(block[:, None] ** 2 * r * a, axis=0))))
    True

    In two jet variables the turn flips both jet axes, and the pairing is the corner ``s_1^1 s_2^2`` of the product,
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
    order = _apply_pair('apply', order, jet, block_weight, full_weight, 'apply_jet_to_dual_jet', 'the jet')
    xnp, _, _ = get_backend(False, tree_contains_jax((jet, block_weight, full_weight)))     # once, over all the inputs
    return xnp.asarray(_flipped(_metric(jet, block_weight, full_weight, None, xnp), len(order)))


def probe_dual_jet_to_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        dual_jet:      typ.Sequence[NDArray],   # Y, turned: len=d, elm_shape=F+W+[K]+C+(Ni,)
        block_weight:  typ.Optional[NDArray],   # shape=(d,)+F exactly; None = ones

        full_weight:   typ.Optional[typ.Sequence[NDArray]],    # len=d, as probe_data_metric's; None = ones
) -> typ.Tuple[NDArray, ...]:                   # Y*: every jet axis flipped back, divided by
                                                #   block_weight**2 * full_weight**2; len=d
    """Make a probe dual jet into a jet: the inverse of :py:func:`probe_jet_to_dual_jet`.

    **Its type is** ``Y -> Y*`` **from the engine's turned coordinates**, the inverse of the data metric at
    ``gamma = 1`` after the turn back; with no weights it is the turn back alone, the engine's form of an element of
    ``Y`` into slot coordinates. Like :py:func:`probe_jet_to_dual_jet` it is for the engine's ``w_tilde`` and its held
    tilde variables, never for a transpose.

    Every jet axis is flipped back and each entry is divided by the metric's diagonal at its slot:

        ``jet[k] = dual_jet[order - k] / (block_weight[k]**2 * full_weight[k]**2)``.

    The dual jet and the weights are taken and checked as :py:func:`probe_jet_to_dual_jet` takes them: one array per
    mode, and a single array raises a ``TypeError`` naming :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`
    (on a packed array the padding of a full weight would divide by zero). **Where a weight is zero this divides by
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
        ``len=d``, ``elm_shape=F+W+[K]+C+(Ni,)``, turned.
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
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> r = [np.random.randn(3, 4, N) for N in (5, 6)]                  # d = 2, F = (3,), W = (4,)
    >>> block = 0.5 + np.random.rand(2, 3)                              # (d,) + F
    >>> full = [0.5 + np.random.rand(3, 1, N) for N in (5, 6)]          # per slot and coordinate, W of 1
    >>> dual = jets.probe_jet_to_dual_jet((2,), r, block, full)
    >>> back = jets.probe_dual_jet_to_jet((2,), dual, block, full)
    >>> print(all(np.allclose(b, r_i) for b, r_i in zip(back, r)))
    True
    """
    order, pairs, _ = _probe_pairs(order, dual_jet, block_weight, full_weight, 'probe_dual_jet_to_jet', True,
                                   'the dual jet')
    use_jax = tree_contains_jax((dual_jet, block_weight, full_weight))                     # once, over all the inputs
    return tuple(_turned_back(dual_X, block_X, full_X, len(order), use_jax) for dual_X, block_X, full_X in pairs)


def apply_dual_jet_to_jet(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        dual_jet:      NDArray,                 # Y, turned: shape=F+W+[K]+C
        block_weight:  typ.Optional[NDArray],   # shape=F exactly; None = ones
        full_weight:   typ.Optional[NDArray],   # as apply_data_metric's; None = ones
) -> NDArray:                                   # Y*: every jet axis flipped back, divided by
                                                #   block_weight**2 * full_weight**2; the dual jet's shape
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
        ``shape=F+W+[K]+C``, turned.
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
    >>> import t3toolbox.backend.jets as jets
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
    order = _apply_pair('apply', order, dual_jet, block_weight, full_weight, 'apply_dual_jet_to_jet', 'the dual jet')
    use_jax = tree_contains_jax((dual_jet, block_weight, full_weight))                     # once, over all the inputs
    return _turned_back(dual_jet, block_weight, full_weight, len(order), use_jax)


######################################
########    The data metric    #######
######################################

def _check_pair(
        r_X:      typ.Any,
        omega_X:  typ.Any,
        where:    str,                      # which array, for the message
        name:     str = 'data_metric',      # the public function, for the message
) -> None:
    '''The structural rule of a pair: equal rank, and each axis of the weight 1 or the array's size, so the product
    has exactly the array's shape. Static, so it runs under ``jax.jit``.'''
    r_shape, omega_shape = tuple(np.shape(r_X)), tuple(np.shape(omega_X))
    if len(omega_shape) != len(r_shape):
        raise ValueError('%s: the weight%s has rank %d, but the array it weighs has rank %d (shape %s); a '
                         'weight is of the type of z, each axis 1 or its size, and never carries the stack of '
                         'directions K' % (name, where, len(omega_shape), len(r_shape), r_shape))
    for axis, (a, b) in enumerate(zip(omega_shape, r_shape)):
        if a not in (1, b):
            raise ValueError('%s: axis %d of the weight%s has size %d, but the array it weighs has size %d '
                             'there (shapes %s and %s); each axis of a weight is 1 or the size of the array'
                             % (name, axis, where, a, b, omega_shape, r_shape))


def _metric(                                                # the data metric's one formula
        r_X:      NDArray,                                  # one array of r: a mode F+W+[K]+C+(Ni,); packed
                                                            #   (d,)+F+W+[K]+C+(N,); apply F+W+[K]+C; entries W+[K]+C
        block_X:  typ.Optional[typ.Union[NDArray, float]],  # on r_X's leading axes: F | (d,)+F | (); None = ones
        full_X:   typ.Optional[NDArray],                    # r_X's rank, each axis 1 or r_X's size; None = ones
        gamma:    typ.Optional[typ.Union[float, NDArray]],  # a number or a 0-d array; None = 1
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
    for either weight and 1 for ``gamma``. It checks nothing: its callers check (the engine on entry; the metrics,
    the dual-jet converters, whose divisor is ``_metric`` of ones, the diagonal of ``M``, and :py:func:`data_metric`
    of this module). Values in a packed ``r_X``'s padding come back multiplied by the weights; masking them is the
    engine's.'''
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
        order:            typ.Tuple[int, ...],      # the jet shape; F = tuple(n+1 for n in order)
        r:                typ.Any,                  # Y*: len=d, elm_shape=F+W+[K]+C+(Ni,); or packed
                                                    #   (d,)+F+W+[K]+C+(N,)
        block_weight:     typ.Optional[NDArray],    # shape=(d,)+F exactly; None = ones
        full_weight:      typ.Optional[typ.Any],    # in r's form and rank: the mode, F and the edge exact, each
                                                    #   other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> typ.Any:                                       # M r: Y, in r's form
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
    for it. It holds no masks: with zero padding in a packed ``r`` and finite padding in its full weight, the result's
    padding is zero.

    **What raises** (structural, so also under ``jax.jit``): a jet shape that is not a tuple of nonnegative integers (a
    ``TypeError``; a negative entry, a ``ValueError``); an ``r`` with no mode, or an array of ``r`` that does not lead
    with ``F`` exactly and then have an edge (packed: the mode axis, ``F``, the edge), since the block weight would
    broadcast a size-1 slot axis of ``r``; a block weight of another shape than ``(d,) + F``; a full weight of another
    rank than ``r``'s, with the mode, a jet axis or the edge other than ``r``'s, or an axis between them neither 1 nor
    ``r``'s size; a scale that is not one number. A ``TypeError`` for a container of the wrong kind: a block weight
    given as a tuple or a list, or a full weight in the other form than ``r``'s.

    **Coordinates.** Data are Taylor coefficients, everywhere: data given as derivatives are converted once, with their
    block weight, by :py:func:`prepare_probe_derivative_data`. A weight computed from the data is computed after the
    conversion, on the Taylor data, for instance ``equalizing_weight(data_block_norms('probe', order, y))``, a block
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
    >>> import t3toolbox.backend.jets as jets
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
    ValueError: probe_data_metric: the block weight has shape (2,); the block weight of the probe kind at the jet ...

    The packed form, its full weight packed too. The mode axis is exact: a full weight with a mode axis of 1 would weigh
    every mode with mode 0's numbers.

    >>> from t3toolbox.backend.ut3_operations import pack_vectors
    >>> packed = pack_vectors(r)                                      # (d,) + F + W + (N,), N = 6, zero padding
    >>> full = 0.5 + rng.random((2, 3, 1, 6))                         # the mode, F and the edge exact; W of 1
    >>> print(jets.probe_data_metric((2,), packed, block, full, None).shape)
    (2, 3, 4, 6)
    >>> jets.probe_data_metric((2,), packed, block, full[:1], None)  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: probe_data_metric: the full weight has shape (1, 3, 1, 6), against (2, 3, 4, 6): it has their rank, ...
    """
    _read_scale(minibatch_scale, 'probe_data_metric')
    order, pairs, ragged = _probe_pairs(order, r, block_weight, full_weight, 'probe_data_metric', False, 'r')
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    out = [_metric(r_X, block_X, full_X, minibatch_scale, xnp) for r_X, block_X, full_X in pairs]
    return tuple(out) if ragged else out[0]


def apply_data_metric(
        order:            typ.Tuple[int, ...],      # the jet shape; F = tuple(n+1 for n in order)
        r:                NDArray,                  # Y*: shape=F+W+[K]+C
        block_weight:     typ.Optional[NDArray],    # shape=F exactly; None = ones
        full_weight:      typ.Optional[NDArray],    # r's rank, F exact, each other axis 1 or r's size; None = ones

        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> NDArray:                                       # M r: Y, r's shape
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
    >>> import t3toolbox.backend.jets as jets
    >>> import t3toolbox.backend.apply as apply
    >>> from t3toolbox.backend.t3_constructors import t3_corewise_randn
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
    _read_scale(minibatch_scale, 'apply_data_metric')
    _apply_pair('apply', order, r, block_weight, full_weight, 'apply_data_metric', 'r')
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    return _metric(r, block_weight, full_weight, minibatch_scale, xnp)


def entries_data_metric(
        r:                NDArray,                  # Y*: shape=W+[K]+C

        block_weight:     typ.Optional[typ.Union[NDArray, float]],   # shape=() exactly (a number); None = 1
        full_weight:      typ.Optional[NDArray],                     # r's rank, each axis 1 or r's size; None = ones
        minibatch_scale:  typ.Optional[typ.Union[float, NDArray]],   # gamma: a number or a 0-d array; None = 1
) -> NDArray:                                       # M r: Y, r's shape
    """The data metric ``M: Y* -> Y`` of the entries kind, which has data and no jets: :py:func:`apply_data_metric`
    at ``order = ()``, with its own name in its messages. ``r`` is one number per grid point, ``W + [K] + C``; the
    block weight one number (the entries kind has one block, all of its data), a scalar or a 0-d array; the full
    weight of ``r``'s rank, each axis 1 or ``r``'s size; ``minibatch_scale`` the scale ``gamma``. All three are
    required (``None`` written out). What raises and the dtype are :py:func:`apply_data_metric`'s. With nothing to
    apply (no weight and no scale, a floating ``r``), the result may be the input itself or a view of it; copy before
    writing into it.

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> r = np.array([1.0, 2.0, 0.5])                                   # W = (3,)
    >>> print(jets.entries_data_metric(r, 2.0, np.array([1.0, 0.0, 1.0]), None).tolist())   # 4 * full**2 * r
    [4.0, 0.0, 2.0]
    """
    _read_scale(minibatch_scale, 'entries_data_metric')
    _apply_pair('entries', (), r, block_weight, full_weight, 'entries_data_metric', 'r')
    xnp, _, _ = get_backend(False, tree_contains_jax((r, block_weight, full_weight, minibatch_scale)))
    return _metric(r, block_weight, full_weight, minibatch_scale, xnp)


def data_metric(
        r:                typ.Any,                  # Y*, of the type of z, no K: probe len=d (or packed (d,)+...), elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        weight:           typ.Optional[typ.Any],    # omega, of the type of z: each axis 1 or r's size; None = ones
        minibatch_scale:  typ.Optional[typ.Any],    # gamma: a number or a 0-d array (traced under jit); None = 1
) -> typ.Any:                                       # M r: Y, gamma * omega**2 * r elementwise, r's structure (a tuple for a tuple or a list)
    """The data metric ``M: Y* -> Y``: ``gamma * omega**2 * r``, elementwise.

    The misfit of a least-squares fit is ``f = 1/2 <M r, r>`` with ``r = z - y``, and its gradient is ``J^T (M r)``.
    ``r`` is a measurement, of the type of ``z`` (an element of ``Y*``); ``M r`` is an element of ``Y``, the space the
    transposes take, paired with ``z`` slot by slot. So the gradient of a weighted fit is a transpose applied to
    this function's result, ``t3_apply_corewise_transpose(x, ww, data_metric(r, weight, minibatch_scale), order)``
    for instance; a transpose applies no weight of its own. On a batch the method
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.data_metric` passes the batch's own weight and scale.

    **The weight is of the type of** ``z``: the same structure and the same rank as ``r``, each axis of size 1 or
    ``r``'s size (a size of 1 means the same along that axis: a weight per slot, per sample, per entry, ...). It
    enters squared, and a zero drops an entry. :py:func:`blocks_to_weight` makes a weight of this form from one value
    per block (per mode and slot for probe, per slot for apply, one number for entries). ``minibatch_scale`` is the
    scale ``gamma`` of a drawn batch, the number of samples of the full batch over the number drawn, so that a
    drawn batch's misfit estimates the full one's. Both are required: ``None`` written out means ones, or a scale
    of 1.

    **How the arrays pair.** ``r`` of the probe kind is ``d`` arrays, a tuple or a list (one per mode); its weight is
    a tuple or a list of ``d`` arrays, or one array whose first axis is the mode, of length exactly ``d`` (a mode
    axis of 1 is not broadcast). An array ``r`` (apply, entries, or a probe packed for the uniform layout,
    ``(d,) + F + W + C + (N,)``) pairs with an array weight, elementwise. A packed ``r`` with a ragged weight raises:
    pack the weight with the data (:py:func:`~t3toolbox.backend.uniform_fitting.pack_batch`). Against a packed
    ``r`` a packed weight with a mode axis of 1 is broadcast over the modes: the checkers take the ragged form, and
    the packing builds the packed weight from it. Values in a packed ``r``'s padding come back multiplied by
    ``omega**2``: masking them is the engine's business, not this function's.

    **What raises** (structural, so also under ``jax.jit``): a weight of another rank than its array, which includes
    an ``r`` with a stack of directions ``K`` (products with a stack of directions go through the oracle); an axis
    of the weight that is neither 1 nor ``r``'s size (a weight never changes ``r``'s shape); a mode count that does
    not match; a packed ``r`` with a ragged weight; a scale that is not a scalar. With ``weight=None`` there is no
    rank to compare, and the result is ``gamma * r`` for any ``r``, a stack of directions included.

    **Coordinates.** Data are Taylor coefficients, everywhere in the library: data given as derivatives are
    converted once, the data and the weight together, by :py:func:`prepare_derivative_data`. A weight computed from
    the data is computed after the conversion, on the Taylor data, for instance
    ``blocks_to_weight(kind, order, equalizing_weight(data_block_norms(kind, order, y)), y)``, and then needs no
    conversion. An element of ``Y`` (this function's result) held in derivative coordinates converts the other way
    than a measurement: slot ``k`` of a measurement in derivatives is ``k_1! ... k_m!`` times its Taylor coefficient,
    so the pairing makes slot ``k`` of an element of ``Y`` in Taylor coordinates ``k_1! ... k_m!`` times its value in
    derivatives, and it converts with :py:func:`taylor_to_derivatives`, the converter of the opposite name.

    The result has the lower floating precision of ``r`` and the weight (the scale is cast to it, and does not
    raise it), and is on jax if any input is.

    Parameters
    ----------
    r: tuple of NDArray or NDArray
        An element of ``Y*``, of the type of ``z``: probe ``len=d``, ``elm_shape=F+W+C+(Ni,)`` (or packed); apply
        ``shape=F+W+C``; entries ``shape=W+C``.
    weight: tuple of NDArray, NDArray or None
        ``omega``, of the type of ``z``: each array of ``r``'s rank, each axis 1 or ``r``'s size. ``None`` is ones.
    minibatch_scale: float, 0-dimensional NDArray or None
        ``gamma``: 1 on a full batch, the number of samples over the number drawn on a drawn batch. ``None`` is 1.

    Returns
    -------
    tuple of NDArray or NDArray
        ``gamma * omega**2 * r``, an element of ``Y`` with ``r``'s shapes: a tuple for a tuple or a list.

    Raises
    ------
    ValueError
        For the structural errors listed above.

    See Also
    --------
    blocks_to_weight
    t3toolbox.backend.fitting.LeastSquaresBatch.data_metric

    Examples
    --------
    One number per sample (apply, ``F + W = (3,) + (4,)``), a weight per slot (``F + (1,)``) and a drawn batch's
    scale:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> r = np.ones((3, 4))
    >>> weight = np.array([[1.0], [2.0], [3.0]])                         # F + (1,): one value per slot
    >>> print(jets.data_metric(r, weight, 2.0)[:, 0].tolist())          # 2 * weight**2 * r
    [2.0, 8.0, 18.0]
    >>> print(jets.data_metric(r, None, None).tolist() == r.tolist())   # no weight, no scale: r itself
    True

    The weight from one value per block, and the probe kind, one array per mode:

    >>> rng = np.random.default_rng(0)
    >>> y = [rng.standard_normal((3, 4, N)) for N in (5, 6)]           # d = 2, F + W + (Ni,)
    >>> weight = jets.blocks_to_weight('probe', (2,), np.array([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]]), y)
    >>> print(weight.shape)                                             # (d,) + F + (1,) for W + (1,) for the edge
    (2, 3, 1, 1)
    >>> c = jets.data_metric(y, weight, None)
    >>> print(type(c).__name__, bool(np.allclose(c[1][2], 9.0 * y[1][2])))
    tuple True

    The limit of the pairing: against a packed probe ``r``, a weight whose mode axis has size 1 is broadcast over
    the modes, and nothing here can tell (this function has no kind, and for apply a leading axis of size 1 is a jet
    axis). A weight per entry built for mode 0 alone is then applied to every mode, a wrong result with no error:

    >>> from t3toolbox.backend.ut3_operations import pack_vectors
    >>> ragged = [np.ones((1, 3)), np.ones((1, 4))]                      # probe, d = 2, W = (1,), Ni = 3, 4
    >>> r = pack_vectors(ragged)                                         # packed: (d,) + W + (N,), N = 4
    >>> right = pack_vectors([np.array([[1.0, 2.0, 3.0]]), np.ones((1, 4))])   # a weight per entry, for each mode
    >>> wrong = right[:1]                                                # mode 0's alone: a mode axis of 1
    >>> print(jets.data_metric(r, right, None)[1].tolist())              # mode 1, as meant
    [[1.0, 1.0, 1.0, 1.0]]
    >>> print(jets.data_metric(r, wrong, None)[1].tolist())              # mode 1 weighted by mode 0's entries
    [[1.0, 4.0, 9.0, 0.0]]

    The checker catches it on the ragged form, before packing (:py:func:`check_weight`):

    >>> jets.check_weight('probe', (), ragged, wrong)                    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the weight of the probe kind has exactly d = 2 arrays, one per mode: ...

    A residual with a stack of directions has no weight of its rank:

    >>> jets.data_metric(np.ones((2, 3, 4)), np.ones((3, 1)), None)    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: data_metric: the weight has rank 2, but the array it weighs has rank 3 ...

    The gradient of a weighted fit: a transpose applied to the result.

    >>> import t3toolbox.backend.apply as apply
    >>> from t3toolbox.backend.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in (4, 5, 6)]                # W = (7,), no jets
    >>> y = np.random.randn(7)
    >>> weight = np.random.rand(7)                                      # one weight per sample
    >>> r = apply.t3_apply(x, ww) - y
    >>> g = apply.t3_apply_corewise_transpose(x, ww, jets.data_metric(r, weight, None))
    >>> dx = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> f = lambda t: 0.5 * float(np.sum(weight**2 * (apply.t3_apply((tuple(a + t * b for a, b in zip(x[0], dx[0])),
    ...                                                                  tuple(a + t * b for a, b in zip(x[1], dx[1]))),
    ...                                                                 ww) - y)**2))
    >>> slope = sum(float(np.sum(gi * di)) for gs, ds in zip(g, dx) for gi, di in zip(gs, ds))
    >>> print(bool(np.isclose(slope, (f(1e-6) - f(-1e-6)) / 2e-6, rtol=1e-6)))
    True
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((r, weight, minibatch_scale)))   # once, over all the inputs
    if minibatch_scale is not None and np.ndim(minibatch_scale) != 0:
        raise ValueError('data_metric: the minibatch scale is one number (a scalar or a 0-d array), got shape %s; a '
                         'weight per sample or per stack element belongs in the weight'
                         % (np.shape(minibatch_scale),))
    ragged = isinstance(r, (tuple, list))
    if ragged:
        arrays = list(r)
        if weight is None:
            weights = [None] * len(arrays)
        elif isinstance(weight, (tuple, list)):
            if len(weight) != len(arrays):
                raise ValueError('data_metric: r has %d arrays (modes) but the weight has %d'
                                 % (len(arrays), len(weight)))
            weights = list(weight)
        else:
            if np.ndim(weight) < 1 or np.shape(weight)[0] != len(arrays):
                raise ValueError('data_metric: r has %d arrays (modes); a weight given as one array has them along '
                                 'its first axis, exactly %d of them (a mode axis of 1 is not broadcast), got shape %s'
                                 % (len(arrays), len(arrays), np.shape(weight)))
            weights = [weight[i] for i in range(len(arrays))]
    else:
        if isinstance(weight, (tuple, list)):
            raise ValueError('data_metric: an array r (packed for the uniform layout, or of the apply or entries kind) '
                             'pairs with an array weight; a ragged weight with a packed r is a layout mix: pack the '
                             'weight with the data (uniform_fitting.pack_batch)')
        arrays, weights = [r], [weight]
    out = []
    for i, (r_X, omega_X) in enumerate(zip(arrays, weights)):
        if omega_X is not None:
            _check_pair(r_X, omega_X, (' of mode %d' % i) if ragged else '')
        out.append(_metric(r_X, None, omega_X, minibatch_scale, xnp))    # the one formula: the weight as a full one
    return tuple(out) if ragged else out[0]


def blocks_to_weight(
        kind:    str,                               # 'probe' | 'apply' | 'entries'
        order:   typ.Tuple[int, ...],               # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        blocks:  typ.Any,                           # one value per block: probe (d,)+F; apply F; entries ()
        y:       typ.Any,                           # Y*, of the type of z: only its rank is read (C included)
) -> NDArray:                                       # omega: probe (d,)+F+(1,)*(len W+len C)+(1,); apply F+(1,)*(len W+len C); entries (1,)*(len W+len C)
    """A weight of the type of ``z`` from one value per block: the blocks on the jet axes, size 1 on every other.

    A block is the data of one mode at one slot of the box ``F`` (probe), of one slot (apply), or all of the data
    (entries). Per-block quantities such as :py:func:`~t3toolbox.backend.data_preparation.equalizing_weight` of
    :py:func:`~t3toolbox.backend.data_preparation.data_block_norms`, a noise level per mode, or a weight per slot
    have that shape: ``(d,) + F``, ``F`` or ``()``. This places them on the leading jet axes of a weight shaped like
    the data ``y``, with size 1 on the sample axes ``W``, the stack ``C`` and (probe) the mode edge, which is the
    form :py:func:`data_metric` takes. For the probe kind the result is one array whose first axis is the mode (the
    modes differ only in their edge, which is 1 here). Only the rank of ``y`` is read: ragged or packed, with or
    without the stack ``C``. The blocks keep their dtype and their backend.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    blocks: NDArray
        probe ``shape=(d,)+F``; apply ``shape=F``; entries ``shape=()``.
    y: tuple of NDArray or NDArray
        Of the type of ``z``: probe ``len=d``, ``elm_shape=F+W+C+(Ni,)`` (or packed ``(d,)+F+W+C+(N,)``); apply
        ``shape=F+W+C``; entries ``shape=W+C``.

    Returns
    -------
    NDArray
        probe ``shape=(d,)+F+(1,)*(len W+len C)+(1,)``; apply ``shape=F+(1,)*(len W+len C)``; entries
        ``shape=(1,)*(len W+len C)``.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three kinds, the entries kind is given a jet shape, the blocks do not have the
        block shape, or ``y`` has too low a rank (or, ragged, modes of different ranks).
    TypeError
        If ``order`` is not a tuple of integers.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> y = np.zeros((3, 7, 2))                                         # apply: F + W + C = (3,) + (7,) + (2,)
    >>> weight = jets.blocks_to_weight('apply', (2,), np.array([1.0, 2.0, 3.0]), y)
    >>> print(weight.shape, weight[:, 0, 0].tolist())
    (3, 1, 1) [1.0, 2.0, 3.0]
    >>> print(jets.blocks_to_weight('entries', (), 0.5, np.zeros(7)).shape)
    (1,)
    """
    order = _kind_and_order(kind, order, 'blocks_to_weight')
    m = len(order)
    box = tuple(n + 1 for n in order)
    if kind == 'probe':
        if isinstance(y, (tuple, list)):
            ranks = {int(np.ndim(y_i)) for y_i in y}
            if len(ranks) != 1:
                raise ValueError('blocks_to_weight: the modes of y have different ranks %s' % sorted(ranks))
            d, n_stack = len(y), ranks.pop() - m - 1
        else:
            d, n_stack = int(np.shape(y)[0]), int(np.ndim(y)) - 1 - m - 1
        expected, tail = (d,) + box, (1,) * max(n_stack, 0) + (1,)
    elif kind == 'apply':
        n_stack = int(np.ndim(y)) - m
        expected, tail = box, (1,) * max(n_stack, 0)
    else:
        n_stack = int(np.ndim(y))
        expected, tail = (), (1,) * n_stack
    if n_stack < 0:
        raise ValueError('blocks_to_weight: y has too low a rank for the %s kind at the jet shape %s' % (kind, order))
    if tuple(np.shape(blocks)) != expected:
        raise ValueError('blocks_to_weight: the blocks of the %s kind at the jet shape %s have shape %s, got %s'
                         % (kind, order, expected, tuple(np.shape(blocks))))
    xnp, _, _ = get_backend(False, tree_contains_jax(blocks))
    return xnp.reshape(xnp.asarray(blocks), expected + tail)


#######################################
########    Derivative data    ########
#######################################

def derivatives_to_taylor(
        kind:   str,                       # 'probe' | 'apply' | 'entries': which type the jets are of
        order:  typ.Tuple[int, ...],       # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        jets:   typ.Any,                   # Y* in derivative coordinates (or Y in Taylor ones: the contragredient):
                                           #   probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W
) -> typ.Any:                              # Y* in Taylor coordinates (or Y in derivative ones), same shapes: slot k
                                           #   divided by k_1! ... k_m!. probe: a tuple
    """Derivatives to Taylor coefficients: slot ``k`` of the jet axes divided by ``k_1! ... k_m!``.

    The library holds a jet as Taylor coefficients, the coefficient of ``s_1^k_1 ... s_m^k_m`` in slot ``k``. The
    mixed derivative ``d^k / ds^k`` at ``s = 0`` is ``k_1! ... k_m!`` times it. Data measured as derivatives are
    converted with this function before they are given to a fit (or with :py:func:`prepare_probe_derivative_data` or
    :py:func:`prepare_apply_derivative_data`, which also convert the block weight). With no jets nothing changes (the
    entries kind: its data as they are).

    This converts a measurement, an element of ``Y*`` (data, a residual, an output). An element of ``Y`` (what
    a data metric returns, what a transpose takes) converts the contragredient way: its pairing with a
    measurement must not change, so slot ``k`` is multiplied where a measurement's is divided, and the conversion of an
    element of ``Y`` from derivative to Taylor coordinates is :py:func:`taylor_to_derivatives`.

    ``kind`` says which type the jets are of. For ``'probe'`` one array per mode, taken along the first axis of
    ``jets`` (a tuple, a list, or an array packed for the uniform layout, ``(d,) + F + ...``), and a tuple is
    returned; for ``'apply'`` and ``'entries'`` one array, its leading axes the jet axes. A tuple given with
    ``kind='apply'`` is not of the apply type (see the module docstring); nothing here checks for it.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    jets: tuple of NDArray or NDArray
        Of the type of ``z`` (a tuple of ``d`` arrays for probe, one array otherwise).
        Derivatives. probe: ``len=d``, ``elm_shape=F+W+(Ni,)``. apply: ``shape=F+W``. entries: ``shape=W``. Any
        axes after the jet axes are carried along.

    Returns
    -------
    tuple of NDArray or NDArray
        Of the type of ``z`` (a tuple of ``d`` arrays for probe, one array otherwise).
        Taylor coefficients, with the shapes of ``jets``. probe: a tuple, one array per mode.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three kinds, or the entries kind is given a jet shape but ``()``.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    taylor_to_derivatives
    derivative_block_weight_to_taylor
    prepare_probe_derivative_data
    prepare_apply_derivative_data

    Examples
    --------
    The derivatives of ``exp(2 s)`` at ``s = 0`` are ``1, 2, 4, 8``; its Taylor coefficients are ``2**t / t!``:

    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> derivatives = np.array([[1.0], [2.0], [4.0], [8.0]])        # apply: F + W = (4, 1)
    >>> taylor = jets.derivatives_to_taylor('apply', (3,), derivatives)
    >>> print(bool(np.allclose(taylor[:, 0], [1.0, 2.0, 2.0, 8.0 / 6.0])))
    True

    In two variables: the mixed derivatives of ``exp(2 s_1 + 3 s_2)`` are ``2**k_1 3**k_2``, its Taylor
    coefficients ``2**k_1 3**k_2 / (k_1! k_2!)``:

    >>> derivatives = np.array([[2.0 ** k1 * 3.0 ** k2 for k2 in range(3)] for k1 in range(2)])  # F = (2, 3)
    >>> taylor = jets.derivatives_to_taylor('apply', (1, 2), derivatives)
    >>> print(bool(np.allclose(taylor[1, 2], 2.0 * 9.0 / 2.0)))
    True

    The probe kind: one array per mode in, a tuple out.

    >>> np.random.seed(0)
    >>> derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]    # d = 2, F = (4,), W = (5,)
    >>> taylor = jets.derivatives_to_taylor('probe', (3,), derivatives)
    >>> print(type(taylor).__name__, [t_i.shape for t_i in taylor])
    tuple [(4, 5, 6), (4, 5, 7)]
    >>> print(bool(np.allclose(taylor[1][3], derivatives[1][3] / 6.0)))
    True
    """
    order = _kind_and_order(kind, order, 'derivatives_to_taylor')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _scale_slots(kind, jets, order, True, xnp)


def taylor_to_derivatives(
        kind:   str,                       # 'probe' | 'apply' | 'entries': which type the jets are of
        order:  typ.Tuple[int, ...],       # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        jets:   typ.Any,                   # Y* in Taylor coordinates (or Y in derivative ones: the contragredient):
                                           #   probe len=d, elm_shape=F+W+(Ni,); apply F+W; entries W
) -> typ.Any:                              # Y* in derivative coordinates (or Y in Taylor ones), same shapes: slot k
                                           #   multiplied by k_1! ... k_m!. probe: a tuple
    """Taylor coefficients to derivatives: slot ``k`` of the jet axes multiplied by ``k_1! ... k_m!``.

    The reverse of :py:func:`derivatives_to_taylor`, for a user who wants an output of the library (which is
    always in Taylor coefficients) as mixed derivatives. On an element of ``Y`` (the dual side, what a data metric
    returns) it is the conversion the other way, from derivative to Taylor coordinates (see
    :py:func:`derivatives_to_taylor`). ``kind`` says which type the jets are of, in the same way:
    for ``'probe'`` one array per mode, taken along the first axis (a tuple, a list, or a packed array), a tuple
    returned; for ``'apply'`` and ``'entries'`` one array, its leading axes the jet axes.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    jets: tuple of NDArray or NDArray
        Of the type of ``z`` (a tuple of ``d`` arrays for probe, one array otherwise).
        Taylor coefficients. probe: ``len=d``, ``elm_shape=F+W+(Ni,)``. apply: ``shape=F+W``. entries:
        ``shape=W``.

    Returns
    -------
    tuple of NDArray or NDArray
        Of the type of ``z`` (a tuple of ``d`` arrays for probe, one array otherwise).
        Derivatives, with the shapes of ``jets``. probe: a tuple, one array per mode.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three kinds, or the entries kind is given a jet shape but ``()``.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    derivatives_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> taylor = np.ones((4, 1))                                    # 1 / (1 - s): every coefficient is 1
    >>> print(jets.taylor_to_derivatives('apply', (3,), taylor)[:, 0].tolist())
    [1.0, 1.0, 2.0, 6.0]
    """
    order = _kind_and_order(kind, order, 'taylor_to_derivatives')
    xnp, _, _ = get_backend(False, tree_contains_jax(jets))                 # once, over all the inputs
    return _scale_slots(kind, jets, order, False, xnp)


def derivative_weight_to_taylor_weight(
        kind:    str,                      # 'probe' | 'apply' | 'entries': which type the weight is of
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        weight:  typ.Any,                  # omega on derivative residuals, of the type of z: probe len=d or (d,)+...; else one array
) -> typ.Any:                              # omega on Taylor residuals, in the form given: slot k times k_1! ... k_m!
    """The Taylor weight that gives the misfit of a weight on derivative residuals: slot ``k`` times
    ``k_1! ... k_m!``.

    A derivative residual is ``k_1! ... k_m!`` times the Taylor residual, so ``weight[k] * (derivative residual)``
    equals ``(weight[k] * k_1! ... k_m!) * (Taylor residual)``. The weight goes the opposite way to the data, which
    are divided by the factorials, and it is the weight itself that is multiplied, not its square.

    The weight is of the type of ``z`` (each axis 1 or the data's size), so its jet axes are its **leading** ``m`` axes:
    of each array of a tuple or a list (probe), after the mode axis of a mode-leading probe array, and of the one array
    of apply. A jet axis of size 1 (a weight constant over the slots) comes back with the full ``F``: the factorials
    differ by slot. The weight comes back in the form it was given (a tuple for a tuple or a list). With no jets
    nothing changes. A weight of too low a rank for its jet axes raises; nothing else is checked here
    (:py:func:`prepare_derivative_data` checks the weight against the data).

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    weight: tuple of NDArray or NDArray
        A weight on derivative residuals, of the type of ``z``.

    Returns
    -------
    tuple of NDArray or NDArray
        The weight on Taylor coefficient residuals, in the form given.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three kinds, the entries kind is given a jet shape but ``()``, or a weight's
        array has fewer axes than its jet axes need.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    prepare_derivative_data
    blocks_to_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> weight = np.array([1.0, 10.0, 10.0, 10.0]).reshape(4, 1)      # apply, per slot: F + W = (4,) + (1,)
    >>> print(jets.derivative_weight_to_taylor_weight('apply', (3,), weight)[:, 0].tolist())
    [1.0, 10.0, 20.0, 60.0]

    A weight constant over the slots (a jet axis of 1) comes back per slot:

    >>> print(jets.derivative_weight_to_taylor_weight('apply', (3,), np.ones((1, 5))).shape)
    (4, 5)

    The probe kind, a mode-leading array ``(d,) + F + W + (edge,)``: the jet axis is after the mode axis.

    >>> probe_weight = np.ones((2, 4, 1, 1))                           # d = 2 modes, F = (4,)
    >>> print(jets.derivative_weight_to_taylor_weight('probe', (3,), probe_weight)[:, :, 0, 0].tolist())
    [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]]
    >>> print(jets.derivative_weight_to_taylor_weight('apply', (1, 2), np.ones((2, 3, 1)))[..., 0].tolist())  # k_1! k_2!
    [[1.0, 1.0, 2.0], [1.0, 1.0, 2.0]]
    """
    order = _kind_and_order(kind, order, 'derivative_weight_to_taylor_weight')
    xnp, _, _ = get_backend(False, tree_contains_jax(weight))
    return _taylor_weights(kind, order, weight, xnp)


def _taylor_weights(
        kind:    str,
        order:   typ.Tuple[int, ...],       # read
        weight:  typ.Any,                   # omega on derivative residuals, of the type of z
        xnp,                                # chosen once by the caller, over all the inputs of its call
) -> typ.Any:                               # omega on Taylor residuals, in the form given
    if kind == 'probe' and isinstance(weight, (tuple, list)):
        return tuple(_taylor_weight(omega, order, 0, xnp) for omega in weight)
    return _taylor_weight(weight, order, 1 if kind == 'probe' else 0, xnp)


def prepare_derivative_data(
        kind:        str,                              # 'probe' | 'apply' | 'entries'
        order:       typ.Tuple[int, ...],              # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        y:           typ.Any,                          # Y*, in derivative coordinates: probe len=d,
                                                       #   elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        weight:      typ.Optional[typ.Any] = None,     # omega on derivative residuals, of the type of z; None = ones on the derivatives
        validation:  typ.Optional[typ.Any] = None,     # Y*, validation data in derivative coordinates, or None
) -> typ.Tuple[
        typ.Any,                                       # y: Y*, in Taylor coordinates, same shapes
        typ.Any,                                       # omega, the Taylor weight, of the type of z: k_1! ... k_m! per
                                                       #   slot when weight is None
        typ.Optional[typ.Any],                         # validation: Y*, in Taylor coordinates, or None
]:
    """Prepare derivative data for a fit: the data, the validation data and the weight, in one call.

    **The library's data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted
    once, at the boundary, data and weight together, by this function, and every stored copy (the data, the validation
    data, anything compared with a model's output) stays in Taylor coordinates. The outputs of the fitted tensor are
    Taylor coefficients too; :py:func:`taylor_to_derivatives` converts them back.

    **The weight** is of the type of ``z`` (each axis 1 or the data's size; :py:func:`blocks_to_weight` makes one from a
    value per block) and is checked against ``y`` here. A weight on the derivative residuals becomes the weight on the
    Taylor residuals that gives the same misfit (:py:func:`derivative_weight_to_taylor_weight`: slot ``k`` times
    ``k_1! ... k_m!``). With ``weight=None`` the default is ones in the data's own coordinates, the derivatives, so the
    weight returned is ``k_1! ... k_m!`` per slot, in the form of :py:func:`blocks_to_weight` (size 1 off the jet axes).
    That default is rarely what data with decaying jets want: their high slots then dominate.

    **The recipe for a weight computed from the data** (an equalizing weight, say): convert the data first, then
    compute the weight from the Taylor data; it then needs no conversion::

        y_taylor, _, _ = prepare_derivative_data(kind, order, y_derivatives)
        weight = blocks_to_weight(kind, order, equalizing_weight(data_block_norms(kind, order, y_taylor)), y_taylor)

    Taylor coordinates widen the spread across slots by up to ``n!`` against derivatives, so an equalizing weight's
    relative floor depends on the coordinates; rescale the direction first, then equalize.

    For ``'probe'`` the data are one array per mode, taken along the first axis of ``y`` (a tuple, a list, or an array
    packed for the uniform layout), and a tuple is returned. The entries kind has no jets: its data are returned as
    they are, with the weight given, or a weight of ones. The result is on jax if any array given is a jax array.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. With no jets, ``()``, there is nothing to convert and the weight returned is ones.
    y: tuple of NDArray or NDArray
        Of the type of ``z``: the data, as derivatives. probe: ``len=d``, ``elm_shape=F+W+C+(Ni,)``. apply:
        ``shape=F+W+C``. entries: ``shape=W+C``.
    weight: tuple of NDArray or NDArray, or None
        A weight on the derivative residuals, of the type of ``z``. ``None`` is ones on the derivatives.
    validation: tuple of NDArray or NDArray, or None
        Validation data, as derivatives, of the type of ``z``.

    Returns
    -------
    y_taylor: tuple of NDArray or NDArray
        The data in Taylor coefficients.
    weight_taylor: tuple of NDArray or NDArray
        The weight on Taylor coefficient residuals, of the type of ``z``: in the form given, or with ``weight=None`` one
        array (mode-leading for probe) from :py:func:`blocks_to_weight`.
    validation_taylor: tuple of NDArray or NDArray, or None
        The validation data in Taylor coefficients, or ``None`` if none were given.

    Raises
    ------
    ValueError
        If ``kind`` is not one of the three kinds, the entries kind is given a jet shape but ``()``, or the weight is not
        of the type of ``y`` (another rank, an axis neither 1 nor ``y``'s size, another mode count).
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    derivatives_to_taylor
    derivative_weight_to_taylor_weight
    blocks_to_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])      # apply: F + W = (4, 1)
    >>> y, weight, validation = jets.prepare_derivative_data('apply', (3,), y_derivatives)
    >>> print(y[:, 0].tolist(), weight[:, 0].tolist(), validation)
    [1.0, 1.0, 1.0, 1.0] [1.0, 1.0, 2.0, 6.0] None

    The module's docstring walks through the same cases with :py:func:`prepare_apply_derivative_data` and
    :py:func:`prepare_probe_derivative_data`, whose block weight, placed by :py:func:`blocks_to_weight`, is the weight
    returned here.
    """
    order = _kind_and_order(kind, order, 'prepare_derivative_data')
    xnp, _, _ = get_backend(False, tree_contains_jax((y, weight, validation)))     # once, over all the inputs
    y_taylor = _scale_slots(kind, y, order, True, xnp)
    arrays = _arrays(kind, y_taylor)
    if weight is None:
        dtype = _lowest_precision_dtype(xnp, arrays[0])
        factors_F = xnp.asarray(_factorials(order), dtype=np.dtype(xnp.result_type(float)) if dtype is None else dtype)
        blocks = xnp.broadcast_to(factors_F, (len(arrays),) + factors_F.shape) if kind == 'probe' else factors_F
        weight_taylor = blocks_to_weight(kind, order, blocks, y_taylor)
    else:
        for i, (y_X, omega_X) in enumerate(zip(arrays, _mode_weights(kind, weight, len(arrays),
                                                                     'prepare_derivative_data'))):
            _check_pair(y_X, omega_X, (' of mode %d' % i) if kind == 'probe' else '', 'prepare_derivative_data')
        weight_taylor = _taylor_weights(kind, order, weight, xnp)
    validation_taylor = None if validation is None else _scale_slots(kind, validation, order, True, xnp)
    return y_taylor, weight_taylor, validation_taylor


def derivative_block_weight_to_taylor(
        order:         typ.Tuple[int, ...],     # the jet shape; F = tuple(n+1 for n in order)
        block_weight:  NDArray,                 # chosen for derivative residuals: probe (d,)+F; apply F
) -> NDArray:                                   # the Taylor block weight, its shape: slot k times k_1! ... k_m!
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
    >>> import t3toolbox.backend.jets as jets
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
    ValueError: derivative_block_weight_to_taylor: the block weight has shape (4, 1); at the jet shape (3,) it is a ...
    """
    order = contractions._read_order(order, 'derivative_block_weight_to_taylor')
    F, m = tuple(n + 1 for n in order), len(order)
    if block_weight is None or isinstance(block_weight, (tuple, list)):
        raise TypeError('derivative_block_weight_to_taylor: it converts a block weight chosen for derivative '
                        'residuals, one array, (d,)+F or F; got %s (with no weight, prepare_probe_derivative_data and '
                        'prepare_apply_derivative_data return the k! table)'
                        % ('None' if block_weight is None else 'a ' + type(block_weight).__name__))
    shape = tuple(np.shape(block_weight))
    if len(shape) not in (m, m + 1) or shape[len(shape) - m:] != F:
        raise ValueError('derivative_block_weight_to_taylor: the block weight has shape %s; at the jet shape %s it is '
                         'a table whose trailing axes are F = %s exactly, (d,)+F (probe) or F (apply)'
                         % (shape, order, F))
    xnp, _, _ = get_backend(False, tree_contains_jax(block_weight))
    return _taylor_block_weight(block_weight, order, len(shape) - m, xnp)


def prepare_probe_derivative_data(
        order:         typ.Tuple[int, ...],            # the jet shape; F = tuple(n+1 for n in order)
        y:             typ.Sequence[NDArray],          # Y* as derivatives: len=d, elm_shape=F+W+C+(Ni,)
        block_weight:  typ.Optional[NDArray] = None,   # chosen for derivatives: (d,)+F; None = ones on them

        validation:    typ.Optional[typ.Sequence[NDArray]] = None,    # as derivatives, y's form (len=d); or None
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],                       # y: Y* in Taylor coordinates, len=d, the shapes of y
        NDArray,                                       # the Taylor block weight, shape=(d,)+F: k! b, or the k! table
        typ.Optional[typ.Tuple[NDArray, ...]],         # validation in Taylor coordinates, or None
]:
    """Prepare probe derivative data for a fit: the data, the validation data and the block weight, in one call.

    **The library's data coordinates are Taylor coefficients, everywhere.** Data measured as derivatives are converted
    once, at the boundary, data and block weight together, by this function, and every stored copy (the data, the
    validation data, anything compared with a model's output) stays in Taylor coordinates. The outputs of the fitted
    tensor are Taylor coefficients too; :py:func:`taylor_to_derivatives` converts them back.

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
        block_weight = equalizing_weight(data_block_norms('probe', order, y_taylor))

    Taylor coordinates widen the spread across slots by up to ``n!`` against derivatives, so an equalizing weight's
    relative floor depends on the coordinates; rescale the direction first, then equalize.

    **The data are one array per mode**, a tuple or a list of ``d`` arrays ``F + W + C + (N_i,)``, and so are the
    validation data; the data come back as tuples. A single array (data packed for the uniform layout) raises a
    ``TypeError`` naming :py:func:`~t3toolbox.backend.ut3_operations.unpack_vectors`: prepare the data ragged, then
    pack. Each array leads with ``F`` exactly; nothing else of its shape is read. The block weight returned is a new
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
        has another count of arrays than ``y``, or the block weight is not of shape ``(d,) + F``.

    See Also
    --------
    prepare_apply_derivative_data
    derivative_block_weight_to_taylor
    derivatives_to_taylor

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> y_derivatives = [np.random.randn(4, 5, N) for N in (6, 7)]          # d = 2, F = (4,), W = (5,)
    >>> y, block, validation = jets.prepare_probe_derivative_data((3,), y_derivatives)
    >>> print([y_i.shape for y_i in y], block.tolist(), validation)
    [(4, 5, 6), (4, 5, 7)] [[1.0, 1.0, 2.0, 6.0], [1.0, 1.0, 2.0, 6.0]] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables.
    """
    return _prepare_derivative_data('probe', order, y, block_weight, validation, 'prepare_probe_derivative_data')


def prepare_apply_derivative_data(
        order:         typ.Tuple[int, ...],            # the jet shape; F = tuple(n+1 for n in order)
        y:             NDArray,                        # Y* as derivatives: shape=F+W+C
        block_weight:  typ.Optional[NDArray] = None,   # chosen for derivatives: F; None = ones on them
        validation:    typ.Optional[NDArray] = None,   # as derivatives, y's shape; or None
) -> typ.Tuple[
        NDArray,                                       # y: Y* in Taylor coordinates, the shape of y
        NDArray,                                       # the Taylor block weight, shape=F: k! b, or the k! table
        typ.Optional[NDArray],                         # validation in Taylor coordinates, or None
]:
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
    >>> import t3toolbox.backend.jets as jets
    >>> y_derivatives = np.array([[1.0], [1.0], [2.0], [6.0]])            # F + W = (4,) + (1,)
    >>> y, block, validation = jets.prepare_apply_derivative_data((3,), y_derivatives)
    >>> print(y[:, 0].tolist(), block.tolist(), validation)
    [1.0, 1.0, 1.0, 1.0] [1.0, 1.0, 2.0, 6.0] None

    The module's docstring walks through the cases: a block weight chosen for derivatives, no weight, validation
    data, two jet variables, and the probe kind.
    """
    return _prepare_derivative_data('apply', order, y, block_weight, validation, 'prepare_apply_derivative_data')


#############################################
########    The input jets    ###############
#############################################

def _affine_jet_of_one_array(
        w:          NDArray,                    # the point: shape=X
        directions: typ.Sequence[NDArray],      # m of them, each shape=X
        axis:       int,                        # where the m jet axes go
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
        ww:             typ.Union[typ.Sequence[NDArray], NDArray],  # V_i, len=d, elm_shape=W+(Ni,); or packed
                                                                    #   (d,)+W+(N,)
        *directions:    typ.Union[typ.Sequence[NDArray], NDArray],  # V_i, m of them, each of the form and shapes of ww
) -> typ.Union[typ.Tuple[NDArray, ...], NDArray]:   # P_in_i⊗V_i, len=d, elm_shape=(2,)*m+W+(Ni,); or packed
                                                    #   (d,)+(2,)*m+W+(N,)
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
    direction it returns ``ww`` as it is (``m = 0``: no jets). The dtype is the one the point and the directions
    promote to. It checks only what it needs to stack: each direction has the form and the shapes of ``ww``.

    Parameters
    ----------
    ww: typ.Union[typ.Sequence[NDArray], NDArray]
        The point. len=d, elm_shape=W+(Ni,); or packed, shape=(d,)+W+(N,)
    *directions: typ.Union[typ.Sequence[NDArray], NDArray]
        The directions ``p_1 ... p_m``, each of the form and the shapes of ``ww``.

    Returns
    -------
    typ.Union[typ.Tuple[NDArray, ...], NDArray]
        The input jet. len=d, elm_shape=(2,)*m+W+(Ni,); or packed, shape=(d,)+(2,)*m+W+(N,)

    Raises
    ------
    ValueError
        If a direction does not have the form of ``ww`` (a sequence of as many arrays, or one array) or the shape
        of ``ww`` in some mode.

    See Also
    --------
    index_to_one_hot
    t3toolbox.backend.probing.dense_probe

    Examples
    --------
    A line in one variable: two slots, the point and the direction.

    >>> import numpy as np
    >>> from t3toolbox.backend.jets import affine_jet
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
    m = len(directions)
    if m == 0:
        return ww
    xnp, _, _ = get_backend(True, tree_contains_jax((ww, directions)))
    if is_ndarray(ww):
        for j, p in enumerate(directions):
            if not is_ndarray(p) or tuple(p.shape) != tuple(ww.shape):
                raise ValueError('affine_jet: direction %d must be packed like ww, an array of shape %s; got %s'
                                 % (j, tuple(ww.shape), tuple(p.shape) if is_ndarray(p) else type(p).__name__))
        return _affine_jet_of_one_array(ww, directions, 1, xnp)
    d = len(ww)
    for j, p in enumerate(directions):
        if is_ndarray(p) or len(p) != d:
            raise ValueError('affine_jet: direction %d must be a sequence of %d arrays, as ww is' % (j, d))
        for i, (w_i, p_i) in enumerate(zip(ww, p)):
            if tuple(p_i.shape) != tuple(w_i.shape):
                raise ValueError('affine_jet: direction %d has the shape %s in mode %d, where ww has %s'
                                 % (j, tuple(p_i.shape), i, tuple(w_i.shape)))
    return tuple(_affine_jet_of_one_array(ww[i], [p[i] for p in directions], 0, xnp) for i in range(d))


def index_to_one_hot(
        index:  NDArray,                # index^d, shape=(d,)+W, int
        shape:  typ.Sequence[int],      # the mode sizes N_i, len=d
) -> typ.Tuple[NDArray, ...]:           # e_index: V_i, len=d, elm_shape=W+(Ni,), in the default float dtype
    """The one-hot vectors of a grid point: ``e_index[i]`` in each mode ``i``.

    ``entries`` at ``index`` is ``apply`` at these vectors. The entries kind has no jets; the jets of a tensor
    along a curve of input vectors that starts at the grid point are the apply kind's at an input jet whose slot
    ``0`` is these vectors, for example ``affine_jet(index_to_one_hot(index, shape), pp)`` for the line
    ``e_index + s pp``. It is also the sample of a tensor with some discrete modes beside continuous ones.

    The vectors are numpy for a numpy index and jax for a jax index (a traced one included), in the library's
    default floating dtype (float64 on numpy; on jax float32 unless x64 is on); there is no ``dtype`` argument, and
    the sampling functions lower it to the cores' precision. Index semantics are numpy's indexing, as in
    :py:func:`~t3toolbox.backend.entries.dense_entries`: an index in ``[-N_i, 0)`` wraps, and a numpy index
    outside ``[-N_i, N_i)`` raises an ``IndexError``. A jax index (a traced one included) cannot be checked, and an
    out-of-range one gives a zero vector.

    Parameters
    ----------
    index: NDArray
        The grid points, one row per mode. dtype=int, shape=(d,)+W
    shape: typ.Sequence[int]
        The mode sizes ``N_i``. len=d

    Returns
    -------
    typ.Tuple[NDArray, ...]
        The one-hot vectors. len=d, elm_shape=W+(Ni,)

    Raises
    ------
    ValueError
        If ``index`` is not of an integer dtype, or has not one row per mode.
    IndexError
        If ``index`` is a numpy array and an index of mode ``i`` is outside ``[-N_i, N_i)``.

    See Also
    --------
    affine_jet
    t3toolbox.backend.entries.dense_entries

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.jets import index_to_one_hot
    >>> index = np.array([[0, 2], [1, -1]])                   # (d,) + W: d = 2, W = (2,)
    >>> e = index_to_one_hot(index, (3, 4))
    >>> print([x.shape for x in e], e[0].dtype)
    [(2, 3), (2, 4)] float64
    >>> print(e[0].tolist(), e[1].tolist())
    [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]] [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]]

    An index outside the grid has no one-hot vector (structural gotcha):

    >>> index_to_one_hot(np.array([[0, 3], [1, 0]]), (3, 4))      # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    IndexError: index_to_one_hot: mode 0 has the index or indices [3], outside [-3, 3)
    """
    use_jax = tree_contains_jax(index)
    xnp, _, _ = get_backend(True, use_jax)
    if not is_ndarray(index):
        index = np.asarray(index)
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError('index_to_one_hot: the index is of an integer dtype; got %s' % (index.dtype,))
    if index.ndim < 1 or index.shape[0] != len(shape):
        raise ValueError('index_to_one_hot: the index has one row per mode, %d; got the shape %s'
                         % (len(shape), tuple(index.shape)))
    if not use_jax:                             # a concrete numpy index: checked as numpy's indexing checks it
        for i, N in enumerate(shape):
            outside = (index[i] < -N) | (index[i] >= N)
            if outside.any():
                raise IndexError('index_to_one_hot: mode %d has the index or indices %s, outside [%d, %d)'
                                 % (i, sorted(set(index[i][outside].tolist()))[:5], -N, N))
    default_float = xnp.zeros(()).dtype
    vectors = []
    for i, N in enumerate(shape):
        index_i = xnp.where(index[i] < 0, index[i] + N, index[i])
        vectors.append((index_i[..., None] == xnp.arange(N)).astype(default_float))
    return tuple(vectors)


######################################################################
########    The checkers of a sample, its data and its weight    #####
######################################################################

def _require_input_jets(
        ww:     typ.Any,                     # expected: len=d, elm_shape=F_in_i+W+(Ni,)
        shape:  typ.Sequence[int],           # the mode sizes N_i, len=d
        m:      int,                         # the number of jet variables
) -> typ.Tuple[int, ...]:                    # W, read from the first input after its m jet axes
    '''A tuple or a list of ``d`` arrays, the ``i``-th of shape ``F_in_i + W + (N_i,)`` with ``m`` jet axes of at
    least one slot each, and one ``W`` for all.'''
    d = len(shape)
    form = 'F_in_i+W+(Ni,), with %d leading jet axes' % m if m else 'W+(Ni,)'
    if not isinstance(ww, (tuple, list)):
        raise ValueError('ww must be a tuple or a list of %d arrays, one per mode, the i-th of shape %s; got a %s'
                         % (d, form, type(ww).__name__))
    if len(ww) != d:
        raise ValueError('ww must have one array per mode: expected %d, got %d' % (d, len(ww)))
    for i, w in enumerate(ww):
        if isinstance(w, (tuple, list)):
            raise ValueError('ww[%d] must be one array of shape %s; got a %s' % (i, form, type(w).__name__))
        if len(np.shape(w)) < m + 1:
            raise ValueError('ww[%d] has shape %s: too few axes for the jet shape, which has %d jet axes, before the '
                             'sample axes W and the mode axis' % (i, tuple(np.shape(w)), m))
        if m and min(np.shape(w)[:m]) < 1:
            raise ValueError('ww[%d] has the jet sizes %s: every jet axis has at least one slot'
                             % (i, tuple(np.shape(w)[:m])))
    W = tuple(np.shape(ww[0])[m:-1])
    for i, w in enumerate(ww):
        if tuple(np.shape(w)[m:-1]) != W:
            raise ValueError('ww[%d] has the sample stack W = %s once its %d jet axes are read; ww[0] has W = %s. '
                             'All modes share one W (is the jet shape right?)'
                             % (i, tuple(np.shape(w)[m:-1]), m, W))
        if np.shape(w)[-1] != shape[i]:
            raise ValueError('ww[%d] has the mode size %d; expected N_%d = %d' % (i, np.shape(w)[-1], i, shape[i]))
    return W


def check_sample(
        kind:    str,                      # 'probe' | 'apply' | 'entries'
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); entries: ()
        sample:  typ.Any,                  # P_in_i⊗V_i (probe, apply: the input jets ww) | index^d (entries)
        shape:   typ.Sequence[int],        # the mode sizes N_i, len=d
) -> None:                                 # P_in_i⊗V_i: d arrays F_in_i+W+(Ni,), each with len(order) jet axes
                                           #   of size >= 1 and one W for all; or index^d, (d,)+W, integer
    """Check the form and the shapes of a sample against the jet shape and the mode sizes; raise a ``ValueError``
    if wrong.

    What a good sample is:

    - for ``'probe'`` and ``'apply'``, the input jets ``ww``: a tuple or a list of ``d`` arrays, the ``i``-th of
      shape ``F_in_i + W + (N_i,)``. Its first ``m = len(order)`` axes are the jet axes, of sizes of its own, each
      at least 1 (an input with fewer slots than the box is zero beyond them; one with more is not read beyond
      the box); then the sample stack ``W``, the same for every mode; then the mode axis, of size ``N_i``;
    - for ``'entries'``, one integer array ``index`` of shape ``(d,) + W``, with ``order = ()``: the entries kind
      has no jets.

    **What a shape cannot say.** How many leading axes of ``ww[i]`` are jet axes is not in its shape: ``W`` has any
    number of axes. This function reads the first ``len(order)`` axes as jet axes and the axes between them and the
    last as ``W``, and requires one ``W`` for all modes. A sample of the wrong form for the jet shape is caught when
    the modes' ``W`` then disagree or an input has too few axes; but an input jet given with ``order = ()`` (a
    forgotten jet shape), or a sample whose every mode has the same jet sizes, can read as one more axis of ``W``
    and pass; and a jet shape with one variable too many reads an axis of ``W`` as a jet axis (``(1, 1)`` given for a
    line), and passes too. The jet shape is never inferred from the sample; say it.

    This is the ragged form of a sample. Vectors packed for the uniform layout, one array ``(d,) + F_in + W + (N,)``,
    are not accepted: check before packing. The values are not looked at (an index out of range is not caught).
    Shapes are static, so the check also runs under ``jax.jit``.

    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    sample
        The input jets ``ww``, or ``index`` for the entries kind.
    shape: Sequence[int]
        The mode sizes ``(N_0, ..., N_(d-1))`` of the tensor the sample is for.

    Raises
    ------
    ValueError
        Naming what is wrong; and for a jet shape given to the entries kind.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    check_data
    check_weight
    affine_jet

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> shape = (4, 5, 6)
    >>> ww = [np.random.randn(7, N) for N in shape]             # W = (7,)
    >>> pp = [np.random.randn(7, N) for N in shape]
    >>> jets.check_sample('probe', (), ww, shape)               # good: returns nothing
    >>> jets.check_sample('apply', (2,), jets.affine_jet(ww, pp), shape)       # input jets of the line ww + s pp
    >>> jets.check_sample('entries', (), np.zeros((3, 7), dtype=int), shape)

    Inputs with too few axes for the jet shape, and modes of different jet sizes read with too few jet axes:

    >>> jets.check_sample('apply', (1, 2), ww, shape)          # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: ww[0] has shape (7, 4): too few axes for the jet shape, which has 2 jet axes, before ...
    >>> mixed = [np.random.randn(2, 7, 4), np.random.randn(3, 7, 5), np.random.randn(1, 7, 6)]  # F_in: (2,), (3,), (1,)
    >>> jets.check_sample('probe', (2,), mixed, shape)          # good: one jet axis, sizes of their own
    >>> jets.check_sample('probe', (), mixed, shape)            # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: ww[1] has the sample stack W = (3, 7) once its 0 jet axes are read; ww[0] has W = (2, 7). ...

    The trap: input jets that all have the same jet sizes, given with no jet shape, pass, their jet axis read as
    one more sample axis:

    >>> jets.check_sample('probe', (), jets.affine_jet(ww, pp), shape)        # passes: W read as (2, 7)
    """
    order = _kind_and_order(kind, order, 'check_sample')
    d = len(shape)
    if kind == 'entries':
        if isinstance(sample, (tuple, list)):
            raise ValueError('index must be one integer array of shape (d,)+W with d=%d; got a %s'
                             % (d, type(sample).__name__))
        index_shape = tuple(np.shape(sample))
        if len(index_shape) < 1 or index_shape[0] != d:
            raise ValueError('index must have shape (d,)+W with d=%d; got shape %s' % (d, index_shape))
        if not np.issubdtype(np.dtype(sample.dtype), np.integer):
            raise ValueError('index must be an integer array; got dtype %s' % (np.dtype(sample.dtype),))
        return
    _require_input_jets(sample, shape, len(order))


def _check_of_type_of_z(
        kind:         str,
        order:        typ.Tuple[int, ...],  # read
        sample:       typ.Any,              # a good sample
        value:        typ.Any,              # y or a weight: probe len=d or a mode-leading array; else one array
        stack_shape:  typ.Tuple[int, ...],  # C
        what:         str,                  # 'the data y' or 'the weight', for the messages
        exact:        bool = False,         # True (y): z's shape but for C axes of 1, one C pattern; False (the
                                            #   weight): each axis 1 or z's size
) -> None:
    '''The rule of a data-space object, against ``z``'s shape read from the sample and the stack: for ``'probe'`` exactly
    ``d`` arrays (a tuple, a list, or one array whose first axis is the mode, of length exactly ``d``), each of shape
    ``F + W + C + (N_i,)``; for ``'apply'`` one array ``F + W + C``, for ``'entries'`` ``W + C``. ``exact`` (``y``):
    that shape exactly but that each ``C`` axis may be 1, the ``d`` arrays of probe data with one pattern of size-1
    ``C`` axes; not ``exact`` (the weight): each axis 1 or that size.'''
    m = len(order)
    F = tuple(n + 1 for n in order)
    C = tuple(int(n) for n in stack_shape)
    W = tuple(np.shape(sample)[1:]) if kind == 'entries' else tuple(np.shape(sample[0])[m:-1])
    describe = '(F = %s, W = %s, C = %s)' % (F, W, C)
    if kind == 'probe':
        d = len(sample)
        if isinstance(value, (tuple, list)):
            count = len(value)
        else:
            count = int(np.shape(value)[0]) if np.ndim(value) >= 1 else None
        if count != d:
            raise ValueError('%s of the probe kind has exactly d = %d arrays, one per mode: a tuple, a list, or one '
                             'array whose first axis is the mode, of length d (a mode axis of 1 is not broadcast); got '
                             '%s' % (what, d, 'shape %s' % (tuple(np.shape(value)),) if count is None or not
                                     isinstance(value, (tuple, list)) else '%d arrays' % count))
        pairs = [(' (mode %d)' % i, value[i], F + W + C + (int(np.shape(sample[i])[-1]),), 'F+W+C+(N_%d,)' % i)
                 for i in range(d)]
    else:
        if isinstance(value, (tuple, list)):
            raise ValueError('%s of the %s kind is one array, of the type of z; got a %s of length %d'
                             % (what, kind, type(value).__name__, len(value)))
        pairs = [('', value, (F + W + C) if kind == 'apply' else (W + C), 'F+W+C' if kind == 'apply' else 'W+C')]
    first = (m if kind != 'entries' else 0) + len(W)
    loose = range(first, first + len(C)) if exact else range(len(F + W + C) + 1)   # the axes that may be 1
    rule = ('exactly that shape, but that each C axis may be 1 (data shared by a stack); never the stack of directions '
            'K' if exact else 'the same rank, each axis 1 or that size, never the stack of directions K')
    for where, array, expected, form in pairs:
        got = tuple(np.shape(array))
        if len(got) != len(expected) or any(a != b and not (k in loose and a == 1)
                                            for k, (a, b) in enumerate(zip(got, expected))):
            raise ValueError('%s of the %s kind%s has shape %s; it is of the type of z, whose array there has shape %s '
                             '= %s %s: %s' % (what, kind, where, got, form, expected, describe, rule))
    if exact and kind == 'probe':
        patterns = [tuple(np.shape(array)[k] for k in loose) for _, array, _, _ in pairs]
        for i, pattern in enumerate(patterns):
            if pattern != patterns[0]:
                raise ValueError('%s of the probe kind: the d arrays have one pattern of size-1 C axes; mode 0 has the '
                                 'C axes %s, mode %d %s; write the shared ones out with np.broadcast_to'
                                 % (what, patterns[0], i, pattern))


def check_data(
        kind:         str,                      # 'probe' | 'apply' | 'entries'
        order:        typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        sample:       typ.Any,                  # P_in_i⊗V_i (the input jets ww) | index^d, a good sample
        y:            typ.Any,                  # Y*, z's shape, only its C axes may be 1: probe len=d (or (d,)+...),
                                                #   elm_shape=F+W+C+(Ni,); apply F+W+C; entries W+C
        stack_shape:  typ.Tuple[int, ...] = (), # C, the model's stack of base points; () for an unstacked model
) -> None:
    """Check the form and the shapes of the data ``y`` against a sample and the model's stack; raise a ``ValueError``
    if wrong.

    The data are of the type of ``z``, on the full box ``F = (n_1 + 1, ..., n_m + 1)`` whatever the input jet sizes,
    and with the model's stack ``C``: for ``'probe'`` ``d`` arrays (a tuple, a list, or one array whose first axis is
    the mode, of length exactly ``d``), the ``i``-th of shape ``F + W + C + (N_i,)``; for ``'apply'`` one array of shape
    ``F + W + C``; for ``'entries'`` one array of shape ``W + C``. **The shape is exact, but that each ``C`` axis may
    be 1**: data shared by every model of a stack have size-1 ``C`` axes, and the ``d`` arrays of probe data have one
    pattern of them. Data the same for every sample are not a dataset (one sample's data passed against many): a
    size-1 ``W``, jet or edge axis is refused, as the engine refuses it. The rank is exact, so data of a stacked model
    checked without its ``stack_shape`` fail by rank. Data measured only up to a total degree are given in the box,
    with a zero block weight on the slots not measured. ``W``, ``d`` and the mode sizes are read from the sample,
    which is taken to be good: call :py:func:`check_sample` on it first. Probe data packed for the uniform layout pass
    only where every ``N_i`` is the padded ``N`` (the checkers take the unpadded form).

    **What a shape cannot say** (the trap of :py:func:`check_sample`). ``W`` is read off the sample with the jet
    shape given, which is never inferred. With a forgotten jet shape (``order = ()``), input jets read as one more
    axis of ``W``, and data whose leading axes happen to have the input jet sizes pass as data with no jets (the
    last example). Axes given in another order pass when their sizes coincide. Say the jet shape.

    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker (the engine checks the same rule
    on entry). It is the checker of ``y`` and of a residual, not of a weight, whose ``W`` axes may be 1: the batch's
    weight is checked by :py:func:`check_weight`.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    sample
        A good sample for ``kind`` and ``order`` (see :py:func:`check_sample`).
    y: tuple of NDArray or NDArray
        The data, of the type of ``z``.
    stack_shape: tuple of int
        The model's stack of base points ``C``; ``()`` (the default) for an unstacked model.

    Raises
    ------
    ValueError
        Naming what is wrong; and for a jet shape given to the entries kind.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    check_sample
    check_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> ww = [np.random.randn(7, N) for N in (4, 5, 6)]         # W = (7,)
    >>> pp = [np.random.randn(7, N) for N in (4, 5, 6)]
    >>> line = jets.affine_jet(ww, pp)                          # F_in = (2,)
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7)))                         # F + W: good
    >>> jets.check_data('probe', (2,), line, [np.zeros((3, 7, N)) for N in (4, 5, 6)])
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7, 2)), stack_shape=(2,))    # F + W + C, C = (2,)
    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7, 1)), stack_shape=(2,))    # shared by the stack: good

    Data on the input's jet sizes, not on the full box:

    >>> jets.check_data('apply', (2,), line, np.zeros((2, 7)))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (2, 7); it is of the type of z, ...

    Data of a stacked model, checked without its stack, fail by rank:

    >>> jets.check_data('apply', (2,), line, np.zeros((3, 7, 2)))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (3, 7, 2); it is of the type of z, ...

    One datum per slot, the same for every sample, is not a dataset (a ``W`` of 1):

    >>> jets.check_data('apply', (2,), line, np.zeros((3, 1)))  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the data y of the apply kind has shape (3, 1); ...

    The trap: the jets of the line at ``(1,)``, checked with the jet shape forgotten, pass as data with no jets
    (``W`` read as ``(2, 7)``):

    >>> jets.check_data('apply', (), line, np.zeros((2, 7)))   # passes: it should have been order=(1,)
    """
    order = _kind_and_order(kind, order, 'check_data')
    _check_of_type_of_z(kind, order, sample, y, stack_shape, 'the data y', exact=True)


def check_weight(
        kind:         str,                      # 'probe' | 'apply' | 'entries'
        order:        typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...). entries: ()
        sample:       typ.Any,                  # P_in_i⊗V_i (the input jets ww) | index^d, a good sample
        weight:       typ.Optional[typ.Any],    # omega, of the type of z (each axis 1 or z's size), or None
        stack_shape:  typ.Tuple[int, ...] = (), # C, the model's stack of base points; () for an unstacked model
) -> None:
    """Check the form and the shapes of a weight against a sample and the model's stack; raise a ``ValueError`` if
    wrong.

    The weight ``omega`` is of the type of ``z``, by the rule of :py:func:`check_data`: for ``'probe'`` ``d`` arrays (a
    tuple, a list, or one array whose first axis is the mode, of length exactly ``d``), each of the shape of ``z``'s
    array, ``F + W + C + (N_i,)``, up to axes of size 1; for ``'apply'`` ``F + W + C``; for ``'entries'`` ``W + C``. A
    size of 1 is the same weight along that axis: a weight per slot has size 1 on ``W``, ``C`` and the edge, a weight
    per sample size 1 on the jet axes. :py:func:`blocks_to_weight` makes one from a value per block (per mode and slot,
    per slot, or one number), the form older code used, which is refused here unless it coincides with the full form
    (no samples axes, no stack). ``None`` is good and means ones. The weight never carries the stack of directions
    ``K``.

    A shape check cannot see what the axes mean: axes given in another order pass when their sizes coincide. And the
    jet shape is taken as given, never inferred (the trap of :py:func:`check_sample`): with a forgotten jet shape the
    weight is checked against the wrong ``z``, and caught only if it then has the wrong shape.

    This is a checker, not a guarantee: no backend function calls it but
    :py:meth:`~t3toolbox.backend.fitting.LeastSquaresBatch.check`, itself a checker. The engine checks a stricter rule
    on entry: the oracle passes the weight to it as the full weight, whose jet and edge axes are exact.

    Parameters
    ----------
    kind: str
        ``'probe'``, ``'apply'`` or ``'entries'``.
    order: tuple of int
        The jet shape. ``()`` for no jets, and the only one the entries kind takes.
    sample
        A good sample for ``kind`` and ``order`` (see :py:func:`check_sample`).
    weight: tuple of NDArray or NDArray, or None
        The weight.
    stack_shape: tuple of int
        The model's stack of base points ``C``; ``()`` (the default) for an unstacked model.

    Raises
    ------
    ValueError
        Naming the shape found and the shape expected; and for a jet shape given to the entries kind.
    TypeError
        If ``order`` is not a tuple of integers.

    See Also
    --------
    check_sample
    check_data
    blocks_to_weight

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.jets as jets
    >>> np.random.seed(0)
    >>> ww = [np.random.randn(7, N) for N in (4, 5, 6)]         # W = (7,)
    >>> line = jets.affine_jet(ww, [np.random.randn(7, N) for N in (4, 5, 6)])
    >>> y = [np.zeros((3, 7, N)) for N in (4, 5, 6)]            # probe at (2,): F + W + (N_i,)
    >>> jets.check_weight('probe', (2,), line, [np.ones((3, 7, N)) for N in (4, 5, 6)])   # per entry: good
    >>> jets.check_weight('probe', (2,), line, np.ones((3, 1, 7, 1)))                     # per sample: good
    >>> jets.check_weight('apply', (2,), line, None)                                     # None is ones

    A weight per mode and slot, from its blocks:

    >>> per_mode_and_slot = np.array([[1.0, 0.5, 0.25]] * 3)
    >>> jets.check_weight('probe', (2,), line, jets.blocks_to_weight('probe', (2,), per_mode_and_slot, y))

    The blocks themselves are not of the type of ``z``:

    >>> jets.check_weight('probe', (2,), line, per_mode_and_slot)    # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: the weight of the probe kind (mode 0) has shape (3,); it is of the type of z, ...
    """
    order = _kind_and_order(kind, order, 'check_weight')
    if weight is None:
        return
    _check_of_type_of_z(kind, order, sample, weight, stack_shape, 'the weight')
