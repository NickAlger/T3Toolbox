'''The least-squares fit: its data (the batch), its rule (the oracle), the model at a point that the optimizers drive
(:py:class:`LocalModel`, :py:func:`local_model`, :py:func:`point_objective`), the default draw and the reduction of a
start to minimal ranks (:py:func:`ragged_minimal`, :py:func:`uniform_minimal`).

A fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` the residual of a sampling kind (probe, apply or entries) at
a jet shape ``order``, and ``M`` the batch's data metric. :py:class:`LeastSquaresBatch` holds the measurements: their
kind and jet shape (static), the sample, ``y``, the weights, the minibatch scale and the drawn indices; it checks itself
against a model, draws from itself, counts its samples and applies its data metric. :py:class:`LeastSquaresOracle` is
the objective's rule, with no fields: it answers what an optimizer asks at a frame or a corewise point (``f``, ``g``,
``Jp``, ``JtJp``, ``Kp``, the block sums, ...) on a batch, through one call of the engine
:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`. What the oracle returns is ``Jp = 𝒥p``
(in ``Y*``), and the covectors ``g = 𝒥ᵀ(M r)`` and ``JtJp = 𝒥ᵀ M 𝒥p`` (in ``T*``), with ``𝒥`` the Jacobian of
``z`` at the frame and ``M`` the batch's data metric (its minibatch scale inside). The geometry (manifold or corewise,
:py:mod:`t3toolbox.backend.optimization.geometry`) is the other half of a fit: it supplies the Riesz map ``T* -> T``
(``geometry.riesz``: the orthogonal projection onto the gauged coordinates on the manifold; on the corewise geometry
the identity, or the per-group mean of tied factors), which turns a covector into a direction;
:py:mod:`t3toolbox.backend.optimization.optimizers` composes the two.
'''

import math
import numbers
from dataclasses import dataclass
from types import ModuleType
from typing import Annotated, Any, Callable, ClassVar, List, Optional, Sequence, Tuple, Union

import dataclasses as dc

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.sampling.sampling_types import INDEX, INPUT_JETS
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.t3_svd as t3_svd
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
from t3toolbox.backend.optimization.regularization import require_unstacked_for_regularizer

if jax_available:
    import jax

__all__ = [
    'LeastSquaresOracle',
    'LeastSquaresBatch',
    'LocalModel',
    'CurvatureState',
    'local_model',
    'point_objective',
    'flat_draw',
    'ragged_minimal',
    'uniform_minimal',
]


# --------------------------------------------------------------------------------------------------
# The flat draw over the sample stack W: flatten W's axes into one and gather the drawn positions. The
# batch's `take` uses it for the sample (and, through `_take_W`, for y and the full weight), wherever W sits in
# the array. A USER-supplied draw bypasses it entirely.
# --------------------------------------------------------------------------------------------------
def _flat_gather(
        arr:     NDArray,    # an array carrying the probe stack W
        w_start: int,        # axis where W begins
        n_w:     int,        # number of W axes (flattened to one, then gathered)
        idx:     NDArray,    # int -- the drawn flat positions over the combined W axis
) -> NDArray:                # arr with its W axes replaced by one axis of len(idx)
    '''Flatten ``arr``'s ``n_w`` W-axes (from ``w_start``) into one and gather ``idx`` along it.'''
    use_jax = is_jax_ndarray(arr)
    xnp, _, _ = get_backend(False, use_jax)
    sh = np.shape(arr)
    return xnp.take(xnp.reshape(arr, sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx, axis=w_start)


#####################################################################
#########    The least-squares oracle and its batch (P14)    ########
#####################################################################
# The fitting layer's extension point (graded messages, Part 1): an oracle answers a query at a frame through the
# engine, its batch holds the data.

_KINDS = ('probe', 'apply', 'entries')
_HOLD_LIST = ('xi', 'mu', 'nu', 'eta', 'r')            # Part 1's fixed hold list (7.2, "as today")
_SCALED = ('f', 'g', 'JtJp', 'Jp_norm_sq', 'Kp', 'r_block_sumsq')   # the minibatch scale's reach (O-21), with the
                                                                      #   oracle's own y_block_sumsq and f_resolution


def _read_kind_and_order(
        kind:   str,               # 'probe' | 'apply' | 'entries'
        order:  Tuple[int, ...],   # a tuple of nonnegative ints; entries: ()
        who:    str,               # the class the words name: 'LeastSquaresBatch', or the frontend's
) -> Tuple[
    str,                           # the kind
    Tuple[int, ...],               # the order, Python ints
]:
    '''The kind and the order of a least-squares batch, checked (structural, always): the kind one of ``_KINDS``, the
    order a tuple of nonnegative integers, ``()`` for entries. The one reader of the two batch classes, the backend's
    and the frontend's (:py:class:`t3toolbox.fitting.LeastSquaresBatch`), each message naming the caller's class.'''
    if not isinstance(kind, str):
        raise TypeError('%s: the kind is a string, one of %s, the first argument: '
                        '%s(kind, order, sample, y, *, block_weight=..., full_weight=..., '
                        'minibatch_scale=..., drawn_indices=...); got a %s' % (who, _KINDS, who, type(kind).__name__))
    if kind not in _KINDS:
        raise ValueError('%s: unknown kind %r; expected one of %s' % (who, kind, _KINDS))
    order = contractions._read_order(order, who)
    if kind == 'entries' and order != ():
        raise ValueError("%s: the entries kind has no jets: its order is (), got %r "
                         "(a derivative of entries is the apply kind at the one-hot jet)" % (who, order))
    return kind, order


@dataclass(frozen=True, eq=False, init=False)
class LeastSquaresBatch:
    """The measurements of a least-squares fit: their kind and jet shape, the sample, the data and the two weights.

    A registered pytree: ``kind`` and ``order`` are static (jax ``aux_data``: a compiled program is for one kind and
    one jet shape, the same for every draw of a fit), every other field a leaf (``None`` allowed). Every field after
    ``y`` is keyword-only, so that no positional call puts a scale in a weight:
    ``LeastSquaresBatch('probe', (2,), ww, y, block_weight=b)``.

    - ``kind``: ``'probe'``, ``'apply'`` or ``'entries'``; ``order``: the jet shape of the sample and the data, a
      tuple of nonnegative integers (``()`` for no jets; the entries kind takes ``()`` only). Both are checked when the
      batch is made, and ``order`` is kept as Python ints.
    - ``sample``: the input jets ``ww`` (probe, apply: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``, or packed
      ``(d,)+F_in+W+(N,)`` on the uniform layout, :py:func:`~t3toolbox.backend.optimization.uniform_fitting.pack_batch`), or the
      integer ``index`` (entries: ``len=d``, ``elm_shape=W``, numpy's multi-index; packed ``(d,)+W``).
    - ``y``: the data, exactly ``z``'s shape with the model's stack of base points ``C``: probe ``F+W+C+(Ni,)`` per
      mode (a tuple or a list of ``d`` arrays; packed ``(d,)+F+W+C+(N,)`` on the uniform layout), apply ``F+W+C``,
      entries ``W+C``. Only its ``C`` axes may be 1 (data shared by a stack); data the same for every sample are not a
      dataset. - ``block_weight``: one number per block, a mode at a slot (probe, ``(d,)+F``), a slot (apply, ``F``) or
      all of the data (entries, ``()``, a number), the same array on both layouts. ``full_weight``: one number per
      measured number, in ``y``'s form and of ``z``'s shape, each ``W`` and ``C`` axis 1 or full (a weight the same for
      every sample has ``W`` axes of 1), the mode, jet and edge axes exact. ``None`` is ones. They multiply: the data
      metric is ``M = gamma * block_weight**2 * full_weight**2`` (:py:meth:`data_metric`). - ``minibatch_scale``:
      ``gamma``, ``n / b`` on a batch drawn by :py:meth:`take`, ``None`` (one) on a full batch; ``drawn_indices``: the
      flat sample indices a draw took, relative to the batch it was taken from.

    The frontend has its own class of this name, :py:class:`t3toolbox.fitting.LeastSquaresBatch`, whose packed per-mode
    members are ``PackedVectors``; it hands this class its ``.data``. This class's ``repr`` names its module.

    The arrays are checked against a model by :py:meth:`check`, which the frontend calls where a batch enters, never by
    the oracle's ``query`` (the engine, and the oracle's own sums of the data, check the rule of ``y`` and the
    weights).

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresBatch
    >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
    >>> batch = LeastSquaresBatch('apply', (), ww, np.zeros(10))
    >>> print(batch.kind, batch.order, batch.n_measurements)
    apply () 10

    A batch made without its kind and jet shape fails at once (here on the missing third argument; with more
    positional arguments, on the kind):

    >>> LeastSquaresBatch(ww, np.zeros(10))                                   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    TypeError: LeastSquaresBatch.__init__() missing 1 required positional argument: 'sample'
    """
    # The patterns of the members are their kind's (the class doc; sampling_types names them): no one pattern per field.
    kind:             str                                                        # 'probe' | 'apply' | 'entries'; static
    order:            Tuple[int, ...]                                            # the jet shape, Python ints; static
    sample:           Union[Sequence[Union[NDArray, int]], NDArray]              # the input jets, or the index
    y:                Optional[Union[Sequence[NDArray], NDArray, float]] = None  # Y*, of the type of z

    block_weight:     Optional[Union[NDArray, float]] = None                     # one number per block; None = ones
    full_weight:      Optional[Union[Sequence[NDArray], NDArray, float]] = None  # of z's type, in y's form; None = ones
    minibatch_scale:  Optional[Union[float, NDArray]] = None                     # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    Optional[NDArray] = None                                   # the draw, flat over the samples W

    def __init__(
            self,
            kind:             str,              # 'probe' | 'apply' | 'entries'
            order:            Tuple[int, ...],  # nonnegative ints; entries: ()
            sample:           Union[Sequence[Union[NDArray, int]], NDArray],
            y:                Optional[Union[Sequence[NDArray], NDArray, float]] = None,
            *,
            block_weight:     Optional[Union[NDArray, float]] = None,
            full_weight:      Optional[Union[Sequence[NDArray], NDArray, float]] = None,
            minibatch_scale:  Optional[Union[float, NDArray]] = None,
            drawn_indices:    Optional[NDArray] = None,
    ) -> None:
        kind, order = _read_kind_and_order(kind, order, 'LeastSquaresBatch')
        for name, value in (('kind', kind), ('order', order), ('sample', sample), ('y', y),
                            ('block_weight', block_weight), ('full_weight', full_weight),
                            ('minibatch_scale', minibatch_scale), ('drawn_indices', drawn_indices)):
            object.__setattr__(self, name, value)

    def __eq__(self, other):
        raise TypeError('LeastSquaresBatch: == is not defined on array-carrying records; compare the fields you mean')

    __hash__ = None

    def __repr__(self) -> str:
        '''The kind, the jet shape and the form, never the arrays:
        ``t3toolbox.backend.optimization.fitting.LeastSquaresBatch(kind='apply', order=(), ragged)``.'''
        members = (self.sample, self.y, self.full_weight) if self.kind == 'probe' else (self.sample,)
        forms = [packing._form(m) for m in members if m is not None]
        form = next((f for f in forms if f is not None), None) or 'no per-mode member'
        return 't3toolbox.backend.optimization.fitting.LeastSquaresBatch(kind=%r, order=%r, %s)' % (self.kind, self.order, form)

    def data_metric(
            self,
            r: Union[Sequence[NDArray], NDArray, float],   # Y*, of the type of z (no K), on this batch's samples: the
                                                           #   kind's metric parses it
    ) -> Union[Tuple[NDArray, ...], NDArray]:              # M r: Y, gamma * block_weight**2 * full_weight**2 * r
        """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``: the metric of its kind
        (:py:func:`~t3toolbox.backend.sampling.jets.probe_data_metric`, ``apply_data_metric`` or ``entries_data_metric``) with
        the batch's order, its two weights and its minibatch scale. The call that cannot forget the scale of a drawn
        batch. ``r`` is checked as the metric checks it (the batch's full weight has no ``K`` axis, so an ``r`` with a
        stack of directions raises when the batch has a full weight; the block weight needs none). It holds no masks:
        it computes on the padded slots like any others.

        >>> import numpy as np
        >>> from t3toolbox.backend.optimization.fitting import LeastSquaresBatch
        >>> y = np.ones((3, 4))                                             # apply: F + W, F = (3,), W = (4,)
        >>> batch = LeastSquaresBatch('apply', (2,), None, y, block_weight=np.array([1.0, 2.0, 3.0]),
        ...                           minibatch_scale=0.5)
        >>> print(batch.data_metric(y)[:, 0].tolist())                     # 0.5 * block_weight**2 * r, slot by slot
        [0.5, 2.0, 4.5]

        The two weights multiply. A full weight of one value per sample has the apply kind's jet axis exact:

        >>> per_sample = np.broadcast_to(np.array([2.0, 1.0, 1.0, 1.0]), (3, 4))   # F + W: sample 0 weighs 2
        >>> both = LeastSquaresBatch('apply', (2,), None, y, block_weight=np.array([1.0, 2.0, 3.0]),
        ...                          full_weight=per_sample)
        >>> print(both.data_metric(y)[:, 0].tolist(), both.data_metric(y)[:, 1].tolist())
        [4.0, 16.0, 36.0] [1.0, 4.0, 9.0]
        """
        if self.kind == 'entries':
            return jets.entries_data_metric(r, self.block_weight, self.full_weight, self.minibatch_scale)
        metric = jets.probe_data_metric if self.kind == 'probe' else jets.apply_data_metric
        return metric(self.order, r, self.block_weight, self.full_weight, self.minibatch_scale)

    # ------------------------------------------------------------------ checks, counts, draws
    def check(
            self,
            shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],   # the model's mode sizes
            stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),              # its stack of base points
    ) -> None:
        '''Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``, on its
        ragged form (check before packing), with the checkers of :py:mod:`~t3toolbox.backend.sampling.packing` for its kind:
        the sample (:py:func:`~t3toolbox.backend.sampling.packing.check_vectors`, or for entries
        :py:func:`~t3toolbox.backend.sampling.packing.check_index`), ``y`` (``check_<kind>_data``: ``z``'s shape exactly but
        that each ``C`` axis may be 1) and the full weight (``check_<kind>_full_weight``: ``z``'s shape but that each
        ``W`` and each ``C`` axis may be 1, the ``d`` arrays of a probe full weight with one pattern of them); the block
        weight exactly the block shape, ``(d,) + F``, ``F`` or ``()``. A wrong container (a packed member: check before
        packing) is a ``TypeError``, anything else a ``ValueError`` naming what is wrong. The ranks are exact, so
        neither ``y`` nor a weight carries the stack of directions ``K``, and data of a stacked model checked without
        its ``stack_shape`` fail by rank. A checker: the oracle's ``query`` does not call it; the frontend does,
        where a batch enters.

        >>> import numpy as np
        >>> from t3toolbox.backend.optimization.fitting import LeastSquaresBatch
        >>> ww = [np.ones((10, N)) for N in (4, 5, 6)]                            # W = (10,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1))).check((4, 5, 6), stack_shape=(2,))   # y for C = (2,)
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 3))).check((4, 5, 6), stack_shape=(2,))
        ... # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: the data y of the apply kind has shape (10, 3); it is of the type of z, ...

        A full weight the same for every sample, one per base point; and a block weight of another shape:

        >>> batch = LeastSquaresBatch('apply', (), ww, np.zeros((10, 1)), block_weight=2.0, full_weight=np.ones((1, 2)))
        >>> batch.check((4, 5, 6), stack_shape=(2,))
        >>> LeastSquaresBatch('apply', (), ww, np.zeros((10, 1)), block_weight=np.ones(10)).check((4, 5, 6), (2,))
        ... # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        ValueError: LeastSquaresBatch.check: the block weight has shape (10,); the block weight of the apply kind ...
        '''
        s = match_types(LeastSquaresBatch.check, locals())
        if self.kind == 'entries':
            packing.check_index(self.sample, shape)
            if self.y is not None:
                packing.check_entries_data(self.y, self.sample, stack_shape)
            if self.full_weight is not None:
                packing.check_entries_full_weight(self.full_weight, self.sample, stack_shape)
        else:
            packing.check_vectors(self.sample, self.order, shape)
            if self.kind == 'probe':
                check_data, check_full_weight = packing.check_probe_data, packing.check_probe_full_weight
            else:
                check_data, check_full_weight = packing.check_apply_data, packing.check_apply_full_weight
            if self.y is not None:
                check_data(self.y, self.sample, self.order, stack_shape)
            if self.full_weight is not None:
                check_full_weight(self.full_weight, self.sample, self.order, stack_shape)
        F = tuple(n + 1 for n in self.order)
        block_shape = ((s['d'],) if self.kind == 'probe' else ()) + (F if self.kind != 'entries' else ())
        jets._read_block_weight(self.block_weight, block_shape, self.kind, self.order, 'LeastSquaresBatch.check')

    def _sample_stack(
            self,
    ) -> Tuple[
        Tuple[int, ...],   # W, the sample stack
        int,               # where W starts: in each array of a ragged sample, or in the one array of a packed one
    ]:
        '''The sample stack ``W`` and where it starts, read by a parse of the sample with its kind's pattern, in either
        form: ``INPUT_JETS`` with ``len(order)`` jet axes first (``W`` after the jets in each array of ragged input
        jets, after the mode axis and the jets in packed ones), ``INDEX`` (``W`` the whole of each member of a ragged
        index, every axis after the mode axis of a packed one). A sample of neither form is a ``TypeError``.'''
        s = match_types('LeastSquaresBatch', given={'F': (0,) * len(self.order)},
                        notes={'sample': _sample_note(self.sample)},
                        sample=(self.sample, INDEX if self.kind == 'entries' else INPUT_JETS))
        if s['d'] == 0:
            raise ValueError('LeastSquaresBatch: the sample has no member: one array per mode, d >= 1')
        return s['W'], len(self.order) + (1 if s['form'] == 'uniform' else 0)

    @property
    def n_measurements(self) -> int:                          # |W|, the number of samples
        '''The number of samples, ``prod(W)``: the population a draw takes from
        (:py:func:`~t3toolbox.backend.optimization.fitting.flat_draw`).'''
        return math.prod(self._sample_stack()[0])

    def take(
            self,
            indices: Annotated[NDArray, Spec(tags='int', shape='(b,)')],   # flat positions over W; b static
    ) -> 'LeastSquaresBatch':                                              # the drawn batch, W flattened to (b,)
        '''A draw: the samples at ``indices`` (flat over ``W``, which becomes one axis of ``b = len(indices)``), with
        ``minibatch_scale = n / b`` (times this batch's own scale) and ``drawn_indices = indices``, relative to this
        batch. The scale makes the drawn ``f`` (and every scaled output) an unbiased estimate of the full one under a
        uniform draw of ``b`` of the ``n`` samples. Traceable, ``b`` static. A ragged entries index is drawn member by
        member and returned as a tuple (numpy's multi-index; a ragged sample of input jets keeps its container). For a
        plain subset with no scale, such as a fixed validation slice, drop it:
        ``dataclasses.replace(sub, minibatch_scale=None)``.

        ``y`` is exactly ``z``'s shape on ``W``, and is gathered at ``indices``. The full weight is drawn like ``y``, or
        kept as it is when every one of its ``W`` axes is 1 (the same for every sample: one axis of 1 in their place,
        no gather); a full weight with some ``W`` axes of 1 is broadcast to the batch's ``W`` first. The block weight
        is constant over the samples and passes through unchanged. So a weight per sample is drawn with its samples,
        and a weight per slot stays one per slot. An object with fewer axes than the sample stack needs raises.

        >>> import dataclasses as dc
        >>> import numpy as np
        >>> from t3toolbox.backend.optimization.fitting import LeastSquaresBatch
        >>> batch = LeastSquaresBatch('apply', (), [np.ones((10, N)) for N in (4, 5, 6)], np.zeros(10))
        >>> sub = batch.take(np.array([0, 3]))
        >>> print(sub.y.shape, sub.minibatch_scale, sub.drawn_indices)
        (2,) 5.0 [0 3]
        >>> print(dc.replace(sub, minibatch_scale=None).minibatch_scale)          # a plain subset
        None

        A full weight per sample is drawn with the samples; one constant over the samples keeps its axis of 1; the
        block weight passes through:

        >>> per_sample = dc.replace(batch, full_weight=np.arange(10.0))
        >>> print(per_sample.take(np.array([0, 3])).full_weight)
        [0. 3.]
        >>> print(dc.replace(batch, full_weight=np.full((1,), 2.0)).take(np.array([0, 3])).full_weight)
        [2.]
        >>> print(dc.replace(batch, block_weight=0.5).take(np.array([0, 3])).block_weight)
        0.5

        An entries batch at numpy's multi-index draws each member:

        >>> index = np.nonzero(np.arange(24).reshape(2, 3, 4) % 5 == 0)      # d = 3 arrays, W = (5,)
        >>> sub = LeastSquaresBatch('entries', (), index, np.arange(5.0)).take(np.array([1, 4]))
        >>> print(type(sub.sample).__name__, [i.tolist() for i in sub.sample], sub.y.tolist())
        tuple [[0, 1], [1, 2], [1, 0]] [1.0, 4.0]
        '''
        s = match_types(LeastSquaresBatch.take, locals())
        W, start = self._sample_stack()
        n, n_w, m = math.prod(W), len(W), len(self.order)
        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):     # a tuple: numpy's index
            sample = tuple(_flat_gather(member, start, n_w, indices) for member in self.sample)
        elif isinstance(self.sample, (tuple, list)):
            sample = [_flat_gather(w, start, n_w, indices) for w in self.sample]
        else:
            sample = _flat_gather(self.sample, start, n_w, indices)
        y = _take_data_space(self.kind, m, W, self.y, indices, 'the data y')
        full = _take_data_space(self.kind, m, W, self.full_weight, indices, 'the full weight')
        scale = n / s['b']
        if self.minibatch_scale is not None:
            scale = self.minibatch_scale * scale
        return LeastSquaresBatch(self.kind, self.order, sample, y, block_weight=self.block_weight, full_weight=full,
                                 minibatch_scale=scale, drawn_indices=indices)


def _sample_note(
        sample: Any,  # the sample of a batch, as given
) -> str:         # the sentence a parse adds to its refusals
    if type(sample).__name__ == 'PackedVectors':
        return 'A PackedVectors is the frontend\'s: its .unpack() is the ragged form, its .array the packed one.'
    return ('The sample is a tuple or a list of d arrays (ragged) or one array whose first axis is the mode '
            '(uniform).')


_BATCH_LEAVES = ('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale', 'drawn_indices')

if jax_available:
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_LEAVES), (b.kind, b.order)),
        lambda aux, children: LeastSquaresBatch(*aux, **dict(zip(_BATCH_LEAVES, children))))


def _same_leaves(
        a:  Any,   # a direction: a pair of tuples of arrays, or a pair of supercores
        b:  Any,
) -> bool:         # the same object, or the same arrays leaf by leaf (identity)
    '''Whether two directions are the one direction: the same object, or containers of the very same arrays (a rebuilt
    tuple of the same arrays is the same direction). Never compares values.'''
    if a is b:
        return True
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same_leaves(p, q) for p, q in zip(a, b))
    return False


def _scale_tree(
        value:  Any,   # an array, or nested tuples of arrays (the blocks)
        scale:  Any,   # a float or a 0-d array (traced under jit)
) -> Any:
    if isinstance(value, (tuple, list)):
        return tuple(_scale_tree(item, scale) for item in value)
    return value * scale


def _y_metric_y_terms(
        batch:  LeastSquaresBatch,   # its kind, order, y (not None), block_weight and full_weight
        frame:  Tuple,               # any of the engine's four forms (frame_form): its layout, its N_i and its N
        W:      Tuple[int, ...],     # the sample stack, read off the sample
        C:      Tuple[int, ...],     # the stack of base points (frame_stack_shape)
) -> List[NDArray]:                  # y * M y at gamma = 1, of the type of z: one array per mode for a probe y on a
                                     #   ragged frame, else one array (the docstring)
    '''``y * M y`` at ``gamma = 1``, entry by entry at ``z``'s shape: the terms of the oracle's two sums of the data,
    ``<y, M y>`` per element of ``C`` and ``y_block_sumsq`` per block. ``M`` is the batch's data metric with its two
    weights, by :py:func:`~t3toolbox.backend.sampling.jets._metric` (the scale is ``query``'s, applied once to the sums).

    ``y``, the full weight and the block weight are first checked by the engine's rule, before anything is packed:
    ``y`` of ``z``'s shape but that each ``C`` axis may be 1, the full weight of ``z``'s shape but that each ``W`` and
    each ``C`` axis may be 1 (:py:func:`~t3toolbox.backend.sampling.packing._check_against_z`, against shapes read off the frame:
    on a ragged frame every probe object a tuple or a list, mode by mode against ``N_i``, as the engine reads it (one
    array: a ``TypeError``); on a uniform frame one packed array, whole against ``(d,) + F + W + C + (N,)`` (a tuple
    or a list: a ``TypeError`` naming ``pack_batch``));
    the block weight of exactly the block shape, ``(d,) + F``, ``F`` or ``()``
    (:py:func:`~t3toolbox.backend.sampling.jets._read_block_weight`, ``d`` the frame's). A ``ValueError`` (a ``TypeError`` for a
    wrong container: one array for a probe object on a ragged frame, a tuple or a list for apply or entries data or a
    block weight), so that a sum the engine is not asked for (``y_block_sumsq`` alone) neither broadcasts a size-1
    sample or structural axis nor places a block weight of another shape. Then ``y`` and the full weight are broadcast
    to ``z``'s shape, so a ``y`` shared by the stack counts in every element's sum, as in ``f``.

    On a ragged frame, mode by mode: one product per mode, ``F + W + C + (N_i,)``. On a uniform frame, one array: a
    ``y`` and the full weight are masked
    on the last axis with the frame's mode sizes, then one product, ``(d,) + F + W + C + (N,)``. Apply and
    entries: one array, as on both layouts. The block weight sits on the leading axes, never masked. The dtype is the
    promotion of ``y``'s with the metric's (the lowest floating precision of ``y`` and the weights given, ``_metric``'s
    rule).'''
    kind, order, y, block, full = batch.kind, batch.order, batch.y, batch.block_weight, batch.full_weight
    layout, _ = sampling_variables.frame_form(frame)
    mode_sizes = sampling_variables.frame_shape(frame)
    d, m = len(mode_sizes), len(order)
    F = tuple(n + 1 for n in order)
    describe = '(F = %s, W = %s, C = %s)' % (F, W, C)
    jets._read_block_weight(block, ((d,) if kind == 'probe' else ()) + (F if kind != 'entries' else ()), kind, order,
                            'LeastSquaresOracle.query')
    xnp, _, _ = get_backend(False, tree_contains_jax((y, block, full)))
    if kind != 'probe':                                     # one array, no edge, on both layouts
        z_shape = (F + W + C) if kind == 'apply' else (W + C)
        first = m if kind == 'apply' else 0
        for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
            _check_data_space(kind, value, z_shape, first, size_one, what, len(W), len(C), describe)
        y_z = xnp.broadcast_to(xnp.asarray(y), z_shape)
        full_z = None if full is None else xnp.broadcast_to(xnp.asarray(full), z_shape)
        return [y_z * jets._metric(y_z, block, full_z, None, xnp)]
    per_mode = tuple(F + W + C + (n,) for n in mode_sizes)
    if layout == 'ragged':                                  # mode by mode: a tuple or a list
                                                            #   (the core refuses one array)
        for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
            _check_data_space(kind, value, per_mode, m, size_one, what, len(W), len(C), describe)
        terms = []
        for i in range(d):
            y_z = xnp.broadcast_to(xnp.asarray(y[i]), per_mode[i])
            full_z = None if full is None else xnp.broadcast_to(xnp.asarray(full[i]), per_mode[i])
            terms.append(y_z * jets._metric(y_z, None if block is None else block[i], full_z, None, xnp))
        return terms
    N = sampling_variables.frame_padded_width(frame)
    packed = (d,) + F + W + C + (N,)
    for value, size_one, what in ((y, ('C',), 'the data y'), (full, ('W', 'C'), 'the full weight')):
        if value is not None and packing._form(value) != 'uniform':     # the batch is packed once (pack_batch)
            raise TypeError('LeastSquaresOracle.query: on a uniform frame %s of the probe kind is one packed array, '
                            '(d,)+F+W+C+(N,)%s' % (what, packing._packed_refusal_end(
                                value, 'pack the batch once with uniform_fitting.pack_batch(batch, N=%d)' % N)))
        _check_data_space(kind, value, packed, 1 + m, size_one, what, len(W), len(C), describe)
    y = _selected(y, mode_sizes, xnp)                                   # then mask
    full = None if full is None else _selected(full, mode_sizes, xnp)
    y_z = xnp.broadcast_to(y, packed)
    full_z = None if full is None else xnp.broadcast_to(full, packed)
    return [y_z * jets._metric(y_z, block, full_z, None, xnp)]          # then one product


def _check_data_space(
        kind:      str,
        value:     Any,                                                 # y or the full weight (None: nothing to check)
        expected:  Union[Tuple[int, ...], Sequence[Tuple[int, ...]]],   # z's shape: one, or d
        first:     int,                                                 # where W starts in each shape
        size_one:  Tuple[str, ...],                                     # ('C',) for y, ('W', 'C') for the full weight
        what:      str,                                                 # 'the data y' or 'the full weight'
        n_W:       int,
        n_C:       int,
        describe:  str,                                                 # what z's shape is made of, for the messages
) -> None:
    """``value`` against ``z``'s shapes read off the frame, by the rule core of :py:mod:`~t3toolbox.backend.sampling.packing`,
    the checkers' own: the axes of the stacks in ``size_one`` may be 1."""
    if value is None:
        return
    start = first if 'W' in size_one else first + n_W
    packing._check_against_z(kind, value, expected, tuple(range(start, first + n_W + n_C)), size_one, what, describe)


def _selected(
        x:           Annotated[NDArray, Spec(len='d', elm_shape='stack+(N[i],)')],  # packed: the edge padded
        mode_sizes:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],     # the real widths
        xnp:         ModuleType,                                                    # the array module of x
) -> Annotated[NDArray, Spec(len='d', elm_shape='stack+(N[i],)')]:                  # x, its padding zero
    """``x`` masked: the mask is on the mode axis and the edge (host numpy)."""
    match_types(_selected, locals())
    x = xnp.asarray(x)
    mask = prefix_mask(np.asarray(mode_sizes), x.shape[-1])
    mask = mask.reshape(mask.shape[:1] + (1,) * (x.ndim - 2) + mask.shape[-1:])
    return xnp.where(mask, x, xnp.zeros((), x.dtype))


def _take_W(
        array:    NDArray,           # one array of a data-space object, its W axes at w_start
        w_start:  int,               # m (an apply or entries array, a ragged probe mode); 1 + m (mode-leading)
        W:        Tuple[int, ...],   # the batch's sample stack
        indices:  NDArray,           # integers, flat positions over W
        what:     str,               # 'the data y' or 'the full weight', for the message
) -> NDArray:                        # W replaced by one axis: of 1 if every W axis was 1, else of len(indices)
    '''One array of ``y`` or the full weight, drawn: its ``W`` axes (each 1 or ``W``'s size) kept as one axis of 1 when
    every one is 1, else broadcast to ``W``, flattened and gathered at ``indices``.'''
    n_w = len(W)
    shape = tuple(np.shape(array))
    if len(shape) < w_start + n_w or any(a not in (1, b) for a, b in zip(shape[w_start:w_start + n_w], W)):
        raise ValueError('LeastSquaresBatch.take: %s has shape %s, whose axes %d to %d are not the sample stack W = '
                         '%s (each axis 1 or its size): it is not of the type of z'
                         % (what, shape, w_start, w_start + n_w - 1, W))
    xnp, _, _ = get_backend(False, is_jax_ndarray(array))
    if all(a == 1 for a in shape[w_start:w_start + n_w]):
        return xnp.reshape(array, shape[:w_start] + (1,) + shape[w_start + n_w:])
    full = xnp.broadcast_to(array, shape[:w_start] + W + shape[w_start + n_w:])
    return _flat_gather(full, w_start, n_w, indices)


def _take_data_space(
        kind:     str,               # 'probe' | 'apply' | 'entries'
        m:        int,               # the number of jet axes
        W:        Tuple[int, ...],   # the batch's sample stack
        value:    Any,               # y or the full weight, of the type of z: probe a tuple or a list of d arrays
                                     #   (ragged), or one packed array; else one array; None
        indices:  NDArray,           # integers, flat positions over W
        what:     str,               # 'the data y' or 'the full weight', for the message
) -> Any:                            # value drawn, its form kept; None for None
    '''``y`` or the full weight of a drawn batch (:py:meth:`LeastSquaresBatch.take`): its ``W`` axes start at ``m`` in
    an apply or entries array and in each array of a ragged probe object, and at ``1 + m`` in a packed probe array.'''
    if value is None:
        return None
    if kind == 'probe' and isinstance(value, (tuple, list)):
        return [_take_W(array, m, W, indices, what) for array in value]
    return _take_W(value, (1 + m) if kind == 'probe' else m, W, indices, what)


@dataclass(frozen=True, eq=False)
class LeastSquaresOracle(ValueHashedFields):
    """The least-squares oracle: ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (:py:meth:`LeastSquaresBatch.data_metric`, ``gamma * block_weight**2 * full_weight**2``), and what an optimizer
    asks of it at a frame, through one call of the engine.

    It is the objective's rule and has no fields (value-hashed, it rides as jax ``aux_data``); the measurements, their
    kind and their jet shape are its batch's, a :py:class:`LeastSquaresBatch` (``LeastSquaresBatch('apply', (), ww,
    y)`` for a plain fit, ``LeastSquaresBatch('probe', (2,), jets, y)`` along a line).

    :py:meth:`query` answers ``want`` at a frame (a manifold frame, or a corewise point ``(B, G)``, told from its
    structure by :py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_form`). At a manifold frame the point is
    given by its ``centers`` ``(Vc, Hc)``, which every output that reads the point needs (the engine raises without
    them); a corewise point is its own cores and takes none. On a corewise point a direction has one
    form, the raw one: the oracle passes ``core_directions`` when it is given, else the ``coordinates`` it is given, as
    ``core_directions``; given both, they must be the same direction (the same object, or the same arrays), else a
    ``ValueError``. The **minibatch scale** of the batch is part of ``M``: it multiplies ``f``, ``g``,
    ``JtJp``, ``Jp_norm_sq``, ``Kp``, ``f_resolution`` and the two block sums, and nothing else: ``r`` and ``Jp`` are
    the plain vectors at the drawn samples. ``f_resolution`` is ``eps * (sqrt(<y, M y>) * sqrt(2 f) + |f|)``, ``eps``
    of ``f``'s dtype: a bound on the rounding of ``f``, per element of ``C`` like ``f``, with ``<y, M y>`` summed over
    every entry of ``z`` (``y`` broadcast to ``z``'s shape, so a ``y`` shared by the stack counts in every element's
    sum, as in ``f``). It needs the batch's ``y`` even when ``f`` comes from a held ``r`` (a ``ValueError`` otherwise).

    **The block sums** ``r_block_sumsq`` and ``y_block_sumsq`` are ``<r, M r>`` and ``<y, M y>`` per block, the block
    shape ``(d,) + F`` (probe: a mode at a slot), ``F`` (apply: a slot) or ``()`` (entries), each summed over the
    samples, the stack ``C`` and the mode edge, over ``z``'s shape (``y`` broadcast to it, as for ``f_resolution``).
    Both carry the scale and the block weight, one number per block, so their ratio per block depends on neither (a
    block weighted zero gives ``0 / 0``); with no weight they are sums of squares. On a drawn batch they estimate the
    full batch's without bias, as ``f`` does. Each batch's sums use that batch's own weights: a validation batch with
    another full weight (or none) gives the ratio under that full weight. On a uniform frame the oracle's own sums of
    the data (``y_block_sumsq``, and the ``<y, M y>`` of ``f_resolution``) mask a packed ``y`` and full weight;
    what the engine computes (``f``, ``r_block_sumsq``, ...) the engine masks too. On a uniform frame
    the batch is packed
    (:py:func:`~t3toolbox.backend.optimization.uniform_fitting.pack_batch`): a ragged sample, ``y`` or full weight is refused,
    whatever is asked. On a ragged
    frame these sums read the sample by the engine's rule, also when the engine is not asked (``y_block_sumsq`` alone):
    one array, an entries index or packed input jets, is the engine's ``TypeError``, and an index of another count its
    ``ValueError``.

    **The outputs, typed** (the glossary's Symbols): ``r`` and ``Jp`` are in ``Y*``, of the type of ``z``; ``g``,
    ``JtJp`` and ``Kp`` in ``T*``, covectors; ``f``, ``Jp_norm_sq`` and
    ``f_resolution`` are numbers, ``ℝ`` per element of ``C`` (``K + C`` for ``Jp_norm_sq``); the two block sums
    ``ℝ`` per block.

    **What it holds.** ``query`` returns, with its values, a
    :py:class:`~t3toolbox.backend.sampling.sampling_variables.HeldVariables`: the ``held`` it was given plus each of ``xi``,
    ``mu``, ``nu``, ``eta``, ``r`` that the call computed anyway (never one computed only to be held). Hand it back
    to a later query **at the same frame and the same batch**: a held ``r`` belongs to its batch's ``y``, and the
    sweeps to its sample. The record carries no identity of either.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> x, target = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> frame, centers = t3_orthogonal_representations(x.data)
    >>> ww, pp = ([np.random.randn(7, N) for N in x.shape] for _ in range(2))          # W = (7,)
    >>> oracle = LeastSquaresOracle()
    >>> batch = LeastSquaresBatch('probe', (1,), affine_jet(ww, pp), target.probe(affine_jet(ww, pp), (1,)))
    >>> (f, g), held = oracle.query(frame, batch, ('f', 'g'), centers=centers)
    >>> print(f.shape, [b.shape for b in g[0]], held.keys())
    () [(2, 4), (3, 5), (2, 6)] ('xi', 'mu', 'nu', 'eta', 'r')

    The trap: a batch made with ``order=()`` from input jets passes every check of shapes (the jet axis is read as one
    more sample axis), and fits a different problem -- the probes at ``ww`` and at ``pp`` separately, not along the
    line:

    >>> plain = LeastSquaresBatch('probe', (), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_wrong,), _ = oracle.query(frame, plain, ('f',), centers=centers)
    >>> (f_right,), _ = oracle.query(frame, LeastSquaresBatch('probe', (1,), affine_jet(ww, pp),
    ...                                                       x.probe(affine_jet(ww, pp), (1,))), ('f',), centers=centers)
    >>> print(float(f_wrong) < 1e-20, float(f_right) < 1e-20)                 # each fits its own data exactly
    True True
    >>> mixed = LeastSquaresBatch('probe', (1,), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_mixed,), _ = oracle.query(frame, mixed, ('f',), centers=centers)
    >>> print(float(f_mixed) > 1.0)                    # the slots of the line are not the probes at ww and pp
    True
    """
    optional_outputs: ClassVar[Tuple[str, ...]] = (
        'Kp', 'Jp', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')

    # ------------------------------------------------------------------ the operation
    def query(
            self,
            frame:            Tuple,                    # any of the engine's four forms, told by frame_form
            batch:            LeastSquaresBatch,        # its data
            want:             Sequence[str],            # f, g, JtJp, Jp_norm_sq; optional: optional_outputs
            centers:          Optional[Tuple] = None,   # (Vc, Hc): the point at a manifold frame; None on a point
            coordinates:      Optional[Tuple] = None,   # X, (V, H): JtJp, Jp_norm_sq, Jp; raw on a point
            core_directions:  Optional[Tuple] = None,   # X, (D_dot, G_dot): Kp
            held:             Any = None,               # a HeldVariables from an earlier query here, or None
    ) -> Tuple[
        Tuple[Any, ...],                                # values, aligned with want: r, Jp Y*; g, JtJp, Kp T*; f,
                                                        #   Jp_norm_sq, f_resolution ℝ; r_block_sumsq, y_block_sumsq ℝ
                                                        #   per block
        Any,                                            # held: a HeldVariables
    ]:
        '''The values ``want`` at ``frame`` on ``batch``, and what to hold for a later query here (the class doc).'''
        want = tuple(want)
        _, call = sampling_variables.frame_form(frame)
        if call == 'corewise' and coordinates is not None:
            if core_directions is None:
                core_directions = coordinates
            elif not _same_leaves(coordinates, core_directions):
                raise ValueError('LeastSquaresOracle.query: a corewise point has one form of a direction, and both '
                                 'coordinates and core_directions were given, not the same direction (pass one, or '
                                 'the same arrays as both)')
            coordinates = None
        local = ('y_block_sumsq', 'f_resolution')
        engine_want = tuple(name for name in want if name not in local)
        if 'f_resolution' in want and 'f' not in engine_want:
            engine_want = engine_want + ('f',)
        values = {}
        held_out = held if held is not None else sampling_variables.HeldVariables()
        if engine_want:
            # one set of arguments for the query and the call: the hold-list names the call computes anyway are
            # added to want and split off (none is computed only to be held; TARGET_DECISIONS, the hold list)
            args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=batch.full_weight,
                        coordinates=coordinates, core_directions=core_directions, centers=centers,
                        held=held)
            free = sampling_variables.computed_names(batch.kind, frame, batch.sample, engine_want, **args)
            extras = tuple(name for name in _HOLD_LIST if name in free and name not in engine_want)
            outs = sampling_variables.sampling_variables(batch.kind, frame, batch.sample, engine_want + extras, **args)
            values = dict(zip(engine_want + extras, outs))
            kept = {name: values[name] for name in _HOLD_LIST if name in free}
            held_out = held_out.with_values(**kept) if kept else held_out
        if 'y_block_sumsq' in want and batch.y is None:
            raise ValueError('LeastSquaresOracle.query: y_block_sumsq is <y, M y> per block and needs the '
                             'batch\'s data y, which is None')
        if 'f_resolution' in want and batch.y is None:  # f can come from a held r; <y, M y> cannot
            raise ValueError('LeastSquaresOracle.query: f_resolution is eps (sqrt(<y, M y>) sqrt(2 f) + |f|) and '
                             'needs the batch\'s data y, which is None (f alone can come from a held r; the '
                             'resolution cannot)')
        if 'y_block_sumsq' in want or 'f_resolution' in want:      # the terms once, for both sums
            # the frame and the sample by the engine's rule, as for f
            sampling_variables._parse_arguments(batch.kind, frame, batch.sample, batch.order)
            W, C = batch._sample_stack()[0], sampling_variables.frame_stack_shape(frame)
            terms = _y_metric_y_terms(batch, frame, W, C)
            xnp, _, _ = get_backend(False, tree_contains_jax((terms,)))
            n_C, edge = len(C), (1 if batch.kind == 'probe' else 0)
            if 'y_block_sumsq' in want:               # the data's half of the block sums: <y, M y> per block
                n_summed = len(W) + n_C + edge          # W, C and the edge: the last axes of each term
                sums = [xnp.sum(t, axis=tuple(range(t.ndim - n_summed, t.ndim))) for t in terms]
                per_mode = batch.kind == 'probe' and sampling_variables.frame_form(frame)[0] == 'ragged'
                values['y_block_sumsq'] = xnp.stack(sums) if per_mode else sums[0]
            if 'f_resolution' in want:                # from the unscaled batch values; the scale once, below
                f = values['f']
                total = None
                for t in terms:                         # every axis but the C group, found from the end
                    c0 = t.ndim - edge - n_C
                    summed = xnp.sum(t, axis=tuple(k for k in range(t.ndim) if not c0 <= k < c0 + n_C))
                    total = summed if total is None else total + summed
                xnp, _, _ = get_backend(False, tree_contains_jax((f, batch.y, batch.block_weight, batch.full_weight)))
                eps = float(np.finfo(np.dtype(f.dtype)).eps)
                values['f_resolution'] = eps * (xnp.sqrt(total) * xnp.sqrt(2.0 * f) + xnp.abs(f))
        scale = batch.minibatch_scale
        if scale is not None:
            for name in _SCALED + ('y_block_sumsq', 'f_resolution'):
                if name in values and name in want:
                    values[name] = _scale_tree(values[name], scale)
        return tuple(values[name] for name in want), held_out



# --------------------------------------------------------------------------------------------------
# The model at a point: what the optimizers see of a fit (moved from backend/optimization/optimizers.py,
# U1 piece A)
# --------------------------------------------------------------------------------------------------
_HESSIAN_MODES = ('gauss_newton', 'exact')                # a local model's modes
_EXACT_GEOMETRY_MEMBERS = ('curvature_precompute', 'lift', 'lift_transpose', 'tangential_curvature')


def _check_hessian(
        hessian:  str,                               # one of `modes` (case-insensitive)
        who:      str,                               # the caller, for the message
        modes:    Tuple[str, ...] = _HESSIAN_MODES,  # the caller's allowed modes
) -> str:  # the lower-cased mode
    """Validate a ``hessian`` mode selector (structural: anything else raises, a ``bool`` included -- the
    keyword is the solver's string mode everywhere). ``modes`` are the caller's: a local model's two by default,
    ``newton_cg``'s three (``_NEWTON_HESSIAN_MODES``)."""
    if not isinstance(hessian, str) or hessian.lower() not in modes:
        raise ValueError("%s: hessian must be %s or %r (case-insensitive); got %r"
                         % (who, ', '.join(map(repr, modes[:-1])), modes[-1], hessian))
    return hessian.lower()


def _require_output(
        oracle,        # an Oracle
        name:    str,  # an optional output: 'Kp', 'Jp', 'r', ...
        needed:  str,  # what needs it, for the message
) -> None:
    """Structural: the oracle lists ``name`` in its ``optional_outputs`` (O-7), else a ``ValueError`` before any work."""
    if name not in tuple(getattr(oracle, 'optional_outputs', ())):
        raise ValueError("%s does not supply %r (it is not in its optional_outputs), which %s needs"
                         % (type(oracle).__name__, name, needed))


def _require_base_point(
        base_point,  # what the caller passed as a base point
        who: str,    # the keyword, for the message: 'local_model: base_point', ...
) -> None:
    """Structural: a given base point is the pair ``(frame, centers)`` with its centers, else a ``ValueError``."""
    if not (isinstance(base_point, (tuple, list)) and len(base_point) == 2 and base_point[1] is not None):
        raise ValueError('%s= takes the pair (frame, centers), the point and its centers, as geom.base_point(x) '
                         'returns it; got %s' % (who, 'a pair with no centers' if isinstance(base_point, (tuple, list))
                                                 and len(base_point) == 2 else 'something else (a bare frame?)'))


def _require_exact_capable(
        oracle,                  # the fit's Oracle
        geom,                    # the fit's Geometry
        hessian: str = 'exact',  # the mode that needs them, for the message: 'exact' | 'switch'
) -> None:
    """The structural checks of ``hessian='exact'`` (and ``'switch'``), run before any work: the oracle supplies
    ``Kp`` (it lists it in ``optional_outputs``, O-7) and the geometry has the four exact-mode members."""
    _require_output(oracle, 'Kp', "hessian=%r (it still works with hessian='gauss_newton')" % hessian)
    missing = [name for name in _EXACT_GEOMETRY_MEMBERS if not callable(getattr(geom, name, None))]
    if missing:
        raise ValueError("%s does not implement %s, which hessian=%r needs (the exact-mode geometry "
                         "members: %s); it still works with hessian='gauss_newton'"
                         % (type(geom).__name__, ', '.join(missing), hessian, ', '.join(_EXACT_GEOMETRY_MEMBERS)))


@dc.dataclass(frozen=True, eq=False)   # eq=False -> identity hash/eq: array fields (a leaf container)
class CurvatureState:
    """The exact-mode companion of a :py:class:`~t3toolbox.backend.optimization.fitting.LocalModel` (``hessian='exact'``):
    a pytree LEAF beside ``held`` / ``geom_aux``, built once per model by :py:func:`local_model`.

    ``misfit_gradient`` is the misfit's derivative ``J^T omega^2 r``, a covector: the build's one ``g``, read by
    :py:attr:`~t3toolbox.backend.optimization.fitting.LocalModel.gradient`; its Riesz image is the geometry's
    curvature data's gradient, so exact mode costs no second transpose. ``geometry_data`` is
    ``geom.curvature_precompute(...)``; ``None`` means the curvature term vanishes at this frame (the manifold at
    ``d = 1``), and ``hvp`` is then the Gauss-Newton one."""
    misfit_gradient:  Any       # T*: J^T omega^2 r (no regularizer), the build's g
    geometry_data:    Any       # geom.curvature_precompute(frame, centers, riesz(misfit_gradient), aux, damping)


@dc.dataclass(frozen=True)
class LocalModel:
    """The local model at one frame: the geometry, the oracle, the batch and the regularizer put together, and the
    holder of what the oracle computed there -- the backend twin of the frontend
    :py:class:`t3toolbox.fitting.LocalModel` (same name, one level down). Built by :py:func:`local_model`, never
    changed after: its ``f`` and ``held`` are the build's, and every method below is one oracle query at the frame on
    the batch, with ``held`` passed back and a literal ``want``.

    **The Newton system.** With ``J: T -> Y*`` the derivative of the sampling map, ``M: Y* -> Y`` the batch's data
    metric (``gamma * omega**2``; in this module ``omega`` is the product of the batch's two weights,
    ``block_weight * full_weight``) and ``r`` the residual, the model states::

        H p = -g,      H = J^T M J : T -> T*  (symmetric),      g = J^T M r  in T*

    :py:attr:`gradient` is the covector ``g`` and :py:meth:`hvp` takes a vector ``p`` and returns the covector
    ``H p``; both are coordinate arrays (``T*`` read on gauged coordinates, :py:class:`Geometry`). Nothing here
    applies the Riesz map: a solver or an optimizer that needs a direction applies :py:meth:`riesz`. A regularizer
    adds its terms (covectors too).

    **Two modes**, derived rather than stored (:py:attr:`is_exact` is ``curvature is not None``):

    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): ``hvp(p) = J^T M J p (+ H_R p)``, the oracle's
      ``JtJp`` at ``p``.
    * **Exact** (``hessian='exact'``): the exact Riemannian Hessian,

      ``hvp(p) = J^T M J p + L^T (K_{A^T M r} - K_{grad f}) L p (+ H_R p)``,

      with ``L`` the geometry's lift from coordinates to raw core variations, ``K_{A^T M r}`` the oracle's
      ``Kp`` along the lifted direction (the second derivative of ``<M r, z>`` at the fixed residual; one query
      with ``JtJp``) and ``K_{grad f}`` the geometry's tangential curvature (Absil, Mahony & Trumpf (2013), "An
      extrinsic look at the Riemannian Hessian": the Weingarten term as ``<N, d^2 Phi>`` with ``N`` the normal part
      of ``A^T M r``). On a corewise geometry it is the plain Hessian of ``f o Phi`` (no lift, no tangential
      term).

    **What must hold of a vector argument** ``p`` (coordinates, stack ``K + C``): its coordinates are gauged (on a
    shared geometry, also tied), as the iterates of Newton-CG and the Riesz images of covectors are. The
    Gauss-Newton product ``J^T M J p`` and :py:meth:`jacobian` do not need it (``J p`` is the same for every
    representative of ``p``); the exact mode's lift, the regularizer's terms and the quadratic forms do (a gauge
    direction added to ``p`` moves the shared exact product by a few per cent). Gauge an arbitrary vector first
    (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection`).

    ``gn_quadratic`` (the oracle's ``Jp_norm_sq``) / ``jacobian`` / ``residual`` / ``retract`` mean the same in both
    modes (``gn_quadratic`` is always ``<M J p, J p> (+ <H_R p, p>)``); ``quadratic`` is the mode's ``<H p, p>``.
    On a drawn batch every misfit value is the oracle's scaled one (an estimate of the full batch's), the
    regularizer's terms unscaled."""
    geom:     Any                                                # a Geometry (backend.optimization.geometry.*
                                                                 #   GeometryOps); aux_data, so it must hash by VALUE
    oracle:   Any                                                # an Oracle (backend.optimization.fitting.
                                                                 #   LeastSquaresOracle); aux_data, value-hashed
    batch:    Any                                                # the oracle's data (a LeastSquaresBatch); leaves; held
                                                                 #   belongs to it
    frame:    Tuple                                              # the frame: (D, U, L, R), a corewise point (B, G), or
                                                                 #   their uniform .data
    centers:  Optional[Tuple[RaggedOrUniform, RaggedOrUniform]]  # (Vc, Hc): the point at the frame (uniform: two
                                                                 #   supercores); None on a corewise point
    held:     Any                                                # what the build's query returned to hand back here (a
                                                                 #   HeldVariables): this frame, this batch
    f:        Union[float, NDArray]                              # the misfit at the build, shape C (the oracle's f;
                                                                 #   scaled on a drawn batch)

    regularizer:  Any = None                       # optional backend.optimization.regularization.Regularizer; ρ folded
                                                   #   into obj/grad/gn_quadratic/hvp
    geom_aux:     Any = None                       # = geom.precompute(frame, centers) (per-frame companion, e.g. SF-T3);
                                                   #   a leaf
    curvature:    Optional[CurvatureState] = None  # CurvatureState in exact mode, else None; a leaf

    @property
    def is_exact(self) -> bool:                          # exact mode (hessian='exact'): derived, never stored
        return self.curvature is not None

    @property
    def _has_curvature_term(self) -> bool:               # exact AND the term does not vanish at this frame
        return self.curvature is not None and self.curvature.geometry_data is not None

    def _require_exact(self, who: str) -> None:
        if self.curvature is None:
            raise ValueError("LocalModel.%s needs an exact-mode model (local_model(..., hessian='exact')); "
                             "this one is Gauss-Newton" % who)

    @property
    def misfit(self) -> Union[float, NDArray]:           # ½<r, M r>  (the weighted data misfit alone): the build's f
        return self.f

    @property
    def regularization(self) -> Union[float, NDArray]:   # ρ(X) at X = geom.point_cores(frame, centers); 0 if none
        if self.regularizer is None:
            return 0.0
        return self.regularizer.value(self.geom, self.geom.point_cores(self.frame, self.centers))

    @property
    def objective(self) -> Union[float, NDArray]:        # ½<r, M r>  (+ ρ(X) if regularized)
        return self.misfit + self.regularization

    @property
    def residual(self) -> Any:                           # r = z(X) - y: Y*, of the type of z (the oracle's optional r)
        _require_output(self.oracle, 'r', 'LocalModel.residual')
        (r,), _ = self.oracle.query(self.frame, self.batch, ('r',), centers=self.centers, held=self.held)
        return r

    @property
    def gradient(self) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T*: g = Jᵀ(M r)  (+ g_R), M = gamma * omega**2
        if self.curvature is not None:                   # exact: the build's g
            g = self.curvature.misfit_gradient
        else:
            (g,), _ = self.oracle.query(self.frame, self.batch, ('g',), centers=self.centers, held=self.held)
        if self.regularizer is not None:
            g = cw.corewise_add(g, self.regularizer.gradient(self.geom, self.frame, self.centers, aux=self.geom_aux))
        return g

    def riesz(
            self,
            covector: Tuple[RaggedOrUniform, RaggedOrUniform],  # T*, coordinates at this frame
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T: the geometry's Riesz map at this frame
        return self.geom.riesz(self.frame, covector, aux=self.geom_aux)

    def jacobian(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Any:  # J p: Y*, of the type of z with K (the oracle's optional Jp)
        _require_output(self.oracle, 'Jp', 'LocalModel.jacobian')
        (Jp,), _ = self.oracle.query(self.frame, self.batch, ('Jp',), centers=self.centers, coordinates=p,
                                     held=self.held)
        return Jp

    def gn_quadratic(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Union[float, NDArray]:  # <M Jp, Jp>  (+ ⟨H_R p, p⟩) -- the Cauchy denominator, by element of K and C
        (q,), _ = self.oracle.query(self.frame, self.batch, ('Jp_norm_sq',), centers=self.centers, coordinates=p,
                                    held=self.held)
        if self.regularizer is not None:
            q = q + self.regularizer.quadratic(self.geom, self.frame, p, aux=self.geom_aux)
        return q

    def hvp(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T*. GN: H p = Jᵀ M J p  (+ H_R p)
        if not self._has_curvature_term:                 # exact: Jᵀ M J p + Lᵀ K_N L p  (+ H_R p)
            (Hp,), _ = self.oracle.query(self.frame, self.batch, ('JtJp',), centers=self.centers, coordinates=p,
                                         held=self.held)
        else:
            theta_hat = self.geom.lift(self.frame, p, self.curvature.geometry_data)    # raw core directions
            (JtJp, Kp), _ = self.oracle.query(self.frame, self.batch, ('JtJp', 'Kp'), centers=self.centers,
                                              coordinates=p, core_directions=theta_hat, held=self.held)
            Hp = cw.corewise_add(JtJp, self._curvature_from(theta_hat, Kp))
        if self.regularizer is not None:
            Hp = cw.corewise_add(Hp, self.regularizer.hessian(self.geom, self.frame, p, aux=self.geom_aux))
        return Hp

    def _curvature_from(
            self,
            theta_hat:  Tuple[RaggedOrUniform, RaggedOrUniform],  # the lifted direction L p (raw core directions)
            Kp:         Tuple[RaggedOrUniform, RaggedOrUniform],  # the oracle's Kp along it: K_{Aᵀ M r} θ̂ (M inside)
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T*: Lᵀ (K_{Aᵀ M r} − K_{grad f}) θ̂
        geom, data = self.geom, self.curvature.geometry_data
        K_grad = geom.tangential_curvature(self.frame, theta_hat, data)           # K_{grad f} θ̂, or None
        K = Kp if K_grad is None else cw.corewise_sub(Kp, K_grad)
        return geom.lift_transpose(self.frame, K, data)

    def _curvature_block(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T*: Lᵀ (K_{Aᵀ M r} − K_{grad f}) L p
        theta_hat = self.geom.lift(self.frame, p, self.curvature.geometry_data)
        (Kp,), _ = self.oracle.query(self.frame, self.batch, ('Kp',), centers=self.centers, core_directions=theta_hat,
                                     held=self.held)
        return self._curvature_from(theta_hat, Kp)

    def curvature_hvp(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # T*: Lᵀ K_N L p, the exact Hessian's curvature term alone
        self._require_exact('curvature_hvp')
        if self.curvature.geometry_data is None:         # the term vanishes at this frame
            return cw.corewise_zeros_like(p)
        return self._curvature_block(p)

    def quadratic(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Union[float, NDArray]:  # ⟨H p, p⟩ of this mode: gn_quadratic (+ curvature_quadratic), by element of K and C
        q = self.gn_quadratic(p)
        if self._has_curvature_term:
            q = q + self.curvature_quadratic(p)
        return q

    def curvature_quadratic(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a vector at this frame
    ) -> Union[float, NDArray]:  # ⟨Lᵀ K_N L p, p⟩, by element of K and C
        self._require_exact('curvature_quadratic')
        if self.curvature.geometry_data is None:         # the term vanishes: an exact 0 of the stack's shape
            return self.geom.inner(p, cw.corewise_zeros_like(p))
        return self.geom.inner(p, self._curvature_block(p))

    def retract(
            self,
            p: Tuple[RaggedOrUniform, RaggedOrUniform],  # T, a step from this point
    ) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # the point the chart step reaches: its tucker cores and its tt cores
        return self.geom.retract(self.frame, self.centers, p, aux=self.geom_aux)


def local_model(
        geom:    Any,  # a Geometry (backend.optimization.geometry.*GeometryOps)
        oracle:  Any,  # an Oracle (backend.optimization.fitting.LeastSquaresOracle)
        batch:   Any,  # its batch (a LeastSquaresBatch; None for an oracle with no data)
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the point to linearize at (uniform: the bare supercore pair)
        regularizer:        Any = None,              # optional backend.optimization.regularization.Regularizer
        hessian:            str = 'gauss_newton',    # or 'exact' (case-insensitive): the model's Hessian
        curvature_damping:  Optional[float] = None,  # exact only: the lift damping; None -> the geometry's
        base_point: Optional[
            Tuple[Tuple, Tuple[RaggedOrUniform, RaggedOrUniform]]
        ] = None,  # (frame, centers) of x_cores to linearize at; None -> geom.base_point(x_cores)
) -> LocalModel:
    """The local model at ``x_cores``: the frame and the point's centers from ``geom.base_point``, then **one** oracle
    query wanting ``f`` (and ``g`` in exact mode), at the point the centers give. The model keeps the build's ``f``
    and the ``held`` the query returned, and every later method of the model is one query at this frame on this batch
    with that ``held`` (:py:class:`LocalModel`). On a corewise geometry the model's ``objective`` and ``gradient`` (the partial
    derivatives with respect to the cores; on a shared one ``model.riesz(model.gradient)``, each group's mean) are what
    an external optimizer needs.

    It checks only what is structural, before any work: the ``hessian`` mode; ``hessian='exact'`` needs an oracle that
    supplies ``Kp`` (``'Kp'`` in ``oracle.optional_outputs``) and a geometry with the four exact-mode members (see
    :py:class:`Geometry`); ``curvature_damping`` with Gauss-Newton raises, where nothing would read it; a regularizer
    on a stacked point raises (``regularization.require_unstacked_for_regularizer``);
    a given start is a base point ``(frame, centers)``, whose frame's structure is checked by the geometry's
    ``require_frame_structure`` (integers and held masks only; a geometry without that member raises). Nothing
    numerical: **a given frame and its centers are the caller's to vouch for**. The model is the model at the point
    of ``(frame, centers)``; ``x_cores`` gives only its structure and stack. A frame not orthonormal, or centers of
    another point, give wrong values with no error: check them with
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual` and
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual` (uniform:
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual`,
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual`).

    Examples
    --------
    A backend-only fit's model, from the oracle and the batch (no frontend object), and its gradient check:

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> import t3toolbox.backend.base.corewise as cw
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.sampling.probing import t3_probe
    >>> np.random.seed(0)
    >>> shape, ranks = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(20, N) for N in shape]
    >>> oracle = LeastSquaresOracle()
    >>> batch = LeastSquaresBatch('probe', (), ww, t3_probe(t3_corewise_randn(shape, *ranks), ww))
    >>> geom = ManifoldGeometryOps()
    >>> x = t3_corewise_randn(shape, *ranks)
    >>> model = bfit.local_model(geom, oracle, batch, x)
    >>> print(model.held.keys(), bool(np.isclose(model.objective, bfit.point_objective(geom, oracle, batch, x))))
    ('xi', 'mu', 'nu', 'eta', 'r') True
    >>> g = model.gradient                                        # a covector (T*)
    >>> v = model.riesz(g)                                        # the Riemannian gradient, a vector (T)
    >>> print(bool(np.isclose(geom.inner(g, v), geom.inner(v, v))))          # <g, v> = ‖v‖²: v represents g
    True
    >>> print(bool(np.isclose(geom.inner(model.hvp(v), v), model.gn_quadratic(v))))   # <H v, v> = ‖J v‖²
    True

    The exact model's quadratic form is the objective's second derivative along the retraction (the T3-SVD retraction
    is second order on a minimal, numerically full-rank frame, as here), where the Gauss-Newton one misses the
    curvature term:

    >>> exact = bfit.local_model(geom, oracle, batch, x, hessian='exact')
    >>> p = cw.corewise_scale(v, 1.0 / float(geom.inner(v, v)) ** 0.5)
    >>> f = lambda t: float(bfit.point_objective(geom, oracle, batch, exact.retract(cw.corewise_scale(p, t))))
    >>> fd = (f(1e-3) - 2 * f(0.0) + f(-1e-3)) / 1e-6
    >>> bool(abs(float(exact.quadratic(p)) - fd) < 1e-4 * abs(fd)), bool(abs(float(model.quadratic(p)) - fd) < 1e-2 * abs(fd))
    (True, False)
    """
    return _local_model_phases(geom, oracle, batch, x_cores, regularizer, hessian, curvature_damping, base_point, None)


def _lap(
        lap:      Optional[Callable],  # lap(phase, outputs), or None
        phase:    str,
        outputs:  Any,
) -> None:
    """``lap(phase, outputs)``, or nothing without a ``lap``."""
    if lap is not None:
        lap(phase, outputs)


def _local_model_phases(
        geom:    Any,  # as local_model
        oracle:  Any,
        batch:   Any,
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # as local_model
        regularizer:        Any,
        hessian:            str,                      # 'gauss_newton' | 'exact' (case-insensitive)
        curvature_damping:  Optional[float],
        base_point:         Optional[Tuple],          # (frame, centers) of x_cores, or None -> geom.base_point(x_cores)
        lap:                Optional[Callable],       # lap(phase, outputs) after each phase; None: nothing timed
) -> LocalModel:
    """:py:func:`local_model`'s body (the build phase), each part reported to ``lap(phase, outputs)`` in run order:
    ``frame``, ``oracle`` (the one query), ``companion`` and, in exact mode, ``gradient`` (the Riesz image of the
    build's ``g``) then ``curvature``. ``local_model`` calls it with ``lap=None``: the same operations in the same order,
    nothing else; ``newton_cg(timing=True)`` passes its clock's ``lap``."""
    exact = _check_hessian(hessian, 'local_model') == 'exact'
    if curvature_damping is not None and not exact:
        raise ValueError("local_model: curvature_damping is only meaningful with hessian='exact'")
    if exact:
        _require_exact_capable(oracle, geom)
    if regularizer is not None:
        require_unstacked_for_regularizer(geom.stack_shape(x_cores), 'local_model')
    if base_point is None:
        frame, centers = geom.base_point(x_cores)
    else:
        _require_base_point(base_point, 'local_model: base_point')
        frame, centers = base_point
        require = getattr(geom, 'require_frame_structure', None)
        if require is None:
            raise ValueError('local_model: base_point= needs a geometry with a require_frame_structure member; '
                             '%s has none' % type(geom).__name__)
        require(x_cores, frame)
    _lap(lap, 'frame', (frame, centers))
    if exact:
        (f, g), held = oracle.query(frame, batch, ('f', 'g'), centers=centers)
    else:
        (f,), held = oracle.query(frame, batch, ('f',), centers=centers)
    _lap(lap, 'oracle', (f, held))
    geom_aux = geom.precompute(frame, centers)    # None when the geometry has no companion
    _lap(lap, 'companion', geom_aux)
    curvature = None
    if exact:                                     # the build's g (LocalModel.gradient reads it); its Riesz image
        riesz_g = geom.riesz(frame, g, aux=geom_aux)   #   is the gradient the curvature data holds
        _lap(lap, 'gradient', riesz_g)
        curvature = CurvatureState(g, geom.curvature_precompute(frame, centers, riesz_g, geom_aux, curvature_damping))
        _lap(lap, 'curvature', curvature)
    return LocalModel(geom, oracle, batch, frame, centers, held, f, regularizer, geom_aux, curvature)


def point_objective(
        geom:    Any,  # a Geometry
        oracle:  Any,  # an Oracle
        batch:   Any,  # its batch
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the raw cores (B, G), ragged or the uniform supercore pair
        regularizer: Any = None,  # optional backend.optimization.regularization.Regularizer
) -> Annotated[NDArray, Spec(shape='C')]:  # f (+ rho(x))
    """The objective at a point with no local model: the oracle's ``f`` at the point read as a corewise frame
    (``geom.point_data(x_cores)``: one query wanting ``f``, nothing held), plus the regularizer's ``rho(x)`` read off
    the cores (``geom.point_norm_sq`` for :py:class:`~t3toolbox.backend.optimization.regularization.IdentityRegularizer`; exact for
    any point). The trial points of the line search and the trust region (policy a) and the full-batch checks of
    ``mc_sgd`` and ``adam`` evaluate it. On a drawn batch ``f`` is the oracle's scaled one and ``rho`` is not scaled.
    A regularizer on a stacked point raises (structural).

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch
    >>> from t3toolbox.backend.optimization.geometry import CorewiseGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.sampling.apply import t3_apply
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(10, N) for N in (4, 5, 6)]
    >>> y = np.random.randn(10)
    >>> f = bfit.point_objective(CorewiseGeometryOps(), LeastSquaresOracle(),
    ...                          LeastSquaresBatch('apply', (), ww, y), x)
    >>> print(bool(np.isclose(f, 0.5 * np.sum((t3_apply(x, ww) - y) ** 2))))
    True
    """
    f, rho = _point_objective_parts(geom, oracle, batch, x_cores, regularizer)
    return f if rho is None else f + rho


def _point_objective_parts(
        geom:    Any,  # as point_objective
        oracle:  Any,
        batch:   Any,
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # as point_objective
        regularizer: Any = None,
) -> Tuple[
    Annotated[NDArray, Spec(shape='C')],            # f
    Optional[Annotated[NDArray, Spec(shape='C')]],  # rho(x); None without a regularizer
]:
    """:py:func:`point_objective`'s two terms, ``(f, rho(x))`` (``rho`` ``None`` without a regularizer): the scored
    misfit and regularization that ``newton_cg`` carries and reports (D9)."""
    if regularizer is not None:
        require_unstacked_for_regularizer(geom.stack_shape(x_cores), 'point_objective')
    (f,), _ = oracle.query(geom.point_data(x_cores), batch, ('f',))
    return f, (None if regularizer is None else regularizer.value(geom, x_cores))


def _scored(
        geom:    Any,  # as point_objective
        oracle:  Any,
        batch:   Any,
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # as point_objective
        regularizer: Any,
) -> Tuple[
    float,            # misfit
    Optional[float],  # regularization; None without a regularizer
    float,            # objective
]:
    """The point-route objective of ``x_cores`` as host floats ``(misfit, regularization, objective)``
    (``regularization`` ``None`` without a regularizer; ``objective = misfit + regularization``): what the step
    acceptance of ``newton_cg`` compares and carries (D9)."""
    f, rho = _point_objective_parts(geom, oracle, batch, x_cores, regularizer)
    misfit, reg = float(f), (None if rho is None else float(rho))
    return misfit, reg, misfit + (reg or 0.0)


def flat_draw(
        batch:       Any,  # the full batch: with the property n_measurements and take(indices)
        batch_size:  int,  # samples per minibatch
) -> Callable:  # draw(rng) -> a drawn batch
    """The **default** minibatch draw: a uniform random subset of ``min(batch_size, n)`` of the ``n`` samples
    (``batch.n_measurements``), flat across the whole sample stack ``W``, as ``batch.take(indices)`` returns it: for
    the least-squares batch a batch with ``minibatch_scale = n / b`` and the ``drawn_indices``. Returns
    ``draw(rng) -> batch``, which calls ``rng.choice(n, size=min(batch_size, n), replace=False)`` once per draw. A user
    may pass **any** ``draw`` instead (slice ``W``, importance-sample, ...), returning a batch of the same kind and jet
    shape as the full batch: the backend does not check it (the frontend optimizers do). Host numpy indices; on a jax
    batch the gather runs on device (the optimizer never compiles the draw, only the step)."""
    n = batch.n_measurements
    size = min(batch_size, n)

    def draw(rng):
        return batch.take(rng.choice(n, size=size, replace=False))
    return draw


if jax_available:
    import jax

    # Register LocalModel as a jax pytree. The DATA are leaves (the batch, the frame, the centers, held, f, the
    # per-frame geometry companion, the curvature state); the STATICS are aux (geometry, oracle, regularizer).
    #
    # This is what makes the jit cache key value-based: geometry and oracle are frozen dataclasses whose parameters
    # are FIELDS, so a model rebuilt at each Newton iteration -- which the outer loop does, every iteration, by
    # construction -- hashes and compares EQUAL to the previous one, and `jit(_cg_core)` compiles once per fit. The
    # regularizers are frozen dataclasses of floats, hence hashable by value already. Which slots `held` fills is its
    # own pytree structure (HeldVariables), so it is static too.
    # The data tuples are partitioned rather than handed over whole: a backend frame is
    # `(supercores..., shape, masks)`, so flattening it naively would TRACE the masks and the shape ints -- which
    # `require_concrete_masks` rejects outright, and which would break the host-integer shape arithmetic the uniform
    # layer runs on. `partition_static` keeps them in the aux, exactly as the frontend `UT3Frame` keeps its masks in
    # aux. A registered record among the leaves (the batch, held) is flattened by jax itself.
    #
    # The exact-mode companion rides in the same tuple: its arrays are leaves, and its PRESENCE (curvature is
    # None or not; geometry_data None or not) is tree structure, so the mode is static under the treedef --
    # there is no mode aux to carry.
    def _flatten_local_model(m):
        dyn, skel = partition_static((m.batch, m.frame, m.centers, m.held, m.f, m.geom_aux, m.curvature))
        return dyn, (m.geom, m.oracle, m.regularizer, skel)

    def _unflatten_local_model(aux, children):
        batch, frame, centers, held, f, geom_aux, curvature = rebuild_static(children, aux[3])
        return LocalModel(aux[0], aux[1], batch, frame, centers, held, f, aux[2], geom_aux, curvature)

    def _flatten_curvature_state(c):
        return partition_static((c.misfit_gradient, c.geometry_data))

    def _unflatten_curvature_state(skeleton, children):
        return CurvatureState(*rebuild_static(children, skeleton))

    jax.tree_util.register_pytree_node(LocalModel, _flatten_local_model, _unflatten_local_model)
    jax.tree_util.register_pytree_node(CurvatureState, _flatten_curvature_state, _unflatten_curvature_state)



# --------------------------------------------------------------------------------------------------
# The start of a fit at minimal ranks
# --------------------------------------------------------------------------------------------------
def _is_minimal(
        shape:         Sequence[int],
        tucker_ranks:  Union[Sequence[int], NDArray],   # (d,) or, uniform, (d,)+C
        tt_ranks:      Union[Sequence[int], NDArray],   # (d+1,) or, uniform, (d+1,)+C
        sharing:       Optional[Sequence],
) -> bool:  # every element of the stack has its minimal ranks (integer arithmetic only)
    minimal_tucker, minimal_tt = ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=sharing)
    return bool(np.all(np.asarray(tucker_ranks) == np.asarray(minimal_tucker))
                and np.all(np.asarray(tt_ranks) == np.asarray(minimal_tt)))


def ragged_minimal(
        x: Tuple[
            Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
]:  # the same tensor at minimal ranks: m[i] <= n[i], q[i] <= r[i]; x itself if already minimal
    """The start of a fit reduced to minimal ranks, the same tensor: the fitting layer's reduction (fitting and
    optimization may require minimal ranks; the rest of the library asks for them only where strictly necessary, so
    this lives here and not beside :py:func:`~t3toolbox.backend.algebra.t3_svd.t3svd`).

    ``x`` itself when its ranks are minimal. Otherwise the uncapped T3-SVD, which is lossless and left-orthogonal;
    then, only if its ranks are still not minimal, a right-to-left
    :py:func:`~t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep` (``docs/t3svd_minimal_ranks.md``: a sweep
    repairs a rank left behind by a capped truncation). Each check is integer arithmetic on the ranks. With
    ``sharing`` minimality is the shared notion and both steps are the grouped ones, which keep tied factors tied;
    the factors are the caller's to tie. The legs are closed with ones (fitting works at boundary size 1).

    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.optimization.fitting import ragged_minimal
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((3, 5, 2), (3, 5, 2), (1, 6, 6, 1))          # TT ranks above what the modes allow
    >>> y = ragged_minimal(x)
    >>> print([B.shape[-2] for B in y[0]], [G.shape[-3] for G in y[1]] + [y[1][-1].shape[-1]])
    [3, 5, 2] [1, 3, 2, 1]
    >>> ragged_minimal(y) is y                                              # already minimal: itself
    True
    """
    s = match_types(ragged_minimal, locals())
    shape = s['N']
    if _is_minimal(shape, s['n'], s['r'], sharing):
        return x
    y, _, _ = t3_svd.t3svd(x, sharing=sharing)
    tucker_cores, tt_cores = y
    tucker_ranks = tuple(B.shape[-2] for B in tucker_cores)
    tt_ranks = tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],)
    if _is_minimal(shape, tucker_ranks, tt_ranks, sharing):
        return y
    return t3_svd.t3_rank_adjustment_sweep(y, 'right_to_left', sharing=sharing)


def uniform_minimal(
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', len='d',   elm_shape='C+(n[i],)')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', len='d+1', elm_shape='C+(r[i],)')],
                ],
                Spec(name='masks')
            ],
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', len='d', elm_shape='C+(m[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', len='d',   elm_shape='C+(m[i],)')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', len='d+1', elm_shape='C+(q[i],)')],
        ],
        Spec(name='masks')
    ],
]:  # the same tensor at minimal ranks, read through its masks; x itself if already minimal
    """The uniform twin of :py:func:`ragged_minimal`: the same three steps on the uniform layer
    (:py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3svd`, then if needed
    :py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep`), the ranks read from the masks, per
    element of the stack. The padded widths are kept. A uniform manifold fit needs this: its geometry holds the
    masks of the start fixed, and from a start that is not minimal the retraction drops to the realizable rank and
    leaves those masks behind (:py:meth:`~t3toolbox.backend.optimization.geometry.UniformManifoldGeometryOps.from_point`).

    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
    >>> from t3toolbox.backend.optimization.fitting import uniform_minimal
    >>> np.random.seed(0)
    >>> x = t3_to_ut3(t3_corewise_randn((3, 5, 2), (3, 5, 2), (1, 6, 6, 1)))
    >>> y = uniform_minimal(x)
    >>> print(y[3][0].sum(axis=-1), y[3][1].sum(axis=-1))                   # the ranks, read through the masks
    [3 5 2] [1 3 2 1]
    """
    s = match_types(uniform_minimal, locals())
    shape = s['N']
    rank_of = lambda masks: tuple(np.asarray(m).sum(axis=-1) for m in masks)
    if _is_minimal(shape, *rank_of(x[3]), sharing):
        return x
    y, _, _ = ut3_svd.ut3svd(x, sharing=sharing)
    if _is_minimal(shape, *rank_of(y[3]), sharing):
        return y
    return ut3_svd.ut3_rank_adjustment_sweep(y, 'right_to_left', sharing=sharing)
