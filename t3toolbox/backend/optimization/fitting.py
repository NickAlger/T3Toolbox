'''The least-squares oracle and its batch: what the optimizers ask of the data.

A fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` the residual of a sampling kind (probe, apply or entries) at
a jet shape ``order``, and ``M`` the batch's data metric. :py:class:`LeastSquaresBatch` holds the measurements: their
kind and jet shape (static), the sample, ``y``, the weights, the minibatch scale and the drawn indices; it checks itself
against a model, draws from itself, counts its samples and applies its data metric. :py:class:`LeastSquaresOracle` is
the objective's rule, with no fields: it answers what an optimizer asks at a frame or a corewise point (``f``, ``g``,
``Jp``, ``JtJp``, ``Kp``, the block sums, ...) on a batch, through one call of the engine
:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`. What the oracle returns is bare, before any
projection: ``Jp = 𝒥p``, ``g = 𝒥ᵀ(M r)`` and
``JtJp = 𝒥ᵀ M 𝒥p``, with ``𝒥`` the Jacobian of ``z`` at the frame and ``M`` the batch's data metric (its minibatch
scale inside). The geometry (manifold or corewise, :py:mod:`t3toolbox.backend.optimization.geometry`) is the other half of a
fit: it supplies the projection ``Π`` (``geometry.project``: the gauge projection on the manifold; on the
corewise geometry the identity, or the per-group mean of tied factors), so that the forward is ``J = 𝒥∘Π`` and
the gradient ``Jᵀr = Π∘𝒥ᵀr``; :py:mod:`t3toolbox.backend.optimization.optimizers` composes the two.
'''

import math
import numbers
import typing as typ
from dataclasses import dataclass

import numpy as np

import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.base.common import *

if jax_available:
    import jax

__all__ = [
    'LeastSquaresOracle',
    'LeastSquaresBatch',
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
    sh = arr.shape
    return xnp.take(arr.reshape(sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx, axis=w_start)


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
        kind:   str,                        # 'probe' | 'apply' | 'entries'
        order:  typ.Tuple[int, ...],        # a tuple of nonnegative ints; entries: ()
        who:    str,                        # the class the words name: 'LeastSquaresBatch', or the frontend's
) -> typ.Tuple[
        str,                                # the kind
        typ.Tuple[int, ...],                # the order, Python ints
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
    kind:             str                                         # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                         # the jet shape, Python ints; entries (); static
    sample:           typ.Union[                                  # P_in_i⊗V_i (the input jets ww) | index^d
                          typ.Sequence[typ.Union[                 #   (entries): ragged len=d (a member of an index
                              NDArray,                            #   an array, an integer or a nested list), or
                              numbers.Integral,                   #   packed (d,)+...
                              typ.Sequence]],
                          NDArray,
                      ]
    y:                typ.Optional[typ.Union[                     # Y*: probe len=d, F+W+C+(Ni,), or packed
                          typ.Sequence[NDArray], NDArray,         #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C (a
                          numbers.Number]] = None                 #   number: 0-d)

    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Optional[typ.Union[                          # z's shape, W and C axes 1 or full, in y's
                          typ.Sequence[NDArray], NDArray,              #   form; None = ones
                          numbers.Number]] = None
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Union[typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]], NDArray],
            y:                typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Optional[typ.Union[typ.Sequence[NDArray], NDArray, numbers.Number]] = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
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
            r:  typ.Any,        # Y*, of the type of z (no K), on this batch's samples
    ) -> typ.Any:               # M r: Y, gamma * block_weight**2 * full_weight**2 * r, in r's form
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
            shape:        typ.Sequence[int],                  # the mode sizes (N0, ..., N(d-1))
            stack_shape:  typ.Tuple[int, ...] = (),           # C, the model's stack of base points; () unstacked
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
        block_shape = ((len(shape),) if self.kind == 'probe' else ()) + (F if self.kind != 'entries' else ())
        jets._read_block_weight(self.block_weight, block_shape, self.kind, self.order, 'LeastSquaresBatch.check')

    def _w_axes(self):
        '''(where W starts in the sample, the number of W axes): after the jets in each array of ragged input jets,
        after the mode axis and the jets in packed ones; at 0 in each member of a ragged index, after the mode axis in
        a packed one.'''
        m = len(self.order)
        if self.kind == 'entries':
            if packing._form(self.sample) == 'ragged':
                return 0, len(self._W())
            return 1, np.ndim(self.sample) - 1
        if isinstance(self.sample, (tuple, list)):
            return m, np.ndim(self.sample[0]) - m - 1
        return 1 + m, np.ndim(self.sample) - m - 2

    def _W(self) -> typ.Tuple[int, ...]:
        '''The sample stack ``W``, read off the sample in its form (the container): off ``sample[0]`` for ragged input
        jets; for a ragged index off the first of the members the index reader returns (every member read, an int
        or a list too, and one ``W`` required); off the axes after the first for a packed one. A sample of
        neither form is a ``TypeError``.'''
        form = packing._form(self.sample)
        if form is None:                                # the frontend's PackedVectors told its two ways back
            raise TypeError('LeastSquaresBatch: the sample is a tuple or a list of d arrays (ragged) or one array '
                            'whose first axis is the mode (packed); got %s'
                            % ('a PackedVectors (its .unpack() is the ragged form, its .array the packed one)'
                               if type(self.sample).__name__ == 'PackedVectors' else packing._given(self.sample)))
        if self.kind == 'entries' and form == 'ragged':
            members = packing._require_index_members(self.sample, 'LeastSquaresBatch: ')
            return tuple(int(n) for n in np.shape(members[0]))
        start, n_w = self._w_axes()
        lead = self.sample if form == 'packed' else self.sample[0]
        return tuple(int(n) for n in np.shape(lead)[start:start + n_w])

    @property
    def n_measurements(self) -> int:                          # |W|, the number of samples
        '''The number of samples, ``prod(W)``: the population a draw takes from
        (:py:func:`~t3toolbox.backend.optimization.optimizers.flat_draw`).'''
        return math.prod(self._W())

    def take(
            self,
            indices:  NDArray,                                # int, (b,): flat positions over W; len(indices) static
    ) -> 'LeastSquaresBatch':                                 # the drawn batch, W flattened to (b,)
        '''A draw: the samples at ``indices`` (flat over ``W``, which becomes one axis of ``b = len(indices)``), with
        ``minibatch_scale = n / b`` (times this batch's own scale) and ``drawn_indices = indices``, relative to this
        batch. The scale makes the drawn ``f`` (and every scaled output) an unbiased estimate of the full one under a
        uniform draw of ``b`` of the ``n`` samples. Traceable, ``b`` static. A ragged entries index is read by the index
        reader (each member one array, of the array module of its leaves), drawn member by member and returned as a
        tuple (numpy's multi-index; a ragged sample of input jets keeps its container). For a plain subset with no
        scale, such as a fixed validation slice, drop it: ``dataclasses.replace(sub, minibatch_scale=None)``.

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
        n = self.n_measurements
        start, n_w = self._w_axes()
        W = self._W()
        m = len(self.order)
        if self.kind == 'entries' and isinstance(self.sample, (tuple, list)):     # a tuple: numpy's index
            sample = tuple(_flat_gather(member, 0, n_w, indices)
                           for member in packing._require_index_members(self.sample, 'LeastSquaresBatch: '))
        elif self.kind == 'entries':
            sample = _flat_gather(self.sample, 1, n_w, indices)
        elif isinstance(self.sample, (tuple, list)):
            sample = [_flat_gather(w, m, n_w, indices) for w in self.sample]
        else:
            sample = _flat_gather(self.sample, 1 + m, n_w, indices)
        y = _take_data_space(self.kind, m, W, self.y, indices, 'the data y')
        full = _take_data_space(self.kind, m, W, self.full_weight, indices, 'the full weight')
        scale = n / len(indices)
        if self.minibatch_scale is not None:
            scale = self.minibatch_scale * scale
        return LeastSquaresBatch(self.kind, self.order, sample, y, block_weight=self.block_weight, full_weight=full,
                                 minibatch_scale=scale, drawn_indices=indices)


_BATCH_LEAVES = ('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale', 'drawn_indices')

if jax_available:
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_LEAVES), (b.kind, b.order)),
        lambda aux, children: LeastSquaresBatch(*aux, **dict(zip(_BATCH_LEAVES, children))))


def _same_leaves(
        a:  typ.Any,                        # a direction: a pair of tuples of arrays, or a pair of supercores
        b:  typ.Any,
) -> bool:                                  # the same object, or the same arrays leaf by leaf (identity)
    '''Whether two directions are the one direction: the same object, or containers of the very same arrays (a rebuilt
    tuple of the same arrays is the same direction). Never compares values.'''
    if a is b:
        return True
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        return len(a) == len(b) and all(_same_leaves(p, q) for p, q in zip(a, b))
    return False


def _scale_tree(
        value:  typ.Any,                    # an array, or nested tuples of arrays (the blocks)
        scale:  typ.Any,                    # a float or a 0-d array (traced under jit)
) -> typ.Any:
    if isinstance(value, (tuple, list)):
        return tuple(_scale_tree(item, scale) for item in value)
    return value * scale


def _y_metric_y_terms(
        batch:  LeastSquaresBatch,          # its kind, order, y (not None), block_weight and full_weight
        frame:  typ.Tuple,                  # a manifold frame or a corewise point: its layout, its N_i and its N
        W:      typ.Tuple[int, ...],        # the sample stack, read off the sample
        C:      typ.Tuple[int, ...],        # the stack of base points (frame_stack_shape)
) -> typ.List[NDArray]:                     # y * M y at gamma = 1, at z's shape: one array per mode for a probe y on a
                                            #   ragged frame; else one: packed (d,)+F+W+C+(N,), apply
                                            #   F+W+C, entries W+C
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
        if value is not None and packing._form(value) != 'packed':     # the batch is packed once (pack_batch)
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
        value:     typ.Any,                 # y or the full weight (None: nothing to check)
        expected:  typ.Union[typ.Tuple[int, ...], typ.Sequence[typ.Tuple[int, ...]]],   # z's shape: one, or d
        first:     int,                     # where W starts in each shape
        size_one:  typ.Tuple[str, ...],     # ('C',) for y, ('W', 'C') for the full weight
        what:      str,                     # 'the data y' or 'the full weight', for the messages
        n_W:       int,
        n_C:       int,
        describe:  str,                     # what z's shape is made of, for the messages
) -> None:
    """``value`` against ``z``'s shapes read off the frame, by the rule core of :py:mod:`~t3toolbox.backend.sampling.packing`,
    the checkers' own: the axes of the stacks in ``size_one`` may be 1."""
    if value is None:
        return
    start = first if 'W' in size_one else first + n_W
    packing._check_against_z(kind, value, expected, tuple(range(start, first + n_W + n_C)), size_one, what, describe)


def _selected(
        x:           NDArray,               # packed: (d,)+...+(N,)
        mode_sizes:  typ.Tuple[int, ...],   # the real N_i
        xnp,
) -> NDArray:                               # x, masked
    """``x`` masked: the mask is on the mode axis and the edge (host numpy)."""
    x = xnp.asarray(x)
    mask = prefix_mask(np.asarray(mode_sizes), x.shape[-1])
    mask = mask.reshape(mask.shape[:1] + (1,) * (x.ndim - 2) + mask.shape[-1:])
    return xnp.where(mask, x, xnp.zeros((), x.dtype))


def _take_W(
        array:    NDArray,                  # one array of a data-space object, its W axes at w_start
        w_start:  int,                      # m (an apply or entries array, a ragged probe mode); 1 + m (mode-leading)
        W:        typ.Tuple[int, ...],      # the batch's sample stack
        indices:  NDArray,                  # int, (b,): flat positions over W
        what:     str,                      # 'the data y' or 'the full weight', for the message
) -> NDArray:                               # W replaced by one axis: (1,) if every W axis was 1, else (b,)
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
        kind:     str,                      # 'probe' | 'apply' | 'entries'
        m:        int,                      # the number of jet axes
        W:        typ.Tuple[int, ...],      # the batch's sample stack
        value:    typ.Any,                  # y or the full weight, of the type of z: probe a tuple or a list of d
                                            #   arrays (ragged), or one packed array; else one array; None
        indices:  NDArray,                  # int, (b,): flat positions over W
        what:     str,                      # 'the data y' or 'the full weight', for the message
) -> typ.Any:                               # value drawn, its form kept; None for None
    '''``y`` or the full weight of a drawn batch (:py:meth:`LeastSquaresBatch.take`): its ``W`` axes start at ``m`` in
    an apply or entries array and in each array of a ragged probe object, and at ``1 + m`` in a packed probe array.'''
    if value is None:
        return None
    if kind == 'probe' and isinstance(value, (tuple, list)):
        return [_take_W(array, m, W, indices, what) for array in value]
    return _take_W(value, (1 + m) if kind == 'probe' else m, W, indices, what)


def _centers(
        frame:  typ.Tuple,                      # a manifold frame or a corewise point (frame_form)
        Vc:     typ.Optional[typ.Any],          # the Tucker centers, or None
) -> typ.Optional[typ.Tuple]:                   # (Vc, Hc) on a manifold frame; None on a corewise point
    """The engine's ``centers`` at a carrier frame, whose last left core ``L[d-1]`` is the last TT center. Temporary:
    the next step gives the oracle real centers.

    With no ``Vc`` they are read through the carriers
    (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_from_carrier_frame` and its uniform twin). With
    ``Vc`` given, ``Hc[d-1]`` is the carrier itself (on the uniform layout moved from the left basis's slots at bond
    ``d`` to the right basis's) and every other ``Hc[i]`` is zero. That adds no sweep over the sites to the oracle's
    compiled program."""
    # The zeros rely on what the engine reads of the centers: Hc[d-1] alone (the point's last TT core, in G) and Vc
    # (the probe kind's z). No engine row reads another slice of Hc.
    layout, call = sampling_variables.frame_form(frame)
    if call == 'corewise':
        return None
    if Vc is None:
        return (ufv_operations.ufv_centers_from_carrier_frame if layout == 'uniform'
                else fv_operations.fv_centers_from_carrier_frame)(frame)
    D, U, L = frame[0], frame[1], frame[2]
    xnp, _, _ = get_backend(layout == 'uniform', tree_contains_jax((L,)))
    if layout == 'ragged':
        zeros = tuple(xnp.zeros(np.shape(A)[:-3] + (np.shape(A)[-3], np.shape(B)[-2], np.shape(A)[-1]),
                                dtype=L[-1].dtype) for A, B in zip(U[:-1], D[:-1]))          # (rL_i, nD_i, rR_(i+1))
        return Vc, zeros + (L[-1],)
    left_mask, right_mask = frame[5][2], frame[5][3]
    pairing = xnp.asarray(ufv_operations._pair_real_slots(left_mask[-1], right_mask[-1]), dtype=L.dtype)
    last = contractions.contract('Caib,Cbc->Caic', L[-1], pairing)                    # C+(rL, nD, rR)
    zeros = xnp.zeros((np.shape(L)[0] - 1,) + np.shape(last), dtype=L.dtype)
    return Vc, xnp.concatenate([zeros, last[None]], axis=0)


@dataclass(frozen=True, eq=False)
class LeastSquaresOracle(ValueHashedFields):
    """The least-squares oracle: ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (:py:meth:`LeastSquaresBatch.data_metric`, ``gamma * block_weight**2 * full_weight**2``), and what an optimizer
    asks of it at a frame, through one call of the engine.

    It is the objective's rule and has no fields (value-hashed, it rides as jax ``aux_data``); the measurements, their
    kind and their jet shape are its batch's, a :py:class:`LeastSquaresBatch` (``LeastSquaresBatch('apply', (), ww,
    y)`` for a plain fit, ``LeastSquaresBatch('probe', (2,), jets, y)`` along a line).

    :py:meth:`query` answers ``want`` at a frame (a manifold frame, or a corewise point ``(B, G)``, told from its
    structure by :py:func:`~t3toolbox.backend.sampling.sampling_variables.frame_form`). On a corewise point a direction has one
    form, the raw one: the oracle passes ``core_directions`` when it is given, else the ``variations`` it is given, as
    ``core_directions``; given both, they must be the same direction (the same object, or the same arrays), else a
    ``ValueError``. The **minibatch scale** of the batch (O-21) is part of ``M``: it multiplies ``f``, ``g``,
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
    ``JtJp`` and ``Kp`` in ``X*``, the blocks before the geometry's projection; ``f``, ``Jp_norm_sq`` and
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
    >>> import t3toolbox.manifold as t3m
    >>> from t3toolbox.backend.optimization.fitting import LeastSquaresOracle, LeastSquaresBatch
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> x, target = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> frame = t3m.MANIFOLD.frame(x).data
    >>> ww, pp = ([np.random.randn(7, N) for N in x.shape] for _ in range(2))          # W = (7,)
    >>> oracle = LeastSquaresOracle()
    >>> batch = LeastSquaresBatch('probe', (1,), affine_jet(ww, pp), target.probe(affine_jet(ww, pp), (1,)))
    >>> (f, g), held = oracle.query(frame, batch, ('f', 'g'))
    >>> print(f.shape, [b.shape for b in g[0]], held.keys())
    () [(2, 4), (3, 5), (2, 6)] ('xi', 'mu', 'nu', 'eta', 'r')

    The trap: a batch made with ``order=()`` from input jets passes every check of shapes (the jet axis is read as one
    more sample axis), and fits a different problem -- the probes at ``ww`` and at ``pp`` separately, not along the
    line:

    >>> plain = LeastSquaresBatch('probe', (), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_wrong,), _ = oracle.query(frame, plain, ('f',))
    >>> (f_right,), _ = oracle.query(frame, LeastSquaresBatch('probe', (1,), affine_jet(ww, pp),
    ...                                                       x.probe(affine_jet(ww, pp), (1,))), ('f',))
    >>> print(float(f_wrong) < 1e-20, float(f_right) < 1e-20)                 # each fits its own data exactly
    True True
    >>> mixed = LeastSquaresBatch('probe', (1,), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_mixed,), _ = oracle.query(frame, mixed, ('f',))
    >>> print(float(f_mixed) > 1.0)                    # the slots of the line are not the probes at ww and pp
    True
    """
    optional_outputs: typ.ClassVar[typ.Tuple[str, ...]] = (
        'Kp', 'Jp', 'r', 'r_block_sumsq', 'y_block_sumsq', 'f_resolution')

    # ------------------------------------------------------------------ the operation
    def query(
            self,
            frame:            typ.Tuple,                      # a manifold frame or a corewise point (frame_form)
            batch:            LeastSquaresBatch,              # its data
            want:             typ.Sequence[str],              # f, g, JtJp, Jp_norm_sq; optional: optional_outputs
            Vc:               typ.Optional[typ.Sequence[NDArray]] = None,
            variations:       typ.Optional[typ.Tuple] = None, # X, (V, H): JtJp, Jp_norm_sq, Jp; raw on a point
            core_directions:  typ.Optional[typ.Tuple] = None, # X, (D_dot, G_dot): Kp
            held:             typ.Any = None,                 # a HeldVariables from an earlier query here, or None
    ) -> typ.Tuple[
            typ.Tuple[typ.Any, ...],                          # values, aligned with want: r, Jp Y*; g, JtJp, Kp X*
                                                              #   (before the projection); f, Jp_norm_sq, f_resolution
                                                              #   ℝ; r_block_sumsq, y_block_sumsq ℝ per block
            typ.Any,                                          # held: a HeldVariables
    ]:
        '''The values ``want`` at ``frame`` on ``batch``, and what to hold for a later query here (the class doc).'''
        want = tuple(want)
        _, call = sampling_variables.frame_form(frame)
        if call == 'corewise' and variations is not None:
            if core_directions is None:
                core_directions = variations
            elif not _same_leaves(variations, core_directions):
                raise ValueError('LeastSquaresOracle.query: a corewise point has one form of a direction, and both '
                                 'variations and core_directions were given, not the same direction (pass one, or '
                                 'the same arrays as both)')
            variations = None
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
                        variations=variations, core_directions=core_directions, centers=_centers(frame, Vc),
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
            if sampling_variables.frame_form(frame)[0] == 'ragged':     # the sample by the engine's rule, as for f
                sampling_variables._require_ragged_engine_sample(batch.kind, batch.sample, len(frame[0]),
                                                                 batch.order)
            else:
                sampling_variables._require_uniform_engine_arguments(batch.kind, frame, batch.sample, batch.order)
            W, C = batch._W(), sampling_variables.frame_stack_shape(frame)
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
