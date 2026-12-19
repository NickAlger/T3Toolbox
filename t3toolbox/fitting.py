# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
'''Frontend for the least-squares fitting layer: one geometry-generic local model.

:py:func:`local_model` builds the local model of an **oracle** (the objective's description, e.g.
:py:class:`LeastSquaresOracle` for ``½‖ω⊙(S(X) − y)‖²``) on a **batch** of data (e.g. :py:class:`LeastSquaresBatch`,
ragged for a ``TuckerTensorTrain``, packed once with :py:meth:`LeastSquaresBatch.pack` for a
``UniformTuckerTensorTrain``) at a point ``X``, linearized through a **geometry**: a :py:class:`LocalModel`
exposing the objective value ``c``, the gradient ``g``, the Gauss-Newton Hessian action ``H p = JᵀJ p`` and the
quadratic-model value ``m(p) = c + <g, p> + ½ <H p, p>``. Built with ``hessian='exact'`` its
:py:meth:`~LocalModel.hessian` is the **exact** Riemannian Hessian instead (the Gauss-Newton term plus the
curvature term). It wraps the backend :py:class:`~t3toolbox.backend.optimization.optimizers.LocalModel` (same name, one level
down) with frontend vectors and covectors in and out. The geometry is one of

  * :py:data:`~t3toolbox.manifold.MANIFOLD` (optimize on the fixed-rank manifold) or
    :py:data:`~t3toolbox.manifold.COREWISE` (optimize the raw cores), or ``shared(...)`` of one; each serves both layers.

The gradient and the Hessian products are covectors and the steps are vectors: on a manifold geometry
(:py:class:`~t3toolbox.tangent_vectors.T3Cotangent`, ``UT3Cotangent``;
:py:class:`~t3toolbox.tangent_vectors.T3Tangent`, ``UT3Tangent``) at ``model.frame``, and the Riemannian
gradient is ``MANIFOLD.riesz(model.gradient)``; on a corewise geometry those of the core space
(:py:class:`~t3toolbox.corewise_vectors.T3CorewiseCotangent`, ``T3CorewiseTangent`` and their uniform twins), and
they live at the point itself, ``model.base_point`` (a corewise model has no ``frame``). Build trial steps there (e.g.
``MANIFOLD.randn(model.frame)``, ``COREWISE.randn(model.base_point)``); a step elsewhere
is refused: other core shapes, mode sizes or rank masks always (a structural check, in safe mode, under
``safety.unsafe()`` and under a jax trace), on a manifold geometry other frame values on the real slots by a numerical
check (made in safe mode, skipped under ``safety.unsafe()`` and a jax trace).

The model's build makes one oracle query and keeps what it computed (``held``); each action is one more query
at the same frame on the same batch with it. ``LocalModel`` is a registered jax pytree (the backend model is
its child, the geometry its aux), so a jitted matvec ``jax.jit(lambda model, p: model.gn_hessian(p))`` compiles
once across frames. See ``docs/fitting_and_optimization.md``.

Preparing data, and the jet helpers
-----------------------------------
The functions a user calls before fitting are reachable here under their backend names, so that a fit needs no
import from ``t3toolbox.backend``:

  * derivative data to the library's Taylor coefficients: :py:func:`probe_derivatives_to_taylor`,
    :py:func:`apply_derivatives_to_taylor`, their reverses :py:func:`probe_taylor_to_derivatives` and
    :py:func:`apply_taylor_to_derivatives`, :py:func:`derivative_block_weight_to_taylor`, and
    :py:func:`prepare_probe_derivative_data` / :py:func:`prepare_apply_derivative_data`, which do the data, the
    validation data and the block weight in one call (:py:mod:`t3toolbox.backend.sampling.jets`);
  * badly scaled data: :py:func:`probe_data_block_norms`, :py:func:`apply_data_block_norms`,
    :py:func:`entries_data_block_norms`, :py:func:`equalizing_weight`, :py:func:`probe_rescale_direction`,
    :py:func:`apply_rescale_direction` and :py:func:`t3_unscale_modes`
    (:py:mod:`t3toolbox.backend.sampling.data_preparation`), and this module's own :py:func:`probe_rescale_modes` and
    :py:func:`apply_rescale_modes`, which check the form of the scales (one per mode coordinate) and then call the
    backend function of the same name, which does not; a tensor fitted in rescaled mode coordinates also has the
    method ``x.unscale_modes(scales)``, which makes the same check;
  * the kind is in each name; the functions take the ragged form, and refuse a ``PackedVectors``, naming its
    ``.unpack()``: prepare the data ragged, then pack the batch once;
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``);
  * the input jets a sampling function with a jet shape takes: :py:func:`affine_jet` (the line ``w + s p``, or a
    point moved along several directions) and :py:func:`index_to_one_hot` (the one-hot vectors of a grid point),
    also reachable from ``t3toolbox`` itself.
'''

import dataclasses as dc
import functools as ft
from dataclasses import dataclass
from typing import Annotated, Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.safety as safety
import t3toolbox.backend.optimization.fitting as fb
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt         # exact mode: its checks, CurvatureState, the backend LocalModel
import t3toolbox.backend.optimization.regularization as breg     # the backend geometry a Regularizer leans on (no cycle: backend never imports fitting)
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.backend.base.common as common
from t3toolbox.backend.optimization.fitting import LeastSquaresOracle   # one oracle class for both tiers; each tier has its batch
from t3toolbox.backend.sampling.jets import (       # reachable here under their backend names
    probe_derivatives_to_taylor,
    apply_derivatives_to_taylor,
    probe_taylor_to_derivatives,
    apply_taylor_to_derivatives,
    derivative_block_weight_to_taylor,
    prepare_probe_derivative_data,
    prepare_apply_derivative_data,
    probe_data_metric,
    apply_data_metric,
    entries_data_metric,
    affine_jet,
    index_to_one_hot,
)
import t3toolbox.backend.sampling.data_preparation as backend_preparation
from t3toolbox.backend.sampling.data_preparation import (    # reachable here under their backend names
    probe_data_block_norms,
    apply_data_block_norms,
    entries_data_block_norms,
    equalizing_weight,
    probe_rescale_direction,
    apply_rescale_direction,
    t3_unscale_modes,
)
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = ['LocalModel', 'local_model',
           'LeastSquaresOracle', 'LeastSquaresBatch',
           # derivative data and the data metric (the backend functions)
           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
           'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor',
           'prepare_probe_derivative_data', 'prepare_apply_derivative_data',
           'probe_data_metric', 'apply_data_metric', 'entries_data_metric',
           # the input jets (the backend functions)
           'affine_jet', 'index_to_one_hot',
           # preparing the data of a fit (the backend functions, and this module's own probe_ and
           # apply_rescale_modes)
           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',
           'probe_rescale_direction', 'apply_rescale_direction',
           'probe_rescale_modes', 'apply_rescale_modes',
           't3_unscale_modes']


_WHO = 't3toolbox.fitting.LeastSquaresBatch'
_PER_MODE_OF = {'probe': ('sample', 'y', 'full_weight'), 'apply': ('sample',), 'entries': ()}   # PackedVectors packed
_BATCH_FIELDS = ('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale', 'drawn_indices')
_FIELD_WORDS = {'sample': 'sample', 'y': 'data y', 'full_weight': 'full weight', 'block_weight': 'block weight',
                'minibatch_scale': 'minibatch scale', 'drawn_indices': 'drawn indices'}


def _member_form(
        kind:   str,   # 'probe' | 'apply' | 'entries'
        name:   str,   # the field
        value:  Any,   # the member as given
) -> Optional[str]:    # 'ragged' | 'uniform' | None (absent, or a member with no mode axis)
    '''The form of one member of a frontend batch, read from its container; a ``TypeError`` (B1 to B3) for a member
    in neither of its field's forms.'''
    if value is None:
        return None
    if name in _PER_MODE_OF[kind]:
        if isinstance(value, ut3.PackedVectors):
            return 'uniform'
        if isinstance(value, (tuple, list)):
            return 'ragged'
        raise TypeError('%s: the %s of the %s kind is a tuple or a list of d arrays (ragged) or a PackedVectors '
                        '(packed: PackedVectors.pack(%s), or batch.pack() for the whole batch); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, name, ut3._given_where_packed(value)))
    if kind == 'entries' and name == 'sample':
        if isinstance(value, (tuple, list)):
            return 'ragged'
        if is_ndarray(value) and not isinstance(value, ut3.PackedVectors):
            return 'uniform'
        raise TypeError('%s: the index of the entries kind is a tuple or a list of d integer arrays (ragged, numpy\'s '
                        'multi-index) or one integer array of shape (d,)+W (uniform); got a %s'
                        % (_WHO, type(value).__name__))
    if isinstance(value, (tuple, list, ut3.PackedVectors)):
        raise TypeError('%s: the %s of the %s kind is one array (it has no mode axis, so no forms); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, ut3._given_where_packed(value)))
    return None


def _unwrapped(
        value: Any,   # a member, as given: a PackedVectors, a tuple or a list, an array, a number, or None
) -> Any:             # a PackedVectors' array; any other as given
    '''A member as the backend batch holds it: a PackedVectors as its array, anything else as it is.'''
    return value.array if isinstance(value, ut3.PackedVectors) else value


@dataclass(frozen=True, eq=False, init=False)
class LeastSquaresBatch:
    """The measurements of a least-squares fit, for the frontend: their kind and jet shape, the sample, the data and the
    two weights, ragged for a :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain` and packed for a
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain`.

    The frontend twin of :py:class:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch` (the same name, one level down), with
    the same fields and arguments: ``LeastSquaresBatch(kind, order, sample, y, *, block_weight=None, full_weight=None,
    minibatch_scale=None, drawn_indices=None)``. What it adds is the widths: packed, its per-mode members (the sample of
    probe and apply, the probe kind's ``y`` and full weight) are
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors`, which carry the mode sizes they were packed from,
    so a packed batch is checked against a point where it enters. Apply's and entries' data, the entries index (one
    integer array ``(d,) + W`` when packed) and the block weight have no edge and are bare arrays. :py:attr:`data` is
    the backend batch of the same fields, what the frontend hands the backend (a ``PackedVectors`` as its ``.array``).

    Make it ragged, from tuples or lists of ``d`` arrays, and pack it once with
    :py:meth:`~t3toolbox.fitting.LeastSquaresBatch.pack` for a uniform point; :py:meth:`unpack` is the way back.
    Made with packed members (``PackedVectors(y_array, (4, 5, 6))``), it checks that they agree in their mode sizes and
    their width. Checked when it is made, always (structural): the kind and the order; each member in a form its field
    has; the per-mode members in one form. A registered jax pytree: the members are its children (a ``PackedVectors``
    with its mode sizes static), the kind and the order static; it is checked again when jax rebuilds it.

    Every frontend entry (:py:func:`~t3toolbox.fitting.local_model`, the optimizers, a validation batch, the batch a
    draw returns) takes this class, and refuses the backend's: a ragged point a ragged batch, a uniform point a packed
    batch of its mode sizes and its ``N``. A batch of a user's own type passes with its arrays unread; its ``check``, if
    it has one, is called where it enters. ``==`` is not defined (compare the fields you mean).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.fitting import LeastSquaresBatch
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(30, N) for N in x.shape]                 # W = (30,)
    >>> batch = LeastSquaresBatch('probe', (), ww, x.probe(ww))         # ragged: lists of d arrays
    >>> print(batch)
    t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)
    >>> packed = batch.pack()                                          # once; N = the largest mode size
    >>> print(packed)
    t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), uniform, mode_sizes=(4, 5, 6), N=6)
    >>> print(type(packed.sample).__name__, packed.sample.array.shape, packed.n_measurements)
    PackedVectors (3, 30, 6) 30

    The backend gets ``.data``, the same fields as bare arrays:

    >>> print(type(packed.data).__module__, type(packed.data.sample).__name__)
    t3toolbox.backend.optimization.fitting ndarray

    Packed members state their mode sizes, and must agree:

    >>> from t3toolbox import PackedVectors
    >>> y_bad = PackedVectors.pack([np.zeros((30, N)) for N in (4, 5, 5)])
    >>> LeastSquaresBatch('probe', (), packed.sample, y_bad)          # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: t3toolbox.fitting.LeastSquaresBatch: the data y has the mode sizes (4, 5, 5), where the sample ...
    """
    # The patterns of the members are their kind's and their form's: the language has no one pattern for a field that is a
    # tuple or a list in one form and a PackedVectors in the other. The Python types stand alone (the class doc).
    kind:             str                                                       # 'probe' | 'apply' | 'entries'; static
    order:            Tuple[int, ...]                                           # the jet shape, Python ints; static
    sample:           Union[Sequence[Union[NDArray, int, Sequence]], ut3.PackedVectors, NDArray]   # jets, or the index
    y:                Optional[Union[Sequence[NDArray], ut3.PackedVectors, NDArray, float]] = None   # Y*, of z's type

    block_weight:     Optional[Union[NDArray, float]] = None                    # one number per block; None = ones
    full_weight:      Optional[Union[Sequence[NDArray], ut3.PackedVectors, NDArray, float]] = None   # in y's form
    minibatch_scale:  Optional[Union[float, NDArray]] = None                    # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    Optional[NDArray] = None                                  # the draw, flat over the samples W

    def __init__(
            self,
            kind:             str,                                             # 'probe' | 'apply' | 'entries'
            order:            Tuple[int, ...],                                 # nonnegative ints; entries: ()
            sample:           Union[Sequence[Union[NDArray, int, Sequence]], ut3.PackedVectors, NDArray],
            y:                Optional[Union[Sequence[NDArray], ut3.PackedVectors, NDArray, float]] = None,
            *,
            block_weight:     Optional[Union[NDArray, float]] = None,
            full_weight:      Optional[Union[Sequence[NDArray], ut3.PackedVectors, NDArray, float]] = None,
            minibatch_scale:  Optional[Union[float, NDArray]] = None,
            drawn_indices:    Optional[NDArray] = None,
    ) -> None:
        kind, order = fb._read_kind_and_order(kind, order, _WHO)                  # B0: the backend's checks
        values = dict(sample=sample, y=y, block_weight=block_weight, full_weight=full_weight,
                      minibatch_scale=minibatch_scale, drawn_indices=drawn_indices)
        forms = {name: _member_form(kind, name, value) for name, value in values.items()}
        given = [(name, form) for name, form in forms.items() if form is not None]
        if len(set(form for _, form in given)) > 1:                               # B4
            raise TypeError('%s: the per-mode members of a batch are in one form; got %s'
                            % (_WHO, ', '.join('the %s %s' % (_FIELD_WORDS[n], f) for n, f in given)))
        packed = [(name, value) for name, value in values.items() if isinstance(value, ut3.PackedVectors)]
        for name, value in packed[1:]:                                            # B5, B6
            first, ref = packed[0]
            if value.mode_sizes != ref.mode_sizes:
                raise ValueError('%s: the %s has the mode sizes %s, where the %s has %s'
                                 % (_WHO, _FIELD_WORDS[name], value.mode_sizes, _FIELD_WORDS[first], ref.mode_sizes))
            if value.N != ref.N:
                raise ValueError('%s: the %s is packed to N = %d, where the %s is packed to N = %d'
                                 % (_WHO, _FIELD_WORDS[name], value.N, _FIELD_WORDS[first], ref.N))
        for name, value in (('kind', kind), ('order', order), *values.items()):
            object.__setattr__(self, name, value)

    def __eq__(self, other):
        raise TypeError('%s: == is not defined on array-carrying records; compare the fields you mean' % _WHO)

    __hash__ = None

    def _form(self) -> Optional[str]:              # 'ragged' | 'uniform' | None (no per-mode member)
        forms = [_member_form(self.kind, name, getattr(self, name)) for name in _BATCH_FIELDS]
        return next((f for f in forms if f is not None), None)

    def _mode_sizes(self) -> Optional[Tuple[Tuple[int, ...], int]]:   # (mode sizes, N) of a packed member
        for name in _BATCH_FIELDS:
            value = getattr(self, name)
            if isinstance(value, ut3.PackedVectors):
                return value.mode_sizes, value.N
        return None

    def __repr__(self) -> str:
        '''The kind, the jet shape, the form and, packed, the mode sizes and N, never the arrays.'''
        sizes = self._mode_sizes()
        return ('%s(kind=%r, order=%r, %s%s)' % (_WHO, self.kind, self.order, self._form() or 'no per-mode member',
                                                  '' if sizes is None else ', mode_sizes=%s, N=%d' % sizes))

    @property
    def data(self) -> 't3toolbox.backend.optimization.fitting.LeastSquaresBatch':   # the same fields, a PackedVectors as .array
        """The backend batch (:py:class:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch`) of the same fields, each
        PackedVectors as its array: what the frontend hands the backend, and what an oracle receives."""
        return fb.LeastSquaresBatch(self.kind, self.order, _unwrapped(self.sample), _unwrapped(self.y),
                                    block_weight=self.block_weight, full_weight=_unwrapped(self.full_weight),
                                    minibatch_scale=self.minibatch_scale, drawn_indices=self.drawn_indices)

    @classmethod
    def _from_data(
            cls,
            b:           fb.LeastSquaresBatch,         # a backend batch
            mode_sizes:  Optional[Tuple[int, ...]],    # its packed per-mode members' sizes; None: ragged
    ) -> 'LeastSquaresBatch':                          # the frontend batch of the same fields
        '''The frontend batch of a backend one: with ``mode_sizes``, each per-mode member that is one array wrapped
        as a PackedVectors of those sizes.'''
        def wrap(name, value):
            if mode_sizes is not None and name in _PER_MODE_OF[b.kind] and is_ndarray(value):
                return ut3.PackedVectors(value, mode_sizes)
            return value
        return cls(b.kind, b.order, wrap('sample', b.sample), wrap('y', b.y), block_weight=b.block_weight,
                   full_weight=wrap('full_weight', b.full_weight), minibatch_scale=b.minibatch_scale,
                   drawn_indices=b.drawn_indices)

    def pack(
            self,
            N: Optional[int] = None,   # the packed width; None = the largest mode size
    ) -> 'LeastSquaresBatch':          # the same batch packed: PackedVectors, an index packed
        """This batch packed for the uniform layer: the sample of probe and apply and a probe ``y`` and full weight as
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the mode sizes they were given with, the
        entries index as one array ``(d,) + W``; the rest unchanged. ``N`` is the width, by default the largest mode
        size of the ragged per-mode members (the sample's, or a probe ``y``'s or full weight's when there is no sample);
        a uniform point padded wider takes a batch packed to its ``N`` (``batch.pack(N=x.N)``). No tensor is needed. A
        batch with no per-mode member (made for ``data_metric`` alone) has nothing to pack: a ``ValueError``. The
        packing is :py:func:`t3toolbox.backend.optimization.uniform_fitting.pack_batch`, whose refusals it shares, in its own words:
        ragged members of different mode sizes (the sample's, ``y``'s and the full weight's arrays, mode by mode, whose
        widths the padding would lose), a probe object whose modes differ before the edge, an ``N`` below a mode size:
        each a ``ValueError``. A batch packed already raises a ``TypeError``."""
        form = self._form()
        if form is None:
            raise ValueError('%s.pack: this batch has no per-mode member (no sample): there is nothing to pack' % _WHO)
        if form == 'uniform':
            raise TypeError('%s.pack: this batch is packed already' % _WHO)
        ragged = [getattr(self, name) for name in _PER_MODE_OF[self.kind]
                  if isinstance(getattr(self, name), (tuple, list))]
        sizes = tuple(int(np.shape(a)[-1]) for a in ragged[0]) if ragged else None    # None: an entries batch
        if N is None and ragged:                         # pack_batch always gets an N: a batch may have no sample
            N = max(int(np.shape(a)[-1]) for member in ragged for a in member)
        try:
            b = ufit.pack_batch(self.data, N)
        except (TypeError, ValueError) as e:             # the backend's refusal, in this method's words
            words = str(e)
            if not words.startswith('pack_batch: '):
                raise
            raise type(e)('%s.pack: %s' % (_WHO, words[len('pack_batch: '):])) from e
        return LeastSquaresBatch._from_data(b, sizes)

    def unpack(
            self,
    ) -> 'LeastSquaresBatch':                            # the same batch ragged: tuples of d arrays of the real widths,
                                                         #   an index numpy's multi-index (a tuple of d arrays)
        """This batch ragged, the inverse of :py:meth:`~t3toolbox.fitting.LeastSquaresBatch.pack`: each
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` member (the sample of probe and apply, a probe
        ``y`` and full weight) as its :py:meth:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors.unpack`, a tuple of
        ``d`` arrays of the real widths (it carries its mode sizes, so no argument is needed); the entries index, one
        array ``(d,) + W``, as :py:func:`t3toolbox.backend.sampling.packing.unpack_index` gives it, a tuple of ``d`` integer
        arrays, numpy's multi-index (``dense[tuple(index)]``). Every other member is the same object (apply's and
        entries' ``y`` and full weight, which have no edge, the block weight, ``minibatch_scale`` and
        ``drawn_indices``: a drawn batch stays a draw). A new batch; on numpy its unpacked members are views of the
        packed arrays (copy one before writing into it). Input jets packed with jet sizes that differed by mode come
        back with the largest, the extra coefficients zero: the same polynomial. Traceable (static slices).

        For a ragged point, which takes a ragged batch. A batch that is ragged already raises a ``TypeError``, as
        :py:meth:`pack` does on a packed one: one operation, one form in and the other out; a batch with no per-mode
        member has nothing to unpack: a ``ValueError``.

        >>> import numpy as np
        >>> from t3toolbox.fitting import LeastSquaresBatch
        >>> np.random.seed(0)
        >>> ww = [np.random.randn(5, N) for N in (4, 5, 6)]                  # W = (5,)
        >>> y = [np.random.randn(5, N) for N in (4, 5, 6)]
        >>> packed = LeastSquaresBatch('probe', (), ww, y).pack(N=8)
        >>> ragged = packed.unpack()                               # the ragged batch: the widths from the mode sizes
        >>> print(ragged)
        t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), ragged)
        >>> print([a.shape for a in ragged.sample], all(bool(np.array_equal(a, b)) for a, b in zip(ragged.y, y)))
        [(5, 4), (5, 5), (5, 6)] True
        >>> index = (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))   # an entries batch: the index comes back as
        >>> back = LeastSquaresBatch('entries', (), index, np.zeros(2)).pack().unpack()   # numpy's multi-index, a tuple
        >>> print(type(back.sample).__name__, [i.tolist() for i in back.sample])
        tuple [[3, 0], [1, 4], [2, 5]]
        >>> ragged.unpack()                                                # doctest: +IGNORE_EXCEPTION_DETAIL
        Traceback (most recent call last):
            ...
        TypeError: t3toolbox.fitting.LeastSquaresBatch.unpack: this batch is ragged already
        """
        form = self._form()
        if form is None:
            raise ValueError('%s.unpack: this batch has no per-mode member (no sample): there is nothing to unpack'
                             % _WHO)
        if form != 'uniform':
            raise TypeError('%s.unpack: this batch is ragged already' % _WHO)

        def ragged(name, value):
            if isinstance(value, ut3.PackedVectors):
                return value.unpack()
            if self.kind == 'entries' and name == 'sample' and value is not None:
                return packing.unpack_index(value)
            return value
        return LeastSquaresBatch(self.kind, self.order, ragged('sample', self.sample), ragged('y', self.y),
                                 block_weight=self.block_weight, full_weight=ragged('full_weight', self.full_weight),
                                 minibatch_scale=self.minibatch_scale, drawn_indices=self.drawn_indices)

    def take(
            self,
            indices: Annotated[NDArray, Spec(tags='int', shape='(b,)')],   # flat positions over W; b static
    ) -> 'LeastSquaresBatch':                                              # the drawn batch, in this batch's form
        """A draw: the samples at ``indices`` (flat over ``W``), in this batch's form, with ``minibatch_scale = n / b``
        and ``drawn_indices = indices``: :py:meth:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch.take` on :py:attr:`data`,
        its packed members wrapped again with this batch's mode sizes. Traceable, ``b`` static; what a draw for the
        stochastic optimizers returns (``draw=lambda rng: batch.take(rng.choice(n, b, replace=False))``). """
        sizes = self._mode_sizes()
        return LeastSquaresBatch._from_data(self.data.take(indices), None if sizes is None else sizes[0])

    def data_metric(
            self,
            r: Union[Sequence[NDArray], ut3.PackedVectors, NDArray],   # Y*, of the type of z, in this batch's form
    ) -> Union[Tuple[NDArray, ...], ut3.PackedVectors, NDArray]:       # M r: Y, in r's form
        """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``
        (:py:meth:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch.data_metric` on :py:attr:`data`), ``r`` in this batch's
        form: for the probe kind a tuple or a list of ``d`` arrays on a ragged batch, a
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the batch's mode sizes on a packed one
        (the result a ``PackedVectors`` of the same sizes; the padding is masked
        with the mode sizes, which the backend metric does not have); for apply and entries one array.
        ``r`` of the other form raises a ``TypeError``; a ``PackedVectors`` of other mode sizes or width a
        ``ValueError``."""
        who = '%s.data_metric' % _WHO
        if self.kind == 'probe' and self._form() == 'uniform':
            sizes, N = self._mode_sizes()
            m = self.data.data_metric(ut3._require_packed(r, 'r', who, 'the batch', sizes, N))    # B9, B10
            xnp, _, _ = get_backend(False, is_jax_ndarray(m))
            m = xnp.where(ut3._real_slots(sizes, N, m.ndim), m, xnp.zeros((), dtype=m.dtype))   # masked
            return ut3.PackedVectors(m, sizes)
        if isinstance(r, ut3.PackedVectors):                                                    # B11
            clause = 'ragged: a tuple or a list of d arrays' if self.kind == 'probe' else 'apply and entries: one array'
            raise TypeError('%s: r is in the form of the batch (%s); got a PackedVectors (its .unpack() is the ragged '
                            'form)' % (who, clause))
        return self.data.data_metric(r)

    def check(
            self,
            shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],   # the model's mode sizes
            stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),              # its stack of base points
    ) -> None:
        """Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``: the backend
        :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check` on the ragged members, the same verdict on a batch
        and on its packed form. A packed batch first compares its mode sizes with ``shape`` (a ``ValueError``), then is
        checked on its members unpacked with them. The frontend's entries make the checks they need themselves; this is
        for a user who wants a batch checked before it is used."""
        if self._form() != 'uniform':
            return self.data.check(shape, stack_shape)
        sizes = self._mode_sizes()
        if sizes is not None and sizes[0] != tuple(shape):                                     # B12
            raise ValueError('%s.check: the batch has the mode sizes %s, where shape is %s'
                             % (_WHO, sizes[0], tuple(shape)))
        return self.unpack().data.check(shape, stack_shape)       # one verdict for a batch and its packed form (D5)

    @property
    def n_measurements(self) -> int:                     # |W|, the number of samples
        """The number of samples, prod(W): the population a draw takes from."""
        return self.data.n_measurements


def _rescale_notes(
        sample:  Any,   # as given
        y:       Any,   # as given
        scales:  Any,   # as given
) -> Dict[str, str]:    # the sentences a parse adds to the refusals of these arguments
    notes = {name: note for name, note in (('sample', packing._ragged_note(sample)), ('y', packing._ragged_note(y)),
                                           ('scales', packing._ragged_note(scales))) if note}
    notes.setdefault('scales', 'One positive scale per coordinate of each mode: d vectors, the i-th of the mode size N[i] '
                               'that the sample has there.')
    return notes


def probe_rescale_modes(
        order:   Tuple[int, ...],                                                                            # F = order+1
        sample:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
        y:       Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')],           # the data
        scales:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(N[i],)')],                           # a scale each
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='sample', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='y',      space='Y*',    len='d', elm_shape='F+X+(N[i],)')],
]:  # every slot of every input jet times its mode's scales; mode i's data divided by scales[i]
    """Rescale the mode coordinates of a probe sample: the inputs times ``scales``, the data divided by them.

    The frontend's function over :py:func:`t3toolbox.backend.sampling.data_preparation.probe_rescale_modes`, with the
    same arguments and the same result (its docstring has the mathematics and an example): coordinate ``j`` of mode
    ``i`` of every slot of every input jet is multiplied by ``scales[i][j]``, and the data of mode ``i`` are divided by
    ``scales[i]``. This changes the unknowns: after the fit, ``x.unscale_modes(scales)`` gives the fitted tensor
    in the original mode coordinates.

    **What this function adds is the check of the scales' widths**, which the backend function does not make: its
    signature states one vector of ``N_i`` scales per mode, ``N_i`` the mode size of the sample (the last axis of each
    ``ww[i]``) and of ``y``, and the parse of the call checks it, the sample read first. Scales that are not a tuple or
    a list raise a ``TypeError``; scales of a wrong count, of a wrong length for a mode (a length of 1 included) or
    that are not vectors raise a ``ValueError``, where the backend function would broadcast. The checks are
    structural, so they are made always: in safe and in unsafe mode, and under ``jax.jit`` (shapes are static). No
    value is checked: a zero scale passes.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: tuple or list of NDArray
        The data: ``len=d``, ``elm_shape=F+X+(Ni,)``.
    scales: tuple or list of NDArray
        One positive scale per mode coordinate: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    sample: tuple of NDArray
        The rescaled input jets, one array per mode.
    y: tuple of NDArray
        The data for the rescaled sample, one array per mode.

    Raises
    ------
    TypeError
        If ``sample``, ``y`` or ``scales`` is not a tuple or a list, a member of one is not an array (numpy or jax),
        or ``order`` is not a tuple of integers.
    ValueError
        If a member of ``sample`` has too few axes, ``scales`` is not one vector of ``Ni`` scales per mode, ``y`` has
        another count than the sample or an array of ``y`` another mode size, or a jet shape entry is negative; or
        (from the backend function) ``sample`` has no mode.

    See Also
    --------
    apply_rescale_modes

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.probe(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per mode coordinate
    >>> ww_rescaled, y_rescaled = fitting.probe_rescale_modes((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), bool(np.allclose(y_rescaled[1], y[1] / scales[1])))
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.probe_rescale_modes((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    match_types(probe_rescale_modes, locals(), given={'F': packing._box(order, 'probe_rescale_modes')}, first=('sample',),
                notes=_rescale_notes(sample, y, scales))
    return backend_preparation.probe_rescale_modes(order, sample, y, scales)


def apply_rescale_modes(
        order:   Tuple[int, ...],                                                                            # F = order+1
        sample:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
        y:       Annotated[NDArray, Spec(space='Y*', shape='F+X')],                                          # the data
        scales:  Annotated[Sequence[NDArray], Spec(len='d', elm_shape='(N[i],)')],                           # a scale each
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='sample', space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
    Annotated[NDArray, Spec(name='y', space='Y*', shape='F+X')],
]:  # every slot of every input jet times its mode's scales; y as given (the same object)
    """Rescale the mode coordinates of an apply sample: the inputs times ``scales``; the data do not change.

    The frontend's function over :py:func:`t3toolbox.backend.sampling.data_preparation.apply_rescale_modes`, with the
    same arguments and the same result: the inputs as in :py:func:`probe_rescale_modes`, the data returned as
    given (an apply output is a number per sample, which the change of mode coordinates does not change). What it adds is
    :py:func:`probe_rescale_modes`' check of ``scales``, made in the same way and order.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: NDArray
        The data: ``shape=F+X``.
    scales: tuple or list of NDArray
        One positive scale per mode coordinate: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    sample: tuple of NDArray
        The rescaled input jets, one array per mode.
    y: NDArray
        The data, as given.

    Raises
    ------
    TypeError
        If ``sample`` or ``scales`` is not a tuple or a list, a member of ``sample`` is not an array (numpy or jax),
        ``y`` is a tuple, a list or a ``PackedVectors``, or ``order`` is not a tuple of integers.
    ValueError
        If a member of ``sample`` has no axis, or ``scales`` is not one vector of ``Ni`` scales per mode; or (from the
        backend function) a jet shape entry is negative, ``sample`` has no mode, or ``y`` does not lead with ``F``
        exactly.

    See Also
    --------
    probe_rescale_modes

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.apply(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per mode coordinate
    >>> ww_rescaled, y_rescaled = fitting.apply_rescale_modes((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), y_rescaled is y)
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.apply_rescale_modes((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    match_types(apply_rescale_modes, locals(), given={'F': packing._box(order, 'apply_rescale_modes')}, first=('sample',),
                notes=_rescale_notes(sample, y, scales))
    return backend_preparation.apply_rescale_modes(order, sample, y, scales)


# --------------------------------------------------------------------------------------------------
# Layer dispatch for the model. ONE LocalModel serves both representations; these helpers are everything that
# differs, and each is a question about the FRAME's layer (on a corewise geometry the frame is the point) -- so they
# dispatch on its type, the library's usual "infer from the input" rule.
# --------------------------------------------------------------------------------------------------
def _is_uniform_frame(frame) -> bool:
    return isinstance(frame, (ubv.UT3Frame, ut3.UniformTuckerTensorTrain))


def _is_corewise_frame(frame) -> bool:   # a corewise model's frame is its point
    return isinstance(frame, (t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain))


def _require_at_frame(frame, p) -> None:
    '''Same-frame guard: a trial tangent must live at the model's frame. The ``is`` fast-path, else a
    NUMERICAL frame compare (safe mode, eager-only; skips under ``safety.unsafe()`` / a jax trace), like
    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: once the four supercores' shapes agree (frames padded to other widths are refused below, as
    of different core shapes), the mode sizes and the rank masks are compared (structural, always: different masks
    are a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since
    the tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.
    Ragged: :py:func:`~t3toolbox.tangent_vectors._require_same_frame`, the tangents' own check. On a corewise
    geometry the frame is the point, and ``p`` a core-space vector of its core shapes (and masks).'''
    if _is_corewise_frame(frame):
        cls = cv.UT3CorewiseTangent if _is_uniform_frame(frame) else cv.T3CorewiseTangent
        cv._require_at_point(frame, p, 'LocalModel', 'the trial vector', cls)
        return
    if not isinstance(p, (bvf.T3Tangent, ubv.UT3Tangent)):
        raise TypeError("LocalModel: the trial vector on a manifold geometry is a T3Tangent or a UT3Tangent at the "
                        "model's frame, got %s" % type(p).__name__)
    if isinstance(frame, bvf.T3Frame) and isinstance(p.frame, bvf.T3Frame):
        bvf._require_same_frame(frame, p.frame, "LocalModel (the trial tangent and the model's frame)")
        return
    if _is_uniform_frame(frame) and isinstance(p.frame, ubv.UT3Frame):
        same_shapes = all(np.shape(u) == np.shape(v) for u, v in zip(p.frame.data[:4], frame.data[:4]))
        if p.frame is not frame and same_shapes and (tuple(p.frame.shape) != tuple(frame.shape)
                                                     or p.frame.masks != frame.masks):
            raise ValueError("trial tangent must live at the model's frame: its frame has %s, a different tangent "
                             'space' % ('other mode sizes (%s vs %s)' % (tuple(p.frame.shape), tuple(frame.shape))
                                        if tuple(p.frame.shape) != tuple(frame.shape) else 'other rank masks'))
        a, b = ufv_masking.ufv_apply_frame_masks(frame.data), ufv_masking.ufv_apply_frame_masks(p.frame.data)
    else:
        a, b = (frame.data[:4], p.frame.data[:4]) if _is_uniform_frame(frame) else (frame.data, p.frame.data)
    if p.frame is not frame:
        # structural first, always: different core shapes are different tangent spaces whatever the values
        # (the numerical compare below is skipped under unsafe()/jit and must not be the only guard)
        sa = tuple(tuple(tuple(c.shape) for c in fam) if isinstance(fam, (list, tuple)) else tuple(fam.shape) for fam in a)
        sb = tuple(tuple(tuple(c.shape) for c in fam) if isinstance(fam, (list, tuple)) else tuple(fam.shape) for fam in b)
        if sa != sb:
            raise ValueError("trial tangent must live at the model's frame: its frame has different core "
                             "shapes (%s vs %s)" % (sb, sa))
    if not (p.frame is frame or safety.frames_equal_or_skip(a, b)):
        raise ValueError("trial tangent must live at the model's frame (it is at a different frame); "
                         "run inside safety.unsafe() to skip this numerical check")


def _tangent_at(frame, raw):
    '''Wrap raw backend coordinates as the frontend tangent of this frame's layer: a ragged pair of core tuples as a
    :py:class:`~t3toolbox.tangent_vectors.T3Tangent`, a bare supercore pair as a
    :py:class:`~t3toolbox.uniform_tangent_vectors.UT3Tangent` (whose masks are the frame's); at a corewise
    model's point, the core-space vector.'''
    if _is_corewise_frame(frame):
        if _is_uniform_frame(frame):
            return cv.UT3CorewiseTangent((raw[0], raw[1]), frame.shape, frame.masks)
        return cv.T3CorewiseTangent(raw)
    if _is_uniform_frame(frame):
        return ubv.UT3Tangent(frame, (raw[0], raw[1]))
    return bvf.T3Tangent(frame, raw)


def _coordinates_of(p):
    '''The raw backend coordinates of a frontend tangent -- what the sampling kind consumes.'''
    return p.coordinates


def ragged_backend_geometry(
        geometry:  Any,                                                                         # a frontend geometry,
                                                                                                #   or anything
        shape:     Optional[Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')]] = None,  # a shared one needs it
) -> Optional[Union[bgeo.ManifoldGeometryOps, bgeo.CorewiseGeometryOps]]:  # None: not a geometry it maps
    '''Map a ragged frontend geometry to its backend geometry (:py:mod:`t3toolbox.backend.optimization.geometry`),
    or ``None`` if ``geometry`` is not one.

    Returning ``None`` rather than raising is deliberate: the two callers -- the regularizer path here and
    the optimizer adapter in :py:mod:`t3toolbox.optimizers` -- want the same mapping but different error
    messages, and duplicating the mapping to get them is how the two copies drifted. A shared wrapper
    needs ``shape`` to canonicalize its partition.'''
    if isinstance(geometry, t3m.ManifoldGeometry):
        return bgeo.ManifoldGeometryOps()
    if isinstance(geometry, t3m.CorewiseGeometry) and geometry.sharing is None:
        return bgeo.CorewiseGeometryOps()
    if isinstance(geometry, t3m.SharedManifoldGeometry) and shape is not None:
        return bgeo.ManifoldGeometryOps().with_sharing(geometry.sharing, shape)
    if isinstance(geometry, t3m.CorewiseGeometry) and shape is not None:
        return bgeo.CorewiseGeometryOps().with_sharing(geometry.sharing, shape)
    return None


@dataclass(frozen=True)
class LocalModel:
    '''The local model of a least-squares objective at a point, generic over the geometry: the objective value,
    the gradient, and the curvature actions there. The frontend twin of the backend
    :py:class:`~t3toolbox.backend.optimization.optimizers.LocalModel`, which it holds (D6): ``geometry`` is the
    frontend geometry, ``backend`` the backend model (its oracle, batch, frame, centers and ``held``), and
    :py:attr:`base_point` the point the model is built at, derived from the backend one (a ``T3BasePoint`` or
    ``UT3BasePoint``, whose :py:attr:`frame` the tangents live at; on a corewise geometry the point itself, a
    ``TuckerTensorTrain`` or ``UniformTuckerTensorTrain``, and no frame).
    Build it with :py:func:`local_model`, not directly.

    **The Newton system** ``H p = -g``. On a manifold geometry the model's derivatives are typed: :py:attr:`gradient`
    is the covector ``g = Jᵀ(M r) (+ g_R)`` (a :py:class:`~t3toolbox.tangent_vectors.T3Cotangent` or
    :py:class:`~t3toolbox.uniform_tangent_vectors.UT3Cotangent`), and :py:meth:`hessian` takes a tangent vector
    ``p`` and returns the covector ``H p``. The Riemannian gradient is ``MANIFOLD.riesz(model.gradient)``. Each member
    that takes ``p`` reads the vector, whatever coordinates represent it (it gauges them first); on a shared geometry
    ``p`` must be a tangent of the shared manifold (tied, e.g. from ``project_tied``), checked in safe mode (a
    ``ValueError``; skipped under ``safety.unsafe()`` and a jax trace). On a corewise geometry the same holds in
    the core space: the gradient and ``H p`` are :py:class:`~t3toolbox.corewise_vectors.T3CorewiseCotangent` (or
    ``UT3CorewiseCotangent``), ``p`` a :py:class:`~t3toolbox.corewise_vectors.T3CorewiseTangent` (or
    ``UT3CorewiseTangent``) at the point, tied on a shared geometry (checked in safe mode), and the gradient vector is
    ``geometry.riesz(model.gradient)``.

    **Two modes**, chosen by :py:func:`local_model`'s ``hessian`` and derived rather than stored
    (:py:attr:`is_exact`):

    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): :py:meth:`hessian` / :py:meth:`quadratic`
      are :py:meth:`gn_hessian` / :py:meth:`gn_quadratic`.
    * **Exact** (``hessian='exact'``): :py:meth:`hessian` is the exact Riemannian Hessian -- the Gauss-Newton
      term plus the curvature term :py:meth:`curvature_hessian` (``Lᵀ(K_{Aᵀ M r} − K_{grad f}) L``), and
      :py:meth:`quadratic` likewise.

    ``gradient``, ``jacobian``, ``residual``, ``gn_hessian``, ``gn_quadratic``, ``objective_value`` and
    :py:meth:`retract` mean the same in both modes. Each action is one query of the oracle at the model's frame, on
    its batch, with the ``held`` of its build (:py:class:`~t3toolbox.backend.optimization.optimizers.LocalModel`). A trial step
    must be a tangent at :py:attr:`frame`. The same-frame guard refuses other core shapes, mode sizes or rank masks
    always (a structural check, in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the
    real slots by a numerical check (made in safe mode, skipped under ``safety.unsafe()`` and a jax trace).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(15, N) for N in (6, 7, 8)]    # 15 samples, each a (w_1, w_2, w_3)
    >>> y = x.apply(ww) - np.random.randn(15)                # data whose residual at x is known
    >>> oracle = fitting.LeastSquaresOracle()
    >>> batch = fitting.LeastSquaresBatch('apply', (), ww, y)

    On the **manifold** geometry the gradient ``g = Jᵀ(M r)`` is a covector, and its Riesz image the Riemannian
    gradient:

    >>> model = fitting.local_model(t3m.MANIFOLD, oracle, batch, x)
    >>> print(round(float(model.objective_value), 6))
    8.295196
    >>> g = model.gradient
    >>> print(type(g).__name__, t3m.MANIFOLD.riesz(g).is_gauged())
    T3Cotangent True

    ``H p`` is a covector too, the same for every representative of the vector ``p``:

    >>> p = t3m.MANIFOLD.randn(model.frame, entrywise=True)   # a vector in ungauged coordinates
    >>> hp = model.gn_hessian(p)
    >>> print(type(hp).__name__, bool(hp.allclose(model.gn_hessian(p.gauged()))))
    T3Cotangent True

    ``evaluate(p)`` is the quadratic-model value ``f + <g, p> + ½<H p, p>``:

    >>> m_built = float(model.objective_value + g.pair(p) + 0.5 * hp.pair(p))
    >>> bool(np.allclose(float(model.evaluate(p)), m_built))
    True

    The Gauss-Newton quadratic form ``<H p, p> = ‖Jp‖²`` is one forward (no ``H p`` assembly):

    >>> bool(np.allclose(float(model.gn_quadratic(p)), float(hp.pair(p))))
    True

    The **corewise** geometry is the same call with a different geometry: the gradient is a covector of the core
    space, the derivative in the cores, and the base point is the point ``x`` itself:

    >>> cmodel = fitting.local_model(t3m.COREWISE, oracle, batch, x)
    >>> print(type(cmodel.gradient).__name__, cmodel.base_point is x)
    T3CorewiseCotangent True
    >>> cp = t3m.COREWISE.randn(cmodel.base_point)
    >>> bool(np.allclose(float(cmodel.evaluate(cp)),
    ...                  float(cmodel.objective_value + cmodel.gradient.pair(cp) + 0.5 * cmodel.gn_hessian(cp).pair(cp))))
    True

    The **uniform** layer is the same call with a uniform ``x`` (and a uniform geometry) and the batch packed once for
    it; a probe-type residual or Jacobian product is then a ``PackedVectors`` (an apply one, as here, one array):

    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> umodel = fitting.local_model(t3m.MANIFOLD, oracle, batch.pack(), ux)
    >>> type(umodel).__name__, type(umodel.gradient).__name__
    ('LocalModel', 'UT3Cotangent')
    >>> print(umodel.batch)                                  # the frontend batch, packed
    t3toolbox.fitting.LeastSquaresBatch(kind='apply', order=(), uniform, mode_sizes=(6, 7, 8), N=8)
    >>> up = t3m.MANIFOLD.randn(umodel.frame)
    >>> bool(np.allclose(float(umodel.gn_quadratic(up)), float(umodel.gn_hessian(up).pair(up))))
    True

    A trial step at a *different* frame raises (the model is tied to its frame):

    >>> other = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1))
    >>> model.gn_hessian(t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(other).frame))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: trial tangent must live at the model's frame (it is at a different frame)
    '''

    geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry]   # MANIFOLD, COREWISE, shared
    backend:   bopt.LocalModel                                                                 # oracle, batch, frame, ...

    # ------------------------------------------------------------------ what the model holds
    @property
    def oracle(self):
        '''The oracle (read-only; the backend model's).'''
        return self.backend.oracle

    @property
    def batch(self):
        '''The batch (read-only): the frontend :py:class:`~t3toolbox.fitting.LeastSquaresBatch`, rebuilt from the
        backend model's, packed on the uniform layer with the frame's mode sizes; a batch of a user's own type as the
        backend model holds it.'''
        b = self.backend.batch
        if not isinstance(b, fb.LeastSquaresBatch):
            return b
        return LeastSquaresBatch._from_data(b, tuple(self._frame.shape) if _is_uniform_frame(self._frame) else None)

    @property
    def held(self):
        '''What the build's query holds for the model's later queries (this frame, this batch).'''
        return self.backend.held

    @ft.cached_property
    def _frame(self):                            # the frame the tangents live at; corewise: the point itself
        return _frontend_frame(self.backend.frame)

    @property
    def frame(self):
        '''The frontend frame the tangents live at (a manifold model only): the frame of :py:attr:`base_point`,
        ``T3Frame(D, U, L, R)`` / ``UT3Frame``, the caller's own object when :py:func:`local_model` was given
        ``base_point=``, else derived from the backend frame. A corewise model has no frame: its vectors live at the
        point, :py:attr:`base_point`.'''
        if not _is_manifold(self.geometry):
            raise AttributeError('a corewise LocalModel has no frame: its vectors live at the point itself, '
                                 'model.base_point')
        return self._frame

    @ft.cached_property
    def base_point(self):
        '''The point the model is built at: on a manifold geometry a ``T3BasePoint`` / ``UT3BasePoint`` (the frame
        and the point's centers; the caller's own object when :py:func:`local_model` was given ``base_point=``), on a
        corewise one the point itself, a ``TuckerTensorTrain`` / ``UniformTuckerTensorTrain``.'''
        if not _is_manifold(self.geometry):
            return self._frame
        if _is_uniform_frame(self._frame):
            return ubv.UT3BasePoint(self._frame, tuple(self.backend.centers[:2]))
        return bvf.T3BasePoint(self._frame, self.backend.centers)

    @property
    def is_exact(self) -> bool:
        '''Whether this model's Hessian is the exact one (``hessian='exact'``) rather than Gauss-Newton.'''
        return self.backend.is_exact

    def _require_exact(self, who: str) -> None:
        if not self.is_exact:
            raise ValueError("LocalModel.%s needs an exact-mode model (local_model(..., hessian='exact')); "
                             "this one is Gauss-Newton" % who)

    def _coordinates(self, p):                   # a trial tangent's raw coordinates, after the same-frame guard
        _require_at_frame(self._frame, p)
        return _coordinates_of(p)

    def _vector(self, p):                        # T: the coordinates of the vector p as the backend model reads them
        raw = self._coordinates(p)               #   (gauged on a manifold; through the Riesz map on a corewise one)
        if not _is_manifold(self.geometry):
            if self.geometry.sharing is not None:   # safe mode: a vector of the tied subspace
                t3m._tied_check(raw, lambda: (
                    backend_sharing.ut3_sharing_residual(raw + (p.shape, p._full_masks), self.geometry.sharing)
                    if _is_uniform_frame(self._frame) else backend_sharing.tucker_sharing_residual(raw[0], self.geometry.sharing)),
                    'LocalModel', 'the trial vector\'s Tucker arrays')
            return self.backend.riesz(raw)
        if _is_uniform_frame(self._frame):
            gauged = utv_operations.utv_oblique_gauge_projection(self._frame.data, p.coordinates)
        else:
            gauged = tv_operations.tv_oblique_gauge_projection(self._frame.data, raw)
        if isinstance(self.geometry, t3m.SharedManifoldGeometry):     # safe mode: a tangent of the shared manifold
            self.geometry._require_tied_vector(self._frame, gauged, self.backend.geom_aux, 'LocalModel',
                                               'an untied one is not a tangent of the shared manifold')
        return tuple(gauged) if _is_uniform_frame(self._frame) else gauged

    def _covector(self, raw):                    # T* coordinates -> a cotangent at frame (corewise: at the point)
        if not _is_manifold(self.geometry):
            if _is_uniform_frame(self._frame):
                return cv.UT3CorewiseCotangent((raw[0], raw[1]), self._frame.shape, self._frame.masks)
            return cv.T3CorewiseCotangent(raw)
        if _is_uniform_frame(self._frame):
            return ubv.UT3Cotangent(self._frame, (raw[0], raw[1]))
        return bvf.T3Cotangent(self._frame, raw)

    def _per_mode(self, value):                  # a probe-type value on a uniform frame -> a PackedVectors
        b = self.backend.batch
        if not (_is_uniform_frame(self._frame) and isinstance(b, fb.LeastSquaresBatch) and b.kind == 'probe'
                and is_ndarray(value)):
            return value
        return ut3.PackedVectors(value, tuple(self._frame.shape))   # the engine's output

    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame
        return _tangent_at(self._frame, raw)

    # ------------------------------------------------------------------ the values
    @ft.cached_property
    def objective_value(self) -> NDArray:        # f = ½<r, M r> (+ ρ(X)), one number per element of C
        return self.backend.objective

    @property
    def residual(self):                          # r = z(X) - y: Y*, of the type of z (the oracle's optional output):
                                                 #   for the probe kind on a uniform point a PackedVectors of the
                                                 #   frame's mode sizes; else as the backend gives it
        return self._per_mode(self.backend.residual)

    @ft.cached_property
    def gradient(self):                          # T*: g = Jᵀ(M r) (+ g_R), M = gamma * omega**2, a cotangent at frame
        """The derivative of the objective, a covector. The vector it represents, the steepest-ascent direction, is
        ``geometry.riesz(model.gradient)``: on ``shared(COREWISE, ...)`` the covector holds each mode's own Tucker
        array and its Riesz image their mean over each group."""
        return self._covector(self.backend.gradient)

    def jacobian(
            self,
            p,       # a trial vector at this model's frame
    ) -> Any:        # J p: Y*, of the type of z with p's stack K; a PackedVectors for the probe kind on a uniform point
        return self._per_mode(self.backend.jacobian(self._vector(p)))

    def gn_quadratic(
            self,
            p,       # a trial vector at this model's frame
    ) -> NDArray:    # <H p, p> = <M J p, J p> (+ <H_R p, p>), one number per element of p's stacks K and C
        return self.backend.gn_quadratic(self._vector(p))

    def gn_hessian(self, p):                     # T -> T*: H p = Jᵀ M J p (+ H_R p), Gauss-Newton in either mode
        model = bopt._gauss_newton_view(self.backend) if self.is_exact else self.backend
        return self._covector(model.hvp(self._vector(p)))

    def hessian(self, p):                        # T -> T*: the mode's Hessian, gn_hessian or the exact one
        return self._covector(self.backend.hvp(self._vector(p)))

    def quadratic(self, p) -> NDArray:           # <H p, p> of this mode, per element of the stacks K and C
        return self.backend.quadratic(self._vector(p))

    def curvature_hessian(self, p):              # T -> T*: Lᵀ K_N L p, the exact Hessian's curvature term
        self._require_exact('curvature_hessian')
        return self._covector(self.backend.curvature_hvp(self._vector(p)))

    def curvature_quadratic(self, p) -> NDArray:  # <Lᵀ K_N L p, p>, per element of the stacks K and C
        self._require_exact('curvature_quadratic')
        return self.backend.curvature_quadratic(self._vector(p))

    def evaluate(self, p) -> NDArray:            # m(p) = f + <g, p> + ½ <H p, p>, per element of K and C
        v = self._vector(p)
        g = self.gradient
        dot = g.pair(self._tangent(v)) if _is_corewise_frame(self._frame) else g.coordinate_dot(self._tangent(v))
        return self.objective_value + dot + 0.5 * self.backend.quadratic(v)

    def retract(self, p):                        # the geometry's retraction from this point: a frontend point
        _require_at_frame(self._frame, p)
        if isinstance(self.geometry, t3m.SharedManifoldGeometry):   # the companion the build computed
            return self.geometry.retract(self.base_point, p, shared_data=self.backend.geom_aux)
        if isinstance(self.geometry, t3m.ManifoldGeometry):
            return self.geometry.retract(self.base_point, p)
        return self.geometry.retract(self.base_point, p)        # corewise: the base point is the point


def _frontend_frame(frame_data):
    '''The frontend frame of a backend frame: a manifold frame ``(D, U, L, R)`` or its uniform 6-tuple, as is; a
    corewise point ``(B, G)`` (or ``(B_sc, G_sc, shape, masks)``) as the point, a ``TuckerTensorTrain`` (or
    ``UniformTuckerTensorTrain``).'''
    import t3toolbox.backend.sampling.sampling_variables as sv
    layout, call = sv.frame_form(frame_data)
    uniform = not isinstance(frame_data[0], (tuple, list))
    if call == 'corewise':
        if uniform:
            return ubv._ut3_from_data(frame_data)
        return t3.TuckerTensorTrain(*frame_data)
    if uniform:
        return ubv.UT3Frame(*frame_data[:5], ubv.UT3FrameMasks(*frame_data[5]))
    return bvf.T3Frame(*frame_data)


def _require_layer(geometry, x) -> None:
    '''The point is a T3 of either layer and the geometry one of the library's (structural); every geometry serves
    both layers.'''
    if not isinstance(x, (t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain)):
        raise TypeError("x must be a TuckerTensorTrain or a UniformTuckerTensorTrain, got %s" % type(x).__name__)
    if not isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry)):
        raise TypeError("geometry must be MANIFOLD, COREWISE or shared(...) of one, got %r" % (geometry,))


def _is_manifold(geometry) -> bool:
    '''Whether ``geometry`` is a manifold geometry, plain or shared (either serves both layers).'''
    return isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry))


def _sharing_of(geometry):
    return geometry.sharing if isinstance(geometry, (t3m.CorewiseGeometry, t3m.SharedManifoldGeometry)) else None


def backend_geometry(
        geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry],
        x:         Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its masks
        frame_data: Optional[Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape', value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', len='d',   elm_shape='C+(nD[i],)')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', len='d',   elm_shape='C+(nU[i],)')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', len='d+1', elm_shape='C+(rL[i],)')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', len='d+1', elm_shape='C+(rR[i],)')],
                ],
                Spec(name='masks')
            ],
        ]] = None,  # a uniform manifold geometry: the frame of x, for the geometry's masks (from_frame)
) -> Union[bgeo.ManifoldGeometryOps, bgeo.CorewiseGeometryOps, bgeo.UniformManifoldGeometryOps,
           bgeo.UniformCorewiseGeometryOps]:
    '''The backend geometry of a frontend geometry at ``x`` (private to the frontend; the optimizers and
    :py:func:`local_model` share it). On the uniform layer the masks are ``x``'s: ``from_point`` for a corewise
    geometry; for a manifold one ``from_frame`` when ``frame_data`` is given (a local model at a point that need not
    be minimal, D5's path), else ``from_point`` (which requires a minimal point, D5).'''
    match_types(backend_geometry, locals())
    _require_layer(geometry, x)
    sharing = _sharing_of(geometry)
    if isinstance(x, t3.TuckerTensorTrain):
        return ragged_backend_geometry(geometry, x.shape)
    if _is_manifold(geometry):
        if frame_data is not None:
            return bgeo.UniformManifoldGeometryOps.from_frame(frame_data, x.masks.data, sharing)
        return bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)
    return bgeo.UniformCorewiseGeometryOps.from_point(x.data, sharing)


def _tied(
        geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry],
        x:         Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],
) -> Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain]:   # x's class, its Tucker factors tied
    '''``x`` with its Tucker factors tied by the geometry's sharing (a shared geometry's base point is on the shared
    set; :py:meth:`~t3toolbox.manifold.SharedManifoldGeometry.base_point`); ``x`` itself otherwise.'''
    sharing = _sharing_of(geometry)
    if sharing is None:
        return x
    import t3toolbox.backend.algebra.sharing as backend_sharing
    backend_sharing.validate_sharing(sharing, x.shape)              # structural validation
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        return ubv._ut3_from_data(backend_sharing.ut3_tie_tucker_factors(x.data, sharing))
    return t3.TuckerTensorTrain(backend_sharing.tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)


def prepare_batch(
        batch:  Any,                                                        # a frontend LeastSquaresBatch, a user's, None
        x:      Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],  # its shape; uniform: its width N

        who:    str,                  # the entry, for the messages: 'local_model', 'newton_cg', ...
        what:   str = 'the batch',    # 'the validation batch' | 'the batch a draw returned'
        check:  bool = True,          # False: the batch is not checked (a draw's, every step)
) -> Any:                             # what the backend takes: the backend LeastSquaresBatch, a user's batch, or None
    '''The frontend's handling of a batch where it enters (private to the frontend; :py:func:`local_model`, the
    optimizers, a validation batch and each batch a user's draw returns share it): a frontend
    :py:class:`LeastSquaresBatch` is refused in the other layer's form and, on the uniform layer, of other mode sizes or
    width (two static tuples); then, on both layers, it is checked whole
    (``batch.check(x.shape, stack_shape=x.stack_shape)``, a packed one on its members unpacked with its mode sizes:
    structural, before any work), unless ``check=False`` (a draw's batch, every step). It returns the batch's
    :py:attr:`~LeastSquaresBatch.data`, the backend batch. A backend ``LeastSquaresBatch`` is refused (its packed
    members carry no widths, so nothing could compare them); a batch of any other type, a user's own, passes with its
    arrays unread, its ``check`` called if it has one. The engine checks the packed form again on every call (the
    backend user's checks).'''
    if batch is None:
        return None
    if isinstance(batch, fb.LeastSquaresBatch):                                                 # E1
        raise TypeError("%s: %s is a t3toolbox.backend.optimization.fitting.LeastSquaresBatch, the backend's; the frontend takes a "
                        't3toolbox.fitting.LeastSquaresBatch, made with the same arguments (a packed per-mode member '
                        'wrapped with its mode sizes, PackedVectors(array, mode_sizes)), and hands the backend its '
                        '.data' % (who, what))
    if not isinstance(batch, LeastSquaresBatch):     # a user's own type: its arrays unread, its check called
        if check and callable(getattr(batch, 'check', None)):
            batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))
        return batch
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    form = batch._form()
    if form == 'uniform' and not uniform:                                                        # E5
        raise TypeError('%s: a TuckerTensorTrain takes a ragged batch; %s is packed (for a '
                        'UniformTuckerTensorTrain): batch.unpack() is the ragged batch' % (who, what))
    if form == 'ragged' and uniform:                                                            # E2
        raise TypeError('%s: a UniformTuckerTensorTrain takes a packed batch; %s is ragged: pack it once with '
                        'batch.pack(N=%d)' % (who, what, x.N))
    sizes = batch._mode_sizes() if form == 'uniform' else None    # None: an entries index has no edge
    if sizes is not None and sizes[0] != tuple(x.shape):                                        # E3
        raise ValueError('%s: %s has the mode sizes %s, where the point has the shape %s'
                         % (who, what, sizes[0], tuple(x.shape)))
    if sizes is not None and sizes[1] != x.N:                                                   # E4
        raise ValueError('%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged '
                         'form with batch.pack(N=%d)' % (who, what, sizes[1], x.N, x.N))
    if check:                                        # structural, before any work; a packed batch on its members
        batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))   # unpacked with its mode sizes
    return batch.data


def _given_start(
        start:  Any,                                                        # a T3BasePoint or a UT3BasePoint: checked here
        x:      Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],  # the point it must be
        who:    str,
) -> Tuple[
    Union[bvf.T3Frame, ubv.UT3Frame],   # the frame object
    Tuple,                              # its point's centers (Vc, Hc); uniform: two supercores
]:
    '''A given start, a base point of ``x``'s layer: its type checked (structural), and its frame and centers.'''
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        if not isinstance(start, ubv.UT3BasePoint):
            raise TypeError('%s: a given start for a UniformTuckerTensorTrain is a UT3BasePoint (e.g. '
                            'MANIFOLD.base_point(x)), got %s' % (who, type(start).__name__))
        return start.frame, start.centers
    if not isinstance(start, bvf.T3BasePoint):
        raise TypeError('%s: a given start for a TuckerTensorTrain is a T3BasePoint (e.g. MANIFOLD.base_point(x)), '
                        'got %s' % (who, type(start).__name__))
    return start.frame, start.centers


def check_given_base_point(
        geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry],   # a corewise one has no frame of its own
        frame:     Union[bvf.T3Frame, ubv.UT3Frame],                          # the caller's
        centers: Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # its point's centers; uniform: two supercores
        x:    Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # the point (frame, centers) must be
        who:  str,                                                         # the caller, for the messages
) -> None:
    '''Safe mode: a base point the caller supplies is checked once, numerically: that the frame is orthonormal
    and the base point consistent (within ``safety.effective_rtol``, so a float32 frame passes: the centers'
    :py:attr:`~t3toolbox.tangent_vectors.T3BasePoint.consistency_residual`), that the
    point's cores (``fv_point_cores``) represent ``x``, and on a shared geometry that the frame's down cores are tied
    under the geometry's sharing. Skipped in unsafe mode and under a jax trace. Before them, always, the parse of the
    frame, the centers and the point against one another (structural: a frame of other mode sizes, or of another
    stack, is not a frame of ``x``).'''
    match_types(check_given_base_point, locals(), who=who)
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    data = frame.data
    arrays = data[:4] if uniform else data[0]
    if not safety.checks_active(*arrays):
        return
    if uniform:
        D, G, shape, (tucker_mask, tt_mask) = ufv_operations.ufv_point_cores(data, centers)
        base = ut3.UniformTuckerTensorTrain(D, G, tuple(shape), ut3.UT3Masks(tucker_mask, tt_mask))
        consistency = ufv_operations.ufv_centers_consistency_residual(data, centers)
    else:
        base = t3.TuckerTensorTrain(*fv_operations.fv_point_cores(data, centers))
        consistency = fv_operations.fv_centers_consistency_residual(data, centers)
    rtol = safety.effective_rtol(*arrays)
    safety.require(bool(np.all(frame.is_orthogonal(atol=rtol))), '%s: the frame is not orthonormal' % who)
    safety.require(bool(np.all(np.asarray(consistency) <= rtol)),
                   '%s: the base point is not consistent (its frame and centers do not describe one point; '
                   'consistency_residual above %.1e)' % (who, rtol))
    sharing = _sharing_of(geometry)
    if sharing is not None:
        safety.require(bool(np.all(base.has_shared_tucker_factors(sharing, rtol=rtol))),
                       '%s: the frame\'s down cores are not tied under the geometry\'s sharing %r (a shared '
                       'geometry\'s frame is the frame of a tied point)' % (who, tuple(sharing)))
    safety.require(bool(np.all(base.allclose(x))), '%s: the frame does not represent the point' % who)


def local_model(
        geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry],
        oracle:    Any,                                                     # known by what it can do: a LeastSquaresOracle
        batch:     Any,                                                     # a LeastSquaresBatch, or a user's own batch
        x:         Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],

        regularizer:        Any = None,                                                 # known by what it can do
        hessian:            str = 'gauss_newton',                                       # or 'exact'
        curvature_damping:  Optional[float] = None,                                     # exact only; None: the default
        base_point:         Optional[Union[bvf.T3BasePoint, ubv.UT3BasePoint]] = None,  # manifold only: x as one
) -> LocalModel:                                                                        # tangents in and out
    '''The local model of ``oracle`` on ``batch`` at ``x`` through ``geometry`` (:py:class:`LocalModel`).

    It takes the batch in the point's form (a frontend :py:class:`LeastSquaresBatch`, ragged for a ragged ``x``, packed
    with :py:meth:`LeastSquaresBatch.pack` for a uniform one, of its mode sizes and ``N``; a batch of a user's own type
    passes with its arrays unread), checks it structurally before any work (``batch.check``), and in safe
    mode checks a start the caller gives as ``base_point=`` (``x`` as a base point of its layer,
    :py:class:`~t3toolbox.tangent_vectors.T3BasePoint` or
    :py:class:`~t3toolbox.uniform_tangent_vectors.UT3BasePoint`) (:py:func:`check_given_base_point`: orthonormal,
    consistent, tied on a shared
    geometry, representing ``x``), then calls the
    backend :py:func:`~t3toolbox.backend.optimization.optimizers.local_model`. The model keeps the user's point: no reduction to
    minimal ranks (the tangents the user builds live at its frame). A shared geometry ties ``x``'s factors first, as
    its ``frame`` does. A uniform manifold model is built from the frame (``from_frame``), so a non-minimal ``x``
    works (D5). ``base_point=`` is for a manifold geometry; on a corewise one the base point is the point itself, and
    a given one raises (structural). On a corewise geometry, ``model.objective_value`` and
    ``model.gradient.coordinates`` (the partial derivatives with respect to the cores), flattened by
    ``model.gradient.to_vector()`` in the layout of ``x.to_vector()``, are what an external optimizer needs (on a
    shared geometry, ``geometry.riesz(model.gradient)``, each group's mean).

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(1)
    >>> target, x = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww, pp = ([np.random.randn(30, N) for N in (4, 5, 6)] for _ in range(2))
    >>> jet = fitting.affine_jet(ww, pp)                       # the lines ww + s pp
    >>> oracle = fitting.LeastSquaresOracle()
    >>> batch = fitting.LeastSquaresBatch('probe', (1,), jet, target.probe(jet, (1,)))
    >>> model = fitting.local_model(t3m.MANIFOLD, oracle, batch, x, hessian='exact')
    >>> p = t3m.MANIFOLD.randn(model.frame)
    >>> bool(np.isclose(float(model.quadratic(p)), float(model.gn_quadratic(p) + model.curvature_quadratic(p))))
    True

    A bad batch raises before any work:

    >>> bad = fitting.LeastSquaresBatch('probe', (1,), ww, batch.y)       # the points, not their lines
    >>> fitting.local_model(t3m.MANIFOLD, oracle, bad, x)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: ...
    '''
    match_types(local_model, locals())
    _require_layer(geometry, x)
    uniform, manifold = isinstance(x, ut3.UniformTuckerTensorTrain), _is_manifold(geometry)
    if base_point is not None and not manifold:
        raise ValueError('local_model: base_point= needs a manifold geometry (MANIFOLD, or shared(MANIFOLD, ...)); on '
                         'a corewise geometry the base point is the point itself: pass base_point=None')
    frame = frame_data = centers = None
    if base_point is not None:                                           # the caller's start: its frame and centers
        frame, centers = _given_start(base_point, x, 'local_model')
        check_given_base_point(geometry, frame, centers, x, 'local_model')
        frame_data = frame.data
    else:
        x = _tied(geometry, x)
    bbatch = prepare_batch(batch, x, 'local_model')
    if frame is None and uniform and manifold:                           # the geometry from the frame
        frame_data, centers = ufv_conversions.ut3_orthogonal_representations(x.data)
    geom = backend_geometry(geometry, x, frame_data if uniform and manifold else None)
    bmodel = bopt.local_model(geom, oracle, bbatch, (x.data[0], x.data[1]), regularizer, hessian, curvature_damping,
                              base_point=None if frame_data is None else (frame_data, centers))
    model = LocalModel(geometry, bmodel)
    if base_point is not None:               # the caller's base point, carried: seed the cached properties with it
        model.__dict__['_frame'] = frame
        model.__dict__['base_point'] = base_point
    elif not manifold:                       # corewise: the base point is the point, the caller's (tied) object
        model.__dict__['_frame'] = x
    return model


if jax_available:
    import jax

    # Register LocalModel as a jax pytree: the backend model is the one child (a registered pytree: its data are
    # leaves, its geometry, oracle and regularizer aux, value-hashed), the frontend geometry the aux. The frontend
    # frame is derived from the backend frame, so a model crossing a jit boundary does not recompile when the
    # frame changes (a caller's base point given to local_model is carried only by the eager model; rebuilt, it is derived).
    jax.tree_util.register_pytree_node(
        LocalModel,
        lambda m: ((m.backend,), m.geometry),
        lambda geometry, children: LocalModel(geometry, children[0]))
    # The frontend LeastSquaresBatch as a jax pytree: its six members are the children (a PackedVectors is itself a
    # node, its mode sizes in the treedef), the kind and the order the static aux_data, as for the backend batch.
    # Rebuilt through common._rebuilt: checked, unless jax's leaves are its placeholders.
    jax.tree_util.register_pytree_node(
        LeastSquaresBatch,
        lambda b: (tuple(getattr(b, name) for name in _BATCH_FIELDS), (b.kind, b.order)),
        lambda aux, children: common._rebuilt(LeastSquaresBatch, jax.tree_util.tree_leaves(children),
                                              dict(zip(('kind', 'order') + _BATCH_FIELDS, aux + tuple(children)))))
