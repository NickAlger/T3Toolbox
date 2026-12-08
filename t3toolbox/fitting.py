# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
'''Frontend for the least-squares fitting layer: one geometry-generic local model.

:py:func:`local_model` builds the local model of an **oracle** (the objective's description, e.g.
:py:class:`LeastSquaresOracle` for ``½‖ω⊙(S(X) − y)‖²``) on a **batch** of data (e.g. :py:class:`LeastSquaresBatch`,
ragged for a ``TuckerTensorTrain``, packed once with :py:meth:`LeastSquaresBatch.pack` for a
``UniformTuckerTensorTrain``) at a point ``X``, linearized through a **geometry**: a :py:class:`LocalModel`
exposing the objective value ``c``, the gradient ``g``, the Gauss-Newton Hessian action ``H p = JᵀJ p`` and the
quadratic-model value ``m(p) = c + gᵀp + ½ pᵀ H p``. Built with ``hessian='exact'`` its
:py:meth:`~LocalModel.hessian` is the **exact** Riemannian Hessian instead (the Gauss-Newton term plus the
curvature term). It wraps the backend :py:class:`~t3toolbox.backend.optimization.optimizers.LocalModel` (same name, one level
down) with tangents in and out. The geometry is one of

  * :py:data:`~t3toolbox.manifold.MANIFOLD` (optimize on the fixed-rank manifold; the gauge projection ``Π``
    makes ``g`` / ``H`` Riemannian) or :py:data:`~t3toolbox.manifold.COREWISE` (optimize the raw cores; no
    ``Π``), their uniform twins, or a shared wrapper over one. **Manifold ⟺ Π, corewise ⟺ no Π is structural**
    (bundled in the geometry), never a flag.

Every input and output is a :py:class:`~t3toolbox.manifold.T3Tangent` (``UT3Tangent``) at ``model.frame`` --
including the **corewise** case, where the tangent lives at the non-orthonormal frame ``(B,G,G,G)`` (a core
perturbation; see :py:class:`~t3toolbox.manifold.CorewiseGeometry`). Build trial steps at ``model.frame``
(e.g. ``geometry.randn(model.frame)``); a step at a different frame is refused by the same-frame guard, like
:py:class:`~t3toolbox.manifold.T3Tangent`'s: other core shapes, mode sizes or rank masks always (a structural check,
in safe mode, under ``safety.unsafe()`` and under a jax trace), other values on the real slots by a numerical check
(made in safe mode, skipped under ``safety.unsafe()`` and a jax trace).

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
    :py:func:`apply_rescale_direction` and :py:func:`t3_unscale_coordinates`
    (:py:mod:`t3toolbox.backend.sampling.data_preparation`), and this module's own :py:func:`probe_rescale_coordinates` and
    :py:func:`apply_rescale_coordinates`, which check the form of the scales (one per coordinate) and then call the
    backend function of the same name, which does not; a tensor fitted in rescaled coordinates also has the
    method ``x.unscale_coordinates(scales)``, which makes the same check;
  * the kind is in each name; the functions take the ragged form, and refuse a ``PackedVectors``, naming its
    ``.unpack()``: prepare the data ragged, then pack the batch once;
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``gamma * block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``);
  * the input jets a sampling function with a jet shape takes: :py:func:`affine_jet` (the line ``w + s p``, or a
    point moved along several directions) and :py:func:`index_to_one_hot` (the one-hot vectors of a grid point),
    also reachable from ``t3toolbox`` itself.
'''

from __future__ import annotations

import dataclasses as dc
import functools as ft
import numbers
import typing as typ
from dataclasses import dataclass

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.frame_variations_format as bvf
import t3toolbox.uniform_frame_variations_format as ubv
import t3toolbox.manifold as t3m
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.shared_geometry as sg
import t3toolbox.safety as safety
import t3toolbox.backend.optimization.fitting as fb
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt         # exact mode: its checks, CurvatureState, the backend LocalModel
import t3toolbox.backend.optimization.regularization as breg     # the backend geometry a Regularizer leans on (no cycle: backend never imports fitting)
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.jets as backend_jets
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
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
    t3_unscale_coordinates,
)
from t3toolbox.backend.base.common import *

__all__ = ['LocalModel', 'local_model', 'point_value_and_gradient',
           'LeastSquaresOracle', 'LeastSquaresBatch',
           # derivative data and the data metric (the backend functions)
           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
           'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor',
           'prepare_probe_derivative_data', 'prepare_apply_derivative_data',
           'probe_data_metric', 'apply_data_metric', 'entries_data_metric',
           # the input jets (the backend functions)
           'affine_jet', 'index_to_one_hot',
           # preparing the data of a fit (the backend functions, and this module's own probe_ and
           # apply_rescale_coordinates)
           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',
           'probe_rescale_direction', 'apply_rescale_direction',
           'probe_rescale_coordinates', 'apply_rescale_coordinates',
           't3_unscale_coordinates']


_WHO = 't3toolbox.fitting.LeastSquaresBatch'
_PER_MODE_OF = {'probe': ('sample', 'y', 'full_weight'), 'apply': ('sample',), 'entries': ()}   # PackedVectors packed
_BATCH_FIELDS = ('sample', 'y', 'block_weight', 'full_weight', 'minibatch_scale', 'drawn_indices')
_FIELD_WORDS = {'sample': 'sample', 'y': 'data y', 'full_weight': 'full weight', 'block_weight': 'block weight',
                'minibatch_scale': 'minibatch scale', 'drawn_indices': 'drawn indices'}


def _member_form(
        kind:   str,                        # 'probe' | 'apply' | 'entries'
        name:   str,                        # the field
        value:  typ.Any,                    # the member as given
) -> typ.Optional[str]:                     # 'ragged' | 'packed' | None (absent, or a member with no mode axis)
    '''The form of one member of a frontend batch, read from its container; a ``TypeError`` (B1 to B3) for a member
    in neither of its field's forms.'''
    if value is None:
        return None
    if name in _PER_MODE_OF[kind]:
        if isinstance(value, ut3.PackedVectors):
            return 'packed'
        if isinstance(value, (tuple, list)):
            return 'ragged'
        raise TypeError('%s: the %s of the %s kind is a tuple or a list of d arrays (ragged) or a PackedVectors '
                        '(packed: PackedVectors.pack(%s), or batch.pack() for the whole batch); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, name, ut3._given_where_packed(value)))
    if kind == 'entries' and name == 'sample':
        if isinstance(value, (tuple, list)):
            return 'ragged'
        if is_ndarray(value) and not isinstance(value, ut3.PackedVectors):
            return 'packed'
        raise TypeError('%s: the index of the entries kind is a tuple or a list of d integer arrays (ragged, numpy\'s '
                        'multi-index) or one integer array of shape (d,)+W (packed); got a %s'
                        % (_WHO, type(value).__name__))
    if isinstance(value, (tuple, list, ut3.PackedVectors)):
        raise TypeError('%s: the %s of the %s kind is one array (it has no mode axis, so no forms); got %s'
                        % (_WHO, _FIELD_WORDS[name], kind, ut3._given_where_packed(value)))
    return None


def _unwrapped(
        value:  typ.Optional[typ.Union[ut3.PackedVectors, typ.Sequence, NDArray, numbers.Number]],  # a member, as given
) -> typ.Optional[typ.Union[typ.Sequence, NDArray, numbers.Number]]:    # a PackedVectors' array; any other as given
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
    t3toolbox.fitting.LeastSquaresBatch(kind='probe', order=(), packed, mode_sizes=(4, 5, 6), N=6)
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
    kind:             str                                  # 'probe' | 'apply' | 'entries'; static (aux_data)
    order:            typ.Tuple[int, ...]                  # the jet shape, Python ints; entries (); static
    sample:           typ.Union[                           # ragged: input jets ww, len=d, F_in_i+W+(Ni,); or the index,
                          typ.Sequence[typ.Union[          #   len=d, W (a member an array, an integer or a nested
                              NDArray,                     #   list). Packed: the input jets a PackedVectors
                              numbers.Integral,            #   (d,)+F_in+W+(N,); the index one array (d,)+W
                              typ.Sequence]],
                          ut3.PackedVectors,
                          NDArray,
                      ]
    y:                typ.Optional[typ.Union[              # Y*: probe len=d, F+W+C+(Ni,), or a PackedVectors
                          typ.Sequence[NDArray],           #   (d,)+F+W+C+(N,); apply F+W+C; entries W+C (a number:
                          ut3.PackedVectors,               #   0-d)
                          NDArray,
                          numbers.Number]] = None
    block_weight:     typ.Optional[typ.Union[NDArray, float]] = None   # probe (d,)+F, apply F, entries (); None = ones
    full_weight:      typ.Optional[typ.Union[                          # z's shape, W and C axes 1 or full, in y's form
                          typ.Sequence[NDArray],                       #   (a PackedVectors when packed); None = ones
                          ut3.PackedVectors,
                          NDArray,
                          numbers.Number]] = None
    minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None   # gamma: n / b on a drawn batch; None = 1
    drawn_indices:    typ.Optional[NDArray] = None                     # int, (batch_size,): the draw, flat over W

    def __init__(
            self,
            kind:             str,                               # 'probe' | 'apply' | 'entries'
            order:            typ.Tuple[int, ...],               # a tuple of nonnegative ints; entries: ()
            sample:           typ.Union[typ.Sequence[typ.Union[NDArray, numbers.Integral, typ.Sequence]],
                                        ut3.PackedVectors, NDArray],
            y:                typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            *,
            block_weight:     typ.Optional[typ.Union[NDArray, float]] = None,
            full_weight:      typ.Optional[typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray,
                                                     numbers.Number]] = None,
            minibatch_scale:  typ.Optional[typ.Union[float, NDArray]] = None,
            drawn_indices:    typ.Optional[NDArray] = None,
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

    def _form(self) -> typ.Optional[str]:          # 'ragged' | 'packed' | None (no per-mode member)
        forms = [_member_form(self.kind, name, getattr(self, name)) for name in _BATCH_FIELDS]
        return next((f for f in forms if f is not None), None)

    def _mode_sizes(self) -> typ.Optional[typ.Tuple[typ.Tuple[int, ...], int]]:   # (mode sizes, N) of a packed member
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
            b:           'fb.LeastSquaresBatch',                 # a backend batch
            mode_sizes:  typ.Optional[typ.Tuple[int, ...]],      # its packed per-mode members' sizes; None: ragged
    ) -> 'LeastSquaresBatch':                                    # the frontend batch of the same fields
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
            N:  typ.Optional[int] = None,                # the packed width; None = the largest mode size
    ) -> 'LeastSquaresBatch':                            # the same batch packed: PackedVectors, an index (d,)+W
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
        if form == 'packed':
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
        if form != 'packed':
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
            indices:  NDArray,                           # int, (b,): flat positions over W; len(indices) static
    ) -> 'LeastSquaresBatch':                            # the drawn batch, in this batch's form, W flattened to (b,)
        """A draw: the samples at ``indices`` (flat over ``W``), in this batch's form, with ``minibatch_scale = n / b``
        and ``drawn_indices = indices``: :py:meth:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch.take` on :py:attr:`data`,
        its packed members wrapped again with this batch's mode sizes. Traceable, ``b`` static; what a draw for the
        stochastic optimizers returns (``draw=lambda rng: batch.take(rng.choice(n, b, replace=False))``). """
        sizes = self._mode_sizes()
        return LeastSquaresBatch._from_data(self.data.take(indices), None if sizes is None else sizes[0])

    def data_metric(
            self,
            r:  typ.Union[typ.Sequence[NDArray], ut3.PackedVectors, NDArray],   # Y*, of the type of z, in the form
                                                                                #   of this batch
    ) -> typ.Union[typ.Tuple[NDArray, ...], ut3.PackedVectors, NDArray]:        # M r: Y, in r's form
        """The data metric of this batch, ``M r = gamma * block_weight**2 * full_weight**2 * r``
        (:py:meth:`t3toolbox.backend.optimization.fitting.LeastSquaresBatch.data_metric` on :py:attr:`data`), ``r`` in this batch's
        form: for the probe kind a tuple or a list of ``d`` arrays on a ragged batch, a
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the batch's mode sizes on a packed one
        (the result a ``PackedVectors`` of the same sizes; the padding is masked
        with the mode sizes, which the backend metric does not have); for apply and entries one array.
        ``r`` of the other form raises a ``TypeError``; a ``PackedVectors`` of other mode sizes or width a
        ``ValueError``."""
        who = '%s.data_metric' % _WHO
        if self.kind == 'probe' and self._form() == 'packed':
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
            shape:        typ.Sequence[int],             # the mode sizes (N0, ..., N(d-1))
            stack_shape:  typ.Tuple[int, ...] = (),      # C, the model's stack of base points; () unstacked
    ) -> None:
        """Check this batch structurally against a model's mode sizes ``shape`` and stack ``stack_shape``: the backend
        :py:meth:`~t3toolbox.backend.optimization.fitting.LeastSquaresBatch.check` on the ragged members, the same verdict on a batch
        and on its packed form. A packed batch first compares its mode sizes with ``shape`` (a ``ValueError``), then is
        checked on its members unpacked with them. The frontend's entries make the checks they need themselves; this is
        for a user who wants a batch checked before it is used."""
        if self._form() != 'packed':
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


def _sample_widths(
        sample:  typ.Sequence[NDArray],    # the input jets ww: len=d, elm_shape=F_in_i+W+(Ni,)
        name:    str,                      # the calling function, for the messages
) -> typ.Tuple[int, ...]:                  # (N_0, ..., N_{d-1}): the last axis of each member
    """The mode sizes read off a ragged sample, its form first: the container (``jets._require_ragged``: a single
    array names :py:func:`~t3toolbox.backend.sampling.packing.unpack_vectors`, a ``PackedVectors`` its ``.unpack()``), then
    each member by ``jets._require_sample_members`` (one that is not an array, a ``TypeError``; one with no axis, a
    number, has no width to read: a ``ValueError``)."""
    backend_jets._require_ragged(sample, name, 'sample')
    backend_jets._require_sample_members(sample, name)
    return tuple(np.shape(w_PWo)[-1] for w_PWo in sample)


def probe_rescale_coordinates(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       typ.Sequence[NDArray],    # Y*, the data: len=d, elm_shape=F+X+(Ni,)
        scales:  typ.Sequence[NDArray],    # len=d, elm_shape=(Ni,): coordinate j of mode i times scales[i][j]
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, every slot of every input jet times its mode's
                                           #   scales
        typ.Tuple[NDArray, ...],           # y: Y*, mode i's data divided by scales[i]
]:
    """Rescale the coordinates of each mode of a probe sample: the inputs times ``scales``, the data divided by them.

    The frontend's function over :py:func:`t3toolbox.backend.sampling.data_preparation.probe_rescale_coordinates`, with the
    same arguments and the same result (its docstring has the mathematics and an example): coordinate ``j`` of mode
    ``i`` of every slot of every input jet is multiplied by ``scales[i][j]``, and the data of mode ``i`` are divided by
    ``scales[i]``. This changes the unknowns: after the fit, ``x.unscale_coordinates(scales)`` gives the fitted tensor
    in the original coordinates.

    **What this function adds is the check of the widths**, which the backend function does not make: one vector of
    ``Ni`` scales per mode, with the mode sizes read off the sample (the last axis of each ``ww[i]``), through
    :py:func:`t3toolbox.backend.sampling.data_preparation.check_coordinate_scales`, and the last axis of each ``y[i]`` the
    sample's ``Ni``. Scales that are not a tuple or a list raise a ``TypeError``; scales of a wrong count, of a wrong
    length for a mode (a length of 1 included) or that are not vectors, and data whose mode sizes are not the
    sample's, raise a ``ValueError``, where the backend function would broadcast, or read one mode's data against
    another mode's scales on a coincidence of sizes. The sample is read first, so a single array or a
    ``PackedVectors`` there is refused before any width is read off it (its ``.unpack()`` is the ragged form), and so
    is a member with no axis to read a width from (a number: a ``ValueError``). The checks are structural, so they are
    made always: in safe and in unsafe mode, and under ``jax.jit`` (shapes are static). No value is checked: a zero
    scale passes.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: tuple or list of NDArray
        The data: ``len=d``, ``elm_shape=F+X+(Ni,)``.
    scales: tuple or list of NDArray
        One positive scale per coordinate: ``len=d``, ``elm_shape=(Ni,)``.

    Returns
    -------
    sample: tuple of NDArray
        The rescaled input jets, one array per mode.
    y: tuple of NDArray
        The data for the rescaled sample, one array per mode.

    Raises
    ------
    TypeError
        If ``sample``, ``y`` or ``scales`` is not a tuple or a list, a member of ``sample`` is not an array (numpy
        or jax), or ``order`` is not a tuple of integers.
    ValueError
        If a member of ``sample`` has no axis, ``scales`` is not one vector of ``Ni`` scales per mode, ``y`` has
        another count than the sample, or an array of ``y`` another mode size; or (from the backend function) a jet
        shape entry is negative, ``sample`` has no mode, or an array of ``y`` does not lead with ``F`` exactly and then
        have a mode axis.

    See Also
    --------
    apply_rescale_coordinates

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.probe(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per coordinate
    >>> ww_rescaled, y_rescaled = fitting.probe_rescale_coordinates((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), bool(np.allclose(y_rescaled[1], y[1] / scales[1])))
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.probe_rescale_coordinates((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    name = 'probe_rescale_coordinates'
    widths = _sample_widths(sample, name)                               # the form first: the widths are read off it
    backend_preparation.check_coordinate_scales(scales, widths)
    backend_jets._require_ragged(y, name, 'y')                          # y's widths against the sample's: a mode of
    backend_jets._require_same_count(name, (('sample', sample), ('y', y)))   #   y that is another mode's is named here
    for i, (y_FXo, N) in enumerate(zip(y, widths)):
        if tuple(np.shape(y_FXo)[-1:]) != (N,):
            raise ValueError('%s: y (mode %d) has shape %s, whose last axis is not the mode size of the sample there, '
                             'N_%d = %d' % (name, i, tuple(np.shape(y_FXo)), i, N))
    return backend_preparation.probe_rescale_coordinates(order, sample, y, scales)


def apply_rescale_coordinates(
        order:   typ.Tuple[int, ...],      # the jet shape (n_1, ..., n_m); F = (n_1 + 1, ...)
        sample:  typ.Sequence[NDArray],    # the input jets ww: P_in_i⊗V_i, len=d, elm_shape=F_in_i+W+(Ni,)
        y:       NDArray,                  # Y*, the data: shape=F+X
        scales:  typ.Sequence[NDArray],    # len=d, elm_shape=(Ni,): coordinate j of mode i times scales[i][j]
) -> typ.Tuple[
        typ.Tuple[NDArray, ...],           # the sample: P_in_i⊗V_i, every slot of every input jet times its mode's
                                           #   scales
        NDArray,                           # y: Y*, as given (the same object): a number per sample does not change
]:
    """Rescale the coordinates of each mode of an apply sample: the inputs times ``scales``; the data do not change.

    The frontend's function over :py:func:`t3toolbox.backend.sampling.data_preparation.apply_rescale_coordinates`, with the
    same arguments and the same result: the inputs as in :py:func:`probe_rescale_coordinates`, the data returned as
    given (an apply output is a number per sample, which the change of coordinates does not change). What it adds is
    :py:func:`probe_rescale_coordinates`' check of ``scales``, made in the same way and order.

    Parameters
    ----------
    order: tuple of int
        The jet shape (``()`` for no jets).
    sample: tuple or list of NDArray
        The input jets ``ww``: ``len=d``, ``elm_shape=F_in_i+W+(Ni,)``.
    y: NDArray
        The data: ``shape=F+X``.
    scales: tuple or list of NDArray
        One positive scale per coordinate: ``len=d``, ``elm_shape=(Ni,)``.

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
    probe_rescale_coordinates

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]
    >>> y = x.apply(ww)
    >>> scales = [10.0 ** np.random.randn(N) for N in x.shape]          # one scale per coordinate
    >>> ww_rescaled, y_rescaled = fitting.apply_rescale_coordinates((), ww, y, scales)
    >>> print(bool(np.allclose(ww_rescaled[1], ww[1] * scales[1])), y_rescaled is y)
    True True

    One number per mode is not the form, and is refused here (the backend function would broadcast it):

    >>> fitting.apply_rescale_coordinates((), ww, y, [np.ones(1)] * 3)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError: scales[0] has shape (1,); expected (N_0,) = (4,): one scale per coordinate of mode 0
    """
    name = 'apply_rescale_coordinates'
    backend_preparation.check_coordinate_scales(scales, _sample_widths(sample, name))   # the sample's form first
    return backend_preparation.apply_rescale_coordinates(order, sample, y, scales)


# --------------------------------------------------------------------------------------------------
# Layer dispatch for the model. ONE LocalModel serves both representations; these three helpers
# are everything that differs, and each is a question about the FRAME's layer -- so they dispatch on the
# frame type, the library's usual "infer from the input" rule. (The geometry could answer instead, but a
# SharedGeometry wraps either layer and would have to forward all three; the frame always knows.)
# --------------------------------------------------------------------------------------------------
def _is_uniform_frame(frame) -> bool:
    return isinstance(frame, ubv.UT3Frame)


def _require_at_frame(frame, p) -> None:
    '''Same-frame guard: a trial tangent must live at the model's frame. The ``is`` fast-path, else a
    NUMERICAL frame compare (safe mode, eager-only; skips under ``safety.unsafe()`` / a jax trace), like
    ``T3Tangent``'s same-tangent-space guard. On the uniform layer, as in ``UT3Tangent``'s guard and
    ``stack_tangents``: once the four supercores' shapes agree (frames padded to other widths are refused below, as
    of different core shapes), the mode sizes and the rank masks are compared (structural, always: different masks
    are a different tangent space), then the four supercores masked (``ufv_masking.ufv_apply_frame_masks``), since
    the tangent space depends only on the real slots and frames equal up to don't-care padding are the same frame.'''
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
    '''Wrap raw backend variation coordinates as the frontend tangent of this frame's layer.

    Ragged: a ``(tucker_variations, tt_variations)`` core-tuple pair -> :py:class:`~t3toolbox.manifold.T3Tangent`.
    Uniform: a bare supercore pair -> :py:class:`~t3toolbox.uniform_manifold.UT3Tangent`, carrying the
    frame's gauge-shifted variation masks -- broadcast over a tangent stack ``K`` when the pair carries one
    (``K + C`` coordinates at a ``C`` frame, as a ``K``-stacked trial tangent's actions return).'''
    if _is_uniform_frame(frame):
        masks = ubv.UT3Variations._variation_masks_of(frame)
        K = tuple(raw[0].shape[1:raw[0].ndim - 2 - len(frame.stack_shape)])
        if K:
            masks = ut3m._broadcast_variation_masks_over_K(masks, K)
        return ut3m.UT3Tangent(frame, ubv.UT3Variations(raw[0], raw[1], frame.shape, masks))
    return t3m.T3Tangent(frame, bvf.T3Variations(*raw))


def _coordinates_of(p):
    '''The raw backend variation coordinates of a frontend tangent -- what the sampling kind consumes.'''
    return p.variations.supercores if isinstance(p, ut3m.UT3Tangent) else p.variations.data


def _canonical_weight(
        weight:    typ.Optional[typ.Any],  # None, or array / (nested) sequence -- the raw ω input
        kind_name: str,                    # 'probe' / 'probe_derivatives' / 'apply_derivatives' / ...
        d:         int,                    # number of modes
        order:     int,                    # highest derivative order (0 for a plain kind)
) -> typ.Optional[NDArray]:                # None, or the canonical 2-D ω[m,o], m in {1,d}, o in {1,order+1}
    '''Validate + canonicalize a residual weight to the 2-D matrix ``ω[mode, order]`` (structural errors,
    both modes -- shape is not a numerical property). Enforces the frontend contracts the backend leaves
    lenient: **plain probe** takes a 1-D per-mode weight ``(d,)`` (a 2-D ``(d, 1)`` is rejected -- it has no
    order axis, and accepting it would break forward compat if a less-important axis is ever added);
    **apply/entries** have no mode axis, so their weight is **order-only** (mode dim must be 1 -- mode
    weighting is probe-only). A bare 1-D vector binds to each model's innermost/most-important axis: order
    for the derivative kinds (the backward-compatible rule), mode for plain probe.'''
    if weight is None:
        return None
    w = np.asarray(weight, dtype=float)
    plain_probe = (kind_name == 'probe')            # plain probe: 1-D per-mode, no order axis
    if plain_probe:
        if w.ndim != 1:
            raise ValueError("plain probe takes a 1-D per-mode residual weight of shape (d,); it has no "
                             "order axis (got shape %s). For per-(mode, order) weighting use "
                             "probe_derivatives." % (w.shape,))
        wm = w[:, None]                             # (d, 1) -- per-mode
    elif w.ndim == 1:
        wm = w[None, :]                             # bare vector -> per-order row (1, order+1)
    elif w.ndim == 2:
        wm = w
    else:
        raise ValueError("residual weight must be 1-D or 2-D (ω[mode, order]); got shape %s" % (w.shape,))
    m, o = wm.shape
    if o not in (1, order + 1):
        raise ValueError("residual weight's order dimension must be 1 or order+1=%d; got %d (shape %s)"
                         % (order + 1, o, wm.shape))
    if 1 < m < d:
        # m > d is allowed: the extra rows are ignored (a continuation scheme can carry one per-mode weight
        # across stages that add modes; the backend truncates at apply time). Fewer rows than modes is a
        # structural error.
        raise ValueError("residual weight's mode dimension must be 1 or >= d=%d (extra rows are ignored); "
                         "got %d (shape %s)" % (d, m, wm.shape))
    if 'probe' not in kind_name and m > 1:          # apply/entries: no mode axis (mode weighting is probe-only)
        raise ValueError("apply / entries contract every mode into a scalar -- they have no mode axis, so a "
                         "per-mode weight (mode dim %d > 1) is undefined. Use an order-only weight "
                         "(order+1,); per-mode weighting is defined only for probe." % m)
    return wm


def ragged_backend_geometry(geometry, shape=None):
    '''Map a ragged frontend geometry to its backend geometry (:py:mod:`t3toolbox.backend.optimization.geometry`),
    or ``None`` if ``geometry`` is not one.

    Returning ``None`` rather than raising is deliberate: the two callers -- the regularizer path here and
    the optimizer adapter in :py:mod:`t3toolbox.optimizers` -- want the same mapping but different error
    messages, and duplicating the mapping to get them is how the two copies drifted. A shared wrapper
    needs ``shape`` to canonicalize its partition.'''
    if geometry is t3m.MANIFOLD:
        return bgeo.ManifoldGeometryOps()
    if geometry is t3m.COREWISE:
        return bgeo.CorewiseGeometryOps()
    if isinstance(geometry, sg.SharedGeometry) and not geometry.is_uniform and shape is not None:
        base = bgeo.ManifoldGeometryOps() if geometry.base is t3m.MANIFOLD else bgeo.CorewiseGeometryOps()
        return base.with_sharing(geometry.sharing, shape)
    return None


@dataclass(frozen=True)
class LocalModel:
    '''The local model of a least-squares objective at a point, generic over the geometry: the objective value,
    the gradient, and the curvature actions there, with ``T3Tangent`` / ``UT3Tangent`` in and out. The frontend twin
    of the backend :py:class:`~t3toolbox.backend.optimization.optimizers.LocalModel`, which it holds (D6): ``geometry`` is the
    frontend geometry, ``backend`` the backend model (its oracle, batch, frame, centers and ``held``), and
    :py:attr:`frame` the frontend frame the tangents live at, derived from the backend one (a ``T3Frame`` or
    ``UT3Frame``; on a corewise geometry the ``(B, G, G, G)`` frame of the point). Build it with
    :py:func:`local_model`, not directly.

    **Two modes**, chosen by :py:func:`local_model`'s ``hessian`` and derived rather than stored
    (:py:attr:`is_exact`):

    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): :py:meth:`hessian` / :py:meth:`quadratic`
      are :py:meth:`gn_hessian` / :py:meth:`gn_quadratic`.
    * **Exact** (``hessian='exact'``): :py:meth:`hessian` is the exact Riemannian Hessian -- the Gauss-Newton
      term plus the curvature term :py:meth:`curvature_hessian` (``Π Lᵀ(K_{Aᵀ M r} − K_{grad f}) L Π``), and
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

    On the **manifold** geometry the gradient ``g = Π Jᵀ(M r)`` is a gauged tangent and ``H p`` stays on the
    gauged tangent space:

    >>> model = fitting.local_model(t3m.MANIFOLD, oracle, batch, x)
    >>> print(round(float(model.objective_value), 6))
    8.295196
    >>> print(model.gradient.is_gauged())
    True
    >>> p = t3m.MANIFOLD.randn(model.frame)                  # a gauged trial step at the model's frame
    >>> print(model.gn_hessian(p).is_gauged())
    True

    ``evaluate(p)`` is the quadratic-model value, consistent with assembling it from ``c``, ``g`` and the Hessian
    action:

    >>> hp = model.gn_hessian(p)
    >>> m_built = float(model.objective_value + model.gradient.corewise_inner(p) + 0.5 * p.corewise_inner(hp))
    >>> bool(np.allclose(float(model.evaluate(p)), m_built))
    True

    The Gauss-Newton quadratic form ``pᵀHp = ‖Jp‖²`` is one forward (no ``H p`` assembly):

    >>> bool(np.allclose(float(model.gn_quadratic(p)), float(p.corewise_inner(model.gn_hessian(p)))))
    True

    The **corewise** geometry is the same call with a different geometry: the gradient is a tangent at the
    raw ``(B,G,G,G)`` frame (a core perturbation), with **no** gauge projection:

    >>> cmodel = fitting.local_model(t3m.COREWISE, oracle, batch, x)
    >>> print(cmodel.gradient.is_gauged())
    False
    >>> cp = t3m.COREWISE.randn(cmodel.frame)
    >>> bool(np.allclose(float(cmodel.evaluate(cp)),
    ...                  float(cmodel.objective_value + cmodel.gradient.corewise_inner(cp)
    ...                        + 0.5 * cp.corewise_inner(cmodel.gn_hessian(cp)))))
    True

    The **uniform** layer is the same call with a uniform ``x`` (and a uniform geometry) and the batch packed once for
    it; a probe-type residual or Jacobian product is then a ``PackedVectors`` (an apply one, as here, one array):

    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_manifold as ut3m
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> umodel = fitting.local_model(ut3m.UNIFORM_MANIFOLD, oracle, batch.pack(), ux)
    >>> type(umodel).__name__, type(umodel.gradient).__name__
    ('LocalModel', 'UT3Tangent')
    >>> print(umodel.batch)                                  # the frontend batch, packed
    t3toolbox.fitting.LeastSquaresBatch(kind='apply', order=(), packed, mode_sizes=(6, 7, 8), N=8)
    >>> up = ut3m.UNIFORM_MANIFOLD.randn(umodel.frame)
    >>> bool(np.allclose(float(umodel.gn_quadratic(up)), float(up.corewise_inner(umodel.gn_hessian(up)))))
    True

    A trial step at a *different* frame raises (the model is tied to its frame):

    >>> other = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1))
    >>> model.gn_hessian(t3m.MANIFOLD.randn(t3m.MANIFOLD.frame(other)))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: trial tangent must live at the model's frame (it is at a different frame)
    '''

    geometry:  typ.Any             # the frontend geometry (MANIFOLD / COREWISE / UNIFORM_* / a SharedGeometry)
    backend:   bopt.LocalModel     # the backend model: oracle, batch, frame, centers, held, f, ...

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
        return LeastSquaresBatch._from_data(b, tuple(self.frame.shape) if _is_uniform_frame(self.frame) else None)

    @property
    def held(self):
        '''What the build's query holds for the model's later queries (this frame, this batch).'''
        return self.backend.held

    @ft.cached_property
    def frame(self):
        '''The frontend frame the tangents live at: the caller's own object when :py:func:`local_model` was given
        ``frame=``, else derived from the backend frame: ``T3Frame(D, U, L, R)`` / ``UT3Frame``; on a corewise geometry
        the ``(B, G, G, G)`` frame of the point.'''
        return _frontend_frame(self.backend.frame)

    @property
    def is_exact(self) -> bool:
        '''Whether this model's Hessian is the exact one (``hessian='exact'``) rather than Gauss-Newton.'''
        return self.backend.is_exact

    def _require_exact(self, who: str) -> None:
        if not self.is_exact:
            raise ValueError("LocalModel.%s needs an exact-mode model (local_model(..., hessian='exact')); "
                             "this one is Gauss-Newton" % who)

    def _coordinates(self, p):                   # a trial tangent's raw coordinates, after the same-frame guard
        _require_at_frame(self.frame, p)
        return _coordinates_of(p)

    def _per_mode(self, value):                  # a probe-type value on a uniform frame -> a PackedVectors
        b = self.backend.batch
        if not (_is_uniform_frame(self.frame) and isinstance(b, fb.LeastSquaresBatch) and b.kind == 'probe'
                and is_ndarray(value)):
            return value
        return ut3.PackedVectors(value, tuple(self.frame.shape))   # the engine's output

    def _tangent(self, raw):                     # raw backend coordinates -> a tangent at frame
        return _tangent_at(self.frame, raw)

    # ------------------------------------------------------------------ the values
    @ft.cached_property
    def objective_value(self) -> NDArray:        # f = ½<r, M r> (+ ρ(X)), shape C
        return self.backend.objective

    @property
    def residual(self):                          # r = z(X) - y: Y*, of the type of z (the oracle's optional output):
                                                 #   for the probe kind on a uniform point a PackedVectors of the
                                                 #   frame's mode sizes; else as the backend gives it
        return self._per_mode(self.backend.residual)

    @ft.cached_property
    def gradient(self):                          # g = Π Jᵀ(M r) (+ g_R), M = gamma * omega**2: a tangent at frame
        return self._tangent(self.backend.gradient)

    def jacobian(
            self,
            p,      # a trial tangent at this model's frame
    ) -> typ.Any:   # J p = J(Π p): Y*, of the type of z with p's stack K; a PackedVectors for the probe kind on a
                    #   uniform point
        return self._per_mode(self.backend.jacobian(self._coordinates(p)))

    def gn_quadratic(
            self,
            p,      # a trial tangent at this model's frame
    ) -> NDArray:   # pᵀ H p = <M J p, J p> (+ ⟨p, H_R p⟩), shape K+C
        return self.backend.gn_quadratic(self._coordinates(p))

    def gn_hessian(self, p):                     # H p = Π Jᵀ M J Π p (+ H_R p): Gauss-Newton in either mode
        raw = self._coordinates(p)
        model = bopt._gauss_newton_view(self.backend) if self.is_exact else self.backend
        return self._tangent(model.hvp(raw))

    def hessian(self, p):                        # the mode's Hessian: gn_hessian, or the exact one
        return self._tangent(self.backend.hvp(self._coordinates(p)))

    def quadratic(self, p) -> NDArray:           # pᵀ H p of this mode, shape K+C
        return self.backend.quadratic(self._coordinates(p))

    def curvature_hessian(self, p):              # Π Lᵀ K_N L Π p, the exact Hessian's curvature term
        self._require_exact('curvature_hessian')
        return self._tangent(self.backend.curvature_hvp(self._coordinates(p)))

    def curvature_quadratic(self, p) -> NDArray:  # ⟨Πp, Lᵀ K_N L Πp⟩, shape K+C
        self._require_exact('curvature_quadratic')
        return self.backend.curvature_quadratic(self._coordinates(p))

    def evaluate(self, p) -> NDArray:            # m(p) = f + ⟨g, Π p⟩ + ½ pᵀ H p, shape K+C
        raw = self._coordinates(p)
        b = self.backend
        Pp = self._tangent(b.geom.project(b.frame, raw, aux=b.geom_aux))
        return self.objective_value + self.gradient.corewise_inner(Pp) + 0.5 * b.quadratic(raw)

    def retract(self, p):                        # the geometry's retraction from this frame: a frontend point
        _require_at_frame(self.frame, p)
        if isinstance(self.geometry, sg.SharedGeometry):        # the companion the build computed (geom.precompute)
            return self.geometry.retract(p, shared_data=self.backend.geom_aux)
        return self.geometry.retract(p)


def _frontend_frame(frame_data):
    '''The frontend frame of a backend frame: a manifold frame ``(D, U, L, R)`` or its uniform 6-tuple, as is; a
    corewise point ``(B, G)`` (or ``(B_sc, G_sc, shape, masks)``) as the ``(B, G, G, G)`` frame of the point.'''
    import t3toolbox.backend.sampling.sampling_variables as sv
    layout, call = sv.frame_form(frame_data)
    uniform = not isinstance(frame_data[0], (tuple, list))
    if call == 'corewise':
        if uniform:
            down, up, left, right, shape, masks = ufv_conversions.ut3_corewise_frame(frame_data)
            return ubv.UT3Frame(down, up, left, right, shape, ubv.UT3FrameMasks(*masks))
        return bvf.T3Frame(*fv_conversions.t3_corewise_frame(frame_data))
    if uniform:
        return ubv.UT3Frame(*frame_data[:5], ubv.UT3FrameMasks(*frame_data[5]))
    return bvf.T3Frame(*frame_data)


def _require_layer(geometry, x) -> None:
    '''A ragged point needs a ragged geometry, a uniform point a uniform one (structural).'''
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        if not (geometry is ut3m.UNIFORM_MANIFOLD or geometry is ut3m.UNIFORM_COREWISE
                or (isinstance(geometry, sg.SharedGeometry) and geometry.is_uniform)):
            raise ValueError("a UniformTuckerTensorTrain requires a uniform geometry "
                             "(uniform_manifold.UNIFORM_MANIFOLD / UNIFORM_COREWISE, or a "
                             "shared_geometry.SharedGeometry over one).")
    elif isinstance(x, t3.TuckerTensorTrain):
        if not (geometry is t3m.MANIFOLD or geometry is t3m.COREWISE
                or (isinstance(geometry, sg.SharedGeometry) and not geometry.is_uniform)):
            raise ValueError("a ragged TuckerTensorTrain requires a ragged geometry (manifold.MANIFOLD / "
                             "manifold.COREWISE, or a shared_geometry.SharedGeometry over one); for a "
                             "UniformTuckerTensorTrain use the uniform geometries "
                             "(uniform_manifold.UNIFORM_MANIFOLD / UNIFORM_COREWISE, or a SharedGeometry "
                             "over one).")
    else:
        raise TypeError("x must be a TuckerTensorTrain or a UniformTuckerTensorTrain, got %s" % type(x).__name__)


def _is_manifold(geometry) -> bool:
    '''Whether ``geometry`` is (a shared wrapper over) a manifold geometry, ragged or uniform.'''
    if isinstance(geometry, sg.SharedGeometry):
        return geometry._is_manifold_kind
    return geometry is t3m.MANIFOLD or geometry is ut3m.UNIFORM_MANIFOLD


def _sharing_of(geometry):
    return geometry.sharing if isinstance(geometry, sg.SharedGeometry) else None


def backend_geometry(
        geometry,                    # a frontend geometry
        x,                           # the point (ragged or uniform): its shape, and on the uniform layer its masks
        frame_data:  typ.Any = None, # uniform manifold: the frame of x, for the geometry's masks (from_frame)
):                                   # the backend geometry (backend.optimization.geometry.*GeometryOps)
    '''The backend geometry of a frontend geometry at ``x`` (private to the frontend; the optimizers and
    :py:func:`local_model` share it). On the uniform layer the masks are ``x``'s: ``from_point`` for a corewise
    geometry; for a manifold one ``from_frame`` when ``frame_data`` is given (a local model at a point that need not
    be minimal, D5's path), else ``from_point`` (which requires a minimal point, D5).'''
    _require_layer(geometry, x)
    sharing = _sharing_of(geometry)
    if isinstance(x, t3.TuckerTensorTrain):
        return ragged_backend_geometry(geometry, x.shape)
    if _is_manifold(geometry):
        if frame_data is not None:
            return bgeo.UniformManifoldGeometryOps.from_frame(frame_data, x.masks.data, sharing)
        return bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)
    return bgeo.UniformCorewiseGeometryOps.from_point(x.data, sharing)


def _tied(geometry, x):
    '''``x`` with its Tucker factors tied by the geometry's sharing (a shared geometry's frame describes a point on
    the shared set; :py:meth:`~t3toolbox.shared_geometry.SharedGeometry.frame`); ``x`` itself otherwise.'''
    sharing = _sharing_of(geometry)
    if sharing is None:
        return x
    geometry.groups(x.shape)                                         # structural validation
    import t3toolbox.backend.algebra.sharing as backend_sharing
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        return ut3m._ut3_from_data(backend_sharing.ut3_tie_tucker_factors(x.data, sharing))
    return t3.TuckerTensorTrain(*backend_sharing.t3_tie_tucker_factors(x.data, sharing))


def prepare_batch(
        batch:  typ.Optional[typ.Union[LeastSquaresBatch, object]],   # the frontend batch, or a batch of a user's
                                                                      #   own type (passed through unread); None

        x:      typ.Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain],   # its shape; uniform: its width N

        who:    str,                         # the entry, for the messages: 'local_model', 'newton_cg', ...
        what:   str = 'the batch',           # 'the validation batch' | 'the batch a draw returned'
        check:  bool = True,                 # False: the batch is not checked (a draw's, every step)
) -> typ.Optional[typ.Union['t3toolbox.backend.optimization.fitting.LeastSquaresBatch', object]]:   # what the backend takes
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
    if form == 'packed' and not uniform:                                                        # E5
        raise TypeError('%s: a TuckerTensorTrain takes a ragged batch; %s is packed (for a '
                        'UniformTuckerTensorTrain): batch.unpack() is the ragged batch' % (who, what))
    if form == 'ragged' and uniform:                                                            # E2
        raise TypeError('%s: a UniformTuckerTensorTrain takes a packed batch; %s is ragged: pack it once with '
                        'batch.pack(N=%d)' % (who, what, x.N))
    sizes = batch._mode_sizes() if form == 'packed' else None    # None: an entries index has no edge
    if sizes is not None and sizes[0] != tuple(x.shape):                                        # E3
        raise ValueError('%s: %s has the mode sizes %s, where the point has the shape %s'
                         % (who, what, sizes[0], tuple(x.shape)))
    if sizes is not None and sizes[1] != x.N:                                                   # E4
        raise ValueError('%s: %s is packed to N = %d, where the point is padded to N = %d; pack its ragged '
                         'form with batch.pack(N=%d)' % (who, what, sizes[1], x.N, x.N))
    if check:                                        # structural, before any work; a packed batch on its members
        batch.check(tuple(x.shape), stack_shape=tuple(x.stack_shape))   # unpacked with its mode sizes
    return batch.data


def check_given_frame(
        geometry,                    # a manifold geometry (a corewise one has no frame of its own: the point)
        frame,                       # a T3Frame / UT3Frame the caller supplied
        x,                           # the point it must be a frame of
        who:  str,
) -> None:
    '''Safe mode (O-5): a frame the caller supplies is checked once, numerically: that it is orthonormal and
    consistent (``orthogonality_residual`` and ``consistency_residual`` within ``safety.effective_rtol``, so a
    float32 frame passes), that it represents ``x``, and on a shared geometry that its down cores are tied under the
    geometry's sharing. Skipped in unsafe mode and under a jax trace. Its type is checked always (structural).'''
    uniform = isinstance(x, ut3.UniformTuckerTensorTrain)
    frame_type = ubv.UT3Frame if uniform else bvf.T3Frame
    if not isinstance(frame, frame_type):
        raise TypeError('%s: the frame must be a %s for a %s, got %s'
                        % (who, frame_type.__name__, type(x).__name__, type(frame).__name__))
    data = frame.data
    arrays = data[:4] if uniform else data[0]
    if not safety.checks_active(*arrays):
        return
    if uniform:
        base = ut3.UniformTuckerTensorTrain(data[0], data[2], tuple(data[4]), ut3.UT3Masks(data[5][0], data[5][2]))
    else:
        base = t3.TuckerTensorTrain(data[0], data[2])
    rtol = safety.effective_rtol(*arrays)
    safety.require(bool(np.all(frame.is_orthogonal(atol=rtol))), '%s: the frame is not orthonormal' % who)
    safety.require(bool(np.all(np.asarray(frame.consistency_residual) <= rtol)),
                   '%s: the frame is not consistent (its left and right cores do not describe one point through '
                   'its down cores; consistency_residual above %.1e)' % (who, rtol))
    sharing = _sharing_of(geometry)
    if sharing is not None:
        safety.require(bool(np.all(base.has_shared_tucker_factors(sharing, rtol=rtol))),
                       '%s: the frame\'s down cores are not tied under the geometry\'s sharing %r (a shared '
                       'geometry\'s frame is the frame of a tied point)' % (who, tuple(sharing)))
    safety.require(bool(np.all(base.allclose(x))), '%s: the frame does not represent the point' % who)


def local_model(
        geometry,                                  # MANIFOLD / COREWISE / UNIFORM_* / a SharedGeometry over one
        oracle,                                    # e.g. LeastSquaresOracle()
        batch,                                     # e.g. LeastSquaresBatch('probe', (3,), affine_jet(ww, pp), y)
        x,                                         # the point: a TuckerTensorTrain or a UniformTuckerTensorTrain
        regularizer:        typ.Any = None,        # e.g. IdentityRegularizer(lam)
        hessian:            str = 'gauss_newton',  # or 'exact'
        curvature_damping:  typ.Optional[float] = None,   # exact only; None = the geometry's default
        frame:              typ.Any = None,        # manifold only: a T3Frame / UT3Frame of x the caller supplies (O-5)
) -> LocalModel:                                   # tangents in and out, the same-frame guard
    '''The local model of ``oracle`` on ``batch`` at ``x`` through ``geometry`` (:py:class:`LocalModel`).

    It takes the batch in the point's form (a frontend :py:class:`LeastSquaresBatch`, ragged for a ragged ``x``, packed
    with :py:meth:`LeastSquaresBatch.pack` for a uniform one, of its mode sizes and ``N``; a batch of a user's own type
    passes with its arrays unread), checks it structurally before any work (``batch.check``), and in safe
    mode checks a ``frame`` the caller gives (:py:func:`check_given_frame`: orthonormal, consistent, tied on a shared
    geometry, representing ``x``), then calls the
    backend :py:func:`~t3toolbox.backend.optimization.optimizers.local_model`. The model keeps the user's point: no reduction to
    minimal ranks (the tangents the user builds live at its frame). A shared geometry ties ``x``'s factors first, as
    its ``frame`` does. A uniform manifold model is built from the frame (``from_frame``), so a non-minimal ``x``
    works (D5). ``frame=`` is for a manifold geometry; on a corewise one the frame is the point itself, and a given
    frame raises (structural).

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
    _require_layer(geometry, x)
    uniform, manifold = isinstance(x, ut3.UniformTuckerTensorTrain), _is_manifold(geometry)
    if frame is not None and not manifold:
        raise ValueError('local_model: frame= needs a manifold geometry (MANIFOLD / UNIFORM_MANIFOLD, or a shared '
                         'wrapper over one); on a corewise geometry the frame is the point itself: pass frame=None')
    if frame is not None:
        check_given_frame(geometry, frame, x, 'local_model')
    else:
        x = _tied(geometry, x)
    bbatch = prepare_batch(batch, x, 'local_model')
    frame_data = centers = None
    if frame is not None:                                                # the caller's frame, without centers
        frame_data = frame.data
    elif uniform and manifold:                                           # D5's path: the geometry from the frame
        frame_data, variations = ufv_conversions.ut3_orthogonal_representations(x.data)
        centers = (variations[0], variations[1])
    geom = backend_geometry(geometry, x, frame_data if uniform and manifold else None)
    bmodel = bopt.local_model(geom, oracle, bbatch, (x.data[0], x.data[1]), regularizer, hessian, curvature_damping,
                              frame=frame_data, centers=centers)
    model = LocalModel(geometry, bmodel)
    if frame is not None:                    # the caller's frame, carried: seed the cached property with the object
        model.__dict__['frame'] = frame
    return model


def point_value_and_gradient(
        geometry,                                  # COREWISE / UNIFORM_COREWISE / a SharedGeometry over one
        oracle,                                    # e.g. LeastSquaresOracle()
        batch,                                     # e.g. LeastSquaresBatch('entries', (), index, y)
        x,                                         # the point: a TuckerTensorTrain or a UniformTuckerTensorTrain
        regularizer:  typ.Any = None,              # e.g. IdentityRegularizer(lam)
) -> typ.Tuple[
        NDArray,                                   # f (+ rho(x)), shape C
        typ.Tuple,                                 # g: X* in core coordinates, the form of x.data's two core members
]:
    '''The objective and its gradient with respect to the cores of ``x``, for an external optimizer (scipy, optax)
    that steps the cores: the ``objective`` and ``gradient`` of the backend
    :py:func:`~t3toolbox.backend.optimization.optimizers.local_model` at ``x``. ``g`` is a pair of raw core tuples (on
    a uniform ``x`` a supercore pair), not a ``TuckerTensorTrain``, because adding those adds tensors, not cores.
    :py:func:`~t3toolbox.backend.algebra.t3_conversions.t3_to_vector` of it is the flat gradient scipy's ``jac=True``
    wants, in the layout of ``x.to_vector()``; optax takes the pair as it is.

    The batch is taken as by :py:func:`local_model` (ragged for a ragged ``x``, packed for a uniform one). On a shared
    geometry ``x``'s factors are tied first (each group's mean) and ``g`` is the mean of each group's partial
    derivatives on every member: the gradient of ``x ↦ f(tied x)``, so a step along ``g`` keeps tied factors tied. On
    a drawn batch the misfit is scaled by the batch's minibatch scale and the regularizer is not. A manifold geometry
    raises (an external optimizer cannot retract); use the library optimizers, or :py:func:`local_model` for the
    Riemannian gradient.

    The flat function scipy's ``minimize(fun, v0, jac=True)`` takes, and its slope along a direction against a
    difference quotient:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> from t3toolbox.backend.algebra.t3_conversions import t3_to_vector
    >>> np.random.seed(0)
    >>> shape, tucker_ranks, tt_ranks = (4, 5, 6), (2, 2, 2), (1, 2, 2, 1)
    >>> target = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)
    >>> index = tuple(np.random.randint(0, N, 60) for N in shape)
    >>> batch = fitting.LeastSquaresBatch('entries', (), index, target.entries(index))
    >>> def fun(v):
    ...     x = t3.TuckerTensorTrain.from_vector(v, shape, tucker_ranks, tt_ranks)
    ...     f, g = fitting.point_value_and_gradient(t3m.COREWISE, fitting.LeastSquaresOracle(), batch, x)
    ...     return float(f), t3_to_vector(g)
    >>> v0 = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks).to_vector()
    >>> u = np.random.randn(v0.size)
    >>> slope = (fun(v0 + 1e-6 * u)[0] - fun(v0 - 1e-6 * u)[0]) / 2e-6
    >>> bool(np.isclose(slope, fun(v0)[1] @ u))
    True
    '''
    _require_layer(geometry, x)
    if _is_manifold(geometry):
        raise ValueError('point_value_and_gradient: a manifold geometry steps by its retraction, which an external '
                         'optimizer cannot apply; use COREWISE / UNIFORM_COREWISE (or a shared wrapper over one), or '
                         'the library optimizers, or local_model for the Riemannian gradient')
    x = _tied(geometry, x)
    bbatch = prepare_batch(batch, x, 'point_value_and_gradient')
    model = bopt.local_model(backend_geometry(geometry, x), oracle, bbatch, (x.data[0], x.data[1]), regularizer)
    return model.objective, model.gradient


if jax_available:
    import jax

    # Register LocalModel as a jax pytree: the backend model is the one child (a registered pytree: its data are
    # leaves, its geometry, oracle and regularizer aux, value-hashed), the frontend geometry the aux. The frontend
    # frame is derived from the backend frame, so a model crossing a jit boundary does not recompile when the
    # frame changes (a caller's frame given to local_model is carried only by the eager model; rebuilt, it is derived).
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
