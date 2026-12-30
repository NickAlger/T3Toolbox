# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
'''Frontend for the least-squares fitting layer: one geometry-generic local model.

:py:func:`local_model` builds the local model of the least-squares objective ``½‖ω⊙(S(X) − y)‖²`` on a **batch**
of data (a :py:class:`ProbeBatch`, :py:class:`ApplyBatch` or :py:class:`EntriesBatch`, by what was measured; ragged for a
``TuckerTensorTrain``, packed once with ``batch.pack()`` for a
``UniformTuckerTensorTrain``) at a point ``X``, linearized through a **geometry**: a :py:class:`LocalModel`
exposing the objective value ``c``, the gradient ``g``, the Gauss-Newton Hessian action ``H p = JᵀJ p`` and the
quadratic-model value ``m(p) = c + <g, p> + ½ <H p, p>``. Built with ``hessian='exact'`` its
:py:meth:`~LocalModel.hessian` is the **exact** Riemannian Hessian instead (the Gauss-Newton term plus the
curvature term). It wraps the backend :py:class:`~t3toolbox.backend.optimization.fitting.LocalModel` (same name, one level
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

The model's build makes one query of the engine and keeps what it computed (``held``); each action is one more query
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
    :py:func:`apply_rescale_direction`, :py:func:`probe_rescale_modes`, :py:func:`apply_rescale_modes` and
    :py:func:`t3_unscale_modes` (:py:mod:`t3toolbox.backend.sampling.data_preparation`); a tensor fitted in rescaled
    mode coordinates also has the method ``x.unscale_modes(scales)``;
  * the kind is in each name; the functions take the ragged form, and refuse a ``PackedVectors``, naming its
    ``.unpack()``: prepare the data ragged, then pack the batch once;
  * the data metric: :py:func:`probe_data_metric`, :py:func:`apply_data_metric`, :py:func:`entries_data_metric`,
    ``block_weight**2 * full_weight**2 * r``, what a transpose is applied to for the gradient of a weighted
    fit (a batch has the metric of its kind as the method ``batch.data_metric(r)``);
  * the input jets a sampling function with a jet shape takes: :py:func:`affine_jet` (the line ``w + s p``, or a
    point moved along several directions) and :py:func:`index_to_one_hot` (the one-hot vectors of a grid point),
    also reachable from ``t3toolbox`` itself.
'''

import dataclasses as dc
import functools as ft
from dataclasses import dataclass
from typing import Annotated, Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.manifold as t3m
import t3toolbox.corewise_vectors as cv
import t3toolbox.uniform as ut3_apart                          # what a user imports as ut3: the masks apart from the supercores
import t3toolbox.uniform.manifold as ut3_apart_manifold
import t3toolbox.uniform.tangent_vectors as ut3_apart_tangents
import t3toolbox.safety as safety
import t3toolbox.backend.optimization.fitting as fb
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt         # exact mode: its checks, CurvatureState, the backend LocalModel
from t3toolbox.backend.optimization.fitting import Plan           # reachable here under its backend name
from t3toolbox.backend.optimization.regularization import Regularizer
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.augmented_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                                     ALIGN_TOL, ALIGN_ALTERNATE)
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
from t3toolbox.backend.sampling.data_preparation import (    # reachable here under their backend names
    probe_data_block_norms,
    apply_data_block_norms,
    entries_data_block_norms,
    equalizing_weight,
    probe_rescale_direction,
    apply_rescale_direction,
    probe_rescale_modes,
    apply_rescale_modes,
    t3_unscale_modes,
)
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types

__all__ = ['LocalModel', 'local_model', 'recomputed_names', 'plan_within', 'measured_plan',
           'ProbeBatch', 'ApplyBatch', 'EntriesBatch', 'Plan', 'augmented_start',
           # derivative data and the data metric (the backend functions)
           'probe_derivatives_to_taylor', 'apply_derivatives_to_taylor', 'probe_taylor_to_derivatives',
           'apply_taylor_to_derivatives', 'derivative_block_weight_to_taylor',
           'prepare_probe_derivative_data', 'prepare_apply_derivative_data',
           'probe_data_metric', 'apply_data_metric', 'entries_data_metric',
           # the input jets (the backend functions)
           'affine_jet', 'index_to_one_hot',
           # preparing the data of a fit (the backend functions)
           'probe_data_block_norms', 'apply_data_block_norms', 'entries_data_block_norms', 'equalizing_weight',
           'probe_rescale_direction', 'apply_rescale_direction',
           'probe_rescale_modes', 'apply_rescale_modes',
           't3_unscale_modes']


def _unwrapped(
        value: Any,   # any field of a batch
) -> Any:             # a PackedVectors' array; any other as given
    '''A member as the backend batch holds it: a PackedVectors as its array, anything else as it is.'''
    return value.array if isinstance(value, ut3.PackedVectors) else value


class _Batch(common.ExplicitEquality):
    """What the three kinds of batch share, whatever their fields: how one is made, packed, unpacked, drawn from and
    printed. Each kind is a class with its own fields, ``validate``, and the backend class of the same name."""
    _backend = None      # the backend class
    _per_mode = ()       # the fields that hold one array per mode: a PackedVectors, packed
    order = ()           # the jet shape; a field of the probe and apply kinds

    def __init__(self, order, sample, y=None, *, block_weight=None, full_weight=None) -> None:   # the types: the fields
        order = fb.contractions._read_order(order, type(self).__name__)
        self._set(order=order, sample=sample, y=y, block_weight=block_weight, full_weight=full_weight)

    def _set(self, **fields) -> None:
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        if self.validate()['d'] == 0:
            raise ValueError('%s: the sample has no member: one array per mode, d >= 1' % type(self).__name__)
        forms = {name: 'packed' if isinstance(value, ut3.PackedVectors) else 'ragged'
                 for name, value in fields.items() if name in self._per_mode and value is not None}
        if len(set(forms.values())) > 1:
            raise TypeError('%s: the per-mode members of a batch are in one form, all ragged or all packed; got %s'
                            % (type(self).__name__, ', '.join('%s %s' % item for item in forms.items())))

    def validate(self) -> TypeMatch:
        raise NotImplementedError

    @property
    def kind(self) -> str:                             # 'probe' | 'apply' | 'entries'
        """The word the sampling engine knows this kind of batch by."""
        return self._backend.kind

    @property
    def _box(self) -> Tuple[int, ...]:                 # F, the jet axes of a value
        return tuple(n + 1 for n in self.order)

    @property
    def _is_packed(self) -> bool:
        return not isinstance(self.sample, (tuple, list))

    def __repr__(self) -> str:
        '''The jet shape, the form and, packed, the mode sizes and N, never the arrays.'''
        order = '' if self.kind == 'entries' else 'order=%r, ' % (self.order,)
        packed = isinstance(self.sample, ut3.PackedVectors)
        sizes = ', mode_sizes=%s, N=%d' % (self.sample.mode_sizes, self.sample.N) if packed else ''
        return '%s.%s(%s%s%s)' % (__name__, type(self).__name__, order, 'uniform' if self._is_packed else 'ragged', sizes)

    @property
    def data(self) -> Union[fb.ProbeBatch, fb.ApplyBatch, fb.EntriesBatch]:   # the backend batch of the same name
        """The backend batch of the same name and fields, each PackedVectors as its array: what the frontend hands the
        backend."""
        return self._backend(**{f.name: _unwrapped(getattr(self, f.name)) for f in dc.fields(self)})

    @classmethod
    def _from_data(
            cls,
            b:           Union[fb.ProbeBatch, fb.ApplyBatch, fb.EntriesBatch],   # of this kind
            mode_sizes:  Optional[Tuple[int, ...]],    # its packed per-mode members' sizes; None: ragged
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:   # the frontend batch of the same fields
        def wrap(name, value):
            if mode_sizes is not None and name in cls._per_mode and value is not None:
                return ut3.PackedVectors(value, mode_sizes)
            return value
        return cls(**{f.name: wrap(f.name, getattr(b, f.name)) for f in dc.fields(cls)})

    def pack(
            self,
            N: Optional[int] = None,   # the packed width; None = the largest mode size
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:   # this batch packed: PackedVectors, an index packed
        """This batch packed for the uniform layer: the sample of probe and apply and a probe ``y`` and full weight as
        :py:class:`~t3toolbox.uniform.packed_vectors.PackedVectors` of the mode sizes they were given with, the
        entries index as one array ``(d,) + W``; the rest unchanged. ``N`` is the width, by default the largest mode
        size; a uniform point padded wider takes a batch packed to its ``N`` (``batch.pack(N=x.N)``). No tensor is
        needed. The packing is :py:func:`t3toolbox.backend.optimization.uniform_fitting.pack_batch`. An ``N`` below a
        mode size raises a ``ValueError``, and so does a probe ``y`` or full weight whose ``d`` arrays differ in
        anything but the edge; a batch packed already raises a ``TypeError``."""
        if self._is_packed:
            raise TypeError('%s.pack: this batch is packed already' % type(self).__name__)
        sizes = None if self.kind == 'entries' else self.validate()['N']
        return self._from_data(ufit.pack_batch(self.data, N), sizes)

    def unpack(
            self,
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:   # this batch ragged: tuples of d arrays of the real
                                                              #   widths, an index numpy's multi-index
        """This batch ragged, the inverse of ``pack``: each
        :py:class:`~t3toolbox.uniform.packed_vectors.PackedVectors` member (the sample of probe and apply, a probe
        ``y`` and full weight) as its :py:meth:`~t3toolbox.uniform.packed_vectors.PackedVectors.unpack`, a tuple of
        ``d`` arrays of the real widths (it carries its mode sizes, so no argument is needed); the entries index, one
        array ``(d,) + W``, as :py:func:`t3toolbox.backend.sampling.packing.unpack_index` gives it, a tuple of ``d`` integer
        arrays, numpy's multi-index (``dense[tuple(index)]``). Every other member is the same object (apply's and
        entries' ``y`` and full weight, which have no edge, and the block weight). On numpy the unpacked members are
        views of the packed arrays (copy one before writing into it). Input jets packed with jet sizes that differed by
        mode come back with the largest, the extra coefficients zero: the same polynomial. Traceable (static slices).
        A batch that is ragged already raises a ``TypeError``.

        >>> import numpy as np
        >>> from t3toolbox.fitting import EntriesBatch, ProbeBatch
        >>> np.random.seed(0)
        >>> ww, y = ([np.random.randn(5, N) for N in (4, 5, 6)] for _ in range(2))     # W = (5,)
        >>> packed = ProbeBatch((), ww, y).pack(N=8)
        >>> ragged = packed.unpack()                               # the ragged batch: the widths from the mode sizes
        >>> print(ragged)
        t3toolbox.fitting.ProbeBatch(order=(), ragged)
        >>> print([a.shape for a in ragged.sample], all(bool(np.array_equal(a, b)) for a, b in zip(ragged.y, y)))
        [(5, 4), (5, 5), (5, 6)] True
        >>> index = (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))   # an entries batch: the index comes back as
        >>> back = EntriesBatch(index, np.zeros(2)).pack().unpack()          # numpy's multi-index, a tuple
        >>> print(type(back.sample).__name__, [i.tolist() for i in back.sample])
        tuple [[3, 0], [1, 4], [2, 5]]
        """
        if not self._is_packed:
            raise TypeError('%s.unpack: this batch is ragged already' % type(self).__name__)
        if self.kind == 'entries':
            return dc.replace(self, sample=packing.unpack_index(self.sample))
        return dc.replace(self, **{name: getattr(self, name).unpack() for name in self._per_mode
                                   if getattr(self, name) is not None})

    def take(
            self,
            indices: Annotated[NDArray, Spec(tags='int', shape='(b,)')],   # flat positions over W; b static
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:                # the drawn batch, in this batch's form
        """A draw: the samples at ``indices`` (flat over ``W``), in this batch's form, with the same weights:
        ``take`` of the backend batch (:py:meth:`t3toolbox.backend.optimization.fitting.ProbeBatch.take`), its packed
        members wrapped again with this batch's mode sizes. Traceable, ``b`` static. A draw for the stochastic optimizers
        returns it with the scale of its estimate: ``draw=lambda rng: (batch.take(rng.choice(n, b, replace=False)),
        n / b)``."""
        packed = isinstance(self.sample, ut3.PackedVectors)
        return self._from_data(self.data.take(indices), self.sample.mode_sizes if packed else None)

    def chunked(
            self,
            size: int,   # B, the samples in a chunk; >= 1
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:   # a batch in this batch's form, W = (A, B), A = ceil(n / B)
        """This batch with its samples in chunks, for a fit of many samples in little memory: the sample stack ``W``,
        flattened, of ``n`` samples becomes ``(A, B)`` with ``B = size`` and ``A = ceil(n / B)``, and a fit with
        ``plan=Plan(chunk_ndim=1)`` (:py:class:`Plan`) contracts ``B`` samples at a time. The fit is the same, to rounding.

        When ``B`` does not divide ``n`` the last ``A B - n`` samples are padding, zero vectors with zero data, which add zero to
        every sum over the samples. An entries batch, and a probe batch of a tensor with one mode, have no such sample: there
        ``B`` must divide ``n``, a limitation (a ``ValueError`` otherwise). The padded samples show in what keeps the sample
        axes, such as a model's ``residual``, and they count in ``n_measurements``, as a draw needs: ``chunked`` of the
        backend batch (:py:meth:`t3toolbox.backend.optimization.fitting.ProbeBatch.chunked`) has the details. In memory it is
        best called on a packed batch: ``batch.pack().chunked(B)``.

        >>> import numpy as np
        >>> from t3toolbox.fitting import ApplyBatch
        >>> batch = ApplyBatch((), [np.ones((5, N)) for N in (4, 5, 6)], np.arange(5.0))     # W = (5,)
        >>> chunks = batch.pack().chunked(3)                                                   # W = (2, 3)
        >>> print(chunks.sample.array.shape, chunks.y.tolist())
        (3, 2, 3, 6) [[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]]
        """
        packed = isinstance(self.sample, ut3.PackedVectors)
        return self._from_data(self.data.chunked(size), self.sample.mode_sizes if packed else None)

    @property
    def n_measurements(self) -> int:                     # |W|, the number of samples
        """The number of samples, prod(W): the population a draw takes from. On a chunked batch its padding counts."""
        return self.data.n_measurements


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ProbeBatch(_Batch):
    """The measurements of a least-squares fit to probes.

    ``ProbeBatch(order, sample, y, *, block_weight=None, full_weight=None)``. Each sample contracts all
    modes of the tensor but one, for each mode in turn, so ``y`` is ``d`` arrays, one per free mode.

    - ``order``: the jet shape of the sample and the data, a tuple of nonnegative integers; ``()`` for no jets.
    - ``sample``: the input jets ``ww`` the tensor was probed with.
    - ``y``: the data, of the type of ``x.probe(ww, order)``. A ``C`` axis (the stack of ``x``) may be 1, data shared by
      the stack.
    - ``block_weight``: one number per mode and jet slot. ``full_weight``: one number per measured number of
      one sample, in ``y``'s form without the sample axes ``W``, each ``C`` axis its size or 1. They are the same for every
      sample (a weight on a sample is that sample rescaled: ``docs/fitting_and_optimization.md``, section 4.6). They
      multiply, and ``None`` is ones: the data metric, your inner product on the data space, is
      ``M = block_weight**2 * full_weight**2`` (:py:meth:`data_metric`).

    **Two forms.** Make a batch ragged, from tuples or lists of ``d`` arrays, for a
    :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain`, and pack it once with :py:meth:`pack` for a
    :py:class:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain`; :py:meth:`unpack` is the way back.
    Packed, the per-mode members are :py:class:`~t3toolbox.uniform.packed_vectors.PackedVectors`, which carry the
    mode sizes they were packed from, all of one width ``N``.

    The two weights are keyword-only, so that no positional call puts one in the place of the other. The batch checks
    itself when it is made: the shapes of its fields fit together. :py:func:`~t3toolbox.fitting.local_model`,
    :py:func:`~t3toolbox.fitting.augmented_start` and the optimizers check it against the point. A registered jax pytree
    (``order`` and the mode sizes static). ``==`` is not defined (compare the fields you mean).

    The backend's class of this name, :py:class:`t3toolbox.backend.optimization.fitting.ProbeBatch`, holds bare arrays;
    :py:attr:`data` is it.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.fitting import ProbeBatch
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(30, N) for N in x.shape]                 # W = (30,)
    >>> batch = ProbeBatch((), ww, x.probe(ww))                        # ragged: lists of d arrays
    >>> print(batch)
    t3toolbox.fitting.ProbeBatch(order=(), ragged)
    >>> packed = batch.pack()                                          # once; N = the largest mode size
    >>> print(packed)
    t3toolbox.fitting.ProbeBatch(order=(), uniform, mode_sizes=(4, 5, 6), N=6)
    >>> print(type(packed.sample).__name__, packed.sample.array.shape, packed.n_measurements)
    PackedVectors (3, 30, 6) 30

    Fields that do not fit together are refused:

    >>> ProbeBatch((), ww, [np.zeros((30, N)) for N in (4, 5, 5)])     # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: ProbeBatch: self.y[2] and self.sample[2] disagree on N[2].
    ...
    """
    order:   Tuple[int, ...]                                        # the jet shape, Python ints; F = order + 1; static
    sample: Union[
        Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
    ]  # input jets
    y: Optional[Union[
        Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+W+~C+(N[i],)')],
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='Y*', shape='(d,)+F+W+~C+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
    ]] = None

    block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]] = None   # None = ones
    full_weight: Optional[Union[
        Annotated[Sequence[NDArray], Spec(len='d', elm_shape='F+~C+(N[i],)')],
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      shape='(d,)+F+~C+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
    ]] = None  # None = ones

    _backend = fb.ProbeBatch
    _per_mode = ('sample', 'y', 'full_weight')

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        s = match_types(ProbeBatch.validate, locals(), who='ProbeBatch', given={'F': self._box},
                        notes={'self': _BATCH_NOTE})
        packing._require_jet_slots(s['F_in'], 'sample', 'ProbeBatch')
        return s

    def data_metric(
            self,
            r: Union[
                Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+X+(N[i],)')],
                Annotated[
                    ut3.PackedVectors,
                    Spec(name='array',      space='Y*', shape='(d,)+F+X+(N,)', real='(N[i],)'),
                    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
                ],
            ],  # in this batch's form
    ) -> Union[
        Annotated[Tuple[NDArray, ...], Spec(space='Y', len='d', elm_shape='F+X+(N[i],)')],
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='Y', shape='(d,)+F+X+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
    ]:  # M r, in r's form
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``
        (:py:func:`~t3toolbox.backend.sampling.jets.probe_data_metric`), ``r`` in this batch's form: a ``TypeError`` for
        the other form, a ``ValueError`` for a ``PackedVectors`` of other mode sizes or width. Packed, the padding of
        the result is zero."""
        who = 'ProbeBatch.data_metric'
        if not self._is_packed:
            if isinstance(r, ut3.PackedVectors):
                raise TypeError('%s: r is in the form of the batch, ragged: a tuple or a list of d arrays; got a '
                                'PackedVectors (its .unpack() is the ragged form)' % who)
            return self.data.data_metric(r)
        sizes, N = self.sample.mode_sizes, self.sample.N
        m = self.data.data_metric(ut3._require_packed(r, 'r', who, 'the batch', sizes, N))
        xnp, _, _ = get_backend(False, is_jax_ndarray(m))
        m = xnp.where(ut3._real_slots(sizes, N, m.ndim), m, xnp.zeros((), dtype=m.dtype))   # masked
        return ut3.PackedVectors(m, sizes)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ApplyBatch(_Batch):
    """The measurements of a least-squares fit to applies.

    ``ApplyBatch(order, sample, y, *, block_weight=None, full_weight=None)``. Each sample contracts every
    mode of the tensor, so ``y`` is one array, of the type of
    ``x.apply(ww, order)``.

    :py:class:`ProbeBatch` describes the fields and the two forms. Here ``y`` and the full weight have no mode axis and
    no edge, so they are one array in both forms, and the block weight is one number per jet slot.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.fitting import ApplyBatch
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(30, N) for N in x.shape]                 # W = (30,)
    >>> print(ApplyBatch((), ww, x.apply(ww)).pack())
    t3toolbox.fitting.ApplyBatch(order=(), uniform, mode_sizes=(4, 5, 6), N=6)
    """
    order:   Tuple[int, ...]                                        # the jet shape, Python ints; F = order + 1; static
    sample: Union[
        Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
    ]  # input jets
    y:  Optional[Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+~C')]] = None

    block_weight:  Optional[Annotated[Union[NDArray, float], Spec(shape='F')]] = None         # None = ones
    full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='F+~C')]] = None   # None = ones

    _backend = fb.ApplyBatch
    _per_mode = ('sample',)

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        s = match_types(ApplyBatch.validate, locals(), who='ApplyBatch', given={'F': self._box},
                        notes={'self': _BATCH_NOTE})
        packing._require_jet_slots(s['F_in'], 'sample', 'ApplyBatch')
        return s

    def data_metric(
            self,
            r: Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+X')],
    ) -> Annotated[NDArray, Spec(space='Y', shape='F+X')]:  # M r
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``
        (:py:func:`~t3toolbox.backend.sampling.jets.apply_data_metric`)."""
        return self.data.data_metric(r)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class EntriesBatch(_Batch):
    """The measurements of a least-squares fit to entries.

    ``EntriesBatch(sample, y, *, block_weight=None, full_weight=None)``. Each sample is one position of the tensor.

    ``sample`` is the index, numpy's multi-index: ``d`` integer arrays of one shape ``W`` (packed: one array
    ``(d,) + W``). ``y`` is of the type of ``x.entries(index)``, one number per sample, and the weights are one number
    (the full weight one per model of a stack ``C``). There are no jets: a derivative of entries is an :py:class:`ApplyBatch`
    at the one-hot jet (:py:func:`index_to_one_hot`). For the rest see :py:class:`ProbeBatch`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> from t3toolbox.fitting import EntriesBatch
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> index = (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))        # W = (2,)
    >>> batch = EntriesBatch(index, x.entries(index))
    >>> print(batch, batch.n_measurements)
    t3toolbox.fitting.EntriesBatch(ragged) 2
    """
    sample:  Annotated[RaggedOrUniform, Spec(tags='int', len='d', elm_shape='W')]   # the index
    y:       Optional[Annotated[Union[NDArray, float], Spec(space='Y*', shape='W+~C')]] = None

    block_weight:  Optional[Annotated[Union[NDArray, float], Spec(shape='()')]] = None      # None = 1
    full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='~C')]] = None   # None = ones

    _backend = fb.EntriesBatch

    def __init__(self, sample, y=None, *, block_weight=None, full_weight=None) -> None:   # the types: the fields
        self._set(sample=sample, y=y, block_weight=block_weight, full_weight=full_weight)

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        return match_types(EntriesBatch.validate, locals(), who='EntriesBatch', notes={'self': packing._INDEX_RULE})

    def data_metric(
            self,
            r: Annotated[Union[NDArray, float], Spec(space='Y*', shape='X')],
    ) -> Annotated[NDArray, Spec(space='Y', shape='X')]:  # M r
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``
        (:py:func:`~t3toolbox.backend.sampling.jets.entries_data_metric`)."""
        return self.data.data_metric(r)


_BATCH_NOTE = packing._JETS + ' Packed, a per-mode member is a PackedVectors, PackedVectors(array, mode_sizes).'


# --------------------------------------------------------------------------------------------------
# Layer dispatch for the model. ONE LocalModel serves both representations; these helpers are everything that
# differs, and each is a question about the FRAME's layer (on a corewise geometry the frame is the point) -- so they
# dispatch on its type, the library's usual "infer from the input" rule.
# --------------------------------------------------------------------------------------------------
def _arrays_of(
        x: Any,  # a point, a base point or a frame, as a user gives it
) -> Any:
    '''What the types of a point are read from: of a uniform object of :py:mod:`t3toolbox.uniform` with its masks, the pair ``(x, masks)``, its arrays ``x``; any other
    as it is. The masks are matched against them by :py:func:`_with_masks`.'''
    return x[0] if isinstance(x, tuple) and len(x) == 2 else x


def _matched_masks(
        x:      ut3_apart.UT3Supercores,
        masks:  Union[ut3_apart.UT3Masks, None],
        who:    str,                              # the caller and its argument, for the message
) -> Tuple[ut3_apart.UT3Supercores, ut3_apart.UT3Masks]:
    match_types(_matched_masks, locals(), who=who)
    return x, ut3_apart.tucker_tensor_train._given(x, masks)


def _with_masks(
        x:    Any,  # a point, whose arrays have been matched
        who:  str,  # the caller and its argument, for the message
) -> Any:           # the same; of a pair the masks fit x, and None is written out
    if isinstance(x, tuple):
        if len(x) != 2 or not isinstance(x[0], ut3_apart.UT3Supercores):
            raise TypeError('%s: a uniform point is the pair (x, masks), its UT3Supercores and its UT3Masks; got a tuple of %s'
                            % (who, ', '.join(type(part).__name__ for part in x) or 'nothing'))
        return _matched_masks(*x, who)
    if isinstance(x, ut3_apart.UT3Supercores):
        raise TypeError('%s: these are the arrays of a uniform T3, without its masks. Give the pair (x, masks); (x, None) says that every rank slot is real' % who)
    return x


def _is_uniform_frame(
        frame: Union[
            bvf.T3Frame, ubv.UT3Frame, t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain,
            ut3_apart.UT3FrameSupercores, ut3_apart.UT3Supercores
        ],  # the last two with their masks: a pair
) -> bool:
    return isinstance(frame, (ubv.UT3Frame, ut3.UniformTuckerTensorTrain, tuple))


def _is_corewise_frame(
        frame: Union[
            bvf.T3Frame, ubv.UT3Frame, t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain,
            ut3_apart.UT3FrameSupercores, ut3_apart.UT3Supercores
        ],  # the last two with their masks: a pair
) -> bool:  # a corewise model's frame is its point
    return isinstance(_arrays_of(frame), (t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores))


def _require_at_frame(
        frame: Union[
            bvf.T3Frame, ubv.UT3Frame, t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain,
            ut3_apart.UT3FrameSupercores, ut3_apart.UT3Supercores
        ],  # corewise: the point. The last two with their masks: a pair
        p: Any,  # what the caller gave as a trial vector
) -> None:
    '''A trial vector belongs to the model's point: a tangent at its frame (:py:func:`_require_tangent_at`), or on a corewise
    geometry, where the frame is the point, a core-space vector of its core shapes (and masks).'''
    if isinstance(frame, tuple):
        cls = ut3_apart.UT3CorewiseTangentSupercores if _is_corewise_frame(frame) else ut3_apart.UT3TangentSupercores
        if not isinstance(p, cls):
            raise TypeError("LocalModel: the trial vector is a %s at the model's %s, got a %s"
                            % (cls.__name__, 'point' if _is_corewise_frame(frame) else 'frame', type(p).__name__))
        (_require_vector_at if _is_corewise_frame(frame) else _require_tangent_at_frame)(*frame, p)
        return
    if _is_corewise_frame(frame):
        cls = cv.UT3CorewiseTangent if _is_uniform_frame(frame) else cv.T3CorewiseTangent
        cv._require_at_point(frame, p, 'LocalModel', 'the trial vector', cls)
        return
    cls = ubv.UT3Tangent if _is_uniform_frame(frame) else bvf.T3Tangent
    if not isinstance(p, cls):
        raise TypeError("LocalModel: the trial vector is a %s at the model's frame, got a %s" % (cls.__name__, type(p).__name__))
    _require_tangent_at(frame, p)


def _require_tangent_at(
        frame:  Annotated[Union[bvf.T3Frame, ubv.UT3Frame], Spec(frame='F')],
        p:      Annotated[Union[bvf.T3Tangent, ubv.UT3Tangent], Spec(frame='F')],  # of the same layer
) -> None:
    '''``p`` is at ``frame``: the same shapes and masks in every mode, and the same numbers (real entries) in safe mode.'''
    match_types(_require_tangent_at, locals(), who='LocalModel',
                notes={'p': "The trial tangent must be at the model's frame."})
    layer = ubv if isinstance(frame, ubv.UT3Frame) else bvf
    layer._require_equal_frames(frame, p.frame, "LocalModel (the trial tangent and the model's frame)")


def _require_tangent_at_frame(
        frame:  Annotated[ut3_apart.UT3FrameSupercores, Spec(frame='F')],
        masks:  ut3_apart.UT3FrameMasks,
        p:      Annotated[ut3_apart.UT3TangentSupercores, Spec(frame='F')],
) -> None:
    ''':py:func:`_require_tangent_at`, of a frame whose masks stand apart. ``p`` brings none: it is read through the model's.'''
    match_types(_require_tangent_at_frame, locals(), who='LocalModel', notes={'p': "The trial tangent must be at the model's frame."})
    ut3_apart_tangents._require_equal_frames(frame, masks.data, p.frame, masks.data, "LocalModel (the trial tangent and the model's frame)")


def _require_vector_at(
        x:      ut3_apart.UT3Supercores,
        masks:  ut3_apart.UT3Masks,
        p: Annotated[
            ut3_apart.UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
) -> None:
    '''A core-space vector has the layout of the point ``x``.'''
    match_types(_require_vector_at, locals(), who='LocalModel', notes={'p': "The trial vector must be at the model's point."})


def _coordinates_of(
        p: Union[bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent],
) -> Tuple[
    Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
    Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
]:
    '''The raw backend coordinates of a frontend tangent -- what the sampling kind consumes.'''
    return p.coordinates


def ragged_backend_geometry(
        geometry:  Union[t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry],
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
    :py:class:`~t3toolbox.backend.optimization.fitting.LocalModel`, which it holds (D6): ``geometry`` is the
    frontend geometry, ``backend`` the backend model (its batch, frame, centers and ``held``), and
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
    :py:meth:`retract` mean the same in both modes. Each action is one query of the engine at the model's frame, on
    its batch, with the ``held`` of its build (:py:class:`~t3toolbox.backend.optimization.fitting.LocalModel`). A trial step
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
    >>> batch = fitting.ApplyBatch((), ww, y)

    On the **manifold** geometry the gradient ``g = Jᵀ(M r)`` is a covector, and its Riesz image the Riemannian
    gradient:

    >>> model = fitting.local_model(t3m.MANIFOLD, batch, x)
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

    >>> cmodel = fitting.local_model(t3m.COREWISE, batch, x)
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
    >>> umodel = fitting.local_model(t3m.MANIFOLD, batch.pack(), ux)
    >>> type(umodel).__name__, type(umodel.gradient).__name__
    ('LocalModel', 'UT3Cotangent')
    >>> print(umodel.batch)                                  # the frontend batch, packed
    t3toolbox.fitting.ApplyBatch(order=(), uniform, mode_sizes=(6, 7, 8), N=8)
    >>> up = t3m.MANIFOLD.randn(umodel.frame)
    >>> bool(np.allclose(float(umodel.gn_quadratic(up)), float(umodel.gn_hessian(up).pair(up))))
    True

    A trial step at a *different* frame raises (the model is tied to its frame):

    >>> other = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1))
    >>> model.gn_hessian(t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(other).frame))   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: trial tangent must live at the model's frame (it is at a different frame)
    '''

    geometry: Union[
        t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
        ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
    ]  # MANIFOLD, COREWISE, shared
    backend: fb.LocalModel  # batch, frame, ...

    # ------------------------------------------------------------------ what the model holds
    @property
    def batch(self) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:
        '''The batch (read-only): the frontend batch, rebuilt from the
        backend model's, packed on the uniform layer with the frame's mode sizes.'''
        b = self.backend.batch
        front = {'probe': ProbeBatch, 'apply': ApplyBatch, 'entries': EntriesBatch}[b.kind]
        return front._from_data(b, tuple(_arrays_of(self._frame).shape) if _is_uniform_frame(self._frame) else None)

    @property
    def held(self) -> fb.sampling_variables.HeldVariables:
        '''What the build's query holds for the model's later queries (this frame, this batch).'''
        return self.backend.held

    @ft.cached_property
    def _frame(self) -> Union[
        bvf.T3Frame, ubv.UT3Frame, t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain,
        ut3_apart.UT3FrameSupercores, ut3_apart.UT3Supercores
    ]:  # the frame the tangents live at; corewise: the point itself. The last two with their masks: a pair
        return _frontend_frame(self.backend.frame, _takes_pairs(self.geometry))

    @property
    def frame(self) -> Union[
        Annotated[Union[bvf.T3Frame, ubv.UT3Frame], Spec(properties='orthonormal frame, squashed')],
        ut3_apart.UT3FrameSupercores,  # with its masks: a pair
    ]:
        '''The frontend frame the tangents live at, on a manifold model only; at a point ``(x, masks)`` the pair of the frame and its masks.

        It is the frame of :py:attr:`base_point`: the caller's own object when :py:func:`local_model` was given
        ``base_point=``, else derived from the backend frame. A corewise model has no frame; its vectors live at the
        point, :py:attr:`base_point`.'''
        if not _is_manifold(self.geometry):
            raise AttributeError('a corewise LocalModel has no frame: its vectors live at the point itself, '
                                 'model.base_point')
        return self._frame

    @ft.cached_property
    def base_point(self) -> Union[
        Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(properties='orthonormal frame, squashed')],
        t3.TuckerTensorTrain,
        ut3.UniformTuckerTensorTrain,
        ut3_apart.UT3BasePointSupercores,  # with the masks of its frame: a pair
        ut3_apart.UT3Supercores,           # with its masks: a pair
    ]:  # corewise: the point
        '''The point the model is built at: on a manifold geometry a ``T3BasePoint`` / ``UT3BasePoint`` (the frame
        and the point's centers; the caller's own object when :py:func:`local_model` was given ``base_point=``), on a
        corewise one the point itself, a ``TuckerTensorTrain`` / ``UniformTuckerTensorTrain``. At a point ``(x, masks)`` it is what the ``base_point(x, masks)`` of the
        geometry gives: a :py:class:`~t3toolbox.uniform.tangent_vectors.UT3BasePointSupercores` and the masks of its frame, or the point.'''
        if not _is_manifold(self.geometry):
            return self._frame
        if _takes_pairs(self.geometry):
            frame, masks = self._frame
            return ut3_apart.UT3BasePointSupercores(frame, tuple(self.backend.centers[:2])), masks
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

    def _coordinates(
            self,
            p: Union[bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent],
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # a trial tangent's raw coordinates, after the same-frame guard
        _require_at_frame(self._frame, p)
        return _coordinates_of(p)

    def _vector(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # the coordinates of p as the backend model reads them: gauged on a manifold; its Riesz image on a corewise one
        raw = self._coordinates(p)
        if not _is_manifold(self.geometry):
            if self.geometry.sharing is not None:   # safe mode: a vector of the tied subspace
                masks = (self._frame[1].data,) if _takes_pairs(self.geometry) else ()
                safety._require_tied(p, self.geometry.sharing, 'LocalModel', 'the trial vector', *masks)
            return self.backend.riesz(raw)
        if _is_uniform_frame(self._frame):
            frame = self.backend.frame
            gauged = utv_operations.utv_oblique_gauge_projection(frame[:4], p.coordinates, *frame[4:])
        else:
            gauged = tv_operations.tv_oblique_gauge_projection(self._frame.data, raw)
        shared_data = self.backend.geom_aux                           # None: no modes are grouped, and every vector is tied
        if shared_data is not None and isinstance(self.geometry, t3m.SharedManifoldGeometry):   # safe mode: a tangent of the shared manifold
            self.geometry._require_tied_vector(self._frame, gauged, shared_data, 'LocalModel',
                                               'an untied one is not a tangent of the shared manifold')
        if shared_data is not None and isinstance(self.geometry, ut3_apart_manifold.UT3SharedManifoldGeometry):
            self.geometry._require_tied_vector(dc.replace(p, coordinates=tuple(gauged)), self._frame[1], shared_data, 'LocalModel')
        return tuple(gauged) if _is_uniform_frame(self._frame) else gauged

    def _covector(
            self,
            raw: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],
    ) -> Union[
        bvf.T3Cotangent, ubv.UT3Cotangent, cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent,
        ut3_apart.UT3CotangentSupercores, ut3_apart.UT3CorewiseCotangentSupercores
    ]:  # at frame (corewise: at the point)
        if _takes_pairs(self.geometry):
            frame = self._frame[0]
            return ut3_apart.UT3CotangentSupercores(frame, (raw[0], raw[1])) if _is_manifold(self.geometry) else \
                ut3_apart.UT3CorewiseCotangentSupercores((raw[0], raw[1]), frame.shape)
        if not _is_manifold(self.geometry):
            if _is_uniform_frame(self._frame):
                return cv.UT3CorewiseCotangent((raw[0], raw[1]), self._frame.shape, self._frame.masks)
            return cv.T3CorewiseCotangent(raw)
        if _is_uniform_frame(self._frame):
            return ubv.UT3Cotangent(self._frame, (raw[0], raw[1]))
        return bvf.T3Cotangent(self._frame, raw)

    def _per_mode(
            self,
            value: Union[RaggedOrUniform, NDArray, float],  # of the type of z
    ) -> Union[
        Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+W+K+C+(N[i],)')],  # probe, ragged
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='Y*', shape='(d,)+F+W+K+C+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # probe, on a uniform point
        Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+K+C')],                   # apply, entries (F = ())
    ]:
        b = self.backend.batch
        if not (_is_uniform_frame(self._frame) and isinstance(b, fb.ProbeBatch)
                and is_ndarray(value)):
            return value
        return ut3.PackedVectors(value, tuple(_arrays_of(self._frame).shape))   # the engine's output

    # ------------------------------------------------------------------ the values
    @ft.cached_property
    def objective_value(self) -> Annotated[NDArray, Spec(shape='C')]:  # f = ½<r, M r> (+ ρ(X))
        return self.backend.objective

    @property
    def residual(self) -> Union[
        Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+W+C+(N[i],)')],  # probe, ragged
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='Y*', shape='(d,)+F+W+C+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # probe, on a uniform point
        Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+C')],                   # apply, entries (F = ())
    ]:  # r = z(X) - y; on a chunked batch W = (A, B), its padding included
        return self._per_mode(self.backend.residual)

    @ft.cached_property
    def gradient(
            self,
    ) -> Union[
        bvf.T3Cotangent, ubv.UT3Cotangent, cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent,
        ut3_apart.UT3CotangentSupercores, ut3_apart.UT3CorewiseCotangentSupercores
    ]:  # g = Jᵀ(M r) (+ g_R), M = gamma * omega**2, at frame
        """The derivative of the objective, a covector. The vector it represents, the steepest-ascent direction, is
        ``geometry.riesz(model.gradient)``: on ``shared(COREWISE, ...)`` the covector holds each mode's own Tucker
        array and its Riesz image their mean over each group."""
        return self._covector(self.backend.gradient)

    def jacobian(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Union[
        Annotated[Sequence[NDArray], Spec(space='Y*', len='d', elm_shape='F+W+K+C+(N[i],)')],  # probe, ragged
        Annotated[
            ut3.PackedVectors,
            Spec(name='array',      space='Y*', shape='(d,)+F+W+K+C+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # probe, on a uniform point
        Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+K+C')],                   # apply, entries (F = ())
    ]:  # J p
        return self._per_mode(self.backend.jacobian(self._vector(p)))

    def gn_quadratic(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # <H p, p> = <M J p, J p> (+ <H_R p, p>)
        return self.backend.gn_quadratic(self._vector(p))

    def gn_hessian(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Union[
        bvf.T3Cotangent, ubv.UT3Cotangent, cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent,
        ut3_apart.UT3CotangentSupercores, ut3_apart.UT3CorewiseCotangentSupercores
    ]:  # H p = Jᵀ M J p (+ H_R p), Gauss-Newton in either mode
        model = bopt._gauss_newton_view(self.backend) if self.is_exact else self.backend
        return self._covector(model.hvp(self._vector(p)))

    def hessian(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Union[
        bvf.T3Cotangent, ubv.UT3Cotangent, cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent,
        ut3_apart.UT3CotangentSupercores, ut3_apart.UT3CorewiseCotangentSupercores
    ]:  # H p, the mode's Hessian: gn_hessian or the exact one
        return self._covector(self.backend.hvp(self._vector(p)))

    def quadratic(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # <H p, p> of this mode
        return self.backend.quadratic(self._vector(p))

    def curvature_hessian(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Union[
        bvf.T3Cotangent, ubv.UT3Cotangent, cv.T3CorewiseCotangent, cv.UT3CorewiseCotangent,
        ut3_apart.UT3CotangentSupercores, ut3_apart.UT3CorewiseCotangentSupercores
    ]:  # Lᵀ K_N L p, the exact Hessian's curvature term
        self._require_exact('curvature_hessian')
        return self._covector(self.backend.curvature_hvp(self._vector(p)))

    def curvature_quadratic(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # <Lᵀ K_N L p, p>
        self._require_exact('curvature_quadratic')
        return self.backend.curvature_quadratic(self._vector(p))

    def evaluate(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # m(p) = f + <g, p> + ½ <H p, p>
        v = self._vector(p)
        lead = int(is_ndarray(v[0]))            # the axes in front of the stack: a uniform array has the mode axis
        xnp, _, _ = get_backend(False, tree_contains_jax((v, self.backend.gradient)))
        def over_K(a, like):
            return xnp.broadcast_to(a.reshape(a.shape[:lead] + (1,) * (like.ndim - a.ndim) + a.shape[lead:]), like.shape)
        g = cw.corewise_map(over_K, self.backend.gradient, v)
        return self.objective_value + self.backend.geom.pair(self.backend.frame, g, v) + 0.5 * self.backend.quadratic(v)

    def retract(
            self,
            p: Union[
                bvf.T3Tangent, ubv.UT3Tangent, cv.T3CorewiseTangent, cv.UT3CorewiseTangent,
                ut3_apart.UT3TangentSupercores, ut3_apart.UT3CorewiseTangentSupercores
            ],  # a trial vector at this model's frame (corewise: at its point); tied if the geometry is shared
    ) -> Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mm'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ]:  # the geometry's retraction from this point, at no more than the point's ranks; tied if the geometry is shared
        _require_at_frame(self._frame, p)
        if _takes_pairs(self.geometry):
            point, masks = self.base_point
            aux = {'shared_data': self.backend.geom_aux} if isinstance(self.geometry, ut3_apart_manifold.UT3SharedManifoldGeometry) else {}
            return self.geometry.retract(point, p, masks, **aux)
        if isinstance(self.geometry, t3m.SharedManifoldGeometry):   # the companion the build computed
            return self.geometry.retract(self.base_point, p, shared_data=self.backend.geom_aux)
        if isinstance(self.geometry, t3m.ManifoldGeometry):
            return self.geometry.retract(self.base_point, p)
        return self.geometry.retract(self.base_point, p)        # corewise: the base point is the point


def _frontend_frame(
        frame_data: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],
        pairs: bool = False,  # a uniform one as the pair of its arrays and its masks
) -> Union[
    bvf.T3Frame, ubv.UT3Frame, t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain,
    ut3_apart.UT3FrameSupercores, ut3_apart.UT3Supercores
]:  # the last two with their masks: a pair
    '''The frontend frame of a backend frame: a manifold frame ``(D, U, L, R)`` or its uniform 6-tuple, as is; a
    corewise point ``(B, G)`` (or ``(B_sc, G_sc, shape, masks)``) as the point, a ``TuckerTensorTrain`` (or
    ``UniformTuckerTensorTrain``).'''
    uniform = not isinstance(frame_data[0], (tuple, list))
    if pairs:
        *arrays, shape, masks = frame_data
        if len(arrays) == 2:
            return ut3_apart.UT3Supercores(*arrays, shape), ut3_apart.UT3Masks(*masks)
        return ut3_apart.UT3FrameSupercores(*arrays, shape), ut3_apart.UT3FrameMasks(*masks)
    if len(frame_data) == (4 if uniform else 2):
        if uniform:
            return ubv._ut3_from_data(frame_data)
        return t3.TuckerTensorTrain(*frame_data)
    if uniform:
        return ubv.UT3Frame(*frame_data[:5], ubv.UT3FrameMasks(*frame_data[5]))
    return bvf.T3Frame(*frame_data)


def _takes_pairs(
        geometry: Any,
) -> bool:
    '''Whether ``geometry`` is one of :py:mod:`t3toolbox.uniform`, whose points are pairs, the arrays and the masks.'''
    return isinstance(geometry, (ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry))


def _require_geometry(
        geometry:  Any,  # what the caller gave as one
        x:         Any,  # the point it is to serve
) -> None:
    '''The geometry is one of the library's (structural): its class states no field types, so no parse reads it. And it is one for points such as ``x``.'''
    pairs = _takes_pairs(geometry)
    if not pairs and not isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry)):
        raise TypeError("geometry must be MANIFOLD, COREWISE or shared(...) of one, got %r" % (geometry,))
    if pairs != isinstance(x, tuple):
        raise TypeError('%s; got %s. %s' % (
            ('%r takes a uniform point as the pair (x, masks)' % (geometry,), 'a %s' % type(x).__name__, 'For that one use the geometry of t3toolbox.manifold') if pairs else
            ('a geometry of t3toolbox.manifold takes a TuckerTensorTrain or a UniformTuckerTensorTrain', 'a pair (x, masks)',
             'For the pair use the geometry of t3toolbox.uniform: ut3.MANIFOLD, ut3.COREWISE or ut3.shared(...)')))


def _is_manifold(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
) -> bool:
    '''Whether ``geometry`` is a manifold geometry, plain or shared (either serves both layers).'''
    return isinstance(geometry, (t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry))


def _sharing_of(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
) -> Optional[Annotated[Sequence, Spec(len='d')]]:  # a group label per mode; None = unshared
    return getattr(geometry, 'sharing', None)


def backend_geometry(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # its shape; uniform: its masks; the last with its masks, (x, masks)
        frame_data: Optional[Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ]] = None,  # a uniform manifold geometry: the frame of x, for the geometry's masks (from_frame)
) -> bgeo.GeometryOps:
    '''The backend geometry of a frontend geometry at ``x`` (private to the frontend; the optimizers and
    :py:func:`local_model` share it). On the uniform layer the masks are ``x``'s: ``from_point`` for a corewise
    geometry; for a manifold one ``from_frame`` when ``frame_data`` is given (a local model at a point that need not
    be minimal, D5's path), else ``from_point`` (which requires a minimal point, D5). The backend geometry of one of
    :py:mod:`t3toolbox.uniform` holds no masks: its points are :py:func:`backend_point`.'''
    match_types(backend_geometry, {**locals(), 'x': _arrays_of(x)})
    _require_geometry(geometry, x)
    sharing = _sharing_of(geometry)
    if _takes_pairs(geometry):
        return (bgeo.UT3ManifoldGeometryOps if _is_manifold(geometry) else bgeo.UT3CorewiseGeometryOps)(tuple(x[0].shape)).with_sharing(sharing)
    if isinstance(x, t3.TuckerTensorTrain):
        return ragged_backend_geometry(geometry, x.shape)
    if _is_manifold(geometry):
        if frame_data is not None:
            return bgeo.UniformManifoldGeometryOps.from_frame(frame_data, x.masks.data, sharing)
        return bgeo.UniformManifoldGeometryOps.from_point(x.data, sharing)
    return bgeo.UniformCorewiseGeometryOps.from_point(x.data, sharing)


def backend_point(
        x: Any,  # a point, a pair with its masks written out
) -> Tuple:      # its cores (B, G), or of a pair (cores, masks)
    '''The point as a backend optimizer takes it.'''
    return (x[0].supercores, x[1].data) if isinstance(x, tuple) else (x.data[0], x.data[1])


def _tied(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the last with its masks, (x, masks)
) -> Union[
    t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
]:  # x's class, its Tucker factors tied
    '''``x`` with its Tucker factors tied by the geometry's sharing (a shared geometry's base point is on the shared
    set; :py:meth:`~t3toolbox.manifold.SharedManifoldGeometry.base_point`); ``x`` itself otherwise.'''
    sharing = _sharing_of(geometry)
    if sharing is None:
        return x
    if isinstance(x, tuple):
        return ut3_apart_manifold._tied_t3(geometry, *x, '%s.base_point' % type(geometry).__name__)
    import t3toolbox.backend.algebra.sharing as backend_sharing
    backend_sharing.validate_sharing(sharing, x.shape)              # structural validation
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        return ut3.UniformTuckerTensorTrain(*backend_sharing.ut3_tie_tucker_factors(x.supercores, x.shape, x.masks.data, sharing), x.shape, x.masks)
    return t3.TuckerTensorTrain(backend_sharing.tucker_tie_factors(x.tucker_cores, sharing), x.tt_cores)


def _width_note(
        batch:  Any,  # what the caller gave as a batch
        x:      Any,  # and as a point
) -> Dict[str, str]:  # the way out, where a batch is packed to another width than the point's
    sample, x = getattr(batch, 'sample', None), _arrays_of(x)
    if isinstance(x, (ut3_apart.UT3Supercores, ut3.UniformTuckerTensorTrain)) and isinstance(sample, ut3.PackedVectors) and sample.N != x.N \
            and sample.mode_sizes == tuple(x.shape):
        return {'batch': 'The batch is packed to N = %d, where the point is padded to N = %d; pack its ragged form with '
                         'batch.pack(N=%d).' % (sample.N, x.N, x.N)}
    return {}


def prepare_batch(
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the last with its masks, (x, masks)
        who: str,  # the entry, for the messages: 'local_model', 'newton_cg, the validation batch', ...
) -> Union[fb.ProbeBatch, fb.ApplyBatch, fb.EntriesBatch]:  # batch.data
    '''A batch where it meets a point (private to the frontend; :py:func:`local_model`, the optimizers, a validation
    batch and each batch a user's draw returns share it): its mode sizes and its ``C`` axes fit the point (the types),
    and it is in the point's form, packed to the same width. Returns the backend batch, ``batch.data``.'''
    match_types(prepare_batch, {**locals(), 'x': _arrays_of(x)}, who=who, given=fb._jets_given(batch), first=('x',), notes=_width_note(batch, x))
    if isinstance(x, t3.TuckerTensorTrain):
        if batch._is_packed:
            raise TypeError('%s: a TuckerTensorTrain takes a ragged batch, and this one is packed (for a '
                            'UniformTuckerTensorTrain): batch.unpack() is the ragged batch' % who)
    elif not batch._is_packed:
        raise TypeError('%s: a %s takes a packed batch, and this one is ragged: pack it once '
                        'with batch.pack(N=%d)' % (who, type(_arrays_of(x)).__name__, _arrays_of(x).N))
    return batch.data


def _given_start(
        start: Union[
            bvf.T3BasePoint, ubv.UT3BasePoint, ut3_apart.UT3BasePointSupercores
        ],  # of x's layer: checked here
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the point it must be; the last with its masks, (x, masks)
        who: str,
) -> Tuple[
    Union[bvf.T3Frame, ubv.UT3Frame, ut3_apart.UT3FrameSupercores],  # the frame object
    Tuple[
        Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ],  # its point's centers; uniform: two supercores
]:
    '''A given start, a base point of ``x``'s layer: its type checked (structural), and its frame and centers.'''
    if isinstance(x, tuple):
        if not (isinstance(start, tuple) and len(start) == 2 and isinstance(start[0], ut3_apart.UT3BasePointSupercores)
                and isinstance(start[1], (ut3_apart.UT3FrameMasks, type(None)))):
            raise TypeError('%s: a given start for a point (x, masks) is the pair of a UT3BasePointSupercores and the UT3FrameMasks of its frame (e.g. '
                            'ut3.MANIFOLD.base_point(x, masks)), got %s'
                            % (who, 'a tuple of %s' % ', '.join(type(part).__name__ for part in start) if isinstance(start, tuple) else type(start).__name__))
        p, masks = start
        return (p.frame, ut3_apart_tangents._given(p.frame, masks)), p.centers
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        if not isinstance(start, ubv.UT3BasePoint):
            raise TypeError('%s: a given start for a UniformTuckerTensorTrain is a UT3BasePoint (e.g. '
                            'MANIFOLD.base_point(x)), got %s' % (who, type(start).__name__))
        return start.frame, start.centers
    if not isinstance(start, bvf.T3BasePoint):
        raise TypeError('%s: a given start for a TuckerTensorTrain is a T3BasePoint (e.g. MANIFOLD.base_point(x)), '
                        'got %s' % (who, type(start).__name__))
    return start.frame, start.centers


def _matched_frame_masks(
        frame:  ut3_apart.UT3FrameSupercores,
        masks:  ut3_apart.UT3FrameMasks,
        who:    str,
) -> None:
    match_types(_matched_frame_masks, locals(), who=who)


def frame_data_of(
        frame: Any,  # a frame, or a corewise point; or the pair of one and its masks
) -> Tuple:          # as the backend takes it
    return (*frame[0].supercores, frame[0].shape, frame[1].data) if isinstance(frame, tuple) else frame.data


def check_given_base_point(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry
        ],  # a corewise one has no frame of its own
        frame: Union[
            bvf.T3Frame, ubv.UT3Frame, ut3_apart.UT3FrameSupercores
        ],  # the caller's; the last with its masks, (frame, masks)
        centers: Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],  # its point's centers; uniform: two supercores
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the point (frame, centers) must be; the last with its masks, (x, masks)
        who: str,  # the caller, for the messages
) -> None:
    '''Safe mode: a base point the caller supplies is checked once, numerically: that the frame is orthonormal
    and the base point consistent (within ``safety.effective_rtol``, so a float32 frame passes: the centers'
    :py:attr:`~t3toolbox.tangent_vectors.T3BasePoint.consistency_residual`), that the
    point's cores (``fv_point_cores``) represent ``x``, and on a shared geometry that the frame's down cores are tied
    under the geometry's sharing. Skipped in unsafe mode and under a jax trace. Before them, always, the parse of the
    frame, the centers and the point against one another (structural: a frame of other mode sizes, or of another
    stack, is not a frame of ``x``); and on the uniform layer that the boundary legs of the frame have the real slots of
    ``x``'s, slot by slot.'''
    match_types(check_given_base_point, {**locals(), 'frame': _arrays_of(frame), 'x': _arrays_of(x)}, who=who)
    pair, uniform = isinstance(x, tuple), not isinstance(x, t3.TuckerTensorTrain)
    if pair:
        _matched_frame_masks(*frame, who)
        if safety.checks_active(*frame[0].supercores):   # on the host: on jax each small step of the check would be compiled
            frame, x = ((arrays.to_numpy(), masks.to_numpy()) for arrays, masks in (frame, x))
            centers = common.tree_to_numpy(tuple(centers))
    data = frame_data_of(frame)
    if uniform:
        (_, _, left, right), (_, bonds) = data[5], (x[1] if pair else x.masks).data
        for name, leg, side, end in (('left[0]', left[0], 'left', bonds[0]), ('right[d]', right[-1], 'right', bonds[-1])):
            ut3_masking.ut3_require_same_slots(leg, end, "%s of the base point's frame" % name, 'the %s leg of the point' % side, who)
    arrays = data[:4] if uniform else data[0]
    if not safety.checks_active(*arrays):
        return
    if pair:
        base = (ut3_apart.UT3Supercores(*ufv_operations.ufv_point_cores(data[:4], centers), data[4]), ut3_apart.UT3Masks(*ufv_masking.ufv_point_cores_masks(data[5])))
        error, norm = ufv_operations.ufv_centers_consistency_residual(data[:4], centers, data[4], data[5])
    elif uniform:
        base = ut3._from_cores_and_masks(ufv_operations.ufv_point_cores(data[:4], centers), data[4], ufv_masking.ufv_point_cores_masks(data[5]))
        error, norm = ufv_operations.ufv_centers_consistency_residual(data[:4], centers, data[4], data[5])
    else:
        base = t3.TuckerTensorTrain(*fv_operations.fv_point_cores(data, centers))
        error, norm = fv_operations.fv_centers_consistency_residual(data, centers)
    rtol = safety.effective_rtol(*arrays)
    safety.require(bool(np.all(ut3_apart.frame_is_orthogonal(*frame, atol=rtol) if pair else frame.is_orthogonal(atol=rtol))),
                   '%s: the frame is not orthonormal' % who)
    safety.require(bool(np.all(np.asarray(error) <= rtol * np.asarray(norm))),
                   '%s: the base point is not consistent (its frame and centers do not describe one point; '
                   'consistency_residual above %.1e times its norm)' % (who, rtol))
    sharing = _sharing_of(geometry)
    if sharing is not None:
        safety.require(bool(np.all(ut3_apart.has_shared_tucker_factors(*base, sharing, rtol=rtol) if pair else
                                   base.has_shared_tucker_factors(sharing, rtol=rtol))),
                       '%s: the frame\'s down cores are not tied under the geometry\'s sharing %r (a shared '
                       'geometry\'s frame is the frame of a tied point)' % (who, tuple(sharing)))
    safety.require(bool(np.all(ut3_apart.allclose(base[0], x[0], base[1], x[1]) if pair else base.allclose(x))),
                   '%s: the frame does not represent the point' % who)


def _minimal(
        x: Annotated[
            Union[t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores],
            Spec(properties='tied if sharing', limitations='squashed')
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # the geometry's sharing labels; None = unshared
) -> Union[
    Annotated[
        t3.TuckerTensorTrain,
        Spec(properties='minimal ranks, squashed, tied if sharing'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
    ],
    Annotated[
        ut3.UniformTuckerTensorTrain,
        Spec(properties='minimal ranks, squashed, prefix masks, tied if sharing'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
    ut3_apart.UT3Supercores,  # with its masks: a pair
]:  # the same tensor at minimal ranks, of x's class
    '''``x`` reduced to minimal ranks by the fitting layer's reduction
    (:py:func:`~t3toolbox.backend.optimization.fitting.ragged_minimal`,
    :py:func:`~t3toolbox.backend.optimization.fitting.uniform_minimal`); ``x`` itself when already minimal. The padded widths stay.'''
    if isinstance(x, tuple):
        data = (*backend_point(x)[0], x[0].shape, x[1].data)
        minimal = fb.uniform_minimal(data, sharing)
        return x if minimal is data else (ut3_apart.UT3Supercores(*minimal[:3]), ut3_apart.UT3Masks(*minimal[3]))
    if isinstance(x, ut3.UniformTuckerTensorTrain):
        data = fb.uniform_minimal(x.data, sharing)
        return x if data is x.data else ubv._ut3_from_data(data)
    data = fb.ragged_minimal(x.data, sharing)
    return x if data is x.data else t3.TuckerTensorTrain(*data)


def _require_closed(
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the last with its masks, (x, masks)
        who: str,  # the function and its argument, for the message
) -> None:
    """A fit works at boundary legs of size 1, a limitation; a wide leg is refused, not closed."""
    if isinstance(x, tuple):
        bgeo._require_closed_legs(x[1].data, who)
        return
    left, right = (int(np.max(x.tt_ranks[k], initial=0)) for k in (0, -1))
    bgeo._require_boundary_legs_of_size_one(left, right, who)


def prepare_fit(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x0: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the last with its masks, (x, masks)
        who: str,  # the optimizer, for the messages

        start_base_point: Optional[
            Union[
                Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(limitations='squashed')],
                ut3_apart.UT3BasePointSupercores,  # with the frame's masks: a pair
            ]
        ] = None,  # manifold only: x0, reduced, as a base point of its layer
) -> Tuple[
    bgeo.GeometryOps,  # the backend geometry
    Union[
        Annotated[
            t3.TuckerTensorTrain,
            Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')
        ],
        Annotated[
            ut3.UniformTuckerTensorTrain,
            Spec(name='tucker_supercore',       shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
            Spec(name='tt_supercore',           shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+C+(m,)',   value='mm'),
            Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
        ],
        ut3_apart.UT3Supercores,  # with its masks: a pair
    ],  # x0, tied if the geometry is shared, and on a manifold geometry reduced: at minimal ranks, squashed, with prefix
        #   masks. m[i] <= n[i], q[i] <= r[i]
    Union[fb.ProbeBatch, fb.ApplyBatch, fb.EntriesBatch],  # batch.data
    Optional[
        Tuple[Union[bvf.T3Frame, ubv.UT3Frame, ut3_apart.UT3FrameSupercores], Tuple[RaggedOrUniform, RaggedOrUniform]]
    ],  # start_base_point's (frame, centers), checked: the frame orthonormal, tied if the geometry is shared; or None
]:
    '''The frontend's work before a backend optimizer, in one place: the batch's form, mode sizes and ``N`` against
    ``x0`` and its check (structural, before any work: :py:func:`prepare_batch`), ``x0``'s factors tied on a shared
    geometry, its reduction to minimal ranks on a manifold geometry (which keeps the padded width ``N``;
    :py:func:`~t3toolbox.backend.optimization.fitting.ragged_minimal` and its uniform twin), the backend geometry,
    and a given start checked against the reduced ``x0`` (:py:func:`check_given_base_point`). A corewise geometry
    keeps the cores it was given. The backend takes the reduced ``x0`` as :py:func:`backend_point`: the ragged cores,
    the bare supercore pair, or of a pair ``(x, masks)`` the supercores and the masks. The optimizers call it; :py:func:`local_model`, which keeps the user's point, does not.'''
    bbatch = prepare_batch(batch, x0, who)           # the types of the batch and the point
    x0 = _with_masks(x0, '%s: x0' % who)
    _require_geometry(geometry, x0)
    sharing = _sharing_of(geometry)
    x0 = _tied(geometry, x0)                         # a shared geometry's base point (tied x0: a fixed point)
    manifold = _is_manifold(geometry)
    _require_closed(x0, '%s: x0' % who)
    if manifold:                                     # the manifold: x0 at minimal ranks, the same tensor
        x0 = _minimal(x0, sharing)
    start = None
    if start_base_point is not None:
        if not manifold:
            raise ValueError('%s: start_base_point needs a manifold geometry (MANIFOLD, or shared(MANIFOLD, ...))' % who)
        frame, centers = _given_start(start_base_point, x0, '%s: start_base_point' % who)
        check_given_base_point(geometry, frame, centers, x0, '%s: start_base_point' % who)
        start = (frame, centers)
    return backend_geometry(geometry, x0), x0, bbatch, start


def local_model(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # squashed: a limitation; the last with its masks, (x, masks)

        regularizer:        Optional[Regularizer] = None,
        hessian:            str = 'gauss_newton',                                                     # or 'exact'
        curvature_damping:  Optional[Annotated[Union[NDArray, float], Spec(shape='() | C')]] = None,  # exact only; None: the default
        base_point: Optional[
            Union[Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(limitations='squashed')], ut3_apart.UT3BasePointSupercores]
        ] = None,  # manifold only: x as one; the last with the masks of its frame, (p, masks)
        misfit_scale: Optional[Annotated[Union[NDArray, float], Spec(shape='()')]] = None,  # gamma: gamma misfit + rho; None: 1
        plan: Optional[Plan] = None,  # how the engine runs, for memory and time; None = Plan()
) -> LocalModel:  # tangents in and out
    '''The local model of the least-squares fit on ``batch`` at ``x`` through ``geometry`` (:py:class:`LocalModel`).

    A uniform point of :py:mod:`t3toolbox.uniform` is given as the pair ``(x, masks)`` with a geometry of that package, and a packed batch:
    ``local_model(ut3.MANIFOLD, batch.pack(), (x, masks))``. Its ``frame`` and ``base_point`` are pairs with the masks of the frame, through which
    its vectors and covectors are read. Inside ``jax.jit`` the masks may be traced.

    It takes the batch in the point's form (ragged for a ragged ``x``, packed with ``batch.pack(N=x.N)`` for a uniform
    one), of its mode sizes and stack: a structural check, before any work. In safe
    mode checks a start the caller gives as ``base_point=`` (``x`` as a base point of its layer,
    :py:class:`~t3toolbox.tangent_vectors.T3BasePoint` or
    :py:class:`~t3toolbox.uniform_tangent_vectors.UT3BasePoint`) (:py:func:`check_given_base_point`: orthonormal,
    consistent, tied on a shared
    geometry, representing ``x``; and in every mode, on the uniform layer, that its boundary legs have the real slots of
    ``x``'s), then calls the backend
    :py:func:`~t3toolbox.backend.optimization.fitting.local_model`. The model keeps the user's point: no reduction to
    minimal ranks (the tangents the user builds live at its frame). A shared geometry ties ``x``'s factors first, as
    its ``frame`` does. A uniform manifold model is built from the frame (``from_frame``), so a non-minimal ``x``
    works (D5). ``base_point=`` is for a manifold geometry; on a corewise one the base point is the point itself, and
    a given one raises (structural). On a corewise geometry, ``model.objective_value`` and
    ``model.gradient.coordinates`` (the partial derivatives with respect to the cores), flattened by
    ``model.gradient.to_vector()`` in the layout of ``x.to_vector()``, are what an external optimizer needs (on a
    shared geometry, ``geometry.riesz(model.gradient)``, each group's mean). ``misfit_scale``, ``gamma``, makes it the
    model of ``gamma * misfit + rho``: a stochastic optimizer's estimate of the full batch's misfit from a drawn one
    (:py:func:`~t3toolbox.backend.optimization.fitting.local_model`); ``None`` is 1. ``plan`` (:py:class:`Plan`) says how
    the engine runs the model's queries, and what the model holds.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(1)
    >>> target, x = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww, pp = ([np.random.randn(30, N) for N in (4, 5, 6)] for _ in range(2))
    >>> jet = fitting.affine_jet(ww, pp)                       # the lines ww + s pp
    >>> batch = fitting.ProbeBatch((1,), jet, target.probe(jet, (1,)))
    >>> model = fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact')
    >>> p = t3m.MANIFOLD.randn(model.frame)
    >>> bool(np.isclose(float(model.quadratic(p)), float(model.gn_quadratic(p) + model.curvature_quadratic(p))))
    True

    A bad batch raises before any work:

    >>> bad = fitting.ProbeBatch((1,), ww, batch.y)       # the points, not their lines
    >>> fitting.local_model(t3m.MANIFOLD, bad, x)   # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
    ValueError: ...
    '''
    match_types(local_model, {**locals(), 'x': _arrays_of(x), 'base_point': _arrays_of(base_point)}, given=fb._jets_given(batch), first=('x',),
                notes={**_width_note(batch, x), 'base_point': bgeo._CLOSE_FIRST})
    x = _with_masks(x, 'local_model: x')
    _require_geometry(geometry, x)
    uniform, manifold = isinstance(x, ut3.UniformTuckerTensorTrain), _is_manifold(geometry)
    if base_point is not None and not manifold:
        raise ValueError('local_model: base_point= needs a manifold geometry (MANIFOLD, or shared(MANIFOLD, ...)); on '
                         'a corewise geometry the base point is the point itself: pass base_point=None')
    frame = frame_data = centers = None
    if base_point is not None:                                           # the caller's start: its frame and centers
        if isinstance(x, tuple):                                         # of a pair the types have not seen the masks
            _require_closed(x, 'local_model: x')
        frame, centers = _given_start(base_point, x, 'local_model')
        check_given_base_point(geometry, frame, centers, x, 'local_model')
        frame_data = frame_data_of(frame)
    else:
        x = _tied(geometry, x)
        _require_closed(x, 'local_model: x')
    bbatch = prepare_batch(batch, x, 'local_model')
    if frame is None and uniform and manifold:                           # the geometry from the frame
        stores, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(x.supercores, x.shape, x.masks.data)
        frame_data = (*stores, x.shape, frame_masks)
    geom = backend_geometry(geometry, x, frame_data if uniform and manifold else None)
    bmodel = fb.local_model(geom, bbatch, backend_point(x), regularizer, hessian, curvature_damping,
                            base_point=None if frame_data is None else (frame_data, centers), misfit_scale=misfit_scale,
                            plan=plan)
    model = LocalModel(geometry, bmodel)
    if base_point is not None:               # the caller's base point, carried: seed the cached properties with it
        model.__dict__['_frame'] = frame
        model.__dict__['base_point'] = base_point
    elif not manifold:                       # corewise: the base point is the point, the caller's (tied) object
        model.__dict__['_frame'] = x
    return model


def recomputed_names(
        model: LocalModel,  # its geometry, batch, point and Hessian mode, and what it holds
) -> Dict[str, int]:        # name -> the numbers it would hold per sample, in the order they are computed
    '''The variables that every Hessian product of ``model`` computes again although they do not depend on the direction, each
    with the numbers it would hold per sample: what to add to a plan's ``hold`` (:py:class:`Plan`) where there is memory for it.
    The backend's :py:func:`~t3toolbox.backend.optimization.fitting.recomputed_names`, of the frontend model.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> batch = fitting.ApplyBatch((), [np.random.randn(20, N) for N in x.shape], np.random.randn(20))
    >>> print(fitting.recomputed_names(fitting.local_model(t3m.MANIFOLD, batch, x)))
    {}
    >>> print(fitting.recomputed_names(fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact')))
    {'w_tilde': 1, 'nu_L_tilde': 5}
    '''
    return fb.recomputed_names(model.backend)


def plan_within(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x0: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the start of the fit; the last with its masks, (x, masks)
        memory:       Union[int, float],                    # bytes, for the batch and the fit
        regularizer:  Optional[Regularizer] = None,
        hessian:      str = 'gauss_newton',                 # or 'exact' or 'switch' (case-insensitive): newton_cg's
        plan:         Optional[Plan] = None,                # where to start: its hold list, and the settings to keep; None = Plan()
        enough:       Optional[Union[int, float]] = 4e9,    # bytes of working memory past which B does not grow; None: no end
) -> Tuple[
    Plan,             # the plan
    Optional[int],    # B: fit batch.chunked(B); None: fit the batch as it is
    Dict[str, int],   # the memory it predicts, in bytes
]:
    '''A plan, and a chunk size ``B``, for a fit within ``memory`` bytes: a hold list, and as many samples at a time as fit, with no
    fit run and the batch unchanged. Fit ``batch.chunked(B)`` with the plan, or the batch as it is where ``B`` is ``None``. The backend's
    :py:func:`~t3toolbox.backend.optimization.fitting.plan_within`, whose docstring says how it chooses and what the account counts,
    for an optimizer's arguments. The arrays decide what is measured: for a fit with ``use_jit=True`` pass jax arrays
    (``x0.to_jax()``, and a batch made of them).

    It plans for one device, a limitation: a ``plan`` with a ``mesh`` raises. For several, call it without the mesh on one device's share
    of the batch and that device's memory, then put the mesh on the plan returned; the number of chunks must be a multiple of the
    number of devices.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> import t3toolbox.optimizers as optimizers
    >>> np.random.seed(0)
    >>> target, x0 = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww = [np.random.randn(100000, N) for N in target.shape]
    >>> batch = fitting.ApplyBatch((), ww, target.apply(ww))                    # 13 MB
    >>> plan, B, account = fitting.plan_within(t3m.MANIFOLD, batch, x0, memory=40e6)
    >>> print(B < 100000, sorted(account))
    True ['batch', 'held', 'hold_given_up', 'total', 'working']
    >>> x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch.chunked(B), x0, plan=plan, max_newton=2)
    '''
    match_types(plan_within, {**locals(), 'x0': _arrays_of(x0)}, given=fb._jets_given(batch), first=('x0',), notes=_width_note(batch, x0))
    geom, x0, bbatch, _ = prepare_fit(geometry, batch, x0, 'plan_within')
    return fb.plan_within(geom, bbatch, backend_point(x0), memory, regularizer, hessian, plan, enough)


def measured_plan(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry, t3m.CorewiseGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry, ut3_apart.UT3CorewiseGeometry
        ],
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x0: Union[
            t3.TuckerTensorTrain, ut3.UniformTuckerTensorTrain, ut3_apart.UT3Supercores
        ],  # the start of the fit; the last with its masks, (x, masks)
        memory:       Union[int, float],                    # bytes, for the batch and the fit
        regularizer:  Optional[Regularizer] = None,
        hessian:      str = 'gauss_newton',                 # or 'exact' or 'switch' (case-insensitive): newton_cg's
        plan:         Optional[Plan] = None,                # where to start, as plan_within's; None = Plan()
        pairs:        bool = True,                          # try which two operands each step contracts first: most of the search's time
        margin:       float = 0.03,                         # a change is kept if it saves more than this fraction of the time
        repeats:      int = 5,                              # the timed products, of which the median counts
) -> Tuple[
    Plan,                  # the plan
    Optional[int],         # B: fit batch.chunked(B); None: fit the batch as it is
    List[Dict[str, Any]],  # what was timed, a row each: 'setting', 'value', 'seconds', 'memory', 'kept'
]:
    '''A plan, and a chunk size ``B``, for a fit within ``memory`` bytes, chosen by timing: from :py:func:`plan_within`'s answer, other
    chunk sizes and settings that fit are tried one at a time on the fit's own Hessian product, and the fastest kept. Use them as
    :py:func:`plan_within`'s. The backend's :py:func:`~t3toolbox.backend.optimization.fitting.measured_plan`, whose docstring says what is
    tried and timed and what it costs, for an optimizer's arguments. Most fits do not need it, and it can take many minutes: the search over
    pairs is the slow part, and ``pairs=False`` skips it. The arrays decide what is measured: for a fit with ``use_jit=True`` pass
    a jax start (``x0.to_jax()``).

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.fitting as fitting
    >>> import t3toolbox.optimizers as optimizers
    >>> np.random.seed(0)
    >>> target, x0 = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> ww = [np.random.randn(1000, N) for N in target.shape]
    >>> batch = fitting.ApplyBatch((), ww, target.apply(ww))
    >>> plan, B, table = fitting.measured_plan(t3m.MANIFOLD, batch, x0, memory=40e6, pairs=False)
    >>> print([(row['setting'], row['value']) for row in table], sorted(table[0]))
    [('start', None), ('chunk', 256), ('chunk', 512)] ['kept', 'memory', 'seconds', 'setting', 'value']
    >>> x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch if B is None else batch.chunked(B), x0, plan=plan, max_newton=2)
    '''
    match_types(measured_plan, {**locals(), 'x0': _arrays_of(x0)}, given=fb._jets_given(batch), first=('x0',), notes=_width_note(batch, x0))
    geom, x0, bbatch, _ = prepare_fit(geometry, batch, x0, 'measured_plan')
    return fb.measured_plan(geom, bbatch, backend_point(x0), memory, regularizer, hessian, plan, pairs, margin, repeats)


def _require_tied_pair(
        x:        ut3_apart.UT3Supercores,
        masks:    ut3_apart.UT3Masks,
        sharing:  Optional[Sequence],
) -> None:
    """Safe mode: the old point of an augmented start is tied under the geometry's sharing."""
    if sharing is not None:
        safety._require_tied(x, sharing, 'augmented_start', 'x_old', masks.data)


def _start_data(
        x:        Tuple[Any, Any],  # a pair, its masks on the host
        use_jit:  bool,
) -> Tuple:  # as the backend's augmented_start takes it; under use_jit the masks on jax, so that they are data of the programs
    (cores, masks), shape = backend_point(x), x[0].shape
    return (*cores, shape, common.tree_to_jax(masks) if use_jit and common.jax_available else masks)


def augmented_start(
        geometry: Union[
            t3m.ManifoldGeometry, t3m.SharedManifoldGeometry,
            ut3_apart.UT3ManifoldGeometry, ut3_apart.UT3SharedManifoldGeometry
        ],

        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],  # in x_old's form
        x_old: Union[
            Annotated[
                t3.TuckerTensorTrain,
                Spec(properties='tied if sharing'),
                Spec(name='tucker_cores', len='d', elm_shape='(old_n[i], N[i])'),
                Spec(name='tt_cores',     len='d', elm_shape='(old_r[i], old_n[i], old_r[i+1])')
            ],
            Annotated[
                ut3.UniformTuckerTensorTrain,
                Spec(properties='tied if sharing'),
                Spec(name='tucker_supercore',       shape='(d,)+(old_n, N)',            real='(mold_n[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+(old_r, old_n, old_r)', real='(mold_r[i], mold_n[i], mold_r[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='bool', shape='(d,)+(old_n,)',   value='mold_n'),
                Spec(name='masks.tt_edge_mask',     tags='bool', shape='(d+1,)+(old_r,)', value='mold_r')
            ],
            Annotated[
                ut3_apart.UT3Supercores,
                Spec(name='tucker_supercore', shape='(d,)+(old_n, N)',            real='(mold_n[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+(old_r, old_n, old_r)', real='(mold_r[i], mold_n[i], mold_r[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],  # with its masks, tied if sharing: a pair
        ],  # the old point; rank 0 = the zero tensor; no stack: a limitation
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1

        oversampling:        int   = ALIGN_OVERSAMPLING,          # as tangent_vectors.fv_aligned_augmented_frame
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,

        plan: Optional[Plan] = None,  # how the engine runs, for memory and time; None = Plan()
) -> Tuple[
    Union[
        Annotated[Union[bvf.T3BasePoint, ubv.UT3BasePoint], Spec(properties='orthonormal frame, squashed')],
        ut3_apart.UT3BasePointSupercores,  # with the masks of its frame: a pair
    ],  # x_old at the target ranks, at a frame aligned with the misfit gradient; tied if the geometry is shared
    Tuple[float, ...],  # the movement of each pass
    float,              # the seconds of the alignment, to a synchronized end
]:
    """The start of a fit continued at higher ranks: ``x_old`` at the target ranks, as a base point whose new
    directions are aligned with the misfit gradient on ``batch``. Pass it to
    :py:func:`~t3toolbox.optimizers.newton_cg` as ``start_base_point``, with its point ``start.to_t3()`` (uniform:
    ``start.to_ut3()``) as ``x0``.

    At a zero-padded rank increase any completion of ``x_old``'s frame represents the same point, but the first Newton
    step depends on it. The alignment (:py:func:`~t3toolbox.tangent_vectors.fv_aligned_augmented_frame`, its uniform twin
    on the uniform layer) takes the misfit gradient as its hint, evaluated at each pass's own frame; the options are
    the alignment's, and ``max_passes=0`` is the hint-free augmented start. ``x_old`` is reduced to minimal ranks first;
    a structurally zero ``x_old`` (any Tucker or interior TT rank 0) is the zero tensor. A uniform start keeps the
    padded widths of ``x_old``, and a target rank above them raises ``ValueError``: widen it first,
    ``x_old.widened(n=, r=)``. Of a pair ``(x_old, masks)`` the start is the pair of a
    :py:class:`~t3toolbox.uniform.tangent_vectors.UT3BasePointSupercores` and the masks of its frame, and its point
    ``ut3.base_point_to_ut3(*start)``; with ``use_jit=True`` one compiled alignment serves every set of ranks. In safe mode, on a shared
    geometry ``x_old``'s factors must be tied. The movements and the seconds are there to tune the alignment against
    the fit (``tol``, ``max_passes``) or to decide to go without it. User guide: :doc:`/aligned_augmented_frame`.

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.optimizers as optimizers
    >>> import t3toolbox.fitting as fitting
    >>> np.random.seed(0)
    >>> shape = (5, 6, 5)
    >>> ww = [np.random.randn(80, n) for n in shape]
    >>> data = t3.TuckerTensorTrain.randn(shape, (3, 4, 3), (1, 3, 3, 1)).probe(ww)
    >>> batch = fitting.ProbeBatch((), ww, data)
    >>> x_old, _ = optimizers.newton_cg(t3m.MANIFOLD, batch,
    ...                                 t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)), max_newton=5)
    >>> start, movements, seconds = fitting.augmented_start(t3m.MANIFOLD, batch, x_old, (3, 4, 3), (1, 3, 3, 1))
    >>> start.frame.down_ranks, bool(start.to_t3().allclose(x_old)), len(movements) <= 10
    ((3, 4, 3), True, True)
    >>> x, stats = optimizers.newton_cg(t3m.MANIFOLD, batch, start.to_t3(), start_base_point=start)
    """
    match_types(augmented_start, {**locals(), 'x_old': _arrays_of(x_old)}, given=fb._jets_given(batch), first=('x_old',),
                notes={'x_old': 'It takes no stack: the alignment stops on a tolerance, so each element needs its own '
                                'number of passes. Start the elements one at a time.'})
    x_old = _with_masks(x_old, 'augmented_start: x_old')
    _require_geometry(geometry, x_old)
    if not _is_manifold(geometry):
        raise ValueError('augmented_start: an augmented start needs a manifold geometry (MANIFOLD, or shared(MANIFOLD, ...))')
    bbatch = prepare_batch(batch, x_old, 'augmented_start')
    sharing = _sharing_of(geometry)
    uniform, pair = isinstance(x_old, ut3.UniformTuckerTensorTrain), isinstance(x_old, tuple)
    tucker, tt = (np.asarray(ranks_) for ranks_ in ((x_old[1] if pair else x_old).tucker_ranks, (x_old[1] if pair else x_old).tt_ranks))
    if not (np.any(tucker == 0) or np.any(tt[1:-1] == 0)):          # the zero tensor as it is (a reduction breaks at
        if pair:                                                    #   rank 0)
            _require_tied_pair(*x_old, sharing)
        else:
            safety.check_numerical_properties(augmented_start, locals(), sharing=sharing)
        x_old = _minimal(x_old, sharing)
    tucker_ranks, tt_ranks = ranks.manifold_ranks(_arrays_of(x_old).shape, tuple(tucker_ranks), tuple(tt_ranks), sharing, 'augmented_start')
    (frame, centers), movements, seconds = fb.augmented_start(
        bbatch, _start_data(x_old, use_jit) if pair else x_old.data, tucker_ranks, tt_ranks, sharing=sharing, oversampling=oversampling,
        oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol, alternate=alternate, seed=seed,
        use_jit=use_jit, plan=plan)
    if pair:
        stores, frame_shape, frame_masks = frame[:4], frame[4], frame[5]
        return (ut3_apart.UT3BasePointSupercores(ut3_apart.UT3FrameSupercores(*stores, frame_shape), centers), ut3_apart.UT3FrameMasks(*frame_masks)), \
            movements, seconds
    if uniform:
        return ubv.UT3BasePoint(ubv._frame_of(frame), centers), movements, seconds
    return bvf.T3BasePoint(bvf.T3Frame(*frame), centers), movements, seconds


if jax_available:
    import jax

    # Register LocalModel as a jax pytree: the backend model is the one child (a registered pytree: its data are
    # leaves, its geometry and regularizer aux, value-hashed), the frontend geometry the aux. The frontend
    # frame is derived from the backend frame, so a model crossing a jit boundary does not recompile when the
    # frame changes (a caller's base point given to local_model is carried only by the eager model; rebuilt, it is derived).
    jax.tree_util.register_pytree_node(
        LocalModel,
        lambda m: ((m.backend,), m.geometry),
        lambda geometry, children: LocalModel(geometry, children[0]))
    for _cls in (ProbeBatch, ApplyBatch, EntriesBatch):        # a PackedVectors member is a node of its own
        fb._register_batch(_cls)
