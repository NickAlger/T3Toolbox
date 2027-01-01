'''The least-squares fit: its data (the batch), the engine's variables on it (:py:func:`fit_variables`), the model at a point that the optimizers drive
(:py:class:`LocalModel`, :py:func:`local_model`, :py:func:`point_objective`), how the engine runs it (:py:class:`Plan`), the default draw and the reduction of a
start to minimal ranks (:py:func:`ragged_minimal`, :py:func:`uniform_minimal`).

A fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` the residual of a sampling kind (probe, apply or entries) at
a jet shape ``order``, and ``M`` the batch's data metric. :py:class:`ProbeBatch`, :py:class:`ApplyBatch` and
:py:class:`EntriesBatch` hold the measurements: their
kind and jet shape (static), the sample, ``y`` and the weights; it checks itself
against a model, draws from itself, counts its samples and applies its data metric. :py:func:`fit_variables`
answers what an optimizer asks at a frame or a corewise point (``f``, ``g``, ``Jp``, ``JtJp``, ``Kp``, the block sums,
...) on a batch, through one call of the engine
:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`. What it returns is ``Jp = 𝒥p``
(in ``Y*``), and the covectors ``g = 𝒥ᵀ(M r)`` and ``JtJp = 𝒥ᵀ M 𝒥p`` (in ``T*``), with ``𝒥`` the Jacobian of
``z`` at the frame and ``M`` the batch's data metric. The geometry (manifold or corewise,
:py:mod:`t3toolbox.backend.optimization.geometry`) is the other half of a fit: it supplies the Riesz map ``T* -> T``
(``geometry.riesz``: the orthogonal projection onto the gauged coordinates on the manifold; on the corewise geometry
the identity, or the per-group mean of tied factors), which turns a covector into a direction;
:py:mod:`t3toolbox.backend.optimization.optimizers` composes the two.
'''

import math
import numbers
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Dict, List, Literal, Mapping, Optional, Sequence, Tuple, Union

import dataclasses as dc
import functools as ft
import gc
import time
import tracemalloc

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.sampling.sampling_variables as sampling_variables
import t3toolbox.backend.sampling.jets as jets
import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import _rebuilt
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.augmented_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                                     ALIGN_TOL)
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.t3_svd as t3_svd
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
from t3toolbox.backend.optimization.regularization import Regularizer, require_regularizer

if jax_available:
    import jax

__all__ = [
    'fit_variables',
    'ProbeBatch',
    'ApplyBatch',
    'EntriesBatch',
    'Plan',
    'LocalModel',
    'CurvatureState',
    'local_model',
    'recomputed_names',
    'plan_within',
    'measured_plan',
    'point_objective',
    'flat_draw',
    'ragged_minimal',
    'uniform_minimal',
    'augmented_start',
]


# --------------------------------------------------------------------------------------------------
# The flat draw over the sample stack W: flatten W's axes into one and gather the drawn positions. The
# batch's `take` uses it for the sample and for y, wherever W sits in the array. A USER-supplied draw bypasses it entirely.
# --------------------------------------------------------------------------------------------------
def _flat_gather(
        arr:      Annotated[NDArray, Spec(shape='before+W+after')],
        w_start:  int,                                                 # axis where W begins
        n_w:      int,                                                 # number of W axes (flattened to one, then gathered)
        idx:      Annotated[NDArray, Spec(tags='int', shape='(b,)')],  # the drawn flat positions over the combined W axis
) -> Annotated[NDArray, Spec(shape='before+(b,)+after')]:
    '''Flatten ``arr``'s ``n_w`` W-axes (from ``w_start``) into one and gather ``idx`` along it.'''
    use_jax = is_jax_ndarray(arr)
    xnp, _, _ = get_backend(False, use_jax)
    sh = np.shape(arr)
    return xnp.take(xnp.reshape(arr, sh[:w_start] + (-1,) + sh[w_start + n_w:]), idx, axis=w_start)


#####################################################################
#########    The least-squares batch and its variables (P14)    ##
#####################################################################
# The batch holds the data; fit_variables answers a query at a frame through the engine.


class _Batch(ExplicitEquality):
    """What the three kinds of batch share: how one is made, counted, drawn from and printed. Each kind is a class with
    its own fields, ``kind`` (the word the engine knows it by) and ``validate``."""
    kind = ''       # 'probe' | 'apply' | 'entries'
    order = ()      # the jet shape; a field of the probe and apply kinds

    def __init__(self, order, sample, y=None, *, block_weight=None, full_weight=None) -> None:   # the types: the fields
        order = contractions._read_order(order, type(self).__name__)
        self._set(order=order, sample=sample, y=y, block_weight=block_weight, full_weight=full_weight)

    def _set(self, **fields) -> None:
        for name, value in fields.items():
            object.__setattr__(self, name, value)
        if self.validate()['d'] == 0:
            raise ValueError('%s: the sample has no member: one array per mode, d >= 1' % type(self).__name__)

    def validate(self) -> TypeMatch:
        raise NotImplementedError

    @property
    def _box(self) -> Tuple[int, ...]:               # F, the jet axes of a value
        return tuple(n + 1 for n in self.order)

    def __repr__(self) -> str:
        '''The jet shape and the form, never the arrays:
        ``t3toolbox.backend.optimization.fitting.ApplyBatch(order=(), ragged)``.'''
        order = '' if self.kind == 'entries' else 'order=%r, ' % (self.order,)
        return '%s.%s(%s%s)' % (__name__, type(self).__name__, order, packing._form(self.sample))

    @property
    def n_measurements(self) -> int:                 # |W|, the number of samples
        '''The number of samples, ``prod(W)``: the population a draw takes from
        (:py:func:`~t3toolbox.backend.optimization.fitting.flat_draw`).'''
        return math.prod(self.validate()['W'])

    def take(
            self,
            indices: Annotated[NDArray, Spec(tags='int', shape='(b,)')],   # flat positions over W; b static
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:                # a batch of this class, W flattened to (b,)
        '''A draw: the samples at ``indices`` (flat over ``W``, which becomes one axis of ``b = len(indices)``), a batch
        of the same kind with the same weights. The scale of an estimate of the full batch's misfit from it is the
        draw's to give (:py:func:`flat_draw`), not the batch's. Traceable, ``b`` static. A ragged entries index is drawn
        member by member and returned as a tuple (numpy's multi-index; a ragged sample of input jets keeps its
        container).

        ``y`` is gathered at ``indices``. The two weights are the same for every sample and pass through unchanged.

        >>> import numpy as np
        >>> from t3toolbox.backend.optimization.fitting import ApplyBatch, EntriesBatch
        >>> batch = ApplyBatch((), [np.ones((10, N)) for N in (4, 5, 6)], np.arange(10.0))
        >>> sub = batch.take(np.array([0, 3]))
        >>> print(sub.y.shape, sub.y.tolist())
        (2,) [0.0, 3.0]

        An entries batch at numpy's multi-index draws each member:

        >>> index = np.nonzero(np.arange(24).reshape(2, 3, 4) % 5 == 0)      # d = 3 arrays, W = (5,)
        >>> sub = EntriesBatch(index, np.arange(5.0)).take(np.array([1, 4]))
        >>> print(type(sub.sample).__name__, [i.tolist() for i in sub.sample], sub.y.tolist())
        tuple [[0, 1], [1, 2], [1, 0]] [1.0, 4.0]
        '''
        match_types('take', indices=(indices, 'int, shape=(b,)'))
        W = self.validate()['W']
        return self._over_W(lambda array, w_start: _flat_gather(array, w_start, len(W), indices))

    def chunked(
            self,
            size: int,   # B, the samples in a chunk; >= 1
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:   # a batch of this class, W = (A, B), A = ceil(n / B)
        '''This batch with its samples in chunks: the sample stack ``W``, flattened, of ``n`` samples becomes ``(A, B)``
        with ``B = size`` and ``A = ceil(n / B)``. A fit with ``Plan(chunk_ndim=1)`` (:py:class:`Plan`) then contracts ``B``
        samples at a time, in less memory. The objective and its derivatives are this batch's, to rounding, with any plan.

        When ``B`` does not divide ``n``, the last ``A B - n`` samples are padding: every vector zero, its jets included, and the
        data zero. The measured value is multilinear in the vectors of a sample, so a zero sample measures zero, whatever the
        tensor, and adds exactly zero to every sum over the samples: the objective, the gradient, the Hessian products.

        **A limitation**: in two cases there is no zero sample, and ``B`` must divide ``n`` (a ``ValueError`` otherwise). An entries
        index cannot be zero (position 0 is a position like any other), and the probe of a tensor with one mode does not depend
        on the sample.

        What keeps the sample axes, such as a model's ``residual``, has the shape ``(A, B)``, padding included; flattened,
        its first ``n`` samples are this batch's. ``n_measurements`` is ``A B``, padding included, which is the ``n`` a
        draw needs: a sum over ``b`` drawn samples times ``A B / b`` is an unbiased estimate of the sum over all,
        and the padded ones add zero to both.

        >>> import numpy as np
        >>> from t3toolbox.backend.optimization.fitting import ApplyBatch
        >>> batch = ApplyBatch((), [np.ones((5, N)) for N in (4, 5, 6)], np.arange(5.0))     # W = (5,)
        >>> chunks = batch.chunked(3)                                                          # W = (2, 3)
        >>> print(chunks.sample[0][..., 0].tolist(), chunks.y.tolist())                      # the last sample is padding
        [[1.0, 1.0, 1.0], [1.0, 1.0, 0.0]] [[0.0, 1.0, 2.0], [3.0, 4.0, 0.0]]
        '''
        if size < 1:
            raise ValueError('%s.chunked: size, the samples in a chunk, is at least 1; got %r' % (type(self).__name__, size))
        W, n = self.validate()['W'], self.n_measurements
        if n % size and not self._has_a_zero_sample:
            raise ValueError('%s.chunked: %d samples do not divide into chunks of %d, and this batch cannot be padded: a zero sample '
                             'adds nothing to a fit, and %s. Choose a size that divides the number of samples, or leave some '
                             'samples out (batch.take)'
                             % (type(self).__name__, n, size, 'an entries index cannot be zero' if self.kind == 'entries' else
                                'the probe of a tensor with one mode does not depend on the sample'))
        return self._over_W(lambda array, w_start: _chunked_W(array, w_start, len(W), (-(-n // size), size)))

    @property
    def _has_a_zero_sample(self) -> bool:            # whether zero vectors measure zero, whatever the tensor
        return self.kind == 'apply' or (self.kind == 'probe' and len(self.sample) > 1)

    def _over_W(
            self,
            change:  Callable[[NDArray, int], NDArray],   # (array, the axis where its W begins) -> array
    ) -> Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch']:
        '''This batch with every array that has sample axes changed, the sample and ``y``. The ``W`` axes start at ``m``, the
        number of jet axes, in each of ``d`` arrays and in apply or entries data, and at ``1 + m`` in one packed array.'''
        m = len(self.order)

        def per_mode(value):
            if isinstance(value, (tuple, list)):
                return [change(member, m) for member in value]
            return change(value, 1 + m)

        sample = per_mode(self.sample)
        if self.kind == 'entries' and isinstance(sample, list):                   # a tuple: numpy's index
            sample = tuple(sample)
        y = None if self.y is None else per_mode(self.y) if self.kind == 'probe' else change(self.y, m)
        return dc.replace(self, sample=sample, y=y)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ProbeBatch(_Batch):
    """The measurements of a least-squares fit to probes.

    ``ProbeBatch(order, sample, y, *, block_weight=None, full_weight=None)``. Each sample contracts all
    modes of the tensor but one, for each mode in turn, so ``y`` is ``d`` arrays, one per free mode.

    - ``order``: the jet shape of the sample and the data, a tuple of nonnegative integers; ``()`` for no jets.
    - ``sample``: the input jets, ``d`` arrays (ragged) or one packed array
      (:py:func:`~t3toolbox.backend.optimization.uniform_fitting.pack_batch`).
    - ``y``: the data, of the type of the probe ``z``. A ``C`` axis (the stack of base points) may be 1, data shared by
      the stack. Data the same for every sample are not a dataset.
    - ``block_weight``: one number per mode and jet slot. ``full_weight``: one number per measured number of
      one sample, in ``y``'s form without the sample axes ``W``, each ``C`` axis its size or 1. They are the same for every
      sample (a weight on a sample is that sample rescaled: ``docs/fitting_and_optimization.md``, section 4.6). They
      multiply, and ``None`` is ones: the data metric, the user's inner product on the data space, is
      ``M = block_weight**2 * full_weight**2`` (:py:meth:`data_metric`).

    The two weights are keyword-only, so that no positional call puts one in the place of the other. The batch checks
    itself when it is made: the shapes of its fields fit together. Whether it fits a tensor is checked where the two
    meet. A registered pytree: ``order`` is static (jax ``aux_data``: a compiled program is for one jet shape, the same
    for every draw of a fit), the other fields are leaves; it is checked again when jax rebuilds it.

    The frontend's class of this name, :py:class:`t3toolbox.fitting.ProbeBatch`, holds packed members as
    ``PackedVectors``, with their mode sizes, and hands this class its ``.data``.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import ProbeBatch
    >>> ww, y = ([np.ones((10, N)) for N in (4, 5, 6)] for _ in range(2))     # W = (10,)
    >>> batch = ProbeBatch((), ww, y)
    >>> print(batch, batch.n_measurements)
    t3toolbox.backend.optimization.fitting.ProbeBatch(order=(), ragged) 10
    >>> ProbeBatch((), ww, [np.ones((9, N)) for N in (4, 5, 6)])              # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: ProbeBatch: self.y[0] and self.sample[0] disagree on W.
    ...
    """
    order:   Tuple[int, ...]                                                       # the jet shape; F = order + 1; static
    sample:  Annotated[RaggedOrUniform, Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')]   # input jets
    y:       Optional[Annotated[RaggedOrUniform, Spec(space='Y*', len='d', elm_shape='F+W+~C+(N[i],)')]] = None

    block_weight:  Optional[Annotated[NDArray, Spec(shape='(d,)+F')]] = None                                   # None = ones
    full_weight:   Optional[Annotated[RaggedOrUniform, Spec(len='d', elm_shape='F+~C+(N[i],)')]] = None   # None = ones

    kind = 'probe'

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        s = match_types(ProbeBatch.validate, locals(), who='ProbeBatch', given={'F': self._box},
                        notes={'self': _sample_note(self.sample)})
        packing._require_jet_slots(s['F_in'], 'sample', 'ProbeBatch')
        return s

    def data_metric(
            self,
            r: Annotated[RaggedOrUniform, Spec(space='Y*', len='d', elm_shape='F+W+K+C+(N[i],)')],
    ) -> Annotated[RaggedOrUniform, Spec(space='Y', len='d', elm_shape='F+W+K+C+(N[i],)')]:  # M r
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``:
        :py:func:`~t3toolbox.backend.sampling.jets.probe_data_metric` with the batch's order and weights, which checks
        ``r``. It holds no masks: it computes on the padded slots like any others."""
        return jets.probe_data_metric(self.order, r, self.block_weight, self.full_weight)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class ApplyBatch(_Batch):
    """The measurements of a least-squares fit to applies.

    ``ApplyBatch(order, sample, y, *, block_weight=None, full_weight=None)``. Each sample contracts every
    mode of the tensor, so ``y`` is one array.

    The fields are those of :py:class:`ProbeBatch`, whose docstring describes them, but that ``y`` and the full weight
    have no mode axis and no edge, and the block weight is one number per jet slot. The same array serves both forms.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import ApplyBatch
    >>> ww = [np.ones((4, N)) for N in (4, 5, 6)]                             # W = (4,)
    >>> jet = [np.stack([w, w]) for w in ww]                                  # F_in = (2,)
    >>> batch = ApplyBatch((2,), jet, np.ones((3, 4)), block_weight=np.array([1.0, 2.0, 3.0]))    # one per jet slot
    >>> print(batch.data_metric(batch.y)[:, 0].tolist())                      # M r for sample 0
    [1.0, 4.0, 9.0]
    """
    order:   Tuple[int, ...]                                                       # the jet shape; F = order + 1; static
    sample:  Annotated[RaggedOrUniform, Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')]   # input jets
    y:       Optional[Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+~C')]] = None

    block_weight:  Optional[Annotated[Union[NDArray, float], Spec(shape='F')]] = None         # None = ones
    full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='F+~C')]] = None   # None = ones

    kind = 'apply'

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        s = match_types(ApplyBatch.validate, locals(), who='ApplyBatch', given={'F': self._box},
                        notes={'self': _sample_note(self.sample)})
        packing._require_jet_slots(s['F_in'], 'sample', 'ApplyBatch')
        return s

    def data_metric(
            self,
            r: Annotated[Union[NDArray, float], Spec(space='Y*', shape='F+W+K+C')],
    ) -> Annotated[NDArray, Spec(space='Y', shape='F+W+K+C')]:  # M r
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``:
        :py:func:`~t3toolbox.backend.sampling.jets.apply_data_metric` with the batch's order and weights, which checks
        ``r``."""
        return jets.apply_data_metric(self.order, r, self.block_weight, self.full_weight)


@dataclass(frozen=True, eq=False, init=False, repr=False)
class EntriesBatch(_Batch):
    """The measurements of a least-squares fit to entries.

    ``EntriesBatch(sample, y, *, block_weight=None, full_weight=None)``. Each sample is one position of the tensor.

    ``sample`` is the index, numpy's multi-index: ``d`` integer arrays of one shape ``W``, or packed, one array
    ``(d,) + W``. ``y`` has one number per sample, and the weights are one number (the full weight one per model of a stack
    ``C``). There are no jets: a derivative of entries is an :py:class:`ApplyBatch` at the one-hot jet. For the rest see
    :py:class:`ProbeBatch`.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.optimization.fitting import EntriesBatch
    >>> index = (np.array([3, 0]), np.array([1, 4]), np.array([2, 5]))        # W = (2,)
    >>> print(EntriesBatch(index, np.zeros(2)).n_measurements)
    2
    """
    sample:  Annotated[RaggedOrUniform, Spec(tags='int', len='d', elm_shape='W')]   # the index
    y:       Optional[Annotated[Union[NDArray, float], Spec(space='Y*', shape='W+~C')]] = None

    block_weight:  Optional[Annotated[Union[NDArray, float], Spec(shape='()')]] = None      # None = 1
    full_weight:   Optional[Annotated[Union[NDArray, float], Spec(shape='~C')]] = None   # None = ones

    kind = 'entries'

    def __init__(self, sample, y=None, *, block_weight=None, full_weight=None) -> None:   # the types: the fields
        self._set(sample=sample, y=y, block_weight=block_weight, full_weight=full_weight)

    def validate(self) -> TypeMatch:
        """Check the fields against their types and each other, as on construction; return the sizes read."""
        return match_types(EntriesBatch.validate, locals(), who='EntriesBatch',
                           notes={'self': packing._index_notes(self.sample)['index']})

    def data_metric(
            self,
            r: Annotated[Union[NDArray, float], Spec(space='Y*', shape='W+K+C')],
    ) -> Annotated[NDArray, Spec(space='Y', shape='W+K+C')]:  # M r
        """The data metric of this batch, ``M r = block_weight**2 * full_weight**2 * r``:
        :py:func:`~t3toolbox.backend.sampling.jets.entries_data_metric` with the batch's weights, which checks ``r``."""
        return jets.entries_data_metric(r, self.block_weight, self.full_weight)


def _sample_note(
        sample: Any,  # the sample of a batch, as given
) -> str:         # the sentence a parse adds to its refusals
    if packing._is_packed_vectors(sample):
        return 'A PackedVectors is the frontend\'s: its .unpack() is the ragged form, its .array the packed one.'
    return packing._JETS


def _jets_given(
        batch: Any,                    # a batch of either layer; anything else, which the parse then refuses
) -> Dict[str, Tuple[int, ...]]:  # the given= of a parse that takes the batch: F, its jet axes
    return {'F': getattr(batch, '_box', ())}      # not a batch: the parse says so


def _register_batch(cls: type) -> None:
    """A batch class as a jax pytree: ``order`` static, the other fields its children; checked when jax rebuilds it."""
    names = tuple(f.name for f in dc.fields(cls))
    leaves = tuple(name for name in names if name != 'order')

    def rebuild(order, children):
        fields = dict(zip(leaves, children), **({'order': order} if 'order' in names else {}))
        return _rebuilt(cls, jax.tree_util.tree_leaves(children), fields)

    jax.tree_util.register_pytree_node(cls, lambda b: (tuple(getattr(b, name) for name in leaves), b.order), rebuild)


if jax_available:
    for _cls in (ProbeBatch, ApplyBatch, EntriesBatch):
        _register_batch(_cls)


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


def _chunked_W(
        array:    Annotated[NDArray, Spec(shape='before+W+after')],    # one array of a sample or of y
        w_start:  int,                                                 # the axis where W begins
        n_w:      int,                                                 # the number of its axes
        chunks:   Annotated[Tuple[int, int], Spec(value='(A, B)')],    # A B >= prod(W)
) -> Annotated[NDArray, Spec(shape='before+(A, B)+after')]:            # zero on the samples past prod(W)
    shape = tuple(np.shape(array))
    before, n, after = shape[:w_start], math.prod(shape[w_start:w_start + n_w]), shape[w_start + n_w:]
    xnp, _, _ = get_backend(False, is_jax_ndarray(array))
    padding = math.prod(chunks) - n
    if padding:
        array = xnp.reshape(array, before + (n,) + after)
        array = xnp.concatenate([array, xnp.zeros(before + (padding,) + after, dtype=array.dtype)], axis=w_start)
    return xnp.reshape(array, before + chunks + after)


@dataclass(frozen=True, eq=False)
class Plan(ValueHashedFields):
    """How the engine runs the queries of a fit: settings that change its memory and its time, and its numbers only by
    rounding. Give it to an optimizer or a model as ``plan=``; every query of the fit then runs under it. ``None`` there
    is ``Plan()``, the engine's defaults.

    - ``chunk_ndim``: a chunk is the last ``chunk_ndim`` axes of the sample stack ``W``; they are contracted at once, and the
      axes before them are run in sequence (``None``: the whole stack at once). It is one number for every batch of a fit:
      under ``Plan(chunk_ndim=1)`` a batch with ``W = (A, B)`` (the batch's method ``chunked(B)``) runs ``B`` samples at a
      time, and a drawn or a validation batch with ``W = (b,)`` all at once.
    - ``first_pairs``, ``over_orders``, ``sites_at_once``: the order of the contractions, how jets are multiplied, and whether the
      uniform layout does its per-site work all at once. They are the engine's arguments of these names
      (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`).
    - ``compiled``: the engine's argument of this name: whether a query on jax arrays that contracts all its samples at once is one
      compiled program, or runs operation by operation. It also governs ``newton_cg(use_jit=True)``: whether each part of a Newton
      step around CG (the frame at the new point, the Riesz map, the quadratic forms, the retraction, ...) is one compiled program.
      CG is one in either case. ``False`` suits a ragged fit with many modes whose ranks keep changing.
    - ``mesh``: the devices (a ``jax.sharding.Mesh``) over which the first axis of ``W`` is split, in every batch of the fit; ``None``:
      not split. Split each batch's arrays over them first, and no sample is moved. Minibatches are not supported: a draw
      takes samples by their number in the whole batch (``take``), so it moves them between devices.
    - ``hold``: the engine's variables that a model computes when it is built and gives back to every later query. What is on the
      list costs memory for each sample, and is not computed again. A name is skipped where it would not help: the kind or
      the geometry does not have it, it depends on a direction, or neither the model's gradient nor its Hessian product reads
      it. So one list serves several fits. ``()`` holds nothing. The default is enough for a Gauss-Newton product; for an exact one
      :py:func:`recomputed_names` says what to add.

    Hashed by value, and part of the key of a compiled program: another plan compiles again, an equal one does not.

    >>> from t3toolbox.backend.optimization.fitting import Plan
    >>> print(Plan().hold, Plan(chunk_ndim=1) == Plan(chunk_ndim=1))
    ('xi', 'mu', 'nu', 'eta', 'r') True
    """
    chunk_ndim:     Optional[int] = None
    first_pairs:    Union[Mapping[str, Tuple[int, int]], Tuple[Tuple[str, Tuple[int, int]], ...]] = ()  # kept as its sorted items
    over_orders:    Optional[Literal['loop', 'scan']] = None
    sites_at_once:  bool = False
    compiled:       bool = True
    mesh:           Optional['jax.sharding.Mesh'] = None
    hold:           Tuple[str, ...] = ('xi', 'mu', 'nu', 'eta', 'r')   # names of the engine's variables

    def __post_init__(self) -> None:
        object.__setattr__(self, 'first_pairs', sampling_variables._read_first_pairs(self.first_pairs))
        object.__setattr__(self, 'hold', tuple(self.hold))
        unknown = [name for name in self.hold if name not in sampling_variables.HeldVariables.slots()]
        if unknown:
            raise ValueError('Plan: hold names %s, not a variable that can be held; they are %s'
                             % (', '.join(map(repr, unknown)), ', '.join(sampling_variables.HeldVariables.slots())))


def _keeping_nothing(plan: Plan) -> Plan:
    '''The plan for a query whose held variables the caller discards: ``hold`` empty, so that the engine is not asked for arrays, as
    large as the sample stack, that nobody keeps. The settings that reach the engine are unchanged.'''
    return dc.replace(plan, hold=())


def _supercores(
        frame: Tuple,  # a frame or a point: ragged, or uniform with its shape and masks
) -> Tuple[RaggedOrUniform, ...]:  # its stores alone, (D, U, L, R) or (B, G)
    return tuple(frame[:-2]) if is_ndarray(frame[0]) else frame


def _masked_coordinates(
        frame: Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],  # D, U, L, R, shape, masks
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
]:
    """``coordinates`` (centers, or a covector), zero outside the real slots of ``frame``."""
    masks = ufv_masking.ufv_coordinate_masks_over_stack(frame[5], frame[0].shape[1:-2], coordinates[0].shape[1:-2])
    return ufv_masking.ufv_apply_coordinates_masks(coordinates, frame[4], masks)


def _masked_cores(
        frame: Union[
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],  # D, U, L, R, shape, masks
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                    # B, G, shape, masks
        ],
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
        ],  # shaped like the point's cores: at a frame ufv_point_cores
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
]:
    """``cores`` (a direction in the point's cores, or a covector), zero outside the real slots of the point."""
    shape, masks = frame[-2:]
    if len(frame) == 6:
        masks = ufv_masking.ufv_point_cores_masks(masks)
    return ut3_masking.ut3_apply_masks(cores, shape, masks)


def _masked_data(
        y:      Any,                                                         # packed probe data, or their full weight, as given: the engine
                                                                             #   checks the form
        shape:  Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
) -> Any:  # zero past each mode's real size, where z is zero: what y holds there would count in r = z - y
    if not is_ndarray(y) or np.ndim(y) < 2 or len(y) != len(shape) or min(shape) == y.shape[-1]:    # the last: every slot is real
        return y
    if not is_jax_ndarray(y) and not any(np.any(y[i, ..., n:]) for i, n in enumerate(shape)):       # as packing leaves it: no copy of the data
        return y
    return y * prefix_mask(shape, y.shape[-1]).reshape((len(shape),) + (1,) * (np.ndim(y) - 2) + (y.shape[-1],))


def fit_variables(
        frame: Union[
            Tuple[Sequence[NDArray], Sequence[NDArray], Sequence[NDArray], Sequence[NDArray]],  # a frame: D, U, L, R
            Tuple[Sequence[NDArray], Sequence[NDArray]],                                        # a corewise point: B, G
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],    # a uniform frame
            Tuple[NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, ...]],                      # a uniform point
        ],  # (D, U, L, R) or (B, G), told from its structure; a uniform one with its shape and masks
        batch:  Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        want:   Sequence[str],  # f, g, JtJp, Jp_norm_sq, Kp, Jp, r, f_resolution, the block sums
        plan:   Plan,           # how the engine runs the query; no default, so that no caller drops the one it was given
        centers: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ]] = None,  # the point at a manifold frame; None on a point
        coordinates: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ]] = None,  # JtJp, Jp_norm_sq, Jp; raw on a point
        core_directions: Optional[Tuple[
            Annotated[RaggedOrUniform, Spec(name='D_dot', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='G_dot', space='X', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
        ]] = None,  # Kp; rG[i] = rL[i] for i < d, rG[d] = rR[d]
        held: Optional[sampling_variables.HeldVariables] = None,  # from an earlier call here
        later: Sequence[str] = (),  # what calls with the returned held will ask: what plan.hold names of it is computed now
) -> Tuple[
    Tuple[Any, ...],                                # values, aligned with want: r, Jp Y*; g, JtJp, Kp T*; f,
                                                    #   Jp_norm_sq, f_resolution ℝ; r_block_norm_sq, y_block_norm_sq ℝ
                                                    #   per block
    sampling_variables.HeldVariables,               # held
]:
    """The engine's variables of a least-squares fit on its batch, at a frame.

    The fit is ``f = 1/2 <M r, r>`` with ``r = z(x) - y`` and ``M`` the batch's data metric
    (its method ``data_metric``); this returns the quantities an optimizer asks for, ``want``, through
    one call of the engine
    (:py:func:`~t3toolbox.backend.sampling.sampling_variables.sampling_variables`) with the batch's kind, jet shape,
    sample, data and weights, run as ``plan`` says.

    ``frame`` is a manifold frame or a corewise point ``(B, G)``, told from its structure. A uniform one comes with its shape and
    masks, and what any array holds at slots that are not real is ignored: this function masks the frame, the centers, the directions
    and the data for the engine, which takes every slot as real, and masks ``g``, ``JtJp`` and ``Kp``. At a manifold frame the point is given by its
    ``centers`` ``(Vc, Hc)``, which every output that reads the point needs (the engine raises without them); a
    corewise point is its own cores and takes none. On a corewise point a direction has one form, the raw one:
    ``core_directions`` when it is given, else the ``coordinates`` given, as ``core_directions``; given both, they must
    be the same direction (the same object, or the same arrays), else a ``ValueError``. ``f_resolution`` is ``eps *
    (sqrt(<y, M y>) * sqrt(2 f) + |f|)``, ``eps`` of ``f``'s dtype: a bound on the rounding of ``f``, per element of
    ``C`` like ``f`` (``<y, M y>`` is the engine's ``y_norm_sq``). It needs the batch's ``y`` even when ``f`` comes
    from a held ``r``.

    **The block sums** ``r_block_norm_sq`` and ``y_block_norm_sq`` are ``<r, M r>`` and ``<y, M y>`` per block, the
    block shape ``(d,) + F`` (probe: a mode at a slot), ``F`` (apply: a slot) or ``()`` (entries), each summed over the
    samples, the stack ``C`` and the mode edge. Both carry the block weight, one number per block, so their ratio per
    block does not depend on it (a block weighted zero gives ``0 / 0``); with no weight they are sums of squares. Each
    batch's sums use that batch's own weights. On a uniform frame the batch is packed
    (:py:func:`~t3toolbox.backend.optimization.uniform_fitting.pack_batch`).

    **The outputs, typed** (the glossary's Symbols): ``r`` and ``Jp`` are in ``Y*``, of the type of ``z``; ``g``,
    ``JtJp`` and ``Kp`` in ``T*``, covectors; ``f``, ``Jp_norm_sq`` and ``f_resolution`` are numbers, ``ℝ`` per element
    of ``C`` (``K + C`` for ``Jp_norm_sq``); the two block sums ``ℝ`` per block.

    **What it holds.** It returns, with its values, a
    :py:class:`~t3toolbox.backend.sampling.sampling_variables.HeldVariables`: the ``held`` it was given plus each variable of
    ``plan.hold`` that the call computed anyway. ``later`` names what the later calls will ask, as a model does when it is built:
    a variable of ``plan.hold`` that they read, and that does not depend on a direction, is then computed in this call too. Hand it
    back to a later call **at the same frame, centers and batch**: a held ``r`` belongs to its batch's ``y`` and to the point, and the
    sweeps to the batch's sample. The record carries no identity of any of them.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
    >>> from t3toolbox.backend.optimization.fitting import Plan, ProbeBatch, fit_variables
    >>> from t3toolbox.backend.sampling.jets import affine_jet
    >>> np.random.seed(0)
    >>> x, target = (t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> frame, centers = t3_orthogonal_representations(x.data)
    >>> ww, pp = ([np.random.randn(7, N) for N in x.shape] for _ in range(2))          # W = (7,)
    >>> batch = ProbeBatch((1,), affine_jet(ww, pp), target.probe(affine_jet(ww, pp), (1,)))
    >>> (f, g), held = fit_variables(frame, batch, ('f', 'g'), Plan(), centers=centers)
    >>> print(f.shape, [b.shape for b in g[0]], held.keys())
    () [(2, 4), (3, 5), (2, 6)] ('xi', 'mu', 'nu', 'eta', 'r')

    The trap: a batch made with ``order=()`` from input jets passes every check of shapes (the jet axis is read as one
    more sample axis), and fits a different problem -- the probes at ``ww`` and at ``pp`` separately, not along the
    line:

    >>> plain = ProbeBatch((), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_wrong,), _ = fit_variables(frame, plain, ('f',), Plan(), centers=centers)
    >>> (f_right,), _ = fit_variables(frame, ProbeBatch((1,), affine_jet(ww, pp),
    ...                                                        x.probe(affine_jet(ww, pp), (1,))), ('f',), Plan(),
    ...                              centers=centers)
    >>> print(float(f_wrong) < 1e-20, float(f_right) < 1e-20)                 # each fits its own data exactly
    True True
    >>> mixed = ProbeBatch((1,), affine_jet(ww, pp), x.probe(affine_jet(ww, pp)))
    >>> (f_mixed,), _ = fit_variables(frame, mixed, ('f',), Plan(), centers=centers)
    >>> print(float(f_mixed) > 1.0)                    # the slots of the line are not the probes at ww and pp
    True
    """
    want = tuple(want)
    _, call = sampling_variables.frame_form(_supercores(frame))
    if call == 'corewise' and coordinates is not None:
        if core_directions is None:
            core_directions = coordinates
        elif not _same_leaves(coordinates, core_directions):
            raise ValueError('fit_variables: a corewise point has one form of a direction, and both '
                             'coordinates and core_directions were given, not the same direction (pass one, or '
                             'the same arrays as both)')
        coordinates = None
    uniform, sample, full_weight, with_masks = is_ndarray(frame[0]), batch.sample, batch.full_weight, frame
    if uniform:                                         # the engine takes every slot as real: what goes in is masked
        frame = (ufv_masking.ufv_apply_frame_masks(with_masks[:4], with_masks[4], with_masks[5]) if call == 'manifold' else
                 ut3_masking.ut3_apply_masks(with_masks[:2], with_masks[2], with_masks[3]))
        centers = None if centers is None else _masked_coordinates(with_masks, centers)
        coordinates = None if coordinates is None else _masked_coordinates(with_masks, coordinates)
        core_directions = None if core_directions is None else _masked_cores(with_masks, core_directions)
        if batch.kind == 'entries' and is_ndarray(sample):      # else the engine refuses it
            sample = sampling_variables.uniform_index(sample, with_masks[-2])
        if batch.kind == 'probe':
            full_weight = _masked_data(full_weight, with_masks[-2])
    engine_want = tuple(name for name in want if name != 'f_resolution')
    if 'f_resolution' in want:            # eps (sqrt(<y, M y>) sqrt(2 f) + |f|): the cancellation error of f
        engine_want = engine_want + tuple(name for name in ('f', 'y_norm_sq') if name not in engine_want)
    values = {}
    held_out = held if held is not None else sampling_variables.HeldVariables()
    if engine_want:
        # one set of arguments for the query and the call: the names to hold are added to want and split off
        args = dict(order=batch.order, y=batch.y, block_weight=batch.block_weight, full_weight=full_weight,
                    coordinates=coordinates, core_directions=core_directions, centers=centers,
                    held=held, chunk_ndim=plan.chunk_ndim, first_pairs=plan.first_pairs, over_orders=plan.over_orders,
                    sites_at_once=plan.sites_at_once, compiled=plan.compiled, mesh=plan.mesh)
        read_later = {rule.name for rule in _rules_along_a_direction(batch, frame, later, centers) if not rule.carries_K}
        made = sampling_variables.computed_names(
            batch.kind, frame, sample, engine_want + tuple(name for name in plan.hold if name in read_later), **args)
        hold = tuple(name for name in plan.hold if name in made)
        extras = tuple(name for name in hold if name not in engine_want)
        if uniform and batch.kind == 'probe' and made & {'r', 'y_norm_sq', 'y_block_norm_sq'}:     # read y; else no copy of it
            args['y'] = _masked_data(batch.y, with_masks[-2])
        outs = sampling_variables.sampling_variables(batch.kind, frame, sample, engine_want + extras, **args)
        values = dict(zip(engine_want + extras, outs))
        if uniform:                                     # and what comes out in the shape of cores, not zero at slots that are not real
            at_the_frame = _masked_coordinates if call == 'manifold' else _masked_cores
            values.update({name: masked(with_masks, values[name]) for name, masked in
                           (('g', at_the_frame), ('JtJp', at_the_frame), ('Kp', _masked_cores)) if name in values})
        held_out = held_out.with_values(**{name: values[name] for name in hold}) if hold else held_out
    if 'f_resolution' in want:
        f, yy = values['f'], values['y_norm_sq']
        xnp, _, _ = get_backend(False, tree_contains_jax((f, yy)))
        eps = float(np.finfo(np.dtype(f.dtype)).eps)
        values['f_resolution'] = eps * (xnp.sqrt(yy) * xnp.sqrt(2.0 * f) + xnp.abs(f))
    return tuple(values[name] for name in want), held_out


def _rules_along_a_direction(
        batch:    Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        frame:    Tuple,                                                # its stores alone, as the engine takes them
        want:     Sequence[str],
        centers:  Optional[Tuple[RaggedOrUniform, RaggedOrUniform]],
        held:     Optional[sampling_variables.HeldVariables] = None,
) -> Tuple[sampling_variables.Rule, ...]:
    '''The rows the engine would run for ``want`` on this batch with a direction given; one with ``carries_K`` depends on it.'''
    direction = ()                                                      # only its presence is read
    at_a_frame = sampling_variables.frame_form(frame)[1] == 'manifold'
    return sampling_variables._closure_facts(batch.kind, frame, want, batch.order, batch.y, direction if at_a_frame else None,
                                             direction, centers, held, 'ones')[-1]


# --------------------------------------------------------------------------------------------------
# The model at a point: what the optimizers see of a fit
# --------------------------------------------------------------------------------------------------
_HESSIAN_MODES = ('gauss_newton', 'exact')                # a local model's modes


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


def _require_base_point(
        base_point:  Any,  # what the caller passed as a base point
        who:         str,  # the keyword, for the message: 'local_model: base_point', ...
) -> None:
    """Structural: a given base point is the pair ``(frame, centers)`` with its centers, else a ``ValueError``."""
    if not (isinstance(base_point, (tuple, list)) and len(base_point) == 2 and base_point[1] is not None):
        raise ValueError('%s= takes the pair (frame, centers), the point and its centers, as geom.base_point(x) '
                         'returns it; got %s' % (who, 'a pair with no centers' if isinstance(base_point, (tuple, list))
                                                 and len(base_point) == 2 else 'something else (a bare frame?)'))


@dc.dataclass(frozen=True, eq=False)   # eq=False -> identity hash/eq: array fields (a leaf container)
class CurvatureState:
    """The exact-mode companion of a :py:class:`~t3toolbox.backend.optimization.fitting.LocalModel` (``hessian='exact'``):
    a pytree LEAF beside ``held`` / ``geom_aux``, built once per model by :py:func:`local_model`.

    ``misfit_gradient`` is the misfit's derivative ``J^T omega^2 r``, a covector: the build's one ``g``, read by
    :py:attr:`~t3toolbox.backend.optimization.fitting.LocalModel.gradient`; its Riesz image is the geometry's
    curvature data's gradient, so exact mode costs no second transpose. ``geometry_data`` is
    ``geom.curvature_precompute(...)``; ``None`` means the curvature term vanishes at this frame (the manifold at
    ``d = 1``), and ``hvp`` is then the Gauss-Newton one."""
    misfit_gradient:  Tuple[RaggedOrUniform, RaggedOrUniform]             # T*: J^T omega^2 r (no regularizer), the build's g
    geometry_data:    Union[bgeo.ManifoldCurvatureData, Tuple[()], None]  # geom.curvature_precompute(...), at the Riesz
                                                                          #   image of misfit_gradient


@dc.dataclass(frozen=True)
class LocalModel:
    """The local model at one frame: the geometry, the batch and the regularizer put together, and the
    holder of what the engine computed there -- the backend twin of the frontend
    :py:class:`t3toolbox.fitting.LocalModel` (same name, one level down). Built by :py:func:`local_model`, never
    changed after: its ``f`` and ``held`` are the build's, and every method below is one call of :py:func:`fit_variables` at the frame on
    the batch, with ``held`` passed back and a literal ``want``.

    **The Newton system.** With ``J: T -> Y*`` the derivative of the sampling map, ``M: Y* -> Y`` the batch's data
    metric (``omega**2``; in this module ``omega`` is the product of the batch's two weights,
    ``block_weight * full_weight``) and ``r`` the residual, the model states::

        H p = -g,      H = J^T M J : T -> T*  (symmetric),      g = J^T M r  in T*

    :py:attr:`gradient` is the covector ``g`` and :py:meth:`hvp` takes a vector ``p`` and returns the covector
    ``H p``; both are coordinate arrays (``T*`` read on gauged coordinates, :py:mod:`~t3toolbox.backend.optimization.geometry`). Nothing here
    applies the Riesz map: a solver or an optimizer that needs a direction applies :py:meth:`riesz`. A regularizer
    adds its terms (covectors too).

    **Two modes**, derived rather than stored (:py:attr:`is_exact` is ``curvature is not None``):

    * **Gauss-Newton** (``hessian='gauss_newton'``, the default): ``hvp(p) = J^T M J p (+ H_R p)``, the fit's
      ``JtJp`` at ``p``.
    * **Exact** (``hessian='exact'``): the exact Riemannian Hessian,

      ``hvp(p) = J^T M J p + L^T (K_{A^T M r} - K_{grad f}) L p (+ H_R p)``,

      with ``L`` the geometry's lift from coordinates to raw core variations, ``K_{A^T M r}`` the fit's
      ``Kp`` along the lifted direction (the second derivative of ``<M r, z>`` at the fixed residual; one query
      with ``JtJp``) and ``K_{grad f}`` the geometry's tangential curvature (Absil, Mahony & Trumpf (2013), "An
      extrinsic look at the Riemannian Hessian": the Weingarten term as ``<N, d^2 Phi>`` with ``N`` the normal part
      of ``A^T M r``). On a corewise geometry it is the plain Hessian of ``f o Phi`` (no lift, no tangential
      term).

    **What must hold of a vector argument** ``p`` (coordinates, stack ``K + C``): its coordinates are gauged (on a
    shared geometry, also tied), as the iterates of Newton-CG and the Riesz images of covectors are. The
    Gauss-Newton product ``J^T M J p`` and :py:meth:`jacobian` do not need it (``J p`` is the same for every
    representative of ``p``), and neither do the exact products and the quadratic forms on an unshared geometry; the
    regularizer's terms and the exact mode on a shared geometry do (a gauge direction added to ``p`` moves the shared
    exact product by a few per cent). Gauge an arbitrary vector first
    (:py:func:`~t3toolbox.backend.algebra.tv_operations.tv_oblique_gauge_projection`).

    **What must hold of the frame.** The Gauss-Newton product needs nothing of it. The exact one needs, on a manifold
    geometry, an orthonormal frame with its own centers: the metric does, which makes ``grad f`` in the geometry's
    ``tangential_curvature``, and so do the lift's formulas (a limitation: any lift of ``p`` would do). The geometry's own
    ``base_point`` gives such a frame; for a given one see :py:func:`local_model`.

    ``gn_quadratic`` (the fit's ``Jp_norm_sq``) / ``jacobian`` / ``residual`` / ``retract`` mean the same in both
    modes (``gn_quadratic`` is always ``<M J p, J p> (+ <H_R p, p>)``); ``quadratic`` is the mode's ``<H p, p>``.
    ``residual`` and ``jacobian`` keep the batch's sample axes; on a chunked batch these are ``(A, B)``, padding included.
    With ``misfit_scale`` every misfit value is scaled by it (an estimate of the full batch's on a drawn one), the
    regularizer's terms unscaled."""
    geom:     bgeo.GeometryOps                                   # aux_data, so it must hash by VALUE
    batch:    Any                                                # a ProbeBatch, an ApplyBatch or an EntriesBatch; leaves;
                                                                 #   held belongs to it
    plan:     Plan                                               # how the engine runs each query; aux_data, as geom
    frame:    Tuple                                              # the frame: (D, U, L, R), a corewise point (B, G), or
                                                                 #   their uniform .data
    centers:  Optional[Tuple[RaggedOrUniform, RaggedOrUniform]]  # (Vc, Hc): the point at the frame (uniform: two
                                                                 #   supercores); None on a corewise point
    held:     sampling_variables.HeldVariables                   # what the build's query returned to hand back here:
                                                                 #   this frame, this batch
    f:        Union[float, NDArray]                              # the misfit at the build, shape C (the fit's f;
                                                                 #   scaled on a drawn batch)

    regularizer:   Optional[Regularizer] = None                 # rho, folded into objective, gradient, gn_quadratic, hvp
    geom_aux:      Optional[sharing_module.SharedFrameData] = None   # geom.precompute(frame, centers); a leaf
    curvature:     Optional[CurvatureState] = None              # in exact mode, else None; a leaf
    misfit_scale:  Optional[Union[float, NDArray]] = None       # gamma: the model of gamma * misfit + rho; None = 1; a leaf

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

    def _scaled(
            self,
            value: Union[Tuple[RaggedOrUniform, RaggedOrUniform], NDArray, float],  # a misfit term: a covector, or a number
    ) -> Union[Tuple[RaggedOrUniform, RaggedOrUniform], NDArray, float]:  # gamma * value; itself at gamma = 1
        if self.misfit_scale is None:
            return value
        if isinstance(value, (tuple, list)):
            return cw.corewise_scale(value, self.misfit_scale)
        return self.misfit_scale * value

    @property
    def misfit(self) -> Annotated[NDArray, Spec(shape='C')]:  # gamma ½<r, M r>  (the weighted data misfit alone): gamma f
        return self._scaled(self.f)

    @property
    def regularization(self) -> Union[float, NDArray]:   # ρ(X) at the point X of (frame, centers), per element of C; 0.0 if none
        if self.regularizer is None:
            return 0.0
        x = self.geom.point_cores(self.frame, self.centers)
        if isinstance(self.geom, (bgeo.UT3ManifoldGeometryOps, bgeo.UT3CorewiseGeometryOps)):   # their points are (cores, masks)
            masks = self.frame[-1]
            x = x, (masks if self.centers is None else ufv_masking.ufv_point_cores_masks(masks))
        return self.regularizer.value(self.geom, x)

    @property
    def objective(self) -> Annotated[NDArray, Spec(shape='C')]:  # ½<r, M r>  (+ ρ(X) if regularized)
        return self.misfit + self.regularization

    @property
    def residual(self) -> Union[RaggedOrUniform, NDArray, float]:  # r = z(X) - y (the fit's r): Y*, of the type of z
        (r,), _ = fit_variables(self.frame, self.batch, ('r',), plan=_keeping_nothing(self.plan),
                                centers=self.centers, held=self.held)
        return r

    @property
    def gradient(self) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ]:  # g = gamma Jᵀ(M r)  (+ g_R), M = omega**2
        if self.curvature is not None:                   # exact: the build's g
            g = self.curvature.misfit_gradient
        else:
            (g,), _ = fit_variables(self.frame, self.batch, ('g',), plan=_keeping_nothing(self.plan),
                                    centers=self.centers, held=self.held)
        g = self._scaled(g)
        if self.regularizer is not None:
            g = cw.corewise_add(g, self.regularizer.gradient(self.geom, self.frame, self.centers, aux=self.geom_aux))
        return g

    def riesz(
            self,
            covector: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # at this frame
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # the geometry's Riesz map at this frame; gauged, and tied, on a manifold geometry
        return self.geom.riesz(self.frame, covector, aux=self.geom_aux)

    def jacobian(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame
    ) -> Union[RaggedOrUniform, NDArray, float]:  # J p (the fit's Jp): Y*, of the type of z with K
        (Jp,), _ = fit_variables(self.frame, self.batch, ('Jp',), plan=_keeping_nothing(self.plan),
                                 centers=self.centers, coordinates=p, held=self.held)
        return Jp

    def gn_quadratic(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # gamma <M Jp, Jp>  (+ ⟨H_R p, p⟩) -- the Cauchy denominator
        (q,), _ = fit_variables(self.frame, self.batch, ('Jp_norm_sq',), plan=_keeping_nothing(self.plan),
                                centers=self.centers, coordinates=p, held=self.held)
        q = self._scaled(q)
        if self.regularizer is not None:
            q = q + self.regularizer.quadratic(self.geom, self.frame, p, aux=self.geom_aux)
        return q

    def hvp(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # GN: H p = gamma Jᵀ M J p  (+ H_R p)
        if not self._has_curvature_term:                 # exact: gamma (Jᵀ M J p + Lᵀ K_N L p)  (+ H_R p)
            (Hp,), _ = fit_variables(self.frame, self.batch, ('JtJp',), plan=_keeping_nothing(self.plan),
                                     centers=self.centers, coordinates=p, held=self.held)
            Hp = self._scaled(Hp)
        else:
            theta_hat = self.geom.lift(self.frame, p, self.curvature.geometry_data)    # raw core directions
            (JtJp, Kp), _ = fit_variables(self.frame, self.batch, ('JtJp', 'Kp'), plan=_keeping_nothing(self.plan),
                                          centers=self.centers, coordinates=p, core_directions=theta_hat, held=self.held)
            Hp = cw.corewise_add(self._scaled(JtJp), self._curvature_from(theta_hat, Kp))
        if self.regularizer is not None:
            Hp = cw.corewise_add(Hp, self.regularizer.hessian(self.geom, self.frame, p, aux=self.geom_aux))
        return Hp

    def _curvature_from(
            self,
            theta_hat: Tuple[
                Annotated[RaggedOrUniform, Spec(name='Bdot', space='X', len='d', elm_shape='K+C+(nD[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='Gdot', space='X', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
            ],  # the lifted direction L p (raw core directions)
            Kp: Tuple[
                Annotated[RaggedOrUniform, Spec(name='dB', space='X*', len='d', elm_shape='K+C+(nD[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='dG', space='X*', len='d', elm_shape='K+C+(rG[i], nD[i], rG[i+1])')],
            ],  # the fit's Kp along it: K_{Aᵀ M r} θ̂ (M inside)
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # gamma Lᵀ (K_{Aᵀ M r} − K_{grad f}) θ̂
        geom, data = self.geom, self.curvature.geometry_data
        K_grad = geom.tangential_curvature(self.frame, theta_hat, data)           # K_{grad f} θ̂, or None
        K = Kp if K_grad is None else cw.corewise_sub(Kp, K_grad)
        return self._scaled(geom.lift_transpose(self.frame, K, data))

    def _curvature_block(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # Lᵀ (K_{Aᵀ M r} − K_{grad f}) L p
        theta_hat = self.geom.lift(self.frame, p, self.curvature.geometry_data)
        (Kp,), _ = fit_variables(self.frame, self.batch, ('Kp',), plan=_keeping_nothing(self.plan),
                                 centers=self.centers, core_directions=theta_hat, held=self.held)
        return self._curvature_from(theta_hat, Kp)

    def curvature_hvp(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]:  # Lᵀ K_N L p, the exact Hessian's curvature term alone
        self._require_exact('curvature_hvp')
        if self.curvature.geometry_data is None:         # the term vanishes at this frame
            return cw.corewise_zeros_like(p)
        return self._curvature_block(p)

    def quadratic(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # ⟨H p, p⟩ of this mode: gn_quadratic (+ curvature_quadratic)
        q = self.gn_quadratic(p)
        if self._has_curvature_term:
            q = q + self.curvature_quadratic(p)
        return q

    def curvature_quadratic(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a vector at this frame, as the class says
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # ⟨Lᵀ K_N L p, p⟩
        self._require_exact('curvature_quadratic')
        if self.curvature.geometry_data is None:         # the term vanishes: an exact 0 of the stack's shape
            return self.geom.pair(self.frame, cw.corewise_zeros_like(p), p)
        return self.geom.pair(self.frame, self._curvature_block(p), p)

    def retract(
            self,
            p: Tuple[
                Annotated[RaggedOrUniform, Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
            ],  # a step from this point; tied if the geometry is shared
    ) -> Tuple[
        Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='K+C+(m[i], N[i])')],
        Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], m[i], q[i+1])')],
    ]:  # the point the chart step reaches
        return self.geom.retract(self.frame, self.centers, p, aux=self.geom_aux)


def local_model(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the point to linearize at (uniform: the bare supercore pair, or (cores, masks) for a geometry whose points carry their masks)
        regularizer:        Optional[Regularizer] = None,
        hessian:            str = 'gauss_newton',    # or 'exact' (case-insensitive): the model's Hessian
        curvature_damping:  Optional[Annotated[Union[NDArray, float], Spec(shape='() | C')]] = None,  # exact only: the lift's; None -> the geometry's
        base_point: Optional[
            Tuple[Tuple, Tuple[RaggedOrUniform, RaggedOrUniform]]
        ] = None,  # (frame, centers) of x_cores to linearize at, squashed: a limitation; None -> geom.base_point(x_cores)
        misfit_scale: Optional[Annotated[Union[NDArray, float], Spec(shape='()')]] = None,  # gamma > 0: the model of
                                                                                            #   gamma * misfit + rho; None: 1
        plan: Optional[Plan] = None,  # how the engine runs, for memory and time; None = Plan()
) -> LocalModel:
    """The local model at ``x_cores``: the frame and the point's centers from ``geom.base_point``, then **one** engine
    query wanting ``f`` (and ``g`` in exact mode), at the point the centers give. The model keeps the build's ``f``
    and the ``held`` the query returned, and every later method of the model is one query at this frame on this batch
    with that ``held`` (:py:class:`LocalModel`). On a corewise geometry the model's ``objective`` and ``gradient``
    (the partial derivatives with respect to the cores; on a shared one ``model.riesz(model.gradient)``, each group's
    mean) are what an external optimizer needs.

    ``misfit_scale`` is ``gamma``: the model is that of ``gamma * misfit + rho``. A stochastic optimizer passes the
    scale its draw returns (``n / b`` for a uniform draw of ``b`` of ``n`` samples), so that the misfit on the drawn
    batch estimates the full batch's at the same magnitude; the regularizer is not scaled. It multiplies the model's
    misfit, its gradient and its Hessian products, and nothing that is not a term of the objective (``residual``,
    ``jacobian``). ``None`` is 1, a fit on its whole batch.

    ``plan`` (:py:class:`Plan`) says how the engine runs the build's query and every later one of the model, and what the
    model holds.

    It checks only what is structural, before any work: the ``hessian`` mode; ``curvature_damping`` with Gauss-Newton
    raises, where nothing would read it; a regularizer on a stacked point raises
    (``regularization.require_regularizer``); a given start is a base point ``(frame, centers)``, on a
    manifold geometry only (on a corewise one the base point is the point itself), whose frame's structure is checked
    by the geometry's ``require_frame_structure`` (integers and held masks only). Nothing numerical: **a given frame
    and its centers are the caller's to vouch for**. The model is the model at the point of ``(frame, centers)``; ``x_cores`` gives only its structure and stack. A frame not orthonormal, or centers of
    another point, give wrong values with no error: check them with
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_frame_orthogonality_residual` and
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual` (uniform:
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual`,
    :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual`).

    Examples
    --------
    A backend-only fit's model, from the batch (no frontend object), and its gradient check:

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> import t3toolbox.backend.base.corewise as cw
    >>> from t3toolbox.backend.optimization.fitting import ProbeBatch
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.sampling.probing import t3_probe
    >>> np.random.seed(0)
    >>> shape, ranks = (4, 5, 6), ((2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(20, N) for N in shape]
    >>> batch = ProbeBatch((), ww, t3_probe(t3_corewise_randn(shape, *ranks), ww))
    >>> geom = ManifoldGeometryOps()
    >>> x = t3_corewise_randn(shape, *ranks)
    >>> model = bfit.local_model(geom, batch, x)
    >>> print(model.held.keys(), bool(np.isclose(model.objective, bfit.point_objective(geom, batch, x))))
    ('xi', 'mu', 'nu', 'eta', 'r') True
    >>> g = model.gradient                                        # a covector (T*)
    >>> v = model.riesz(g)                                        # the Riemannian gradient, a vector (T)
    >>> print(bool(np.isclose(geom.pair(model.frame, g, v), geom.inner(model.frame, v, v))))          # <g, v> = ‖v‖²: v represents g
    True
    >>> print(bool(np.isclose(geom.pair(model.frame, model.hvp(v), v), model.gn_quadratic(v))))   # <H v, v> = ‖J v‖²
    True

    The exact model's quadratic form is the objective's second derivative along the retraction (the T3-SVD retraction
    is of second order where no singular value is zero inside the minimal ranks, as here), where the Gauss-Newton one misses the
    curvature term:

    >>> exact = bfit.local_model(geom, batch, x, hessian='exact')
    >>> p = cw.corewise_scale(v, 1.0 / float(geom.inner(exact.frame, v, v)) ** 0.5)
    >>> f = lambda t: float(bfit.point_objective(geom, batch, exact.retract(cw.corewise_scale(p, t))))
    >>> fd = (f(1e-3) - 2 * f(0.0) + f(-1e-3)) / 1e-6
    >>> bool(abs(float(exact.quadratic(p)) - fd) < 1e-4 * abs(fd)), bool(abs(float(model.quadratic(p)) - fd) < 1e-2 * abs(fd))
    (True, False)
    """
    match_types(local_model, {**locals(), 'x_cores': _cores_of(x_cores)}, given=_jets_given(batch), first=('x_cores',))
    return _local_model_phases(geom, batch, x_cores, regularizer, hessian, curvature_damping, base_point,
                               Plan() if plan is None else plan, None, misfit_scale)


def _lap(
        lap:      Optional[Callable[[str, Any], None]],  # lap(phase, outputs), or None
        phase:    str,
        outputs:  Any,
) -> None:
    """``lap(phase, outputs)``, or nothing without a ``lap``."""
    if lap is not None:
        lap(phase, outputs)


def _local_model_phases(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # as local_model
        regularizer:        Optional[Regularizer],
        hessian:            str,                      # 'gauss_newton' | 'exact' (case-insensitive)
        curvature_damping:  Union[None, float, NDArray],
        base_point:         Optional[Tuple],          # (frame, centers) of x_cores, or None -> geom.base_point(x_cores)
        plan:               Plan,

        lap:           Optional[Callable[[str, Any], None]],                                 # lap(phase, outputs)
        misfit_scale:  Optional[Annotated[Union[NDArray, float], Spec(shape='()')]] = None,  # gamma; None = 1
        compiled:      bool = False,                                                         # each part as one jax program
) -> LocalModel:
    """:py:func:`local_model`'s body (the build phase), each part reported to ``lap(phase, outputs)`` in run order:
    ``frame``, ``fit_variables`` (the one query of :py:func:`fit_variables`), ``companion`` and, in exact mode, ``gradient`` (the Riesz image of the
    build's ``g``) then ``curvature``. ``local_model`` calls it with ``lap=None``: the same operations in the same order,
    nothing else; ``newton_cg(timing=True)`` passes its clock's ``lap``. ``compiled`` makes each member of the geometry one
    program (:py:func:`~t3toolbox.backend.optimization.geometry._member`); the query is the engine's own, as ``plan`` says."""
    member = ft.partial(bgeo._member, geom, compiled)
    exact = _check_hessian(hessian, 'local_model') == 'exact'
    if curvature_damping is not None and not exact:
        raise ValueError("local_model: curvature_damping is only meaningful with hessian='exact'")
    if regularizer is not None:
        require_regularizer(regularizer, 'local_model')
    if base_point is None:
        frame, centers = member('base_point', x_cores)
    else:
        _require_base_point(base_point, 'local_model: base_point')
        frame, centers = base_point
        if not isinstance(geom, (bgeo.ManifoldGeometryOps, bgeo._UniformManifoldMembers)):
            raise ValueError('local_model: base_point= needs a manifold geometry; on a corewise geometry the base '
                             'point is the point itself (pass base_point=None)')
        geom.require_frame_structure(x_cores, frame)
    _lap(lap, 'frame', (frame, centers))
    if exact:                                     # later: the model's own queries, which read what it holds
        (f, g), held = fit_variables(frame, batch, ('f', 'g'), plan=plan, centers=centers, later=('JtJp', 'Kp'))
    else:
        (f,), held = fit_variables(frame, batch, ('f',), plan=plan, centers=centers, later=('g', 'JtJp'))
    _lap(lap, 'fit_variables', (f, held))
    geom_aux = member('precompute', frame, centers)    # None when the geometry has no companion
    _lap(lap, 'companion', geom_aux)
    curvature = None
    if exact:                                     # the build's g (LocalModel.gradient reads it); its Riesz image
        riesz_g = member('riesz', frame, g, geom_aux)   #   is the gradient the curvature data holds
        _lap(lap, 'gradient', riesz_g)
        if compiled and curvature_damping is not None:
            curvature_damping = float(curvature_damping)   # static in the program: the member checks its value
        curvature = CurvatureState(g, member('curvature_precompute', frame, centers, riesz_g, geom_aux,
                                             curvature_damping=curvature_damping))
        _lap(lap, 'curvature', curvature)
    return LocalModel(geom, batch, plan, frame, centers, held, f, regularizer, geom_aux, curvature, misfit_scale)


def recomputed_names(
        model: LocalModel,  # its geometry, batch, point and Hessian mode, and what it holds
) -> Dict[str, int]:        # name -> the numbers it would hold per sample, in the order they are computed
    """The variables that every Hessian product of a model (:py:meth:`LocalModel.hvp`) computes again although they do not depend on the
    direction. Put on the plan's ``hold`` they are computed once, when the model is built; then every variable that a product
    computes depends on its direction. The number beside each is its memory: how many numbers it has for each sample, over all sites
    and base points (padding included on the uniform layout).

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> batch = bfit.ProbeBatch((), *([np.random.randn(20, N) for N in (4, 5, 6)] for _ in range(2)))
    >>> model = bfit.local_model(ManifoldGeometryOps(), batch, x, hessian='exact')
    >>> print(bfit.recomputed_names(model))
    {'w_tilde': 15, 'xi_tilde': 7, 'mu_tilde': 5, 'nu_L': 5, 'nu_L_tilde': 5}
    >>> plan = bfit.Plan(hold=bfit.Plan().hold + tuple(bfit.recomputed_names(model)))
    >>> print(bfit.recomputed_names(bfit.local_model(ManifoldGeometryOps(), batch, x, hessian='exact', plan=plan)))
    {}
    """
    batch, frame = model.batch, _supercores(model.frame)
    layout, call = sampling_variables.frame_form(frame)
    rules = _rules_along_a_direction(batch, frame, ('JtJp', 'Kp') if model._has_curvature_term else ('JtJp',), model.centers,
                                     model.held)
    read = {name for rule in rules if rule.carries_K for name in sampling_variables._deps(rule)}
    names = [rule.name for rule in rules if not rule.carries_K and rule.name in read and not rule.name.startswith('_')]
    s = sampling_variables._parse_arguments(batch.kind, frame, batch.sample, batch.order, model.centers)
    setting = sampling_variables._read_setting(
        s, batch.kind, '_' + call, batch.order, (), frame_dot=False, keep_W=False,
        uniform=layout == 'uniform', legs=())._replace(W=())

    def count(shape):                                                       # a shape, or a tuple of them over the index
        return math.prod(shape) if all(isinstance(n, int) for n in shape) else sum(map(count, shape))
    return {name: count(sampling_variables._expected(name, setting)) for name in names}


# --------------------------------------------------------------------------------------------------
# A plan within a memory budget
# --------------------------------------------------------------------------------------------------
def _stored_bytes(
        tree: Any,  # nested tuples and lists of arrays, or of their shapes and dtypes (jax's); None is nothing
) -> int:
    '''The bytes that hold the arrays. A numpy axis that repeats one slice (a broadcast view) counts once.'''
    if isinstance(tree, (tuple, list)):
        return sum(map(_stored_bytes, tree))
    if not hasattr(tree, 'dtype'):
        return 0
    shape = tuple(tree.shape)
    if isinstance(tree, np.ndarray):
        shape = tuple(size for size, stride in zip(shape, tree.strides) if stride != 0)
    return math.prod(shape) * np.dtype(tree.dtype).itemsize


def _compiled_memory(
        fn:     Callable,
        *args:  Any,      # pytrees of jax arrays, or of their shapes and dtypes
) -> Tuple[int, Any]:     # XLA's scratch for fn, compiled; the shapes and dtypes of its value
    memory = jax.jit(fn).lower(*args).compile().memory_analysis()
    if memory is None:
        raise RuntimeError('plan_within: this jax does not report the memory of a compiled program (memory_analysis)')
    return memory.temp_size_in_bytes, jax.eval_shape(fn, *args)


def _measured_memory(
        fn:     Callable,
        *args:  Any,
) -> Tuple[int, Any]:     # the peak of the memory allocated while fn runs, its value included; its value
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    try:
        gc.collect()                                 # freed later, inside fn, it would hide a part of the peak
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        value = fn(*args)
        return tracemalloc.get_traced_memory()[1] - before, value
    finally:
        if started:
            tracemalloc.stop()


def _query_memory(
        geom:         bgeo.GeometryOps,
        batch:        Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores:      Tuple[RaggedOrUniform, RaggedOrUniform],
        regularizer:  Optional[Regularizer],
        hessian:      str,
        plan:         Plan,                                        # chunk_ndim = 1
        size:         int,                                         # B
        use_jax:      bool,
        samples:      Optional[int] = None,                        # how many; None: two chunks of them
) -> Tuple[
    float,           # the bytes a model holds per sample
    Dict[str, int],  # 'build', 'gradient', 'product' -> the working memory of the query
]:
    def build(batch, x_cores):
        return local_model(geom, batch, x_cores, regularizer, hessian, plan=plan)

    def gradient(model):                             # with nothing held: as at the zero reference, the most it takes
        return dc.replace(model, held=sampling_variables.HeldVariables()).gradient

    if samples is None:
        samples = 2 * size
    # the first `samples` samples of the batch (past its own, they repeat), in chunks
    chunks = lambda batch: batch.take(np.arange(samples) % batch.n_measurements).chunked(size)
    chunks = jax.eval_shape(chunks, batch) if use_jax else chunks(batch)
    query = _compiled_memory if use_jax else _measured_memory
    working = {}
    working['build'], model = query(build, chunks, x_cores)
    held = _stored_bytes([model.held[name] for name in model.held.keys()])
    if not use_jax:                                  # XLA's scratch leaves out the value; the peak of a run does not
        working['build'] -= held
    working['gradient'], g = query(gradient, model)
    if model.is_exact:                               # the build made it
        del working['gradient']
    working['product'], _ = query(LocalModel.hvp, model, g)
    return held / (-(-samples // size) * size), working


_SMALLEST_CHUNK = {True: 256, False: 16}   # on jax, or on numpy: the smallest chunk plan_within measures, and the smallest it returns


def _memory_lines(
        *problem:  Any,   # the arguments of _query_memory before size
        use_jax:   bool,
) -> Tuple[
    float,                            # the bytes a model holds per sample
    Dict[str, Callable[[int], int]],  # query -> (B -> its working memory)
]:
    '''The working memory of each query as a line in the chunk size ``B``, through the readings at two sizes, one four times the other.
    On numpy a small run is mostly what does not depend on ``B``, so the sizes grow until four times the samples take nearly four
    times the memory in every query.'''
    size = _SMALLEST_CHUNK[use_jax]
    (_, low), (held, high) = (_query_memory(*problem, b, use_jax) for b in (size, 4 * size))
    while not use_jax and size < 1024 and any(high[name] < 3.4 * low[name] for name in low):
        size, low = 4 * size, high
        held, high = _query_memory(*problem, 4 * size, use_jax)

    def line(a, b):                                                  # the readings at size and at 4 size
        slope = max(b - a, 0) / (3 * size)
        return lambda B: math.ceil(max(a - slope * size, 0) + slope * B)
    return held, {name: line(low[name], high[name]) for name in low}


def _chunked_bytes(
        batch:  Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        size:   int,
) -> int:  # what batch.chunked(size) takes, its padding included, read off two small batches
    n = batch.n_measurements
    stored = []
    for few in (4, 6):                                               # samples, in chunks of 2
        small = lambda batch, few=few: batch.take(np.arange(few) % batch.n_measurements).chunked(2)
        small = jax.eval_shape(small, batch) if tree_contains_jax(batch.sample) else small(batch)
        stored.append(_stored_bytes((small.sample, small.y, small.block_weight, small.full_weight)))
    return stored[0] + (stored[1] - stored[0]) * (-(-n // size) * size - 4) // 2


def _chunk_sizes(
        batch:    Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        use_jax:  bool,
) -> List[Optional[int]]:  # the chunk sizes a plan may take, largest first; None: the whole batch at once
    n = batch.n_measurements
    return [None] + [2 ** k for k in reversed(range(n.bit_length()))
                     if _SMALLEST_CHUNK[use_jax] <= 2 ** k < n and (n % 2 ** k == 0 or batch._has_a_zero_sample)]


def _account(
        *problem:  Any,            # the arguments of _query_memory before size
        size:      Optional[int],  # B; None: the whole batch at once
        lines:     Optional[Tuple[float, Dict[str, Callable[[int], int]]]] = None,   # _memory_lines of the problem; None: jax only,
                                                                                    #   XLA's figures for these very chunks
) -> Dict[str, int]:  # 'batch', 'held', 'working', 'total'
    '''The memory of a fit of ``batch.chunked(size)``, as :py:func:`plan_within` states it.'''
    batch = problem[1]
    n = batch.n_measurements
    chunk_size, samples = (n, n) if size is None else (size, -(-n // size) * size)
    if lines is None:
        per_sample, working = _query_memory(*problem, chunk_size, True, samples=n)
    else:
        per_sample, working = lines[0], {name: line(chunk_size) for name, line in lines[1].items()}
    out = dict(batch=_stored_bytes((batch.sample, batch.y, batch.block_weight, batch.full_weight)) if size is None
               else _chunked_bytes(batch, size), held=round(per_sample * samples), working=max(working.values()))
    out['total'] = sum(out.values())
    return out


def plan_within(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the start of the fit (uniform: as for local_model)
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
    """A plan, and a chunk size ``B``, for a fit within ``memory`` bytes. Fit ``batch.chunked(B)`` with the plan; where ``B`` is
    ``None`` the whole batch fits at once: fit it as it is. The batch is not changed here, and no fit is run.

    **How it chooses.** ``B`` is the largest that fits, of the whole batch and the powers of 2 below the number of samples (few sizes,
    so few compiled programs), from 256 up on jax and 16 on numpy, the smallest size it measures. The hold list is ``plan``'s where it
    fits at that ``B``, else ``()``: the list goes before the chunk shrinks, since holding nothing costs a Gauss-Newton product about a
    sixth more time and a small chunk can cost several times as much. So more memory never gives a smaller ``B``. ``B`` does not grow
    past ``enough`` bytes of working memory, where a larger chunk no longer saved time; the default was measured on one kind of GPU
    (NVIDIA A100). ``chunk_ndim`` is chosen here, and the other settings of ``plan`` are kept, and in force where memory is measured. If
    nothing fits, a ``ValueError`` gives the numbers. A batch that cannot be padded (entries, and the probe of a tensor with one mode:
    :py:meth:`EntriesBatch.chunked`) is offered the sizes that divide its number of samples only.

    **What it predicts**, in bytes:

    - ``'batch'``: the batch, in its chunks, with its padding, the samples that fill the last chunk.
    - ``'held'``: what a model holds (``plan.hold``). Exact, as is the batch.
    - ``'working'``: the most that one query takes beside those two: the model's build, the gradient or the Hessian product.
    - ``'total'``: ``batch + held + working``, at most ``memory``. An optimizer frees a model before it builds the next, so what a model
      holds counts once; a callback that keeps the models it is given keeps their memory too.
    - ``'hold_given_up'``: 1 if the hold list was given up, else 0.

    **How the working memory is known.** It is a fixed part plus a part proportional to ``B``, read for each query at two small sizes.
    On jax arrays each query is compiled and not run, and XLA reports its scratch memory. The ``B`` chosen is compiled too: the account
    has the figures of that size, and where they do not fit, the next choice is tried. On a GPU those reports came within 7% of the real
    peak; with jets, the two small sizes can take twice as much per sample as large ones there, so ``B`` can come out half of what
    fits. On numpy the queries are run on a few samples and ``tracemalloc`` gives the peak, which is rougher. The arrays decide, so for a
    fit with ``use_jit=True`` pass jax arrays. A call takes from seconds to a minute.

    It plans for one device, a limitation: a ``plan`` with a ``mesh`` raises. For several, call it without the mesh on one device's
    share of the batch and that device's memory, then put the mesh on the plan returned; the number of chunks must be a multiple of the
    number of devices. Not counted: the arrays of the size of the point (its frame, the vectors of CG), the batch before it was chunked,
    if it is kept, and whatever else is in memory.

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> batch = bfit.ApplyBatch((), [np.random.randn(100000, N) for N in (4, 5, 6)], np.random.randn(100000))   # 13 MB
    >>> plan, B, account = bfit.plan_within(ManifoldGeometryOps(), batch, x, memory=40e6)
    >>> print(plan.chunk_ndim, B < 100000, account['batch'] < account['total'] <= 40e6)
    1 True True
    >>> model = bfit.local_model(ManifoldGeometryOps(), batch.chunked(B), x, plan=plan)
    >>> bfit.plan_within(ManifoldGeometryOps(), batch, x, memory=1e6)     # doctest: +ELLIPSIS
    Traceback (most recent call last):
        ...
    ValueError: plan_within: no plan fits in 1,000,000 bytes. The batch alone takes 12,800,000; ...
    """
    match_types(plan_within, {**locals(), 'x_cores': _cores_of(x_cores)}, given=_jets_given(batch), first=('x_cores',))
    exact = _check_hessian(hessian, 'plan_within', _HESSIAN_MODES + ('switch',)) != 'gauss_newton'     # 'switch' builds exact models
    given = Plan() if plan is None else plan
    if given.mesh is not None:
        raise ValueError("plan_within: the plan has a mesh, and plan_within plans for one device, a limitation. Call it without the mesh, on one "
                         "device's share of the batch and that device's memory; then put the mesh on the plan it returns "
                         "(dataclasses.replace(plan, mesh=mesh)), and split a number of chunks that is a multiple of the number of devices.")
    use_jax = tree_contains_jax((x_cores, batch.sample, batch.y))
    n = batch.n_measurements

    def problem(hold):
        return geom, batch, x_cores, regularizer, 'exact' if exact else 'gauss_newton', dc.replace(given, chunk_ndim=1, hold=hold)

    @ft.lru_cache(maxsize=None)
    def lines(hold):
        return _memory_lines(*problem(hold), use_jax=use_jax)

    def account(size, hold, compiled=False):                      # the working memory by the lines, or XLA's for these very chunks
        return dict(_account(*problem(hold), size=size, lines=None if compiled else lines(hold)),
                    hold_given_up=int(hold != given.hold))

    smallest = _SMALLEST_CHUNK[use_jax]
    sizes = _chunk_sizes(batch, use_jax)
    if enough is not None:
        most = lambda size: max(line(n if size is None else size) for line in lines(given.hold)[1].values())
        sizes = [size for size in sizes if most(size) <= enough] or sizes[-1:]
    tried = []
    for size in sizes:
        for hold in dict.fromkeys((given.hold, ())):
            predicted = account(size, hold)
            if use_jax and predicted['total'] <= memory:
                predicted = account(size, hold, compiled=True)
            if predicted['total'] <= memory:
                return dc.replace(given, chunk_ndim=None if size is None else 1, hold=hold), size, predicted
            tried.append((predicted['total'], size))
    total, size = min(tried, key=lambda t: t[0])
    alone = account(None, given.hold)['batch']
    padding = 0 if sizes[-1] is None else _chunked_bytes(batch, sizes[-1]) - alone
    raise ValueError(
        'plan_within: no plan fits in {:,} bytes. The batch alone takes {:,}; the smallest plan, {}, would take {:,}.'.format(
            int(memory), alone, 'on the whole batch at once' if size is None else 'in chunks of %d' % size, total)
        + (' Padding the batch to whole chunks of {} adds {:,}.'.format(sizes[-1], padding) if padding else '')
        + ' Give it a larger memory. Smaller chunks than {} are not tried: they are slow.'.format(smallest)
        + ('' if batch._has_a_zero_sample else ' This batch cannot be padded, so only the powers of 2 that divide its {:,} samples '
                                               'are tried.'.format(n)))


def _product_seconds(
        model:    LocalModel,
        p:        Tuple[RaggedOrUniform, RaggedOrUniform],  # a vector at its frame
        repeats:  int,
) -> float:  # the median time of model.hvp(p), after one call that is not timed; on jax the product is one program
    on_jax = tree_contains_jax(p)
    product = jax.jit(LocalModel.hvp) if on_jax else LocalModel.hvp
    ready = jax.block_until_ready if on_jax else lambda value: value
    ready(product(model, p))
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        ready(product(model, p))
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def _three_operand_strings(
        model:  LocalModel,                                 # numpy: a compiled call would hide its steps
        p:      Tuple[RaggedOrUniform, RaggedOrUniform],    # a vector at its frame
) -> List[str]:  # the strings of sampling_steps.THREE_OPERAND_STEPS that model.hvp(p) contracts, in the order of their first use
    used, plain = {}, contractions.jet_contract

    def recording(string, *args, **kwargs):
        used[string] = None
        return plain(string, *args, **kwargs)
    contractions.jet_contract = recording
    try:
        model.hvp(p)
    finally:
        contractions.jet_contract = plain
    return [string for string in used if string in sampling_variables.sampling_steps.THREE_OPERAND_STEPS]


def measured_plan(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the start of the fit (uniform: as for local_model)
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
    """A plan, and a chunk size ``B``, for a fit within ``memory`` bytes, chosen by timing the fit's Hessian product on this machine. Use
    them as those of :py:func:`plan_within`, which chooses by its prediction of the memory alone: fit ``batch.chunked(B)``, or the batch
    as it is where ``B`` is ``None``, with the plan. No fit is run.

    Most fits do not need it. The defaults, the pair with the smallest intermediate result and a chunk from the memory budget, do well on many
    problems. This is the tool for the last speed on a particular one, before a long fit, and it can take many minutes: read what it costs, below.

    **The search.** It starts from the answer of :py:func:`plan_within` and tries one setting at a time, in this order:

    - ``'chunk'``: a quarter, half, double and four times ``B``, of the sizes that :py:func:`plan_within` may return. (Four times, since the time can
      hold still over one doubling and drop at the next: an exact product with jets took 491, 464 and 309 ms at 8,192, 16,384 and
      32,768 samples a chunk, on an NVIDIA A100.)
    - ``'over_orders'``: ``'loop'`` or ``'scan'``, whichever is not in force; for a batch with jets.
    - ``'sites_at_once'``: on the uniform layout with jax arrays.
    - ``'hold'``: the list of ``plan`` and what :py:func:`recomputed_names` adds to it; also ``plan``'s own, if the start gave it up.
    - ``'first_pairs'``, unless ``pairs=False``: at each step of three operands that the product has, each first pair, step after step.

    The fastest value of a setting is kept if it saves more than the fraction ``margin`` of the time before; the default, 3%, is above
    the percent or two by which repeated timings differ. A candidate whose memory does not fit is not run and has no row. The other
    settings of ``plan``, ``compiled`` among them, are kept.

    **What is timed**: the model's :py:meth:`LocalModel.hvp` at ``x_cores`` along a fixed random direction, on the whole batch in its chunks,
    padding included; on jax compiled, as CG runs it. It is the product of the ``hessian`` mode, and for ``'switch'`` the exact one, which
    costs more and is what :py:func:`plan_within` sizes.

    **The rows** of the table: the first is the start (``'setting'`` is ``'start'``, ``'value'`` its ``B``). ``'seconds'`` is the time of a product,
    ``'memory'`` the ``'total'`` of :py:func:`plan_within`'s account for that candidate, ``'kept'`` whether it is in the plan returned.

    **What it costs.** On jax each candidate compiles the build, the gradient and the product for XLA's figure of their memory, and the
    product again to run it: about four programs. **The search over pairs is the slow part**, and ``pairs=False`` skips it. It has three
    candidates at each step, and an apply Gauss-Newton product has 6 steps, an exact product of probes with jets 24. On an NVIDIA A100, on
    medium problems (``d = 6``, mode size 64, ranks 8), a call for the first took 190 seconds, and the pairs alone made the product 1.47 times
    faster; a call for the second was stopped at 20 minutes, at the last step, and no pair had gained 3%. Some pairs took XLA minutes to compile
    on a larger problem, and a compile cannot be interrupted. With ``pairs=False``, eight calls on large problems (``d = 8``, mode size 128, ranks
    16) took 23 to 197 seconds there, and the product became 1.06 to 1.68 times faster. On numpy a candidate's memory is read from small runs, up
    to some seconds each.

    Timing a candidate puts a copy of the batch, in its chunks, beside the batch given, which the account does not count. A numpy
    batch with a jax start keeps the one given off the device.

    What :py:func:`plan_within` refuses is refused here, a ``mesh`` among it. XLA's setting for jets on a GPU changes which chunk is fastest;
    it is read when jax starts, so set it before (:doc:`/howdoi/gpu`).

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> batch = bfit.ApplyBatch((), [np.random.randn(1000, N) for N in (4, 5, 6)], np.random.randn(1000))
    >>> plan, B, table = bfit.measured_plan(ManifoldGeometryOps(), batch, x, memory=40e6, hessian='exact', pairs=False)
    >>> print([(row['setting'], row['value']) for row in table[:3]], table[-1]['setting'])
    [('start', None), ('chunk', 256), ('chunk', 512)] hold
    >>> model = bfit.local_model(ManifoldGeometryOps(), batch if B is None else batch.chunked(B), x, hessian='exact', plan=plan)
    """
    match_types(measured_plan, {**locals(), 'x_cores': _cores_of(x_cores)}, given=_jets_given(batch), first=('x_cores',))
    if repeats < 1:
        raise ValueError('measured_plan: repeats, the number of timed products, is at least 1; got %r' % (repeats,))
    given = Plan() if plan is None else plan
    start, B, predicted = plan_within(geom, batch, x_cores, memory, regularizer, hessian, given)
    hessian = 'gauss_newton' if hessian.lower() == 'gauss_newton' else 'exact'
    use_jax, uniform = tree_contains_jax((x_cores, batch.sample, batch.y)), is_ndarray(_cores_of(x_cores)[1])

    # a model of two samples in numpy: which names and steps its product has, and the shapes of a direction
    few = batch.take(np.arange(2) % batch.n_measurements), x_cores
    small = local_model(geom, *(jax.tree_util.tree_map(np.asarray, few) if use_jax else few), regularizer, hessian,
                        plan=dc.replace(start, chunk_ndim=None))
    random = np.random.default_rng(0)
    direction = cw.corewise_map(lambda a: random.standard_normal(a.shape).astype(a.dtype), small.gradient)

    def seconds(plan, size):
        data = batch if size is None else batch.chunked(size), x_cores, direction
        if use_jax:
            data = jax.tree_util.tree_map(lambda a: jax.device_put(a) if is_ndarray(a) else a, data)
        chunks, x, v = data
        model = _local_model_phases(geom, chunks, x, regularizer, hessian, None, None, plan, None, compiled=use_jax)
        return _product_seconds(model, bgeo._member(geom, use_jax, 'riesz', model.frame, v, model.geom_aux), repeats)

    @ft.lru_cache(maxsize=None)
    def lines(plan):
        return _memory_lines(geom, batch, x_cores, regularizer, hessian, plan, use_jax=use_jax)

    def total(plan, size):                                            # on jax XLA's figure for these very chunks
        plan = dc.replace(plan, chunk_ndim=1)
        return _account(geom, batch, x_cores, regularizer, hessian, plan, size=size, lines=None if use_jax else lines(plan))['total']

    table = [dict(setting='start', value=B, seconds=seconds(start, B), memory=predicted['total'], kept=True)]

    def fastest(setting, candidates, best):                           # candidates: (value, plan, B); best: (plan, B, seconds)
        tried = []
        for value, plan, size in candidates:
            needed = total(plan, size)
            if needed <= memory:
                tried.append((plan, size, seconds(plan, size)))
                table.append(dict(setting=setting, value=value, seconds=tried[-1][2], memory=needed, kept=False))
        if tried:
            k = min(range(len(tried)), key=lambda k: tried[k][2])
            if tried[k][2] < (1 - margin) * best[2]:
                table[k - len(tried)]['kept'] = True
                return tried[k]
        return best

    best = start, B, table[0]['seconds']
    sizes = _chunk_sizes(batch, use_jax)                              # largest first, each half of the one before
    i = sizes.index(B)
    best = fastest('chunk', [(size, dc.replace(start, chunk_ndim=None if size is None else 1), size)
                             for size in sizes[max(i - 2, 0):i + 3][::-1] if size != B], best)

    def changed(setting, values, best):
        return fastest(setting, [(value, dc.replace(best[0], **{setting: value}), best[1]) for value in values], best)

    if any(batch.order):
        now = start.over_orders or ('scan' if uniform else 'loop')
        best = changed('over_orders', ['scan' if now == 'loop' else 'loop'], best)
    if uniform and use_jax:
        best = changed('sites_at_once', [not start.sites_at_once], best)
    longer = given.hold + tuple(name for name in recomputed_names(small) if name not in given.hold)
    best = changed('hold', [hold for hold in dict.fromkeys((given.hold, longer)) if hold != start.hold], best)
    if pairs:
        for string in _three_operand_strings(small, small.riesz(direction)):
            table_of_pairs = dict(best[0].first_pairs)
            best = changed('first_pairs', [{**table_of_pairs, string: pair} for pair in ((0, 1), (0, 2), (1, 2))
                                           if table_of_pairs.get(string) != pair], best)
    return best[0], best[1], table


def _carries_masks(
        x: Tuple,  # a point: ragged cores (B, G); a bare supercore pair; or (cores, masks), a pair of supercores and a pair of masks
) -> bool:  # whether it is the last
    return isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], tuple) and len(x[1]) == 2 and is_ndarray(x[1][0]) and x[1][0].dtype == bool


def _cores_of(
        x: Tuple,  # a point, as _carries_masks
) -> Tuple[RaggedOrUniform, RaggedOrUniform]:  # its cores
    """A point as the signatures state it. One that carries its masks is a point of :py:class:`~t3toolbox.backend.optimization.geometry.UT3ManifoldGeometryOps`
    or its corewise sibling, whose members check the masks against the cores."""
    return x[0] if _carries_masks(x) else x


def _require_closed(
        x_cores:  Tuple,  # the point, as _carries_masks
        who:      str,    # the function, for the message
) -> None:
    """A fit works at boundary legs of size 1, a limitation. A bare supercore pair passes: the geometry that holds its masks has checked them."""
    if _carries_masks(x_cores):
        bgeo._require_closed_legs(x_cores[1], who + ': x_cores')
    elif not is_ndarray(x_cores[1]):
        bgeo._require_boundary_legs_of_size_one(x_cores[1][0].shape[-3], x_cores[1][-1].shape[-1], who + ': x_cores')


def point_objective(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # the raw cores (B, G), ragged or the uniform supercore pair, or (cores, masks), as for local_model
        regularizer: Optional[Regularizer] = None,
        plan: Optional[Plan] = None,  # how the engine runs, for memory and time; None = Plan()
) -> Annotated[NDArray, Spec(shape='C')]:  # f (+ rho(x))
    """The objective at a point with no local model: the fit's ``f`` at the point read as a corewise frame
    (``geom.point_data(x_cores)``: one query wanting ``f``, nothing held), plus the regularizer's ``rho(x)`` read off
    the cores (``geom.point_norm_sq`` for :py:class:`~t3toolbox.backend.optimization.regularization.IdentityRegularizer`; exact for
    any point). The trial points of the line search and the trust region (policy a) and the full-batch checks of
    ``mc_sgd`` and ``adam`` evaluate it, on the full batch.
    The boundary legs of the point have size 1 (``ValueError`` otherwise), a limitation.

    >>> import numpy as np
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.fitting import ApplyBatch
    >>> from t3toolbox.backend.optimization.geometry import CorewiseGeometryOps
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.sampling.apply import t3_apply
    >>> np.random.seed(0)
    >>> x = t3_corewise_randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> ww = [np.random.randn(10, N) for N in (4, 5, 6)]
    >>> y = np.random.randn(10)
    >>> f = bfit.point_objective(CorewiseGeometryOps(), 
    ...                          ApplyBatch((), ww, y), x)
    >>> print(bool(np.isclose(f, 0.5 * np.sum((t3_apply(x, ww) - y) ** 2))))
    True
    """
    match_types(point_objective, {**locals(), 'x_cores': _cores_of(x_cores)}, given=_jets_given(batch), first=('x_cores',))
    _require_closed(x_cores, 'point_objective')
    f, rho = _point_objective_parts(geom, batch, x_cores, regularizer, Plan() if plan is None else plan)
    return f if rho is None else f + rho


def _point_objective_parts(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Tuple[
            Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
            Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
        ],  # as point_objective
        regularizer: Optional[Regularizer],
        plan:        Plan,
) -> Tuple[
    Annotated[NDArray, Spec(shape='C')],            # f
    Optional[Annotated[NDArray, Spec(shape='C')]],  # rho(x); None without a regularizer
]:
    """:py:func:`point_objective`'s two terms, ``(f, rho(x))`` (``rho`` ``None`` without a regularizer): the scored
    misfit and regularization that ``newton_cg`` carries and reports (D9)."""
    if regularizer is not None:
        require_regularizer(regularizer, 'point_objective')
    (f,), _ = fit_variables(geom.point_data(x_cores), batch, ('f',), plan=_keeping_nothing(plan))
    return f, (None if regularizer is None else regularizer.value(geom, x_cores))


def _scored(
        geom: bgeo.GeometryOps,
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_cores: Annotated[
            Tuple[
                Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            Spec(limitations='C=()')
        ],  # as point_objective
        regularizer: Optional[Regularizer],
        plan:        Plan,
        compiled:    bool,  # both terms as one jax program
) -> Tuple[
    float,            # misfit
    Optional[float],  # regularization; None without a regularizer
    float,            # objective
]:
    """The point-route objective of ``x_cores`` as host floats ``(misfit, regularization, objective)``
    (``regularization`` ``None`` without a regularizer; ``objective = misfit + regularization``): what the step
    acceptance of ``newton_cg`` compares and carries (D9)."""
    parts = jitted(_point_objective_parts, (0, 3, 4)) if compiled else _point_objective_parts
    f, rho = parts(geom, batch, x_cores, regularizer, plan)
    misfit, reg = float(f), (None if rho is None else float(rho))
    return misfit, reg, misfit + (reg or 0.0)


def flat_draw(
        batch:       Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],  # the full batch
        batch_size:  int,                # samples per minibatch
) -> Callable[[np.random.Generator], Tuple[Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'], float]]:
    """The **default** minibatch draw: a uniform random subset of ``b = min(batch_size, n)`` of the ``n`` samples
    (``batch.n_measurements``), flat across the whole sample stack ``W``, as ``batch.take(indices)`` returns it, and
    ``gamma = n / b``, the scale that makes the drawn misfit an unbiased estimate of the full one under this uniform
    draw. Returns ``draw(rng) -> (batch, gamma)``, which calls ``rng.choice(n, size=b, replace=False)`` once per draw.
    A user may pass **any** ``draw`` instead (slice ``W``, importance-sample, ...), returning a batch of the same kind
    and jet shape as the full batch and the scale of its estimate; a weight per sample (importance sampling) is each drawn
    sample rescaled (``docs/fitting_and_optimization.md``, section 4.6). The backend does not check it (the frontend
    optimizers do). Host numpy indices; on
    a jax batch the gather runs on device (the optimizer never compiles the draw, only the step)."""
    n = batch.n_measurements
    size = min(batch_size, n)

    def draw(rng):
        return batch.take(rng.choice(n, size=size, replace=False)), n / size
    return draw


if jax_available:
    import jax

    # Register LocalModel as a jax pytree. The DATA are leaves (the batch, the frame, the centers, held, f, the
    # per-frame geometry companion, the curvature state); the STATICS are aux (geometry, regularizer, plan).
    #
    # This is what makes the jit cache key value-based: the geometry is a frozen dataclass whose parameters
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
        dyn, skel = partition_static((m.batch, m.frame, m.centers, m.held, m.f, m.geom_aux, m.curvature, m.misfit_scale))
        return dyn, (m.geom, m.regularizer, m.plan, skel)

    def _unflatten_local_model(aux, children):
        batch, frame, centers, held, f, geom_aux, curvature, misfit_scale = rebuild_static(children, aux[3])
        return LocalModel(aux[0], batch, aux[2], frame, centers, held, f, aux[1], geom_aux, curvature, misfit_scale)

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
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks: Union[
            Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],  # uniform: per element of the stack
        tt_ranks: Union[
            Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]],  # a hashable group label per mode; None = unshared
) -> bool:  # every element of the stack has its minimal ranks (integer arithmetic only)
    minimal_tucker, minimal_tt = ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks, sharing=sharing)
    return bool(np.all(np.asarray(tucker_ranks) == np.asarray(minimal_tucker))
                and np.all(np.asarray(tt_ranks) == np.asarray(minimal_tt)))


def ragged_minimal(
        x: Annotated[
            Tuple[
                Annotated[Sequence[NDArray], Spec(name='tucker_cores', len='d', elm_shape='C+(n[i], N[i])')],
                Annotated[Sequence[NDArray], Spec(name='tt_cores',     len='d', elm_shape='C+(r[i], n[i], r[i+1])')],
            ],
            Spec(properties='tied if sharing', limitations='squashed')
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
) -> Annotated[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_cores', len='d', elm_shape='C+(m[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], m[i], q[i+1])')],
    ],
    Spec(properties='minimal ranks, squashed, tied if sharing')
]:  # the same tensor at minimal ranks: m[i] <= n[i], q[i] <= r[i]; x itself if already minimal
    """The start of a fit reduced to minimal ranks, the same tensor: the fitting layer's reduction (fitting and
    optimization may require minimal ranks; the rest of the library asks for them only where strictly necessary, so
    this lives here and not beside :py:func:`~t3toolbox.backend.algebra.t3_svd.t3svd`).

    ``x`` itself when its ranks are minimal. Otherwise the uncapped T3-SVD, which is lossless and left-orthogonal;
    then, only if its ranks are still not minimal, a right-to-left
    :py:func:`~t3toolbox.backend.algebra.t3_svd.t3_rank_adjustment_sweep` (``docs/t3svd_minimal_ranks.md``: a sweep
    repairs a rank left behind by a capped truncation). Each check is integer arithmetic on the ranks. With
    ``sharing`` minimality is the shared notion and both steps are the grouped ones, which keep tied factors tied;
    the factors are the caller's to tie. Boundary legs wider than 1 are refused: fitting works at boundary size 1.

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
    s = match_types(ragged_minimal, locals(), notes={'x': bgeo._CLOSE_FIRST})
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
        x: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
                Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
                Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
                Annotated[
                    Tuple[
                        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
                        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
                    ],
                    Spec(name='masks')
                ],
            ],
            Spec(properties='tied if sharing', limitations='squashed')
        ],
        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='minimal ranks, squashed, prefix masks, tied if sharing')
]:  # the same tensor at minimal ranks, read through its masks; x itself if already minimal. mm and mq are prefixes, but at
    #   the two boundary legs: mq[0] = mr[0], mq[d] = mr[d]
    """The uniform twin of :py:func:`ragged_minimal`: the same three steps on the uniform layer
    (:py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3svd`, then if needed
    :py:func:`~t3toolbox.backend.algebra.ut3_svd.ut3_rank_adjustment_sweep`), the ranks read from the masks, per
    element of the stack, after moving real slots with gaps between them to the front, except those of the boundary legs, which stay
    where they are. The padded widths are kept.
    A uniform manifold fit needs this: its geometry holds the masks of the start fixed, the retraction puts the real slots first,
    and from a start that is not minimal the retraction drops to the realizable rank and leaves those masks behind
    (:py:meth:`~t3toolbox.backend.optimization.geometry.UniformManifoldGeometryOps.from_point`).

    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
    >>> from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
    >>> from t3toolbox.backend.optimization.fitting import uniform_minimal
    >>> np.random.seed(0)
    >>> cores, shape, masks = t3_to_ut3(t3_corewise_randn((3, 5, 2), (3, 5, 2), (1, 6, 6, 1)))
    >>> y = uniform_minimal((*cores, shape, masks))
    >>> print(y[3][0].sum(axis=-1), y[3][1].sum(axis=-1))                   # the ranks, read through the masks
    [3 5 2] [1 3 2 1]
    """
    s = match_types(uniform_minimal, locals(), notes={'x': bgeo._CLOSE_FIRST})
    shape = s['N']
    cores, masks = ut3_masking._real_slots_first(x[:2], x[3])
    rank_of = lambda masks: tuple(np.asarray(m).sum(axis=-1) for m in masks)
    if _is_minimal(shape, *rank_of(masks), sharing):
        return x if masks is x[3] else (*cores, x[2], masks)
    cores, masks, _, _ = ut3_svd.ut3svd(cores, x[2], masks, sharing=sharing)
    if not _is_minimal(shape, *rank_of(masks), sharing):
        cores, masks = ut3_svd.ut3_rank_adjustment_sweep(cores, x[2], masks, 'right_to_left', sharing=sharing)
    return (*cores, x[2], masks)


# --------------------------------------------------------------------------------------------------
# The augmented start: the start of a fit continued at higher ranks
# --------------------------------------------------------------------------------------------------
@ft.lru_cache(maxsize=None)     # one entry per sharing and plan
def _augmented_misfit_gradient(
        sharing:  Optional[Tuple],  # a group label per mode, as a tuple; None = unshared
        plan:     Plan,
) -> Callable:
    """The ``hint_values`` of the ragged alignment: the misfit gradient at a frame, the old point's centers padded there. Its hint is the batch and the old centers. The
    engine gives a covector by its values on the frame, which is what the alignment asks for. The chain is whole, so there is nothing beyond its ends.

    With shared factors a fit moves in the tied directions alone, and the hint is the gradient there. Tying changes the values of ``V`` beyond ``D``, which are then those of
    the Riesz image, and leaves ``H``, and ``V`` along ``D``, where it is ``H`` with ``U`` put into it."""
    def hint_values(frame, hint):
        batch, old_centers = hint
        centers = augmented_frames.fv_augmented_centers(old_centers, frame)
        ((V, H),), _ = fit_variables(frame, batch, ('g',), plan=_keeping_nothing(plan), centers=centers)
        if sharing is not None:
            D, U, _, _ = frame
            geom = bgeo.ManifoldGeometryOps().with_sharing(sharing, tuple(int(D_i.shape[-1]) for D_i in D))
            beyond_D, _ = geom.riesz(frame, (V, H), aux=geom.precompute(frame, centers))
            V = tuple(V_i + contractions.contract('Cun,Cno->Cuo', contractions.contract('Canb,Caub->Cun', H_i, U_i), D_i) for V_i, H_i, U_i, D_i in zip(beyond_D, H, U, D))
        return (V, H), (None, None)
    return hint_values


@ft.lru_cache(maxsize=None)     # one entry per sharing and plan: a stable function, a static of the compiled alignment
def _augmented_misfit_gradient_uniform(
        sharing:  Optional[Tuple],  # a group label per mode, as a tuple; None = unshared
        plan:     Plan,
) -> Callable:
    """:py:func:`_augmented_misfit_gradient` on the uniform layer. The old masks belong to the hint."""
    def hint_values(frame, hint, shape, frame_masks):
        batch, old_centers, old_masks = hint
        nD, nU, rL, rR = (m.shape[-1] for m in frame_masks)
        centers = uniform_augmented_frames.ufv_augmented_centers(old_centers, shape, old_masks, nD, nU, rL, rR)
        data = (*frame, shape, frame_masks)
        ((V, H),), _ = fit_variables(data, batch, ('g',), plan=_keeping_nothing(plan), centers=centers)
        if sharing is not None:
            geom = bgeo.UT3ManifoldGeometryOps(tuple(shape)).with_sharing(sharing)
            beyond_D, _ = geom.riesz(data, (V, H), aux=geom.precompute(data, centers))
            D, U, _, _ = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
            V = beyond_D + contractions.contract('dCun,dCno->dCuo', contractions.contract('dCanb,dCaub->dCun', H, U), D)
        return (V, H), (None, None)
    return hint_values


_ALIGNED_ONE_AT_A_TIME = {'x_old': 'It takes no stack: the alignment stops on a tolerance, so each element needs its own number of passes. '
                                   'Start the elements one at a time.'}


def augmented_start(
        batch: Union['ProbeBatch', 'ApplyBatch', 'EntriesBatch'],
        x_old: Annotated[
            Tuple[
                Annotated[RaggedOrUniform, Spec(name='tucker_cores', len='d', elm_shape='C+(old_n[i], N[i])')],
                Annotated[RaggedOrUniform, Spec(name='tt_cores',     len='d', elm_shape='C+(old_r[i], old_n[i], old_r[i+1])')],
            ],
            Spec(limitations='C=()')
        ],  # the old point: ragged, or a uniform T3's .data, these two and its shape and masks; rank 0 = the zero tensor; squashed: a limitation
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode: the geometry's

        oversampling:        int   = ALIGN_OVERSAMPLING,        # as fv_aligned_augmented_frame
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,

        plan: Optional[Plan] = None,  # how the engine runs, for memory and time; None = Plan()
) -> Tuple[
    Tuple[Tuple, Tuple],  # the start (frame, centers), at the target ranks; uniform: frame .data at the widths of
                          #   x_old's frame, centers two supercores
    Tuple[float, ...],    # the movement of each pass
    float,                # the seconds of the whole call, to a synchronized end
]:
    """The start of a fit continued at higher ranks: the old point at the target ranks, as a base point whose frame is
    aligned with the misfit gradient (user guide :doc:`/aligned_augmented_frame`).

    The old frame is the frame of ``x_old`` (the empty frame for the zero tensor); the alignment is the layer's
    ``fv_aligned_augmented_frame`` / ``ufv_aligned_augmented_frame`` with the hint ``g``, the misfit gradient on
    ``batch``, which each pass evaluates at its own frame with the old point's centers padded there. The centers of the start are the old point's, padded: the
    start is ``x_old`` at the target ranks. A uniform start has the widths of the frame of ``x_old``
    (``ufv_frame_widths(N, n, r)``), so the ranks change its masks only; its new slots follow the last real one of each edge, and if the width has no
    room for them, ``ValueError`` is raised, and ``ut3_widened`` makes room first. With ``use_jit`` and the masks of ``x_old`` on jax, one compiled loop serves
    every set of ranks. ``max_passes=0`` is the hint-free augmented start; any other has to be above ``oversampled_passes``.
    ``x_old`` has no stack (the loop stops on a tolerance; align the elements one at a time), and boundary legs of size 1. The
    seconds are those of the whole call, so that the alignment's cost can be set against the fit's.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.optimization.optimizers as bopt
    >>> import t3toolbox.backend.optimization.fitting as bfit
    >>> from t3toolbox.backend.optimization.fitting import ProbeBatch
    >>> from t3toolbox.backend.optimization.geometry import ManifoldGeometryOps
    >>> from t3toolbox.backend.optimization.fitting import augmented_start
    >>> np.random.seed(0)
    >>> shape = (5, 6, 5)
    >>> ww = [np.random.randn(60, n) for n in shape]
    >>> batch = ProbeBatch((), ww, t3.TuckerTensorTrain.randn(shape, (3, 4, 3), (1, 3, 3, 1)).probe(ww))
    >>> x_old = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    >>> start, movements, seconds = augmented_start(batch, x_old.data, (3, 4, 3), (1, 3, 3, 1))
    >>> [D.shape[0] for D in start[0][0]], len(movements) <= 9
    ([3, 4, 3], True)

    Newton starts from it, at ``x_old`` zero-padded to the target ranks:

    >>> x0 = x_old.resize(shape, (3, 4, 3), (1, 3, 3, 1))
    >>> x, stats = bopt.newton_cg(bgeo.ManifoldGeometryOps(), batch, x0.data, max_newton=3, start_base_point=start)
    >>> bool(np.isclose(stats['losses'][0], bfit.point_objective(bgeo.ManifoldGeometryOps(), batch, x0.data)))
    True
    """
    match_types(augmented_start, {**locals(), 'x_old': x_old[:2]}, given=_jets_given(batch), first=('x_old',), notes=_ALIGNED_ONE_AT_A_TIME)
    t_start = time.perf_counter()
    uniform = len(x_old) == 4
    tucker, tt = ((np.asarray(m).sum(axis=-1) for m in x_old[3]) if uniform else
                  (np.array([B.shape[-2] for B in x_old[0]]), np.array([G.shape[-3] for G in x_old[1]])))
    bgeo._require_boundary_legs_of_size_one(int(tt[0]), int(tt[-1]) if uniform else x_old[1][-1].shape[-1],
                                            'augmented_start: x_old')
    zero = bool(np.any(tucker == 0) or np.any(tt[1:] == 0))     # any Tucker or interior TT rank 0: the zero tensor
    use_jax = tree_contains_jax(x_old[:2])
    sharing = None if sharing is None else tuple(sharing)
    plan = Plan() if plan is None else plan
    options = dict(sharing=sharing, oversampling=oversampling, oversampled_passes=oversampled_passes,
                   max_passes=max_passes, tol=tol, seed=seed, use_jit=use_jit)
    if uniform:
        n, N, r = x_old[0].shape[-2:] + x_old[1].shape[-1:]
        if max(tucker_ranks) > n or max(tt_ranks) > r:
            raise ValueError('augmented_start: the target ranks %s and %s do not fit the padded widths of x_old, n=%d and r=%d. '
                             'Widen it first: x_old.widened(n=%d, r=%d).'
                             % (tuple(tucker_ranks), tuple(tt_ranks), n, r, max(n, *tucker_ranks), max(r, *tt_ranks)))
        if zero:
            legs = x_old[3][1][0], x_old[3][1][-1]
            old_frame, frame_masks = uniform_augmented_frames.ufv_empty_frame(x_old[2], N, (), *legs, use_jax=use_jax)
            old_centers = tuple(get_backend(True, use_jax)[0].zeros(widths, dtype=x_old[0].dtype) for widths in ufv_operations.ufv_coordinate_shapes(old_frame))
            if tree_contains_jax(x_old[3]):                                    # the masks stay data where they are
                frame_masks = tree_to_jax(tuple(frame_masks))
        else:
            compiled = bool(use_jit) and tree_contains_jax(x_old[3])          # with the masks as data, the program that newton_cg runs too
            (*old_frame, _, frame_masks), old_centers = bgeo._member(
                bgeo.UT3ManifoldGeometryOps(tuple(int(N_) for N_ in x_old[2])), compiled, 'base_point',
                (tree_to_jax(tuple(x_old[:2])) if compiled else tuple(x_old[:2]), x_old[3]))
            old_frame = tuple(old_frame)
        widths = ufv_masking.ufv_frame_widths(N, n, r)
        shape = x_old[2]
        old_masks = frame_masks
        target = ranks.compute_orthogonal_representation_ranks(shape, tucker_ranks, tt_ranks)
        stores, frame_masks, _, _, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
            old_frame, shape, old_masks, *target, *widths, (batch, old_centers, old_masks), _augmented_misfit_gradient_uniform(sharing, plan), **options)
        movements = np.asarray(movements)
        movements = movements[~np.isnan(movements)]                                       # nan: a pass that was not needed
        if tree_contains_jax(stores):                                                     # use_jit, from a point in numpy
            old_centers = tree_to_jax(old_centers)
        centers = uniform_augmented_frames.ufv_augmented_centers(old_centers, shape, old_masks, *widths)
        frame = (*stores, shape, frame_masks)
    else:
        old_frame, old_centers = augmented_frames.fv_empty_frame([B.shape[-1] for B in x_old[0]], use_jax=use_jax), None
        if not zero:
            old_frame, old_centers = t3_orthogonal_representations(x_old)
        target = ranks.compute_orthogonal_representation_ranks([B.shape[-1] for B in x_old[0]], tucker_ranks, tt_ranks)
        frame, _, _, movements = augmented_frames.fv_aligned_augmented_frame(old_frame, *target, (batch, old_centers), _augmented_misfit_gradient(sharing, plan), **options)
        centers = augmented_frames.fv_augmented_centers(old_centers, frame)
    tree_block_until_ready((frame, centers))
    return (frame, centers), tuple(np.asarray(movements).tolist()), time.perf_counter() - t_start
