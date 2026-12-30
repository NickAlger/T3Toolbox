# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Edge weights: diagonal matrices on the internal edges of a Tucker tensor train, or on the coordinates of a tangent. Experimental:
the interface may change in any release.

:py:class:`T3Weights` weighs a T3 and :py:class:`T3FrameWeights` the coordinates of a tangent, as a metric; ``UT3Weights`` and ``UT3FrameWeights``
are their uniform twins. The functions absorb weights into an object, or take its weighted norm and inner product. :doc:`/weighting`
explains them; :py:mod:`t3toolbox.experimental.weights_backend` has the same on raw data.

A uniform weight holds its masks. A T3 or a tangent of :py:mod:`t3toolbox.uniform` does not, so a function takes them in ``masks=``, and refuses weights
whose masks are others. Here masks are constants of a program that ``jax.jit`` compiles: use them from the enclosing scope, not as an argument.

Not to be confused with the weights of a fit, which weigh the data (:py:class:`~t3toolbox.fitting.ProbeBatch`).
"""
import functools as ft
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.sharing as backend_sharing
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.experimental.weights_backend as weights_backend
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform.tangent_vectors as ubvf_apart  # these hold no masks: the caller gives them beside
import t3toolbox.uniform.tucker_tensor_train as ut3_apart
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, class_pattern, match_types
from t3toolbox.tangent_vectors import T3Tangent
from t3toolbox.tucker_tensor_train import TuckerTensorTrain
from t3toolbox.uniform.masks import UT3FrameMasks
from t3toolbox.uniform.tangent_vectors import UT3TangentSupercores
from t3toolbox.uniform.tucker_tensor_train import UT3Supercores
from t3toolbox.uniform_tangent_vectors import UT3Tangent
from t3toolbox.uniform_tucker_tensor_train import UT3Masks, UniformTuckerTensorTrain, _from_data

__all__ = [
    'T3Weights',
    'UT3Weights',
    'T3FrameWeights',
    'UT3FrameWeights',
    't3_absorb_weights',
    't3_weighted_norm',
    't3_weighted_inner',
    'ut3_absorb_weights',
    'ut3_weighted_norm',
    'ut3_weighted_inner',
    'absorb_weights',
    'weighted_norm',
    'weighted_inner',
]


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class T3Weights(common.ExplicitEquality):
    """Diagonal weights on the internal edges of a :py:class:`TuckerTensorTrain` -- one vector per edge.

    A weight is a diagonal matrix inserted on a network edge (stored as its diagonal vector). Two edge
    families: **Tucker-rank** edges ``nᵢ`` (between each Tucker factor and its TT core, ``len=d``) and
    **TT-bond** edges ``rᵢ`` (between neighbouring TT cores, ``len=d+1``, the boundary legs ``r₀``, ``r_d`` included). The
    represented tensor is ``absorb_weights(x, W).to_dense()``; the plain (unweighted) network norm squares
    the inserted diagonal, so ``diag(1/σ)`` penalises by ``1/σ²``. Batching mirrors ``TuckerTensorTrain``:
    every vector is ``stack_shape + (rank,)`` (the frame/core stack ``C``); one object holds a stack of
    weights.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)).t3svd()[0]   # the cores the weights belong to
    >>> W = t3w.T3Weights.from_t3svd(x)          # the singular values are the canonical weight object
    >>> print(W.tucker_ranks, W.tt_ranks)
    (2, 2, 2) (1, 2, 2, 1)
    >>> xw = t3w.t3_absorb_weights(x, W)            # shape-preserving; ranks unchanged
    >>> print(xw.ranks == x.ranks)
    True
    """
    tucker_weights:  Annotated[Tuple[NDArray, ...], Spec(len='d',   elm_shape='C+(n[i],)')]
    tt_weights:      Annotated[Tuple[NDArray, ...], Spec(len='d+1', elm_shape='C+(r[i],)')]

    @cached_property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i],)')],
    ]:
        return self.tucker_weights, self.tt_weights

    @cached_property
    def d(self) -> int:
        return len(self.tucker_weights)

    @cached_property
    def tucker_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(n[0],...,n[d-1])')]:
        return tuple(int(w.shape[-1]) for w in self.tucker_weights)

    @cached_property
    def tt_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(r[0],...,r[d])')]:
        return tuple(int(w.shape[-1]) for w in self.tt_weights)

    @cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        return self.tucker_weights[0].shape[:-1]

    def validate(self) -> None:
        """Check that the vectors fit together: ``d`` Tucker weights and ``d+1`` TT weights, at least one mode, and
        one stack on every vector. A misfit raises ``ValueError`` (``TypeError`` for a wrong container) naming the
        vectors."""
        tucker_pattern, tt_pattern = class_pattern(T3Weights).body.patterns
        s = match_types('T3Weights', tucker_weights=(self.tucker_weights, tucker_pattern),
                        tt_weights=(self.tt_weights, tt_pattern))
        if s['d'] < 1:
            raise ValueError('T3Weights: tucker_weights is empty; weights are for a Tucker tensor train of at least '
                             'one mode.')

    def __post_init__(self) -> None:
        self.validate()

    def has_shared_tucker_weights(
            self,
            sharing:  Annotated[Sequence, Spec(len='d')],  # one hashable group label per mode
            rtol:     Optional[float] = None,                        # relative tolerance on the Tucker-weight deviation
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if the Tucker weights are equal within every sharing group --
        i.e. these weights are COMPATIBLE with the sharing partition: absorbing them into a tied
        T3 keeps it tied (Tucker weights scale the factors; equal group weights scale a shared
        factor identically). TT-bond weights are unconstrained (they never touch the factors).

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Non-enforcing checker (see :py:func:`~t3toolbox.experimental.weights_backend.t3_tucker_weights_sharing_residual`):
        absorbing group-unequal weights is legitimate -- it just unties the result. Weights built
        from the grouped T3-SVD (``from_t3svd(x, sharing=...)``) are group-equal by construction,
        and ``reciprocal``/``sqrt``/``concatenate``/``kronecker`` preserve group-equality.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.experimental.weights as t3w
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1))
        >>> tk, tt = x.data
        >>> xs = t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt)         # a tied point
        >>> W = t3w.T3Weights.from_t3svd(xs, sharing=(0, 0, 1))           # the grouped spectra
        >>> print(bool(W.has_shared_tucker_weights((0, 0, 1))))
        True
        >>> W2 = t3w.T3Weights.from_t3svd(xs)                             # per-mode spectra: unequal
        >>> print(bool(W2.has_shared_tucker_weights((0, 0, 1))))
        False
        >>> xa = t3w.t3_absorb_weights(xs, W.reciprocal())                # compatible weights ...
        >>> print(bool(np.all(xa.has_shared_tucker_factors((0, 0, 1))))) # ... keep the T3 tied
        True
        """
        match_types(T3Weights.has_shared_tucker_weights, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data)
        sharing = tuple(sharing)
        return weights_backend.t3_tucker_weights_shared(self.data, sharing, rtol=rtol)

    def reciprocal(self) -> 'T3Weights':
        """Elementwise ``1/w`` on every edge (e.g. to form inverse-singular-value weights)."""
        return T3Weights(tuple(1.0 / w for w in self.tucker_weights),
                         tuple(1.0 / w for w in self.tt_weights))

    def sqrt(self) -> 'T3Weights':
        """Elementwise ``sqrt`` on every edge."""
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax(self.data))
        return T3Weights(tuple(xnp.sqrt(w) for w in self.tucker_weights),
                         tuple(xnp.sqrt(w) for w in self.tt_weights))

    def reverse(
            self,
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(m[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(q[i],)')
    ]:  # m[i] = n[d-1-i], q[i] = r[d-i]
        """Reverse the mode order (reverses both edge-vector tuples), matching ``TuckerTensorTrain.reverse``."""
        return T3Weights(self.tucker_weights[::-1], self.tt_weights[::-1])

    def allclose(
            self,
            other: 'T3Weights',

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the edge-weight vectors are numerically equal, per stack element:
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the concatenated edge
        vectors (the weights ARE the mathematical object). Weights of other ranks or another stack raise. Bitwise:
        :py:meth:`corewise_equal`; ``==`` is intentionally not defined -- say which you mean."""
        match_types(T3Weights.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data, other.data)
        atol = 0.0 if atol is None else atol
        n_stack = np.ndim(self.tucker_weights[0]) - 1
        use_jax = common.tree_contains_jax((self.data, other.data))
        xnp, _, _ = common.get_backend(False, use_jax)
        diff = corewise.corewise_sub(self.data, other.data)
        dn = corewise.corewise_stack_dot(diff, diff, n_stack) ** 0.5
        rn = xnp.maximum(corewise.corewise_stack_dot(self.data, self.data, n_stack),
                         corewise.corewise_stack_dot(other.data, other.data, n_stack)) ** 0.5
        return dn <= atol + rtol * rn

    def corewise_equal(
            self,
            other: object,  # anything: False but for a T3Weights with the same arrays
    ) -> bool:
        """Bitwise equality of the stored edge vectors (``False`` on mismatch, never raises)."""
        return type(other) is type(self) and corewise.corewise_equal(self.data, other.data)

    def concatenate(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]+n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]+r_other[i],)')
    ]:
        """Per-edge concatenation with ``other`` -- the ``+`` / direct-sum combine (ranks add)."""
        match_types(T3Weights.concatenate, locals())
        return T3Weights(*weights_backend.t3_concatenate_weights(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'T3Weights',
                Spec(name='tucker_weights', len='d',   elm_shape='C+(n_other[i],)'),
                Spec(name='tt_weights',     len='d+1', elm_shape='C+(r_other[i],)')
            ],
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(n[i]*n_other[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(r[i]*r_other[i],)')
    ]:
        """Per-edge Kronecker product with ``other`` -- the Hadamard (elementwise-product) combine (ranks
        multiply): the weights of ``A ⊙ B`` are the Kronecker products of the edge weights."""
        match_types(T3Weights.kronecker, locals())
        return T3Weights(*weights_backend.t3_kronecker_weights(self.data, other.data))

    def unstack(self):  # an array-like tree of T3Weights, one leaf per element of the stack
        """Unstack a stack of weights into an array-like tree (mirrors ``TuckerTensorTrain.unstack``)."""
        result_tuple = stacking.basic_ragged_unstack(self.data, 1)
        return stacking.apply_func_to_leaf_subtrees(result_tuple, lambda x: T3Weights(*x), self.data)

    @staticmethod
    def stack(xx) -> 'T3Weights':  # array-like tree of T3Weights -> one stacked T3Weights
        """Stack an array-like tree of T3Weights into one (mirrors ``TuckerTensorTrain.stack``)."""
        stacking.require_no_empty_branch(xx, 'T3Weights.stack')
        xx_tuples = stacking.apply_func_to_leaf_subtrees(xx, lambda x: x.data, None)
        return T3Weights(*stacking.basic_ragged_stack(xx_tuples))

    @classmethod
    def from_t3svd(
            cls,
            x: 'TuckerTensorTrain',
            **kwargs,  # as x.t3svd takes them
    ) -> Annotated[
        'T3Weights',
        Spec(name='tucker_weights', len='d',   elm_shape='C+(m[i],)'),
        Spec(name='tt_weights',     len='d+1', elm_shape='C+(k[i],)')
    ]:  # the singular values of x.t3svd(**kwargs), whose ranks are m and k
        """The singular values of ``x`` as a weight object -- the canonical (unmodified) σ's, so
        ``from_t3svd(x).reciprocal()`` is the inverse-σ (Grasedyck-Kramer) weighting. ``**kwargs`` pass to
        :py:meth:`t3svd`; the weights are shape-consistent with the ``t3svd`` result (with ``x`` itself when
        ``x`` has minimal ranks, the usual case). The exception is a boundary leg left open that is wider than the rank
        of its unfolding: it has fewer singular values than its size, and the weights do not fit there.

        The σ's are per-coordinate **in the T3-SVD gauge**. As a tangent metric
        (``T3FrameWeights.from_t3weights``) they pair with a frame whose Tucker basis is the singular
        basis -- build it with :py:func:`~t3toolbox.tangent_vectors.t3svd_orthogonal_representations`
        (one SVD, gauge-preserving), not with the default ``t3_orthogonal_representations(x)``, whose
        re-orthogonalization rotates the basis arbitrarily."""
        _, tucker_svals, tt_svals = x.t3svd(**kwargs)
        return cls(tuple(tucker_svals), tuple(tt_svals))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3Weights(common.ExplicitEquality):
    """Diagonal weights on the internal edges of a :py:class:`UniformTuckerTensorTrain` -- the uniform
    twin of :py:class:`~t3toolbox.experimental.weights.T3Weights`.

    One vector per internal edge, packed into two supercores + a :py:class:`UT3Masks` holder:

    - ``tucker_weight_supercore``: ``(d,) + stack_shape + (n,)`` -- the Tucker-rank edges
    - ``tt_weight_supercore``: ``(d+1,) + stack_shape + (r,)`` -- the TT-bond edges
    - ``masks``: **the same two edge masks as the train it weights** (a weight's edges *are* the tensor's
      edges, so it declares the same ranks). This is a genuine precondition, not bookkeeping: under padding the
      masks are all that tell the ranks apart, and :py:func:`ut3_absorb_weights` refuses weights whose masks differ.

    There is deliberately **no ``shape`` field** (unlike ``UniformTuckerTensorTrain``): weights live only
    on the *internal* edges, so a weight has no physical mode legs at all.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x  = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1)).t3svd()[0]   # the cores the weights belong to
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x, n=4, r=3)   # padded ABOVE the real ranks
    >>> W  = t3w.UT3Weights.from_t3weights(t3w.T3Weights.from_t3svd(x), n=ux.n, r=ux.r)
    >>> print(W.tucker_weight_supercore.shape, np.asarray(W.tucker_ranks).tolist())  # padded to 4, real 2
    (3, 4) [2, 2, 2]
    >>> xw = t3w.ut3_absorb_weights(ux, W)      # shape-preserving; masks unchanged
    >>> print(xw.tucker_supercore.shape == ux.tucker_supercore.shape, xw.masks == ux.masks)
    True True

    The padding is a canonical zero, so ``reciprocal`` cannot naively divide (``1/0 = inf`` would poison
    every masked reduction downstream: masking multiplies, and ``0 * inf = nan``). It guards the padding
    instead -- which matters because the Grasedyck-Kramer metric *is* a reciprocal of singular values:

    >>> with np.errstate(divide='ignore'):                             # the naive divide DOES blow up
    ...     naive = 1.0 / W.tucker_weight_supercore
    >>> print(bool(np.isinf(naive).any()))
    True
    >>> Wr = W.reciprocal()                                            # ...the guarded one does not
    >>> print(bool(np.isfinite(Wr.tucker_weight_supercore).all()))
    True
    >>> print(bool(np.isfinite(t3w.ut3_weighted_norm(ux, Wr))))            # so the GK norm stays finite
    True
    """
    tucker_weight_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n,)',   real='(mn[i],)')]
    tt_weight_supercore:      Annotated[NDArray, Spec(shape='(d+1,)+C+(r,)', real='(mr[i],)')]
    masks:                    UT3Masks  # static rank structure: the SAME edge masks as the weighted train

    # ----------------------------------------------------------------- views
    @cached_property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
        Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
    ]:
        """``(tucker_weight_supercore, tt_weight_supercore)``."""
        return self.tucker_weight_supercore, self.tt_weight_supercore

    @cached_property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
        Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ]:
        """Raw-array view, mirroring the fields.

        ``(tucker_weight_supercore, tt_weight_supercore, (2 rank masks))``. Backend ``ut3_*_weights``
        functions take this layout. Note it is a **3-tuple**,
        one shorter than ``UniformTuckerTensorTrain.data`` -- there is no ``shape`` slot."""
        return self.tucker_weight_supercore, self.tt_weight_supercore, self.masks.data

    # ------------------------------------------------- padded (uniform) structure
    @cached_property
    def d(self) -> int:
        """Number of modes."""
        return self.tucker_weight_supercore.shape[0]

    @cached_property
    def n(self) -> int:
        """Padded Tucker rank."""
        return self.tucker_weight_supercore.shape[-1]

    @cached_property
    def r(self) -> int:
        """Padded TT rank."""
        return self.tt_weight_supercore.shape[-1]

    @cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """Stack shape (``()`` if unstacked). Lives at axes ``1 .. len(stack_shape)`` (``d`` is axis 0)."""
        return self.tucker_weight_supercore.shape[1:-1]

    # ------------------------------------------------- original (real) structure
    @cached_property
    def tucker_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        """Real Tucker ranks (from ``tucker_edge_mask``; may vary across the stack)."""
        return self.masks.tucker_edge_mask.sum(axis=-1)

    @cached_property
    def tt_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')]:
        """Real TT ranks (from ``tt_edge_mask``; may vary across the stack)."""
        return self.masks.tt_edge_mask.sum(axis=-1)

    # ----------------------------------------------------------------- validation
    def validate(self) -> None:
        """Check that the supercores and the masks fit together: one ``d``, one stack, one padded width for each of ``n``
        and ``r``, and masks that are boolean numpy arrays. A misfit raises ``ValueError`` (``TypeError`` for a wrong
        container) naming the part."""
        match_types(UT3Weights.validate, locals(), who='UT3Weights')

    def __post_init__(self):
        self.validate()

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3Weights(d=%d, n=%d, r=%d%s)' % (self.d, self.n, self.r, ss)

    # ----------------------------------------------------------------- operations
    def has_shared_tucker_weights(
            self,
            sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
            rtol:     Optional[float] = None,                        # relative tolerance on the Tucker-weight deviation
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True (per stack element) if the MASKED Tucker weights are equal within every sharing
        group -- the uniform twin of
        :py:meth:`~t3toolbox.experimental.weights.T3Weights.has_shared_tucker_weights` (padding is
        don't-care; unequal group rank masks raise). Non-enforcing.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.experimental.weights as t3w
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 5), (3, 3, 2), (1, 3, 2, 1))
        >>> tk, tt = x.data
        >>> uxs = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain((tk[0], tk[0], tk[2]), tt))
        >>> W = t3w.UT3Weights.from_ut3svd(uxs, sharing=(0, 0, 1))
        >>> print(bool(W.has_shared_tucker_weights((0, 0, 1))))
        True
        >>> print(bool(t3w.UT3Weights.from_ut3svd(uxs).has_shared_tucker_weights((0, 0, 1))))
        False
        """
        match_types(UT3Weights.has_shared_tucker_weights, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.supercores)
        return weights_backend.ut3_tucker_weights_shared(self.data, sharing, rtol=rtol)

    def reciprocal(self) -> Annotated['UT3Weights', Spec(properties='prefix masks if self')]:
        """Elementwise ``1/w`` on the real slots (e.g. to form inverse-singular-value weights); the
        padding stays a canonical, **finite** zero rather than becoming ``inf``. Masks unchanged. See
        :py:func:`~t3toolbox.experimental.weights_backend.ut3_reciprocal_weights` for why that guard is
        load-bearing (and why real-slot zeros are deliberately *not* guarded)."""
        return _weights_from_data(weights_backend.ut3_reciprocal_weights(self.data))

    def sqrt(self) -> Annotated['UT3Weights', Spec(properties='prefix masks if self')]:
        """Elementwise ``sqrt`` on the real slots; the padding stays a canonical, finite zero (masks
        unchanged)."""
        return _weights_from_data(weights_backend.ut3_sqrt_weights(self.data))

    def concatenate(
            self,
            other: Annotated[
                'UT3Weights',
                Spec(name='tucker_weight_supercore', shape='(d,)+C+(n_other,)',   real='(mn_other[i],)'),
                Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r_other,)', real='(mr_other[i],)'),
                Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(n_other,)',   value='mn_other'),
                Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(r_other,)', value='mr_other')
            ],
    ) -> Annotated[
        'UT3Weights',
        Spec(name='tucker_weight_supercore', shape='(d,)+C+(n+n_other,)',   real='(mn[i]⊕mn_other[i],)'),
        Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r+r_other,)', real='(mr[i]⊕mr_other[i],)'),
        Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(n+n_other,)',   value='mn⊕mn_other'),
        Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(r+r_other,)', value='mr⊕mr_other')
    ]:
        """Per-edge concatenation with ``other`` -- the ``+`` / direct-sum combine (ranks add, padded
        widths add). The output mask **may go gappy** if either input has rank slack, which is expected
        and correct (``docs/uniform_masks_vs_ranks.md``)."""
        match_types(UT3Weights.concatenate, locals())
        return _weights_from_data(weights_backend.ut3_concatenate_weights(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'UT3Weights',
                Spec(name='tucker_weight_supercore', shape='(d,)+C+(n_other,)',   real='(mn_other[i],)'),
                Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r_other,)', real='(mr_other[i],)'),
                Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(n_other,)',   value='mn_other'),
                Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(r_other,)', value='mr_other')
            ],
    ) -> Annotated[
        'UT3Weights',
        Spec(name='tucker_weight_supercore', shape='(d,)+C+(n*n_other,)',   real='(mn[i]⊗mn_other[i],)'),
        Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r*r_other,)', real='(mr[i]⊗mr_other[i],)'),
        Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(n*n_other,)',   value='mn⊗mn_other'),
        Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(r*r_other,)', value='mr⊗mr_other')
    ]:
        """Per-edge Kronecker product with ``other`` -- the Hadamard (elementwise-product) combine (ranks
        multiply, padded widths multiply). The output mask is **strided/gappy** (the real set is
        ``{a*nB + b}`` over the *padded* width), which is correct; see
        :py:func:`~t3toolbox.experimental.weights_backend.ut3_kronecker_weights`."""
        match_types(UT3Weights.kronecker, locals())
        return _weights_from_data(weights_backend.ut3_kronecker_weights(self.data, other.data))

    def allclose(
            self,
            other: 'UT3Weights',  # with self's masks

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the MASKED edge-weight vectors are numerically equal, per stack element
        (padding is don't-care; norm-based ``atol + rtol * max`` reference). Different rank masks
        raise. Bitwise on the real slots: :py:meth:`corewise_equal`; ``==`` is intentionally not
        defined."""
        match_types(UT3Weights.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.supercores + other.supercores)
        atol = 0.0 if atol is None else atol
        use_jax = common.tree_contains_jax(self.supercores + other.supercores)
        xnp, _, _ = common.get_backend(True, use_jax)
        n = len(self.stack_shape)
        def sq(u, v):   # per family (Tucker (d,), TT (d+1,) lead): (len,)+stack+(w,) -> stack, on the real slots
            return sum(cw.corewise_stack_dot(a, b, 1 + n, mask=m).sum(axis=0) for a, b, m in zip(u, v, self.masks.data))
        a, b = self.supercores, other.supercores
        diff = cw.corewise_sub(a, b)
        dn = sq(diff, diff) ** 0.5
        rn = xnp.maximum(sq(a, a), sq(b, b)) ** 0.5
        return dn <= atol + rtol * rn

    def corewise_equal(
            self,
            other: object,  # anything: False but for a UT3Weights with the same representation
    ) -> bool:
        """Bitwise equality of the stored representation -- masks, and supercores on the real slots
        (the padding is not compared; ``False`` on any mismatch, never raises)."""
        return (type(other) is type(self)
                and cw.corewise_equal(self.masks.data, other.masks.data)
                and cw.corewise_equal(self.supercores, other.supercores, mask=self.masks.data))

    # ----------------------------------------------------------------- constructors
    @classmethod
    def from_ut3svd(
            cls,
            x:      Union['UniformTuckerTensorTrain', 'UT3Supercores'],
            masks:  Union['UT3Masks', None] = None,  # those of a UT3Supercores (None: every slot is real); the other holds its own

            n:  Optional[int] = None,  # padded Tucker width of the result, at least x.n (None: x.n)
            r:  Optional[int] = None,  # padded TT width of the result,     at least x.r (None: x.r)
            **kwargs,                  # passed to the t3svd of x (max_*_ranks, sharing, the boundary arguments)
    ) -> Annotated[
        'UT3Weights',
        Spec(properties='prefix masks'),
        Spec(name='tucker_weight_supercore', shape='(d,)+C+(m,)',   real='(mm[i],)'),
        Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(k,)', real='(mk[i],)'),
        Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(k,)', value='mk')
    ]:  # the singular values of x.t3svd(**kwargs), whose ranks are m and k
        """The singular values of ``x`` as a weight object -- the canonical (unmodified) sigmas, so
        ``from_ut3svd(x).reciprocal()`` is the inverse-sigma (Grasedyck-Kramer) weighting. Uniform twin of
        :py:meth:`~t3toolbox.experimental.weights.T3Weights.from_t3svd`.

        The weights carry the **t3svd result's** masks, at ``x``'s padded widths, so they pair with that
        result -- and with ``x`` itself when ``x`` already has minimal ranks, the real slots of its Tucker edges and interior bonds first:

            ``xs, _, _ = x.t3svd(); W = UT3Weights.from_ut3svd(x); absorb_weights(xs, W)``

        ``n`` and ``r`` zero-pad the weights further, to pair with a wider train; smaller ones raise. As a tangent
        metric (:py:meth:`UT3FrameWeights.from_ut3weights`) they pair with ``x``'s frame when ``x.n`` is at most ``N``
        and ``x.r**2``, which bound the widths of a frame; otherwise, narrow ``x`` first
        (:py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.narrowed`).

        Examples
        --------
        A T3 of :py:mod:`t3toolbox.uniform`, with its masks beside it. Its T3-SVD has the singular values already:

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> import t3toolbox.experimental.weights as t3w
        >>> np.random.seed(0)
        >>> x, masks, ss_tucker, ss_tt = ut3.t3svd(*ut3.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)))
        >>> W = t3w.UT3Weights(ss_tucker, ss_tt, masks)
        >>> print(W.allclose(t3w.UT3Weights.from_ut3svd(x, masks)))
        True
        """
        match_types(UT3Weights.from_ut3svd, locals())
        _, x_masks = _apart(x, masks, 'UT3Weights.from_ut3svd')
        if isinstance(x, UT3Supercores):
            _, masks, tucker_svals, tt_svals = ut3_apart.t3svd(x, x_masks, **kwargs)
        else:
            new_x, tucker_svals, tt_svals = x.t3svd(**kwargs)
            masks = new_x.masks
        if n is not None or r is not None:
            n2 = masks.n if n is None else int(n)
            r2 = masks.r if r is None else int(r)
            if n2 < masks.n or r2 < masks.r:
                raise ValueError(
                    'from_ut3svd: n/r must be >= the padded widths (%d, %d) of x; got (%d, %d). '
                    'These kwargs only GROW the padding; narrow x first (x.narrowed) for smaller weights.'
                    % (masks.n, masks.r, n2, r2))
            xnp, _, _ = common.get_backend(False, common.tree_contains_jax((tucker_svals, tt_svals)))
            if n2 > masks.n:
                tucker_svals = xnp.concatenate(
                    [tucker_svals, xnp.zeros(tucker_svals.shape[:-1] + (n2 - masks.n,))], axis=-1)
            if r2 > masks.r:
                tt_svals = xnp.concatenate(
                    [tt_svals, xnp.zeros(tt_svals.shape[:-1] + (r2 - masks.r,))], axis=-1)
            tkm, ttm = masks.data                    # HOST bool; padded with False (real slots unchanged)
            masks = UT3Masks(
                np.concatenate([tkm, np.zeros(tkm.shape[:-1] + (n2 - masks.n,), dtype=bool)], axis=-1),
                np.concatenate([ttm, np.zeros(ttm.shape[:-1] + (r2 - masks.r,), dtype=bool)], axis=-1))
        return cls(tucker_svals, tt_svals, masks)

    # ----------------------------------------------------------------- mode order and stacking
    def reverse(
            self,
    ) -> Annotated[
        'UT3Weights',
        Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mm[i],)'),
        Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mq[i],)'),
        Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(r,)', value='mq'),
        Spec(properties='prefix masks if self')
    ]:  # mm[i] = mn[d-1-i], mq[i] = mr[d-i]
        """The weights of the train with its modes in the reverse order, matching ``UniformTuckerTensorTrain.reverse``."""
        tkw, ttw, (tkm, ttm) = self.data
        return _weights_from_data((tkw[::-1], ttw[::-1], (tkm[::-1], ttm[::-1])))

    def unstack(self):  # an array-like tree (shaped like C) of unstacked UT3Weights
        """Unstack into an array-like tree of unstacked weights (mirrors ``UniformTuckerTensorTrain.unstack``)."""
        tkw, ttw, (tkm, ttm) = self.data
        tree = stacking.unstack((tkw, ttw, tkm, ttm), axes=tuple(range(1, 1 + len(self.stack_shape))))
        return stacking.apply_func_to_leaf_subtrees(
            tree, lambda leaf: _weights_from_data((leaf[0], leaf[1], (leaf[2], leaf[3]))), (None,) * 4)

    @staticmethod
    def stack(
            xx,  # an array-like tree of UT3Weights
    ) -> 'UT3Weights':
        """Stack an array-like tree of weights into one. Every leaf has the same ``d`` and padded ``(n, r)``; the ranks may
        differ.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> import t3toolbox.experimental.weights as t3w
        >>> np.random.seed(0)
        >>> x = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        >>> W = t3w.UT3Weights.from_t3weights(t3w.T3Weights.from_t3svd(x))
        >>> again = t3w.UT3Weights.stack(W.unstack())
        >>> print(W.stack_shape, again.corewise_equal(W))
        (2,) True
        """
        layouts = set()
        def supercores(w):
            layouts.add((w.d, w.n, w.r))
            return w.supercores
        supercore_tree = stacking.apply_func_to_leaf_subtrees(xx, supercores, None)
        if len(layouts) > 1:
            raise ValueError('UT3Weights.stack: every leaf has the same d and the same padded (n, r); got %s. The ranks may '
                             'differ: pad them alike with from_t3weights(w, n=, r=).' % sorted(layouts))
        mask_tree = stacking.apply_func_to_leaf_subtrees(xx, lambda w: w.masks.data, None)    # apart: masks stay host numpy
        axes = tuple(range(1, 1 + ut3_operations.tree_depth_of_tree_over_leaf(supercore_tree)))
        return _weights_from_data(tuple(stacking.stack(supercore_tree, axes)) + (tuple(stacking.stack(mask_tree, axes)),))

    # ----------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3weights(
            weights:  'T3Weights',
            n:        Optional[int] = None,  # padded Tucker rank (default max rank); pass to match the train's pad
            r:        Optional[int] = None,  # padded TT rank     (default max rank)
    ) -> Annotated['UT3Weights', Spec(properties='prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.experimental.weights.T3Weights` into a uniform one.

        Pass ``n``/``r`` to match the padding of the :py:class:`UniformTuckerTensorTrain` these weights
        will pair with (e.g. ``n=ux.n, r=ux.r``); the defaults pad tightly to the weights' own max rank,
        which only matches a tightly-padded train.

        Raises
        ------
        ValueError
            If ``n`` or ``r`` is below a rank of the weights.
        """
        match_types(UT3Weights.from_t3weights, locals())
        return _weights_from_data(weights_backend.t3weights_to_ut3weights(weights.data, n=n, r=r))

    def to_t3weights(self):  # a T3Weights if C = (), else a nested tree (shaped like C) of them
        """Convert back to ragged form.

        Unstacked: one :py:class:`~t3toolbox.experimental.weights.T3Weights`. Stacked: a nested tree of
        them (a varying-rank stack has no single stacked ``T3Weights``, exactly as for
        :py:meth:`UniformTuckerTensorTrain.to_t3`; ``docs/uniform_ranks_and_varieties.md``).
        """
        def _wrap(res):
            if common.is_ndarray(res[0][0]):   # res = (tucker_weights, tt_weights) leaf
                return T3Weights(*res)
            return tuple(_wrap(w) for w in res)

        return _wrap(weights_backend.ut3weights_to_t3weights(self.data))


def _weights_from_data(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_weight_supercore', shape='(d,)+C+(n,)',   real='(mn[i],)')],
            Annotated[NDArray, Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(r,)', real='(mr[i],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> 'UT3Weights':
    """Wrap a backend weights ``.data`` tuple into a :py:class:`UT3Weights` (the ``_from_data`` twin)."""
    tucker_weight_supercore, tt_weight_supercore, masks = data
    return UT3Weights(tucker_weight_supercore, tt_weight_supercore, UT3Masks(*masks))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class T3FrameWeights(common.ExplicitEquality):
    """Diagonal weights defining a **metric on the tangent coordinates** -- a Grasedyck-Kramer-style
    reweighting of the ``d`` coordinate directions (penalise poorly-informed ones with e.g. ``1/sigma``).

    Four families, each ``len=d`` (one per coordinate core; the weights are a metric on the coordinates):
    ``down`` (on ``H``'s ``nD`` leg), ``up`` (on ``V``'s ``nU`` leg), ``left`` (``H``'s ``rL``),
    ``right`` (``H``'s ``rR``). :py:meth:`T3Tangent.weighted_norm` / :py:meth:`~T3Tangent.weighted_inner`
    absorb these into the coordinate cores and take the coordinate norm/inner -- the frame stays orthonormal
    and untouched.

    **Batching: a weight is FRAME-like** (it is *absorbed into* the coordinates, but it *batches with* the
    frame -- do not conflate the two). Every vector is ``stack_shape + (rank,)``, and that stack is the frame
    stack ``C``, like :py:class:`T3Frame` -- **not** the coordinates' ``K + C``: a weight is one metric per
    base point, shared by all ``K`` tangent vectors at that frame, and it broadcasts over ``K`` for free
    (``C`` is innermost). Pairing with coordinates alone follows the same trailing-stack rule as
    the tangent's coordinates (the weight's stack is the trailing/inner part of theirs); at the
    tangent level, where the frame is present too, the exact ``weights.stack_shape == frame.stack_shape`` is
    enforced.
    """
    down_weights:   Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(nD[i],)')]
    up_weights:     Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(nU[i],)')]
    left_weights:   Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rL[i],)')]
    right_weights:  Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rR[i+1],)')]

    @ft.cached_property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
        Annotated[Tuple[NDArray, ...], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
    ]:
        return self.down_weights, self.up_weights, self.left_weights, self.right_weights

    def allclose(
            self,
            other: 'T3FrameWeights',

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the four weight families are numerically equal, per stack element (norm-based:
        ``atol + rtol * max(||self||, ||other||)``). Structural mismatches raise. Bitwise:
        :py:meth:`corewise_equal`; ``==`` is undefined."""
        match_types(T3FrameWeights.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.data, other.data)
        atol = 0.0 if atol is None else atol
        n_stack = np.ndim(self.down_weights[0]) - 1
        use_jax = common.tree_contains_jax((self.data, other.data))
        xnp, _, _ = common.get_backend(False, use_jax)
        diff = cw.corewise_sub(self.data, other.data)
        dn = cw.corewise_stack_dot(diff, diff, n_stack) ** 0.5
        rn = xnp.maximum(cw.corewise_stack_dot(self.data, self.data, n_stack),
                         cw.corewise_stack_dot(other.data, other.data, n_stack)) ** 0.5
        return dn <= atol + rtol * rn

    def corewise_equal(
            self,
            other: object,  # anything: False but for a T3FrameWeights with the same arrays
    ) -> bool:
        """Bitwise equality of the stored weight vectors (``False`` on mismatch, never raises)."""
        return type(other) is type(self) and cw.corewise_equal(self.data, other.data)

    @ft.cached_property
    def d(self) -> int:
        return len(self.down_weights)

    @ft.cached_property
    def down_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(nD[0],...,nD[d-1])')]:
        return tuple(int(w.shape[-1]) for w in self.down_weights)

    @ft.cached_property
    def up_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(nU[0],...,nU[d-1])')]:
        return tuple(int(w.shape[-1]) for w in self.up_weights)

    @ft.cached_property
    def left_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(rL[0],...,rL[d-1])')]:
        return tuple(int(w.shape[-1]) for w in self.left_weights)

    @ft.cached_property
    def right_ranks(self) -> Annotated[Tuple[int, ...], Spec(len='d')]:  # rR[1], ..., rR[d]
        return tuple(int(w.shape[-1]) for w in self.right_weights)

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        return self.down_weights[0].shape[:-1]

    def validate(self) -> None:
        """Structural: four families each of length d, and one stack C on every vector."""
        down, up, left, right = class_pattern(T3FrameWeights).body.patterns
        match_types('T3FrameWeights', down_weights=(self.down_weights, down), up_weights=(self.up_weights, up),
                    left_weights=(self.left_weights, left), right_weights=(self.right_weights, right))

    def __post_init__(self):
        self.validate()

    def reciprocal(self) -> 'T3FrameWeights':
        """Elementwise ``1/w`` on every family (e.g. inverse-singular-value weights)."""
        return T3FrameWeights(*[tuple(1.0 / w for w in fam) for fam in self.data])

    def sqrt(self) -> 'T3FrameWeights':
        """Elementwise ``sqrt`` on every family."""
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax(self.data))
        return T3FrameWeights(*[tuple(xnp.sqrt(w) for w in fam) for fam in self.data])

    def reverse(
            self,
    ) -> Annotated[
        'T3FrameWeights',
        Spec(name='down_weights',  len='d', elm_shape='C+(mD[i],)'),
        Spec(name='up_weights',    len='d', elm_shape='C+(mU[i],)'),
        Spec(name='left_weights',  len='d', elm_shape='C+(sL[i],)'),
        Spec(name='right_weights', len='d', elm_shape='C+(sR[i+1],)')
    ]:  # mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """Reverse the mode order, swapping ``left``<->``right`` (mirrors :py:meth:`T3Frame.reverse`)."""
        return T3FrameWeights(self.down_weights[::-1], self.up_weights[::-1],
                              self.right_weights[::-1], self.left_weights[::-1])

    def concatenate(
            self,
            other: Annotated[
                'T3FrameWeights',
                Spec(name='down_weights',  len='d', elm_shape='C+(nD_other[i],)'),
                Spec(name='up_weights',    len='d', elm_shape='C+(nU_other[i],)'),
                Spec(name='left_weights',  len='d', elm_shape='C+(rL_other[i],)'),
                Spec(name='right_weights', len='d', elm_shape='C+(rR_other[i+1],)')
            ],
    ) -> Annotated[
        'T3FrameWeights',
        Spec(name='down_weights',  len='d', elm_shape='C+(nD[i]+nD_other[i],)'),
        Spec(name='up_weights',    len='d', elm_shape='C+(nU[i]+nU_other[i],)'),
        Spec(name='left_weights',  len='d', elm_shape='C+(rL[i]+rL_other[i],)'),
        Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1]+rR_other[i+1],)')
    ]:
        """Per-edge concatenation (the ``+`` combine; ranks add)."""
        match_types(T3FrameWeights.concatenate, locals())
        return T3FrameWeights(*weights_backend.fv_concatenate_weights(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'T3FrameWeights',
                Spec(name='down_weights',  len='d', elm_shape='C+(nD_other[i],)'),
                Spec(name='up_weights',    len='d', elm_shape='C+(nU_other[i],)'),
                Spec(name='left_weights',  len='d', elm_shape='C+(rL_other[i],)'),
                Spec(name='right_weights', len='d', elm_shape='C+(rR_other[i+1],)')
            ],
    ) -> Annotated[
        'T3FrameWeights',
        Spec(name='down_weights',  len='d', elm_shape='C+(nD[i]*nD_other[i],)'),
        Spec(name='up_weights',    len='d', elm_shape='C+(nU[i]*nU_other[i],)'),
        Spec(name='left_weights',  len='d', elm_shape='C+(rL[i]*rL_other[i],)'),
        Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1]*rR_other[i+1],)')
    ]:
        """Per-edge Kronecker product (the Hadamard combine; ranks multiply)."""
        match_types(T3FrameWeights.kronecker, locals())
        return T3FrameWeights(*weights_backend.fv_kronecker_weights(self.data, other.data))

    def unstack(self):  # a T3FrameWeights if C = (), else a nested tuple of them, shaped like C
        """Unstack a stack of frame-weights into an array-like tree ."""
        result_tuple = stacking.basic_ragged_unstack(self.data, 1)
        return stacking.apply_func_to_leaf_subtrees(result_tuple, lambda x: T3FrameWeights(*x), self.data)

    @staticmethod
    def stack(
            xx,  # nested tuples of T3FrameWeights
    ) -> 'T3FrameWeights':  # the tree's levels before the weights' own stack
        """Stack an array-like tree of frame-weights into one ."""
        stacking.require_no_empty_branch(xx, 'T3FrameWeights.stack')
        xx_tuples = stacking.apply_func_to_leaf_subtrees(xx, lambda x: x.data, None)
        return T3FrameWeights(*stacking.basic_ragged_stack(xx_tuples))

    @classmethod
    def from_t3weights(
            cls,
            t3_weights: 'T3Weights',
    ) -> Annotated[
        'T3FrameWeights',
        Spec(name='down_weights',  len='d', elm_shape='C+(n[i],)'),
        Spec(name='up_weights',    len='d', elm_shape='C+(n[i],)'),
        Spec(name='left_weights',  len='d', elm_shape='C+(r[i],)'),
        Spec(name='right_weights', len='d', elm_shape='C+(r[i+1],)')
    ]:
        """Build a tangent metric from base-point edge weights (e.g. ``T3Weights.from_t3svd(x)``):
        ``down = up = tucker_weights``, ``left = tt_weights[:-1]``, ``right = tt_weights[1:]``. The TT
        slicing follows the ``Hᵢ`` bond convention (``Hᵢ``'s left bond is TT bond ``i``, right bond
        ``i+1``) -- simple but convention-dependent, hence a named method. The result pairs with a
        **minimal-rank** tangent at ``x`` (where the complement rank ``nU`` equals the Tucker rank ``nD``,
        as for ``t3svd`` output); the Grasedyck–Kramer metric is
        ``T3FrameWeights.from_t3weights(T3Weights.from_t3svd(x)).reciprocal()``."""
        match_types(T3FrameWeights.from_t3weights, locals(), who='%s.from_t3weights' % cls.__name__)
        return cls(*weights_backend.t3weights_to_t3frameweights(t3_weights.data))


@dataclass(frozen=True, eq=False)  # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand
class UT3FrameWeightsMasks(common.ValueHashedMasks):
    """The static rank structure of a :py:class:`UT3FrameWeights`: the frame's slot masks, at the frame stack ``C``.

    Value-hashed (the :py:class:`~t3toolbox.backend.base.common.ValueHashedMasks` mixin) so a rebuilt-but-identical
    holder is the same jit cache key. The left and right masks have ``d`` rows, one per TT slot (the frame's bond
    masks have ``d + 1``)."""
    down_mask:   Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')]
    up_mask:     Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')]
    left_mask:   Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')]
    right_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')]

    def __post_init__(self):
        # Defensive READ-ONLY copies: the value key is cached on this frozen holder.
        for _f in ('down_mask', 'up_mask', 'left_mask', 'right_mask'):
            _m = np.array(getattr(self, _f), copy=True)
            _m.setflags(write=False)
            object.__setattr__(self, _f, _m)

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
        Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
    ]:
        """``(down_mask, up_mask, left_mask, right_mask)``."""
        return self.down_mask, self.up_mask, self.left_mask, self.right_mask


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3FrameWeights(common.ExplicitEquality):
    """Diagonal weights defining a **metric on the tangent coordinates** of a :py:class:`UT3Frame` -- the
    uniform twin of :py:class:`~t3toolbox.experimental.weights.T3FrameWeights`.

    Four families, each ``len=d`` (one per coordinate core), packed into supercores + a
    :py:class:`UT3FrameWeightsMasks` holder: ``down`` (on ``H``'s ``nD`` leg), ``up`` (on ``V``'s ``nU``
    leg), ``left`` (``H``'s ``rL``), ``right`` (``H``'s ``rR``). Absorbed into the **coordinate**
    supercores, leaving the frame orthonormal and untouched -- so it is ``O(ranks)``.

    **Batching: a weight is FRAME-like** (it is *absorbed into* the coordinates, but it *batches with* the
    frame -- do not conflate the two). Every supercore is ``(d,) + C + (size,)`` where ``C`` is the
    **frame** stack, not the coordinates' ``K + C``: one metric per base point, shared by all ``K`` tangent
    vectors at that frame, broadcast over ``K`` for free (``C`` is innermost). There is no ``shape``
    field: weights live only on internal edges.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_tangent_vectors as ubvf
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x  = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> p, _, _ = ubvf.ut3svd_orthogonal_representations(ux)     # the frame the singular values belong to
    >>> frame = p.frame
    >>> v = t3m.MANIFOLD.randn(frame, (3,), entrywise=True)   # 3 tangents at each of 2 base points
    >>> print(frame.stack_shape, v.stack_shape)            # C, then K + C
    (2,) (3, 2)

    The metric is built from the base point's singular values, so it carries ``C`` -- and pairs directly
    with the ``K``-stack of tangents there:

    >>> W = t3w.UT3FrameWeights.from_ut3weights(t3w.UT3Weights.from_ut3svd(ux)).reciprocal()
    >>> print(W.stack_shape)                               # C, NOT K + C
    (2,)
    >>> print(np.asarray(t3w.weighted_norm(v, W)).shape)        # one norm per stacked tangent
    (3, 2)
    """
    down_weight_supercore:   Annotated[NDArray, Spec(shape='(d,)+C+(nD,)', real='(mnD[i],)')]
    up_weight_supercore:     Annotated[NDArray, Spec(shape='(d,)+C+(nU,)', real='(mnU[i],)')]
    left_weight_supercore:   Annotated[NDArray, Spec(shape='(d,)+C+(rL,)', real='(mrL[i],)')]
    right_weight_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(rR,)', real='(mrR[i+1],)')]
    masks:                   UT3FrameWeightsMasks  # static rank structure: the frame's slot masks, at C

    # ----------------------------------------------------------------- views
    @ft.cached_property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
        Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
        Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
        Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
    ]:
        """``(down, up, left, right)`` weight supercores."""
        return (self.down_weight_supercore, self.up_weight_supercore,
                self.left_weight_supercore, self.right_weight_supercore)

    @ft.cached_property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
        Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
        Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
        Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
            ],
            Spec(name='masks')
        ],
    ]:
        """Raw-array view, mirroring the fields: ``(down, up, left, right, (4 rank masks))``. Backend
        ``ufv_*_weights`` / ``utv_weighted_*`` functions take this layout. A **5-tuple** -- one shorter
        than ``UT3Frame.data``, which also carries ``shape``."""
        return self.supercores + (self.masks.data,)

    # ------------------------------------------------- padded (uniform) structure
    @ft.cached_property
    def d(self) -> int:
        return self.down_weight_supercore.shape[0]

    @ft.cached_property
    def nD(self) -> int:
        return self.down_weight_supercore.shape[-1]

    @ft.cached_property
    def nU(self) -> int:
        return self.up_weight_supercore.shape[-1]

    @ft.cached_property
    def rL(self) -> int:
        return self.left_weight_supercore.shape[-1]

    @ft.cached_property
    def rR(self) -> int:
        return self.right_weight_supercore.shape[-1]

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The **frame** stack ``C`` (``()`` if unstacked) -- never the coordinates' ``K + C``."""
        return self.down_weight_supercore.shape[1:-1]

    # ------------------------------------------------- original (real) structure
    @ft.cached_property
    def down_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.down_mask.sum(axis=-1)

    @ft.cached_property
    def up_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.up_mask.sum(axis=-1)

    @ft.cached_property
    def left_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.left_mask.sum(axis=-1)

    @ft.cached_property
    def right_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.right_mask.sum(axis=-1)

    # ----------------------------------------------------------------- validation
    def validate(self) -> None:
        """Check that the supercores and the masks fit together: one ``d``, one stack, one padded width for each of
        ``nD``, ``nU``, ``rL`` and ``rR``, and masks that are boolean numpy arrays. A misfit raises ``ValueError``
        (``TypeError`` for a wrong container) naming the part."""
        match_types(UT3FrameWeights.validate, locals(), who='UT3FrameWeights')

    def __post_init__(self):
        self.validate()

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return ('UT3FrameWeights(d=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)'
                % (self.d, self.nD, self.nU, self.rL, self.rR, ss))

    # ----------------------------------------------------------------- operations
    def reciprocal(self) -> Annotated['UT3FrameWeights', Spec(properties='prefix masks if self')]:
        """Elementwise ``1/w`` on the real slots of all four families (e.g. the inverse-singular-value /
        Grasedyck-Kramer metric); the padding stays a canonical, **finite** zero rather than becoming
        ``inf``. Masks unchanged. See
        :py:func:`~t3toolbox.experimental.weights_backend.ufv_reciprocal_weights`."""
        return _frame_weights_from_data(weights_backend.ufv_reciprocal_weights(self.data))

    def sqrt(self) -> Annotated['UT3FrameWeights', Spec(properties='prefix masks if self')]:
        """Elementwise ``sqrt`` on the real slots of all four families; the padding stays a canonical,
        finite zero (masks unchanged)."""
        return _frame_weights_from_data(weights_backend.ufv_sqrt_weights(self.data))

    def concatenate(
            self,
            other: Annotated[
                'UT3FrameWeights',
                Spec(name='down_weight_supercore',  shape='(d,)+C+(nD_other,)', real='(mnD_other[i],)'),
                Spec(name='up_weight_supercore',    shape='(d,)+C+(nU_other,)', real='(mnU_other[i],)'),
                Spec(name='left_weight_supercore',  shape='(d,)+C+(rL_other,)', real='(mrL_other[i],)'),
                Spec(name='right_weight_supercore', shape='(d,)+C+(rR_other,)', real='(mrR_other[i+1],)'),
                Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD_other,)', value='mnD_other'),
                Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU_other,)', value='mnU_other'),
                Spec(name='masks.left_mask',        tags='HOST bool', shape='(d,)+C+(rL_other,)', value='mrL_other'),
                Spec(name='masks.right_mask',       tags='HOST bool', shape='(d,)+C+(rR_other,)', value='mrR_other[i+1]')
            ],
    ) -> Annotated[
        'UT3FrameWeights',
        Spec(name='down_weight_supercore',  shape='(d,)+C+(nD+nD_other,)', real='(mnD[i]⊕mnD_other[i],)'),
        Spec(name='up_weight_supercore',    shape='(d,)+C+(nU+nU_other,)', real='(mnU[i]⊕mnU_other[i],)'),
        Spec(name='left_weight_supercore',  shape='(d,)+C+(rL+rL_other,)', real='(mrL[i]⊕mrL_other[i],)'),
        Spec(name='right_weight_supercore', shape='(d,)+C+(rR+rR_other,)', real='(mrR[i+1]⊕mrR_other[i+1],)'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD+nD_other,)', value='mnD⊕mnD_other'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU+nU_other,)', value='mnU⊕mnU_other'),
        Spec(name='masks.left_mask',        tags='HOST bool', shape='(d,)+C+(rL+rL_other,)', value='mrL⊕mrL_other'),
        Spec(name='masks.right_mask',       tags='HOST bool', shape='(d,)+C+(rR+rR_other,)', value='mrR[i+1]⊕mrR_other[i+1]')
    ]:
        """Per-edge concatenation (the ``+`` combine; ranks add). Output masks may go gappy."""
        match_types(UT3FrameWeights.concatenate, locals())
        return _frame_weights_from_data(weights_backend.ufv_concatenate_weights(self.data, other.data))

    def kronecker(
            self,
            other: Annotated[
                'UT3FrameWeights',
                Spec(name='down_weight_supercore',  shape='(d,)+C+(nD_other,)', real='(mnD_other[i],)'),
                Spec(name='up_weight_supercore',    shape='(d,)+C+(nU_other,)', real='(mnU_other[i],)'),
                Spec(name='left_weight_supercore',  shape='(d,)+C+(rL_other,)', real='(mrL_other[i],)'),
                Spec(name='right_weight_supercore', shape='(d,)+C+(rR_other,)', real='(mrR_other[i+1],)'),
                Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD_other,)', value='mnD_other'),
                Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU_other,)', value='mnU_other'),
                Spec(name='masks.left_mask',        tags='HOST bool', shape='(d,)+C+(rL_other,)', value='mrL_other'),
                Spec(name='masks.right_mask',       tags='HOST bool', shape='(d,)+C+(rR_other,)', value='mrR_other[i+1]')
            ],
    ) -> Annotated[
        'UT3FrameWeights',
        Spec(name='down_weight_supercore',  shape='(d,)+C+(nD*nD_other,)', real='(mnD[i]⊗mnD_other[i],)'),
        Spec(name='up_weight_supercore',    shape='(d,)+C+(nU*nU_other,)', real='(mnU[i]⊗mnU_other[i],)'),
        Spec(name='left_weight_supercore',  shape='(d,)+C+(rL*rL_other,)', real='(mrL[i]⊗mrL_other[i],)'),
        Spec(name='right_weight_supercore', shape='(d,)+C+(rR*rR_other,)', real='(mrR[i+1]⊗mrR_other[i+1],)'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD*nD_other,)', value='mnD⊗mnD_other'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU*nU_other,)', value='mnU⊗mnU_other'),
        Spec(name='masks.left_mask',        tags='HOST bool', shape='(d,)+C+(rL*rL_other,)', value='mrL⊗mrL_other'),
        Spec(name='masks.right_mask',       tags='HOST bool', shape='(d,)+C+(rR*rR_other,)', value='mrR[i+1]⊗mrR_other[i+1]')
    ]:
        """Per-edge Kronecker product (the Hadamard combine; ranks multiply). Output masks are strided."""
        match_types(UT3FrameWeights.kronecker, locals())
        return _frame_weights_from_data(weights_backend.ufv_kronecker_weights(self.data, other.data))

    # ----------------------------------------------------------------- constructors
    @classmethod
    def from_ut3weights(
            cls,
            weights: 'UT3Weights',
    ) -> Annotated[
        'UT3FrameWeights',
        Spec(properties='prefix masks if weights'),
        Spec(name='down_weight_supercore',  shape='(d,)+C+(n,)', real='(mn[i],)'),
        Spec(name='up_weight_supercore',    shape='(d,)+C+(n,)', real='(mn[i],)'),
        Spec(name='left_weight_supercore',  shape='(d,)+C+(r,)', real='(mr[i],)'),
        Spec(name='right_weight_supercore', shape='(d,)+C+(r,)', real='(mr[i+1],)'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(n,)', value='mn'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(n,)', value='mn'),
        Spec(name='masks.left_mask',        tags='HOST bool', shape='(d,)+C+(r,)', value='mr'),
        Spec(name='masks.right_mask',       tags='HOST bool', shape='(d,)+C+(r,)', value='mr[i+1]')
    ]:
        """Build a tangent metric from uniform base-point edge weights (e.g.
        ``UT3Weights.from_ut3svd(x)``): ``down = up = tucker``, ``left = tt[:-1]``, ``right = tt[1:]``, on
        the supercores **and** the masks. The TT slicing follows the ``H_i`` bond convention (``H_i``'s
        left bond is TT bond ``i``, its right bond is bond ``i+1``) -- simple but convention-dependent,
        hence a named method.

        The result pairs with a **minimal-rank** tangent (where the complement rank ``nU`` equals the
        Tucker rank ``nD``, as for ``ut3svd`` output); a non-minimal tangent has ``nU < nD``, and absorbing the
        metric into it is refused. The Grasedyck-Kramer
        metric is ``UT3FrameWeights.from_ut3weights(UT3Weights.from_ut3svd(x)).reciprocal()``.
        """
        match_types(UT3FrameWeights.from_ut3weights, locals(), who='%s.from_ut3weights' % cls.__name__)
        return _frame_weights_from_data(weights_backend.ufv_weights_from_ut3_weights(weights.data))

    # ----------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3frameweights(
            weights:  'T3FrameWeights',
            nD:       Optional[int] = None,  # padded down rank  (default max); pass to match the tangent's pad
            nU:       Optional[int] = None,  # padded up rank    (default max)
            rL:       Optional[int] = None,  # padded left rank  (default max)
            rR:       Optional[int] = None,  # padded right rank (default max)
    ) -> Annotated['UT3FrameWeights', Spec(properties='prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.experimental.weights.T3FrameWeights` into a uniform one.

        Pass the padded sizes to match the tangent these weights will pair with (e.g. from
        ``frame.uniform_structure``); the defaults pad tightly to the weights' own max ranks.

        Raises
        ------
        ValueError
            If a padded rank is below a rank of the weights.
        """
        match_types(UT3FrameWeights.from_t3frameweights, locals())
        return _frame_weights_from_data(
            weights_backend.t3frameweights_to_ut3frameweights(weights.data, nD=nD, nU=nU, rL=rL, rR=rR))

    def allclose(
            self,
            other: 'UT3FrameWeights',  # with self's masks

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
        """True where the MASKED weight supercores are numerically equal, per stack element
        (norm-based ``atol + rtol * max`` reference). Different masks raise. Bitwise on the real slots:
        :py:meth:`corewise_equal`; ``==`` is undefined."""
        match_types(UT3FrameWeights.allclose, locals())
        if rtol is None:
            rtol = safety.comparison_rtol(self.supercores + other.supercores)
        atol = 0.0 if atol is None else atol
        use_jax = common.tree_contains_jax(self.supercores + other.supercores)
        xnp, _, _ = common.get_backend(True, use_jax)
        sq = lambda u, v: cw.corewise_stack_dot(u, v, 1 + len(self.stack_shape),   # (d,)+stack+(w,) -> stack
                                                mask=self.masks.data).sum(axis=0)
        a, b = self.supercores, other.supercores
        diff = cw.corewise_sub(a, b)
        dn = sq(diff, diff) ** 0.5
        rn = xnp.maximum(sq(a, a), sq(b, b)) ** 0.5
        return dn <= atol + rtol * rn

    def corewise_equal(
            self,
            other: object,  # anything: False but for a UT3FrameWeights with the same representation
    ) -> bool:
        """Bitwise equality of the stored representation -- masks, and supercores on the real slots
        (the padding is not compared; ``False`` on any mismatch, never raises)."""
        return (type(other) is type(self)
                and cw.corewise_equal(self.masks.data, other.masks.data)
                and cw.corewise_equal(self.supercores, other.supercores, mask=self.masks.data))

    def to_t3frameweights(self):  # a T3FrameWeights if C = (), else a nested tree (shaped like C) of them
        """Convert back to ragged form. Unstacked: one
        :py:class:`~t3toolbox.experimental.weights.T3FrameWeights`. Stacked: a nested tree of them (a
        varying-rank stack has no single stacked ragged weight -- the :py:meth:`UT3Frame.to_t3frame`
        pattern)."""
        def _wrap(res):
            if common.is_ndarray(res[0][0]):   # res = (down, up, left, right) leaf
                return T3FrameWeights(*res)
            return tuple(_wrap(w) for w in res)

        return _wrap(weights_backend.ut3frameweights_to_t3frameweights(self.data))


def _frame_weights_from_data(
        data: Tuple[
            Annotated[NDArray, Spec(name='down_weight_supercore',  shape='(d,)+C+(nD,)', real='(mnD[i],)')],
            Annotated[NDArray, Spec(name='up_weight_supercore',    shape='(d,)+C+(nU,)', real='(mnU[i],)')],
            Annotated[NDArray, Spec(name='left_weight_supercore',  shape='(d,)+C+(rL,)', real='(mrL[i],)')],
            Annotated[NDArray, Spec(name='right_weight_supercore', shape='(d,)+C+(rR,)', real='(mrR[i+1],)')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',  tags='HOST bool', shape='(d,)+C+(nD,)', value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',    tags='HOST bool', shape='(d,)+C+(nU,)', value='mnU')],
                    Annotated[NDArray, Spec(name='left_mask',  tags='HOST bool', shape='(d,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='right_mask', tags='HOST bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
                ],
                Spec(name='masks')
            ],
        ],
) -> 'UT3FrameWeights':
    """Wrap a backend frame-weights ``.data`` tuple ``(down, up, left, right, (4 masks))`` into a
    :py:class:`UT3FrameWeights`."""
    return UT3FrameWeights(*data[:4], UT3FrameWeightsMasks(*data[4]))


def _apart(
        x:      Union['UniformTuckerTensorTrain', 'UT3Supercores'],
        masks:  Union['UT3Masks', None],  # those given beside x
        who:    str,                      # the caller, for the message
):  # (x's data as the backend takes it, x's masks)
    """A uniform T3 that holds its masks, or one with its masks beside it, in one form. Refuses masks beside the first, and masks on jax."""
    if isinstance(x, UT3Supercores):
        masks = _on_host(ut3_apart._given(x, masks), who)
        return (*x.supercores, x.shape, masks.data), masks
    _require_no_masks(x, masks, who)
    return x.data, x.masks


def _coordinate_masks(
        v:      Union[T3Tangent, UT3Tangent, UT3TangentSupercores],
        masks:  Union[UT3FrameMasks, None],  # those given beside v
        who:    str,                         # the caller, for the message
):  # the four masks its coordinates are read through, over K + C; None for a ragged one
    """The same for a tangent."""
    if isinstance(v, UT3TangentSupercores):
        return ubvf_apart._over_stack(v, _on_host(ubvf_apart._given(v.frame, masks), who))
    _require_no_masks(v, masks, who)
    return v._coordinate_masks if isinstance(v, UT3Tangent) else None


def _on_host(masks, who):
    if any(common.is_jax_ndarray(m) for m in masks.data):
        raise TypeError('%s: with weights, the masks must be numpy arrays, and these are on jax. Outside a compiled function, masks.to_numpy() gives them; '
                        'inside one, use the masks from the enclosing scope and not as an argument.' % who)
    return masks


def _require_no_masks(x, masks, who):
    if masks is not None:
        raise TypeError('%s: masks= is for an object of t3toolbox.uniform, which does not hold its masks; a %s needs none.' % (who, type(x).__name__))


def t3_absorb_weights(
        x: 'TuckerTensorTrain',
        weights: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(n[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack
) -> Annotated['TuckerTensorTrain', Spec(properties='squashed if x, minimal ranks if x')]:
    """Contract diagonal edge weights into ``x``'s cores (shape-preserving): the returned
    ``TuckerTensorTrain`` represents the fully-weighted network. ``weights`` must match ``x``'s ranks;
    each axis of its stack has the size of ``x``'s, or 1: one set of weights for that axis. See
    :py:func:`t3toolbox.experimental.weights_backend.t3_absorb_weights` for the side-conventions."""
    match_types(t3_absorb_weights, locals(), notes={'weights': weights_backend._ONE_FOR_A_STACK})
    return TuckerTensorTrain(*weights_backend.t3_absorb_weights(x.data, weights.data))


def t3_weighted_norm(
        x: 'TuckerTensorTrain',
        weights: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(n[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(r[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack

        use_orthogonalization: bool = True,  # for numerical stability (as the backend / uniform twins)
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm ``||absorb_weights(x, weights)||`` (returns an array of shape
    ``stack_shape``; a scalar when unstacked). ``use_orthogonalization`` passes through to the backend
    (the kwarg its backend and uniform twins always had). A wide boundary leg is read against ones."""
    match_types(t3_weighted_norm, locals(), notes={'weights': weights_backend._ONE_FOR_A_STACK})
    return weights_backend.t3_weighted_norm(x.data, weights.data,
                                          use_orthogonalization=use_orthogonalization)


def t3_weighted_inner(
        x_A: Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(nA[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(rA[i], nA[i], rA[i+1])')
        ],
        weights_A: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(nA[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rA[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack
        x_B: Annotated[
            'TuckerTensorTrain',
            Spec(name='tucker_cores', len='d', elm_shape='C+(nB[i], N[i])'),
            Spec(name='tt_cores',     len='d', elm_shape='C+(rB[i], nB[i], rB[i+1])')
        ],
        weights_B: Annotated[
            'T3Weights',
            Spec(name='tucker_weights', len='d',   elm_shape='~C+(nB[i],)'),
            Spec(name='tt_weights',     len='d+1', elm_shape='~C+(rB[i],)')
        ],  # an axis of size 1: one set of weights for that axis of the stack

        use_orthogonalization: bool = True,  # for numerical stability (as the backend / uniform twins)
) -> Annotated[NDArray, Spec(shape='C')]:  # the weighted Hilbert-Schmidt inner product
    """Weighted Hilbert-Schmidt inner product of two weighted Tucker tensor trains
    ``<absorb_weights(x_A, weights_A), absorb_weights(x_B, weights_B)>``. Operands share physical shape;
    ranks/weights may differ."""
    match_types(t3_weighted_inner, locals(), notes={'weights_A': weights_backend._ONE_FOR_A_STACK, 'weights_B': weights_backend._ONE_FOR_A_STACK})
    return weights_backend.t3_weighted_inner(x_A.data, weights_A.data, x_B.data, weights_B.data,
                                           use_orthogonalization=use_orthogonalization)


def ut3_absorb_weights(
        x: Union['UniformTuckerTensorTrain', 'UT3Supercores'],
        weights: Annotated[
            'UT3Weights',
            Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)'),
            Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)'),
            Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn'),
            Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')
        ],  # with x's masks; an axis of size 1: one set of weights for that axis of the stack
        masks: Union['UT3Masks', None] = None,  # those of a UT3Supercores (None: every slot is real); the other holds its own
) -> Union[
    Annotated['UniformTuckerTensorTrain', Spec(properties='squashed if x, minimal ranks if x, prefix masks if x')],
    'UT3Supercores',
]:  # of x's class, with x's masks
    """Contract diagonal edge weights into ``x``'s supercores (shape-preserving): the returned
    T3, of the class of ``x``, represents the fully-weighted network, with ``x``'s masks unchanged.
    Uniform twin of :py:func:`t3toolbox.experimental.weights.t3_absorb_weights`; see
    :py:func:`~t3toolbox.experimental.weights_backend.ut3_absorb_weights` for the side-conventions.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x, masks, ss_tucker, ss_tt = ut3.t3svd(*ut3.randn((6, 7, 8), (2, 3, 2), (1, 2, 2, 1)))
    >>> W = t3w.UT3Weights(ss_tucker, ss_tt, masks).reciprocal()
    >>> xw = t3w.ut3_absorb_weights(x, W, masks)                             # read through masks, as x is
    >>> print(bool(np.isclose(ut3.norm(xw, masks), t3w.ut3_weighted_norm(x, W, masks))))
    True
    """
    match_types(ut3_absorb_weights, locals())
    x_data, _ = _apart(x, masks, 'ut3_absorb_weights')
    weighted = weights_backend.ut3_absorb_weights(x_data, weights.data)
    return UT3Supercores(*weighted[:3]) if isinstance(x, UT3Supercores) else _from_data(weighted)


def ut3_weighted_norm(
        x: Union['UniformTuckerTensorTrain', 'UT3Supercores'],
        weights: Annotated[
            'UT3Weights',
            Spec(name='tucker_weight_supercore', shape='(d,)+~C+(n,)',   real='(mn[i],)'),
            Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(r,)', real='(mr[i],)'),
            Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+~C+(n,)',   value='mn'),
            Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+~C+(r,)', value='mr')
        ],  # with x's masks; an axis of size 1: one set of weights for that axis of the stack
        masks: Union['UT3Masks', None] = None,  # those of a UT3Supercores (None: every slot is real); the other holds its own

        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """Weighted Hilbert-Schmidt norm ``||absorb_weights(x, weights)||`` (shape ``stack_shape``; a scalar
    when unstacked). The plain norm squares the inserted diagonal, so ``diag(1/sigma)`` penalises by
    ``1/sigma^2``. Uniform twin of :py:func:`t3toolbox.experimental.weights.t3_weighted_norm`."""
    match_types(ut3_weighted_norm, locals())
    return weights_backend.ut3_weighted_norm(_apart(x, masks, 'ut3_weighted_norm')[0], weights.data, use_orthogonalization=use_orthogonalization)


def ut3_weighted_inner(
        x_A: Union[
            Annotated[
                'UniformTuckerTensorTrain',
                Spec(name='tucker_supercore',       shape='(d,)+C+(nA, N)',      real='(mnA[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+C+(rA, nA, rA)', real='(mrA[i], mnA[i], mrA[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nA,)',   value='mnA'),
                Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rA,)', value='mrA')
            ],
            Annotated[
                'UT3Supercores',
                Spec(name='tucker_supercore', shape='(d,)+C+(nA, N)',      real='(mnA[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+C+(rA, nA, rA)', real='(mrA[i], mnA[i], mrA[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],
        ],
        weights_A: Annotated[
            'UT3Weights',
            Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nA,)',   real='(mnA[i],)'),
            Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rA,)', real='(mrA[i],)'),
            Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+~C+(nA,)',   value='mnA'),
            Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+~C+(rA,)', value='mrA')
        ],  # with x_A's masks
        x_B: Union[
            Annotated[
                'UniformTuckerTensorTrain',
                Spec(name='tucker_supercore',       shape='(d,)+C+(nB, NB)',     real='(mnB[i], N[i])'),
                Spec(name='tt_supercore',           shape='(d,)+C+(rB, nB, rB)', real='(mrB[i], mnB[i], mrB[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nB,)',   value='mnB'),
                Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(rB,)', value='mrB')
            ],
            Annotated[
                'UT3Supercores',
                Spec(name='tucker_supercore', shape='(d,)+C+(nB, NB)',     real='(mnB[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+C+(rB, nB, rB)', real='(mrB[i], mnB[i], mrB[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],
        ],
        weights_B: Annotated[
            'UT3Weights',
            Spec(name='tucker_weight_supercore', shape='(d,)+~C+(nB,)',   real='(mnB[i],)'),
            Spec(name='tt_weight_supercore',     shape='(d+1,)+~C+(rB,)', real='(mrB[i],)'),
            Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+~C+(nB,)',   value='mnB'),
            Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+~C+(rB,)', value='mrB')
        ],  # with x_B's masks
        masks_A: Union[
            Annotated[
                'UT3Masks',
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nA,)',   value='mnA'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rA,)', value='mrA')
            ],
            None
        ] = None,  # those of x_A if it is a UT3Supercores (None: every slot is real)
        masks_B: Union[
            Annotated[
                'UT3Masks',
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nB,)',   value='mnB'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rB,)', value='mrB')
            ],
            None
        ] = None,  # those of x_B if it is a UT3Supercores (None: every slot is real)

        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:  # the weighted Hilbert-Schmidt inner product
    """Weighted Hilbert-Schmidt inner product
    ``<absorb_weights(x_A, weights_A), absorb_weights(x_B, weights_B)>``. Operands share physical shape;
    ranks/masks/weights may differ. Uniform twin of
    :py:func:`t3toolbox.experimental.weights.t3_weighted_inner`."""
    match_types(ut3_weighted_inner, locals())
    A_data, _ = _apart(x_A, masks_A, 'ut3_weighted_inner, x_A')
    B_data, _ = _apart(x_B, masks_B, 'ut3_weighted_inner, x_B')
    return weights_backend.ut3_weighted_inner(A_data, weights_A.data, B_data, weights_B.data,
                                              use_orthogonalization=use_orthogonalization)


def absorb_weights(
        v:        Annotated[Union[T3Tangent, UT3Tangent, UT3TangentSupercores], Spec(frame='F')],
        weights:  Union[T3FrameWeights, UT3FrameWeights],  # of v's layer, at its frame: its stack C exactly, its ranks the slots'
        masks:    Union[UT3FrameMasks, None] = None,  # the frame's, for a UT3TangentSupercores (None: every slot is real); the others need none
) -> Annotated[Union[T3Tangent, UT3Tangent, UT3TangentSupercores], Spec(frame='F')]:
    """The tangent with the metric ``weights`` absorbed into its coordinates (``up`` into ``V``; ``down``, ``left``, ``right``
    into ``H``), at the same frame. Its :py:meth:`coordinate_norm` is :py:func:`weighted_norm`. The result is not gauged in
    general.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.experimental.weights as t3w
    >>> np.random.seed(0)
    >>> x = t3t.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1))
    >>> p, ss_tucker, ss_tt = t3t.t3svd_orthogonal_representations(x)     # the frame the singular values belong to
    >>> v = t3t.MANIFOLD.randn(p.frame)                                   # gauged
    >>> W = t3w.T3FrameWeights.from_t3weights(t3w.T3Weights(ss_tucker, ss_tt))
    >>> vw = t3w.absorb_weights(v, W)
    >>> print(bool(np.isclose(vw.coordinate_norm(), t3w.weighted_norm(v, W))), bool(vw.is_gauged()))
    True False

    A tangent of :py:mod:`t3toolbox.uniform`, with the masks of its frame:

    >>> import t3toolbox.uniform as ut3
    >>> p, masks, ss_tucker, ss_tt = ut3.t3svd_orthogonal_representations(*ut3.from_t3(x))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> W = t3w.UT3FrameWeights.from_ut3weights(t3w.UT3Weights.from_ut3svd(*ut3.from_t3(x)))
    >>> vw = t3w.absorb_weights(v, W, masks)
    >>> print(bool(np.isclose(ut3.tangent_coordinate_norm(vw, masks), t3w.weighted_norm(v, W, masks))))
    True
    """
    match_types(absorb_weights, locals())
    legs = _coordinate_masks(v, masks, 'absorb_weights')
    if legs is not None:
        return type(v)(v.frame, weights_backend.ufv_absorb_weights(v.coordinates, legs, weights.data))
    return T3Tangent(v.frame, weights_backend.fv_absorb_weights(v.coordinates, weights.data))


def weighted_norm(
        v:        Union[T3Tangent, UT3Tangent, UT3TangentSupercores],
        weights:  Union[T3FrameWeights, UT3FrameWeights],  # of v's layer, at its frame: its stack C exactly, its ranks the slots'
        masks:    Union[UT3FrameMasks, None] = None,  # the frame's, for a UT3TangentSupercores (None: every slot is real); the others need none
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The coordinate norm of a tangent with the metric ``weights`` absorbed (Grasedyck-Kramer). ``v`` is not gauged first, so
    the value depends on the coordinates that represent the vector, unlike ``MANIFOLD.norm``: pass ``v.gauged()``, or
    ``ut3.gauged(v, masks)``, for one value for each vector."""
    match_types(weighted_norm, locals())
    legs = _coordinate_masks(v, masks, 'weighted_norm')
    if legs is not None:
        return weights_backend.ufv_weighted_norm(v.coordinates, v.frame.shape, legs, weights.data, len(v.stack_shape))
    return weights_backend.fv_weighted_norm(v.coordinates, weights.data, len(v.stack_shape))


def weighted_inner(
        v:        Annotated[Union[T3Tangent, UT3Tangent, UT3TangentSupercores], Spec(frame='F')],
        w:        Annotated[Union[T3Tangent, UT3Tangent, UT3TangentSupercores], Spec(frame='F')],
        weights:  Union[T3FrameWeights, UT3FrameWeights],  # of their layer, at their frame: its stack C exactly, its ranks the slots'
        masks:    Union[UT3FrameMasks, None] = None,  # the frame's, for a UT3TangentSupercores (None: every slot is real); the others need none
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The coordinate dot of two tangents at one frame with the metric ``weights`` absorbed into both. Neither is gauged
    first, as in :py:func:`weighted_norm`."""
    match_types(weighted_inner, locals())
    legs = _coordinate_masks(v, masks, 'weighted_inner')
    if isinstance(v, UT3TangentSupercores):    # read off the signature, the masks of the frame would be those in the weights, which have other rows
        frame_masks = ubvf_apart._given(v.frame, masks).data
        ubvf_apart._require_equal_frames(v.frame, frame_masks, w.frame, frame_masks, 'weighted_inner')
    else:
        safety.check_numerical_properties(weighted_inner, locals())
    if legs is not None:
        return weights_backend.ufv_weighted_inner(v.coordinates, w.coordinates, v.frame.shape, legs, weights.data,
                                                  len(v.stack_shape))
    return weights_backend.fv_weighted_inner(v.coordinates, w.coordinates, weights.data, len(v.stack_shape))


if common.jax_available:
    import jax

    # The weights are traced leaves (parameters, differentiable). A uniform one's masks are static and hashed by value (structure);
    # there is no shape beside them, since weights have no mode legs.
    for _cls in (T3Weights, T3FrameWeights):
        jax.tree_util.register_pytree_node(_cls, lambda w: (w.data, None),
                                           (lambda cls: lambda aux, children: cls(*children))(_cls))
    for _cls in (UT3Weights, UT3FrameWeights):
        jax.tree_util.register_pytree_node(_cls, lambda w: (w.supercores, w.masks),
                                           (lambda cls: lambda aux, children: cls(*children, aux))(_cls))
