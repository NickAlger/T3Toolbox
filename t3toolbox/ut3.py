# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform Tucker tensor trains as two parts: :py:class:`UT3Supercores`, the arrays, and :py:class:`UT3Masks`, which say which slots of
the padded edges are in use. Neither is a tensor alone.

What needs both parts is a function here, and the masks are a required argument of it: ``ut3.norm(x, masks)``. ``None`` in their place says that every
slot is in use. What can be done to each part by itself is a method of both, of one name: ``x.segment(1, 3)`` and ``masks.segment(1, 3)``.

>>> import numpy as np
>>> import t3toolbox as t3t
>>> import t3toolbox.ut3 as ut3
>>> np.random.seed(0)
>>> a, b = (t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
>>> x, x_masks = ut3.from_t3(a)
>>> y, y_masks = ut3.from_t3(b)
>>> print(np.isclose(ut3.inner(x, y, x_masks, y_masks), a.inner(b)))
True
>>> z, z_masks = x.direct_sum(2.0 * y), x_masks.direct_sum(y_masks)            # a + 2 b
>>> print(np.allclose(ut3.to_dense(z, z_masks), a.to_dense() + 2.0 * b.to_dense()))
True
"""
import math
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, BinaryIO, Literal, NoReturn, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.sampling.data_preparation as data_preparation
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.corewise_vectors as cv
import t3toolbox.safety as safety
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform_tucker_tensor_train import PackedVectors, UT3Masks, _require_packed, _require_right_leg_closed, _sample_notes

if common.jax_available:
    import jax

__all__ = [
    'UT3Supercores', 'UT3Masks', 'PackedVectors', 'UT3CorewiseTangentSupercores', 'UT3CorewiseCotangentSupercores',
    'from_t3', 'to_t3', 'zeros', 'ones', 'randn', 'save', 'load',
    'apply_masks', 'to_dense', 'norm', 'inner', 'allclose', 'corewise_equal', 'sum', 'data_size',
    'squash_tails', 'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores', 'left_orthogonalize_tt_cores',
    'right_orthogonalize_tt_cores', 'is_left_orthogonal', 'is_right_orthogonal', 't3svd', 'rank_adjustment_sweep',
    'has_shared_tucker_factors', 'minimal_ranks', 'has_minimal_ranks', 'oversampled_ranks',
    'coordinate_dot', 'coordinate_norm', 'pair', 'from_t3corewisetangent', 'pushforward', 'pushforward_boundaries',
    'entries', 'apply', 'probe', 'entries_corewise_tangent', 'apply_corewise_tangent', 'probe_corewise_tangent',
    'entries_corewise_transpose', 'apply_corewise_transpose', 'probe_corewise_transpose',
    'entries_corewise_hessian', 'apply_corewise_hessian', 'probe_corewise_hessian',
]


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3Supercores(common.ExplicitEquality):
    """The arrays of a uniform Tucker tensor train: its Tucker cores and its TT cores, each family padded and stacked into one supercore, and the
    tensor's ``shape``. A tensor only with a :py:class:`UT3Masks`, which says which rank slots are in use.

    The mode index ``d`` leads, then the stack ``C``. ``shape`` has the real mode sizes; ``N``, ``n`` and ``r`` are the padded widths. What is in a slot
    that is not in use is arbitrary. The methods are the operations that need no masks; a method of the same name on the masks
    gives the masks of the result, where they are not the ones before."""
    tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')]
    tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]
    shape:             Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one ``n``, and ``shape`` within the padded ``N``."""
        match_types(UT3Supercores.validate, locals(), who='UT3Supercores')

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3Supercores(shape=%s, N=%d, n=%d, r=%d%s)' % (self.shape, self.N, self.n, self.r, ss)

    # ---- structure
    @property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)')],
    ]:
        """The two arrays, ``(tucker_supercore, tt_supercore)``, as the backend's functions take them."""
        return self.tucker_supercore, self.tt_supercore

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.tucker_supercore.shape[0]

    @property
    def N(self) -> int:
        """The padded mode size."""
        return self.tucker_supercore.shape[-1]

    @property
    def n(self) -> int:
        """The padded Tucker rank."""
        return self.tucker_supercore.shape[-2]

    @property
    def r(self) -> int:
        """The padded TT rank, the width of the boundary legs too."""
        return self.tt_supercore.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.tucker_supercore.shape[1:-2]

    @property
    def uniform_structure(self) -> Tuple[int, int, int, int, Tuple[int, ...]]:
        """The padded sizes, ``(d, N, n, r, stack_shape)``."""
        return self.d, self.N, self.n, self.r, self.stack_shape

    @property
    def size(self) -> int:
        """The number of entries of the dense tensor, one element of the stack."""
        return math.prod(self.shape)

    # ---- numpy and jax
    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UT3Supercores':
        return UT3Supercores(*(common.to_jax(A) for A in self.supercores), self.shape)

    def to_numpy(self) -> 'UT3Supercores':
        return UT3Supercores(*(common.to_numpy(A) for A in self.supercores), self.shape)

    def copy(self) -> 'UT3Supercores':
        return UT3Supercores(*(A.copy() for A in self.supercores), self.shape)

    # ---- the masks stay the same
    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> 'UT3Supercores':
        """The tensor times a number, or each tensor of a stack times its own, lined up with the stack axes. The masks stay the same.

        >>> import numpy as np
        >>> import t3toolbox.ut3 as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
        >>> s = np.array([2.0, -1.0, 0.5])
        >>> print(np.allclose(ut3.to_dense(x * s, masks), s[:, None, None, None] * ut3.to_dense(x, masks)))
        True
        """
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.shape(s) not in ((), self.stack_shape):
            raise TypeError('UT3Supercores times a number, or one number per stack element (shape %s); got %s of shape %s. The elementwise product of two '
                            'tensors is a ragged operation: convert with ut3.to_t3.' % (self.stack_shape, type(s).__name__, getattr(s, 'shape', None)))
        return UT3Supercores(*ut3_linalg.ut3_scale(self.supercores, s), self.shape)

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * x, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> 'UT3Supercores':
        """The tensor times ``1/s``, as in ``s * x``."""
        return self * (1.0 / s)

    def __neg__(self) -> 'UT3Supercores':
        return self * (-1.0)

    def _refuse_sum(self, other) -> NoReturn:
        raise TypeError('The sum of two uniform T3s is x.direct_sum(y), with x_masks.direct_sum(y_masks) for its masks, and the difference x.direct_sum(-y): its '
                        'boundary legs are those of both, and ut3.squash_tails closes them (docs/boundary_legs.md).')

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_sum

    def unscale_modes(
            self,
            scales: PackedVectors,  # as given to the rescaling, packed at this N
    ) -> 'UT3Supercores':
        """The tensor of a fit in rescaled mode coordinates, as a function of the original ones: the uniform twin of
        :py:meth:`TuckerTensorTrain.unscale_modes <t3toolbox.tucker_tensor_train.TuckerTensorTrain.unscale_modes>`. The masks stay the same."""
        scales = _require_packed(scales, 'scales', 'UT3Supercores.unscale_modes', 'this tensor', self.shape, self.N)
        return UT3Supercores(*data_preparation.ut3_unscale_modes(self.supercores, scales), self.shape)

    # ---- the masks have the same method
    def direct_sum(
            self,
            other: Annotated[
                'UT3Supercores',
                Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(n+ny, M)',          real='(mn[i]⊕mny[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r+ry, n+ny, r+ry)', real='(mr[i]⊕mry[i], mn[i]⊕mny[i], mr[i+1]⊕mry[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # M = max(N, Ny)
        """The direct sum of two chains, which is how uniform T3s are added: their bonds and boundary legs joined end to end, ``self``'s slots
        first. With its legs closed with ones, the default everywhere, it is the sum of the two tensors.

        Where ``x`` stands in the environment ``a_x``, ``b_x`` and ``y`` in ``a_y``, ``b_y``, close the sum with ``(a_x, a_y)`` and ``(b_x, b_y)``
        (:doc:`/boundary_legs`). The masks: :py:meth:`UT3Masks.direct_sum`."""
        match_types(UT3Supercores.direct_sum, locals())
        N = max(self.N, other.N)
        x, y = ((ut3_operations._widen_modes(z.tucker_supercore, N), z.tt_supercore) for z in (self, other))
        return UT3Supercores(*ut3_linalg.ut3_direct_sum(x, y), self.shape)

    def direct_sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: the whole stack
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+S+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+S+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # S what is kept of C; m = k n, q = k r, k the elements summed
        """The direct sum of the elements of the stack over one or more of its axes, the last varying fastest. The masks:
        :py:meth:`UT3Masks.direct_sum_stack`."""
        return UT3Supercores(*ut3_linalg.ut3_direct_sum_stack(self.supercores, axis), self.shape)

    def reverse(self) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(M[0],...,M[d-1])')
    ]:  # M[i] = N[d-1-i]
        """The modes in the other order. The masks: :py:meth:`UT3Masks.reverse`."""
        return UT3Supercores(*ut3_operations.ut3_reverse(self.supercores), self.shape[::-1])

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(e,)+C+(n, N)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',     shape='(e,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            len='e')
    ]:  # e = stop - start; M[i] = N[start+i]
        """The piece at the sites ``start, ..., stop - 1``, at the same widths. Its boundary legs are the cut bonds. The masks: :py:meth:`UT3Masks.segment`.

        >>> import numpy as np
        >>> import t3toolbox.ut3 as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 3, 2, 3, 1))
        >>> a, b = (x.segment(*sites) for sites in ((0, 2), (2, 4)))
        >>> a_masks, b_masks = (masks.segment(*sites) for sites in ((0, 2), (2, 4)))
        >>> print(a_masks.tt_ranks, b_masks.tt_ranks)
        [1 3 2] [2 3 1]
        >>> y, y_masks = ut3.UT3Supercores.concatenate([a, b]), ut3.UT3Masks.concatenate([a_masks, b_masks])
        >>> print(np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks)))
        True
        """
        return UT3Supercores(*ut3_operations.ut3_segment(self.supercores, start, stop), self.shape[start:stop])

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3Supercores'],  # in order, with one stack
    ) -> 'UT3Supercores':                       # the joined chain, at the largest widths of the pieces
        """The pieces joined end to end; the inverse of :py:meth:`segment`. The masks: :py:meth:`UT3Masks.concatenate`, which refuses a seam whose
        real slots differ."""
        pieces = list(pieces)
        N, n, r = (max((getattr(x, width) for x in pieces), default=0) for width in ('N', 'n', 'r'))    # no piece: refused below
        cores = [ut3_operations.ut3_widened(x.supercores, n=n, r=r) for x in pieces]
        return UT3Supercores(*ut3_operations.ut3_concatenate([(ut3_operations._widen_modes(B, N), G) for B, G in cores]),
                             tuple(N_i for x in pieces for N_i in x.shape))

    def widened(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # m = n, q = r, the widths asked for
        """The same tensor at larger padded widths. The masks: :py:meth:`UT3Masks.widened`."""
        return UT3Supercores(*ut3_operations.ut3_widened(self.supercores, n=n, r=r), self.shape)

    def narrowed(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at most self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at most self.r (None: self.r)
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # m = n, q = r, the widths asked for
        """The same tensor at smaller padded widths, the last slots of every edge dropped. The masks: :py:meth:`UT3Masks.narrowed`, which refuses if one
        of those slots is in use.

        The functions that lower ranks keep the widths, so this is how to get smaller arrays afterwards.

        >>> import numpy as np
        >>> import t3toolbox.ut3 as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((6, 7, 5), (4, 5, 3), (1, 4, 3, 1))
        >>> y, y_masks, _, _ = ut3.t3svd(x, masks, max_tucker_ranks=2, max_tt_ranks=2)
        >>> z, z_masks = y.narrowed(n=2, r=2), y_masks.narrowed(n=2, r=2)
        >>> print((y.n, y.r), (z.n, z.r), np.allclose(ut3.to_dense(z, z_masks), ut3.to_dense(y, y_masks)))
        (5, 4) (2, 2) True
        """
        n, r = _narrower('UT3Supercores.narrowed', n, r, self.n, self.r)
        return UT3Supercores(self.tucker_supercore[..., :n, :], self.tt_supercore[..., :r, :n, :r], self.shape)

    def unstack(self):  # a nested tuple shaped like C of UT3Supercores without a stack
        """The elements of the stack, in a nested tuple of its shape. The masks: :py:meth:`UT3Masks.unstack`."""
        return _map_leaves(lambda cores: UT3Supercores(*cores, self.shape), ut3_operations.ut3_unstack(self.supercores), len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # a nested tuple of UT3Supercores, of one shape and one N, n, r
    ) -> 'UT3Supercores':
        """The inverse of :py:meth:`unstack`. The masks: :py:meth:`UT3Masks.stack`; the ranks may differ from element to element."""
        layouts = set()
        stacking.apply_func_to_leaf_subtrees(tree, lambda x: layouts.add((x.shape, x.N, x.n, x.r)), None)
        if len(layouts) > 1:
            raise ValueError('UT3Supercores.stack: the elements must have one shape and one N, n, r; got %s. Widen the narrower ones first: x.widened(n=, r=), '
                             'or ut3.from_t3(x, N=) for N.' % sorted(layouts))
        cores = ut3_operations.ut3_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda x: x.supercores, None))
        return UT3Supercores(*cores, *(shape for shape, *_ in layouts))


def _narrower(who, n, r, n0, r0):
    """The widths asked for, checked: at least 1 and at most the present ones."""
    n, r = n0 if n is None else int(n), r0 if r is None else int(r)
    if not (1 <= n <= n0 and 1 <= r <= r0):
        raise ValueError('%s: the widths n=%d, r=%d must be at least 1 and at most the present ones, n=%d, r=%d' % (who, n, r, n0, r0))
    return n, r


def _map_leaves(func, tree, levels):
    """``func`` of each leaf of nested tuples ``levels`` deep, whose leaves are tuples themselves."""
    return func(tree) if levels == 0 else tuple(_map_leaves(func, branch, levels - 1) for branch in tree)


def _given(x: UT3Supercores, masks: Union[UT3Masks, None]) -> UT3Masks:
    """The masks, or for ``None`` those on which every slot is in use."""
    if masks is not None:
        return masks
    B, G = x.supercores
    return UT3Masks(np.ones(B.shape[:-1], dtype=bool), np.ones((x.d + 1,) + G.shape[1:-3] + (x.r,), dtype=bool))


def _masked(x: UT3Supercores, masks: Union[UT3Masks, None]) -> Tuple[NDArray, NDArray]:
    """The supercores of ``x``, zero at the slots that are not in use."""
    return ut3_masking.ut3_apply_masks(x.supercores, x.shape, _given(x, masks).data)


# --------------------------------------------------------------------------------------------------
# Conversions, constructors, files
# --------------------------------------------------------------------------------------------------
def from_t3(
        x:  't3.TuckerTensorTrain',
        N:  Optional[int] = None,  # padded mode size   (default max(N[i])); pass to force a larger pad
        n:  Optional[int] = None,  # padded Tucker rank (default max(n[i]))
        r:  Optional[int] = None,  # padded TT rank     (default max(r[i]))
) -> Tuple[
    Annotated[UT3Supercores, Spec(properties='orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x')],
    Annotated[UT3Masks, Spec(properties='squashed if x, prefix masks')],
]:
    """A ragged Tucker tensor train as a uniform one: its supercores and its masks. A padded size below the size it is to hold raises ``ValueError``."""
    match_types(from_t3, locals())
    cores, shape, masks = ut3_conversions.t3_to_ut3(x.data, N=N, n=n, r=r)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def to_t3(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
):  # a TuckerTensorTrain if C = (), else a nested tuple (shaped like C) of them
    """The ragged Tucker tensor train; of a stack, whose elements may differ in rank, a nested tuple of them."""
    match_types(to_t3, locals())
    return _map_leaves(lambda cores: t3.TuckerTensorTrain(*cores), ut3_conversions.ut3_to_t3(x.supercores, x.shape, _given(x, masks).data), len(x.stack_shape))


def zeros(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Union[None, int, Annotated[Union[Sequence[int], NDArray], Spec(len='d')]] = None,    # None: all 1
        tt_ranks:      Union[None, int, Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]] = None,  # None: all 1
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:       bool = False,                                                                        # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='prefix masks')]]:
    """The zero tensor at the given ranks. Ranks are one number, one per edge, or arrays ``(d,)+C``, ``(d+1,)+C``, which may vary over the stack."""
    cores, masks = ut3_constructors.ut3_zeros(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def ones(
        shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:      bool = False,  # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='squashed, prefix masks')]]:
    """The tensor of ones, at ranks 1."""
    cores, masks = ut3_constructors.ut3_ones(shape, tuple(stack_shape), use_jax=use_jax)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def randn(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d')]],    # as in zeros
        tt_ranks:      Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]],  # as in zeros
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:       bool = False,                                                           # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='prefix masks')]]:
    """A uniform T3 whose core entries are standard normal, from numpy's global state."""
    cores, masks = ut3_constructors.ut3_corewise_randn(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def save(
        file:   Union[str, os.PathLike, BinaryIO],  # path or open file object to write the .npz to
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],              # required; None: every slot is in use
) -> None:
    """Save the supercores, the shape and the masks to a ``.npz`` file; :py:func:`load` reads it."""
    match_types(save, locals())
    ut3_constructors.ut3_save(file, x.supercores, x.shape, _given(x, masks).data)


def load(
        file:     Union[str, os.PathLike, BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                       # the supercores' type
) -> Tuple[UT3Supercores, UT3Masks]:
    """What :py:func:`save` saved."""
    cores, shape, masks = ut3_constructors.ut3_load(file, use_jax=use_jax)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


# --------------------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------------------
def apply_masks(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> UT3Supercores:
    """The supercores with zeros at the slots that are not in use, and past the real mode sizes."""
    match_types(apply_masks, locals())
    return UT3Supercores(*_masked(x, masks), x.shape)


def to_dense(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='C+[(r,) if left_open]+(N[0],...,N[d-1])+[(r,) if right_open]')]:
    """The dense tensor. A boundary leg is closed with ones, or with a given vector whose entry ``k`` closes slot ``k``; ``'open'`` makes it an axis of
    length ``r``, zero at the slots that are not in use (:doc:`/boundary_legs`)."""
    match_types(to_dense, locals())
    return ut3_conversions.ut3_to_dense(_masked(x, masks), x.shape, left_boundary, right_boundary)


def norm(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """The Hilbert-Schmidt norm of the tensor, ``np.linalg.norm(ut3.to_dense(x, masks, a, b))``, an open leg being an axis. It orthogonalizes a copy
    first; ``use_orthogonalization=False`` is the root of ``<x, x>``, right only where the square of the norm is representable."""
    match_types(norm, locals())
    return ut3_linalg.ut3_norm(_masked(x, masks), x.shape, left_boundary, right_boundary, use_orthogonalization=use_orthogonalization)


def inner(
        x: UT3Supercores,
        y: Annotated[
            UT3Supercores,
            Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        x_masks: Union[UT3Masks, None],  # required; None: every slot is in use
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, ry) | C+(r, ry)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, ry) | C+(r, ry)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """The Hilbert-Schmidt inner product of the two tensors.

    ``'ones'`` closes the leg of each with ones, a matrix stands between the two legs, and ``'open'`` contracts them, slot ``k`` with slot ``k``: the same
    slots must then be in use in both, ``ValueError`` otherwise (:doc:`/boundary_legs`). The widths may differ."""
    match_types(inner, locals())
    x_cores, y_cores, *legs = _to_meet(x, y, x_masks, y_masks, left_boundary, right_boundary, 'ut3.inner')
    return ut3_linalg.ut3_inner(x_cores, y_cores, x.shape, *legs, use_orthogonalization=use_orthogonalization)


def _to_meet(x, y, x_masks, y_masks, left_boundary, right_boundary, who):
    """The masked supercores of two T3s of one shape, at one mode width, and the boundary arguments for them."""
    return ut3_linalg._masked_to_meet(*((*z.supercores, z.shape, _given(z, m).data) for z, m in ((x, x_masks), (y, y_masks))),
                                      left_boundary, right_boundary, who)


def allclose(
        x: UT3Supercores,
        y: Annotated[
            UT3Supercores,
            Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        x_masks: Union[UT3Masks, None],  # required; None: every slot is in use
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is in use

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  Optional[float] = None,  # None: 0.0

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
    """True where the two tensors are numerically equal, ``||x - y|| <= atol + rtol * max(||x||, ||y||)``. The boundary arguments are those of
    :py:func:`to_dense`, for both; with ``'open'`` the same slots must be in use in both."""
    match_types(allclose, locals())
    rtol = safety.comparison_rtol(x.supercores + y.supercores) if rtol is None else rtol
    atol = 0.0 if atol is None else atol
    (x, x_masks), (y, y_masks) = (squash_tails(z, m, left_boundary, right_boundary) for z, m in ((x, x_masks), (y, y_masks)))
    xnp, _, _ = common.get_backend(False, common.tree_contains_jax(x.supercores + y.supercores))
    x_cores, y_cores, *_ = _to_meet(x, y, x_masks, y_masks, 'open', 'open', 'ut3.allclose')
    difference = ut3_linalg._ut3_difference_norm(x_cores, y_cores, x.shape)
    return difference <= atol + rtol * xnp.maximum(norm(x, x_masks, 'open', 'open'), norm(y, y_masks, 'open', 'open'))


def corewise_equal(
        x: UT3Supercores,
        y: Annotated[
            UT3Supercores,
            Spec(name='tucker_supercore', shape='(dy,)+Cy+(ny, Ny)',     real='(mny[i], Ny[i])'),
            Spec(name='tt_supercore',     shape='(dy,)+Cy+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
            Spec(name='shape',            len='dy')
        ],  # of any sizes
        x_masks: Union[UT3Masks, None],  # required; None: every slot is in use
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(dy,)+Cy+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(dy+1,)+Cy+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is in use
) -> bool:
    """Whether the two are stored alike: one shape, equal masks, and equal supercores at the slots in use, bit by bit. ``False`` on any mismatch, never
    an error. For equality of the tensors, :py:func:`allclose`."""
    if x.shape != y.shape or x.uniform_structure != y.uniform_structure:
        return False
    x_masks, y_masks = _given(x, x_masks).data, _given(y, y_masks).data
    return bool(corewise.corewise_equal(x_masks, y_masks) and corewise.corewise_equal(
        x.supercores, y.supercores, mask=common._supercore_real_slots(ut3_masking.ut3_apply_masks, x.supercores, (x.shape, x_masks))))


def sum(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='C')]:
    """The sum of all entries of the tensor, its boundary legs closed with ones. For a sum over some of the modes, convert with :py:func:`to_t3`."""
    match_types(sum, locals())
    return ut3_sampling.ut3_full_sum(_masked(x, masks))


def data_size(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> int:
    """The number of core entries in use, over the whole stack: what the ragged cores would store."""
    match_types(data_size, locals())
    masks = _given(x, masks)
    n, r, N = masks.tucker_ranks, masks.tt_ranks, np.reshape(x.shape, (x.d,) + (1,) * len(x.stack_shape))
    return int(np.sum(n * N) + np.sum(r[:-1] * n * r[1:]))


# --------------------------------------------------------------------------------------------------
# New uniform T3s: the supercores and the masks
# --------------------------------------------------------------------------------------------------
def squash_tails(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q = r; a closed end has the one real slot 0, an open one its slots
    """The closing vectors contracted into the end TT cores, so that a closed leg has one slot in use, the first. The closed tensor is the same
    (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 4, 4, 2))
    >>> a = np.random.randn(x.r)
    >>> y, y_masks = ut3.squash_tails(x, masks, a)
    >>> print(masks.tt_ranks, y_masks.tt_ranks, np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks, a)))
    [2 4 4 2] [1 4 4 1] True
    """
    match_types(squash_tails, locals())
    return (UT3Supercores(*ut3_operations.ut3_squash_tails(_masked(x, masks), left_boundary, right_boundary), x.shape),
            UT3Masks(*ut3_masking.ut3_squash_tails_masks(_given(x, masks).data, left_boundary, right_boundary)))


def _orthogonalized(step, x, masks):
    cores, masks = step(x.supercores, x.shape, _given(x, masks).data)
    return UT3Supercores(*cores, x.shape), UT3Masks(*masks)


def down_orthogonalize_tucker_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, m, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')
    ],
]:  # m[i] = min(N[i], n[i])
    """The Tucker cores with orthonormal rows, what remains pushed up into the TT cores."""
    match_types(down_orthogonalize_tucker_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores, x, masks)


def up_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, m, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')
    ],
]:  # m[i] = min(n[i], r[i] r[i+1])
    """The TT cores orthonormal over their Tucker edge, what remains pushed down into the Tucker cores."""
    match_types(up_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_up_orthogonalize_tt_cores, x, masks)


def left_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q[0] = r[0], q[i+1] = min(q[i] n[i], r[i+1]) for i < d-1, q[d] = r[d]
    """The TT cores left-orthogonal, all but the last."""
    match_types(left_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_left_orthogonalize_tt_cores, x, masks)


def right_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q[d] = r[d], q[i] = min(n[i] q[i+1], r[i]) for i > 0, q[0] = r[0]
    """The TT cores right-orthogonal, all but the first."""
    match_types(right_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_right_orthogonalize_tt_cores, x, masks)


def is_left_orthogonal(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],   # required; None: every slot is in use
        atol:   Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the Tucker cores have orthonormal rows and the TT cores are left-orthogonal, as :py:func:`t3svd` returns them."""
    match_types(is_left_orthogonal, locals())
    return _is_orthogonal(x, masks, atol, 'left')


def is_right_orthogonal(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],   # required; None: every slot is in use
        atol:   Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the Tucker cores have orthonormal rows and the TT cores are right-orthogonal."""
    match_types(is_right_orthogonal, locals())
    return _is_orthogonal(x, masks, atol, 'right')


def _is_orthogonal(x, masks, atol, side):
    atol = safety.comparison_rtol(x.supercores) if atol is None else atol
    return ut3_orthogonalization.ut3_orthogonality_residual(x.supercores, x.shape, _given(x, masks).data, side) <= atol


def _require_tied(x, masks, sharing, who):
    if sharing is not None and safety.checks_active(*x.supercores):
        safety.require(bool(np.all(has_shared_tucker_factors(x, masks, sharing))),
                       '%s: the Tucker factors of x are not tied under sharing=%r. Tie them first (TuckerTensorTrain.share, on the ragged layer), or run in unsafe '
                       'mode (safety.unsafe()).' % (who, tuple(sharing)))


def t3svd(
        x:      Annotated[UT3Supercores, Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')],
        masks:  Union[UT3Masks, None],  # required; None: every slot is in use

        max_tt_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d+1')]
        ] = None,  # one cap, one per bond, or one per bond and stack element, (d+1,)+C
        max_tucker_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d')]
        ] = None,  # one cap, one per mode, or one per mode and stack element, (d,)+C

        assume_orthogonal:  bool = False,                                         # x is right-orthogonal already: skip that sweep
        sharing:            Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(properties='orthogonal(tt[d-1]), tied if sharing'),
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='prefix masks, squashed if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:  # the new masks have their real slots first, but on the boundary legs, which keep theirs
    """The T3-SVD, truncated to the given ranks: the new supercores, their masks, and the singular values of the Tucker edges and of the bonds.

    The ranks are capped and not chosen by a tolerance, so that they do not depend on the numbers. The widths stay; :py:meth:`UT3Supercores.narrowed` gives
    smaller arrays. A truncated result need not have minimal ranks (:py:func:`rank_adjustment_sweep`). The boundary legs are kept and never
    truncated. With ``sharing``, the modes of a group get one basis; their factors must be tied.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((6, 7, 8), (4, 5, 4), (1, 4, 4, 1))
    >>> y, y_masks, ss_tucker, ss_tt = ut3.t3svd(x, masks, max_tt_ranks=2)
    >>> print(y_masks.tt_ranks, bool(ut3.is_left_orthogonal(y, y_masks)), ss_tt.shape)
    [1 2 2 1] True (4, 4)
    """
    match_types(t3svd, locals())
    _require_tied(x, masks, sharing, 'ut3.t3svd')
    if assume_orthogonal and safety.checks_active(*x.supercores):
        safety.require(bool(np.all(is_right_orthogonal(x, masks))),
                       'ut3.t3svd(assume_orthogonal=True): x is not right-orthogonal (ut3.is_right_orthogonal). Leave the argument out, or run in unsafe mode '
                       '(safety.unsafe()).')
    cores, new_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(
        x.supercores, x.shape, _given(x, masks).data, max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks,
        assume_orthogonal=assume_orthogonal, sharing=sharing)
    return UT3Supercores(*cores, x.shape), UT3Masks(*new_masks), ss_tucker, ss_tt


def rank_adjustment_sweep(
        x:          Annotated[UT3Supercores, Spec(properties='tied if sharing')],
        masks:      Union[UT3Masks, None],                                # required; None: every slot is in use
        direction:  Literal['right_to_left', 'left_to_right'] = 'right_to_left',
        sharing:    Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(properties='tied if sharing'),
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='prefix masks, squashed if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
]:
    """One sweep that drops ranks the structure cannot use; the tensor stays. It reaches minimal ranks if ``x`` is orthogonal in the opposite
    direction: ``'right_to_left'`` after :py:func:`t3svd`."""
    match_types(rank_adjustment_sweep, locals())
    _require_tied(x, masks, sharing, 'ut3.rank_adjustment_sweep')
    cores, new_masks = ut3_svd.ut3_rank_adjustment_sweep(x.supercores, x.shape, _given(x, masks).data, direction, sharing=sharing)
    return UT3Supercores(*cores, x.shape), UT3Masks(*new_masks)


def has_shared_tucker_factors(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],               # required; None: every slot is in use
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
        rtol:     Optional[float] = None,              # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the Tucker factors are tied within every group of modes. Modes of one group with unequal sizes or masks raise ``ValueError``."""
    match_types(has_shared_tucker_factors, locals())
    rtol = safety.comparison_rtol(x.supercores) if rtol is None else rtol
    return sharing_module.ut3_tucker_factors_shared(x.supercores, x.shape, _given(x, masks).data, sharing, rtol=rtol)


# --------------------------------------------------------------------------------------------------
# Ranks, which depend on the masks and on the shape
# --------------------------------------------------------------------------------------------------
def minimal_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is in use
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_ranks', tags='HOST int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt_ranks',     tags='HOST int', shape='(d+1,)+C')],
]:
    """The largest ranks, at most the present ones, that the structure can use. The boundary legs keep their sizes. With ``sharing``, for tied factors."""
    match_types(minimal_ranks, locals())
    masks = _given(x, masks)
    return ranks.compute_minimal_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, sharing=sharing, use_jax=False)


def has_minimal_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is in use
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the ranks are the minimal ones, per stack element."""
    match_types(has_minimal_ranks, locals())
    masks = _given(x, masks)
    return ranks.has_minimal_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, sharing=sharing)


def oversampled_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is in use
        p:        int,                                                  # the rank increment, p >= 0
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_ranks', tags='HOST int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt_ranks',     tags='HOST int', shape='(d+1,)+C')],
]:
    """The ranks plus ``p``, as far as the structure can use them, and never below the present ones. The boundary legs keep their sizes."""
    match_types(oversampled_ranks, locals())
    masks = _given(x, masks)
    return ranks.oversampled_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, p, sharing)


# --------------------------------------------------------------------------------------------------
# Vectors and covectors of the core space
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True, eq=False)
class _CorewiseCoordinates(common.ExplicitEquality):
    """Two arrays ``(dB, dG)`` in the layout of a point's supercores, with its shape: what the vector and the covector class share. Not public."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]
    shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one ``n``, and ``shape`` within the padded ``N``."""
        match_types(_CorewiseCoordinates.validate, locals(), who=type(self).__name__)

    def __post_init__(self):
        if isinstance(self.coordinates, (tuple, list)):
            object.__setattr__(self, 'coordinates', tuple(self.coordinates))
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))

    def __repr__(self) -> str:
        dB, dG = self.coordinates
        return '%s(shape=%s, N=%d, n=%d, r=%d, stack_shape=%s)' % (type(self).__name__, self.shape, dB.shape[-1], dB.shape[-2], dG.shape[-1], self.stack_shape)

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.coordinates[0].shape[0]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='S')]:
        """The stack: of the vectors, ``K``, then of the point, ``C``."""
        return self.coordinates[0].shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        return common.tree_contains_jax(self.coordinates)

    def _like(self, coordinates):
        return type(self)(tuple(coordinates), self.shape)

    def to_jax(self):
        return self._like(common.to_jax(A) for A in self.coordinates)

    def to_numpy(self):
        return self._like(common.to_numpy(A) for A in self.coordinates)

    def copy(self):
        return self._like(A.copy() for A in self.coordinates)

    @classmethod
    def zeros(
            cls,
            x:      UT3Supercores,                                 # the point
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),  # of the vectors, in front of the point's
    ):  # of this class
        """Zeros in the layout of ``x``."""
        xnp, _, _ = common.get_backend(True, x.contains_jax)
        return cls(tuple(xnp.zeros(A.shape[:1] + tuple(stack) + A.shape[1:], dtype=A.dtype) for A in x.supercores), x.shape)

    def _combined(self, other, combine, op):
        if type(other) is not type(self):
            raise TypeError('v %s w takes two of one class; got a %s and a %s. The tensor of a vector is ut3.pushforward(x, v, masks).'
                            % (op, type(self).__name__, type(other).__name__))
        shapes = [(v.shape, tuple(A.shape for A in v.coordinates)) for v in (self, other)]
        if shapes[0] != shapes[1]:
            raise ValueError('v %s w: the two have different layouts, %s and %s' % ((op,) + tuple(shapes)))
        return self._like(combine(self.coordinates, other.coordinates))

    def __add__(self, other):
        return self._combined(other, corewise.corewise_add, '+')

    def __sub__(self, other):
        return self._combined(other, corewise.corewise_sub, '-')

    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):  # of this class
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.ndim(s) != 0:
            raise TypeError('%s times a number; got %s of shape %s' % (type(self).__name__, type(s).__name__, getattr(s, 'shape', None)))
        return self._like(corewise.corewise_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='()')],
    ):  # of this class
        return self * (1.0 / s)

    def __neg__(self):
        return self * (-1.0)


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseTangentSupercores(_CorewiseCoordinates):
    """A vector of the core space at a point: a direction in which its two supercores move. It is read through the point's masks, and like a
    :py:class:`UT3Supercores` it may hold anything at the slots that are not in use. Addition and scaling need no masks."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]


@dataclass(frozen=True, eq=False, repr=False)
class UT3CorewiseCotangentSupercores(_CorewiseCoordinates):
    """A covector of the core space at a point, such as a gradient in the cores: its value at a vector is :py:func:`pair`. It is read through the
    point's masks."""
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+S+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+S+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
    ]


def _dot(u, v, masks) -> Annotated[NDArray, Spec(shape='S')]:
    """The dot of the entries in use, per stack element; ``masks`` are the point's, whose stack ends that of ``u`` and ``v``."""
    if masks is None:
        full = [np.ones(u.coordinates[0].shape[:1] + (n,), dtype=bool) for n in u.coordinates[0].shape[-2:-1]] + [
            np.ones((u.d + 1, u.coordinates[1].shape[-1]), dtype=bool)]
        masks, C = tuple(full), ()
    else:
        masks, C = masks.data, masks.stack_shape
    over = ufv_masking._masks_over_stack(ufv_masking.ufv_corewise_coordinate_masks(masks), C, u.stack_shape)
    return utv_operations.utv_corewise_inner(u.coordinates, v.coordinates, u.shape, over, len(u.stack_shape))


def coordinate_dot(
        u: UT3CorewiseTangentSupercores,
        v: UT3CorewiseTangentSupercores,
        masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')
            ],
            None
        ],  # the point's, of a stack C that S ends with; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='S')]:
    """The dot of two vectors of the core space, over the entries in use: the metric of the core space."""
    match_types(coordinate_dot, locals())
    return _dot(u, v, masks)


def coordinate_norm(
        v: UT3CorewiseTangentSupercores,
        masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')
            ],
            None
        ],  # the point's, of a stack C that S ends with; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='S')]:
    """The norm of a vector of the core space, over the entries in use."""
    match_types(coordinate_norm, locals())
    xnp, _, _ = common.get_backend(True, v.contains_jax)
    return xnp.sqrt(_dot(v, v, masks))


def pair(
        g: UT3CorewiseCotangentSupercores,
        v: UT3CorewiseTangentSupercores,
        masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn'),
                Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')
            ],
            None
        ],  # the point's, of a stack C that S ends with; required; None: every slot is in use
) -> Annotated[NDArray, Spec(shape='S')]:
    """The covector ``g`` applied to the vector ``v``."""
    match_types(pair, locals())
    return _dot(g, v, masks)


def from_t3corewisetangent(
        v:      'cv.T3CorewiseTangent',  # of the ranks of x, the same for every element of its stack
        x:      UT3Supercores,           # the point, for the layout
        masks:  Union[UT3Masks, None],   # required; None: every slot is in use
) -> Annotated[
    UT3CorewiseTangentSupercores,
    Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """A ragged vector of the core space as a uniform one at the point ``x``: its entries at the slots in use, zeros elsewhere."""
    match_types(from_t3corewisetangent, locals())
    return UT3CorewiseTangentSupercores(ut3_conversions.ut3_corewise_from_t3(x.supercores, v.coordinates, x.shape, _given(x, masks).data), x.shape)


# --------------------------------------------------------------------------------------------------
# The derivative of the tensor in the cores
# --------------------------------------------------------------------------------------------------
def pushforward(
        x: UT3Supercores,
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(n+n, N)',    real='(mn[i]⊕mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, n+n, q)', real='(mq[i], mn[i]⊕mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks'),
        Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n+n,)', value='mn⊕mn'),
        Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ],
]:  # q = r+r; mq[i] = mr[i]⊕mr[i] for 0 < i < d, but mq[0] = mr[0]⊕False and mq[d] = False⊕mr[d]
    """The tensor of the vector ``v`` of the core space at ``x``, the derivative of the tensor as the cores move along ``v``: a uniform T3 of doubled
    ranks, and its masks.

    Every TT core is ``[[G, dG], [0, G]]``. The left leg is in the first block of its bond and the right leg in the second;
    :py:func:`pushforward_boundaries` gives what closes them (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 3, 1))
    >>> v = ut3.UT3CorewiseTangentSupercores(tuple(np.random.randn(2, *A.shape).swapaxes(0, 1) for A in x.supercores), x.shape)     # two vectors, K = (2,)
    >>> z, z_masks = ut3.pushforward(x, v, masks)
    >>> print(z.stack_shape, z_masks.tt_ranks[:, 0])
    (2,) [1 4 6 1]
    >>> s = 1e-6
    >>> moved = ut3.UT3Supercores(*(A[:, None] + s * dA for A, dA in zip(x.supercores, v.coordinates)), x.shape)
    >>> over_K = ut3.UT3Masks.stack((masks, masks))
    >>> finite_difference = (ut3.to_dense(moved, over_K) - ut3.to_dense(x, masks)) / s
    >>> print(np.allclose(ut3.to_dense(z, z_masks), finite_difference, atol=1e-4))
    True
    """
    match_types(pushforward, locals())
    K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
    return (UT3Supercores(*ut3_operations.ut3_pushforward(x.supercores, v.coordinates), x.shape),
            UT3Masks(*ut3_masking.ut3_pushforward_masks(_given(x, masks).data, K)))


def pushforward_boundaries(
        x: UT3Supercores,
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(r,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(r,) if right_open]+(q,)')],  # (0, b); open: (0, I)
]:  # q = r+r
    """What closes ``pushforward(x, v, masks)`` where ``a``, ``b`` close ``x``: ``(a, 0)`` and ``(0, b)``. For ``'open'``, the matrices ``(I, 0)`` and
    ``(0, I)`` between the chain and an object on ``x``'s legs. It needs no masks: only sizes are read."""
    match_types(pushforward_boundaries, locals())
    return ut3_operations.ut3_pushforward_boundaries(x.supercores, v.coordinates, left_boundary, right_boundary)


# --------------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------------
def _masked_at(x, v, masks):
    """The arrays of a vector at ``x``, zero at the slots that are not in use."""
    return ut3_masking.ut3_apply_masks(v.coordinates, x.shape, _given(x, masks).data)


def entries(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """Entries of the tensor, at the multi-indices ``index[:, w]``, one for each ``w`` of the sample stack ``W``. The dense tensor is not formed.

    ``index`` is one integer array; numpy's multi-index ``idx`` is ``np.stack(idx)``. A negative coordinate counts from the end of its mode. A boundary leg is
    closed with ones, with a given vector, or left ``'open'`` as an axis of the result (:doc:`/boundary_legs`).

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))
    >>> print(np.allclose(ut3.entries(x, np.stack(idx), masks), ut3.to_dense(x, masks)[idx]))
    True
    """
    match_types(entries, locals(), notes=_sample_notes(x.shape, x.N, (), index=index))
    z = ut3_sampling.ut3_entries(
        _masked(x, masks), uniform_index(index, x.shape),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def apply(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The tensor contracted with a vector in every mode, a number for each sample of ``W``. The dense tensor is not formed.

    ``ww`` holds the vectors, packed at ``x``'s width: ``PackedVectors.pack(vectors, N=x.N)``. With ``order``, the vectors are jets and the result is one
    (:doc:`/entries_apply_probe`). Boundary legs as in :py:func:`entries`.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww = [np.random.randn(N) for N in x.shape]
    >>> print(np.allclose(ut3.apply(x, ut3.PackedVectors.pack(ww), masks), np.einsum('ijk,i,j,k->', ut3.to_dense(x, masks), *ww)))
    True
    """
    match_types(apply, locals(), given={'F': packing._box(order, 'ut3.apply')}, notes=_sample_notes(x.shape, x.N, order, ww=ww))
    z = ut3_sampling.ut3_apply(
        _masked(x, masks), ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def probe(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    PackedVectors,
    Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
]:
    """The tensor contracted with a vector in every mode but one, for each mode: ``d`` vectors for each sample. The dense tensor is not formed.

    ``ww`` as in :py:func:`apply`; the result is a :py:class:`PackedVectors` too, and ``.unpack()`` gives its ``d`` arrays. A left leg may be open; the right
    one may not, since a ``PackedVectors`` has the mode last.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww = [np.random.randn(N) for N in x.shape]
    >>> z = ut3.probe(x, ut3.PackedVectors.pack(ww), masks).unpack()
    >>> print(np.allclose(z[0], np.einsum('ijk,j,k->i', ut3.to_dense(x, masks), ww[1], ww[2])))
    True
    """
    match_types(probe, locals(), given={'F': packing._box(order, 'ut3.probe')}, notes=_sample_notes(x.shape, x.N, order, ww=ww))
    _require_right_leg_closed(incoming_right, 'ut3.probe')
    z = ut3_sampling.ut3_probe(
        _masked(x, masks), ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, x.shape)


def entries_corewise_tangent(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='Y*', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`entries` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(entries_corewise_tangent, locals(), notes=_sample_notes(x.shape, x.N, (), index=index))
    z = ut3_sampling.ut3_entries_corewise_tangent(
        _masked(x, masks), uniform_index(index, x.shape), _masked_at(x, v, masks),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def apply_corewise_tangent(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='J v', space='P', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The derivative ``J v`` of :py:func:`apply` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(apply_corewise_tangent, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_tangent')}, notes=_sample_notes(x.shape, x.N, order, ww=ww))
    z = ut3_sampling.ut3_apply_corewise_tangent(
        _masked(x, masks), ww.array, _masked_at(x, v, masks),
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def probe_corewise_tangent(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    PackedVectors,
    Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
]:
    """The derivative ``J v`` of :py:func:`probe` as the cores of ``x`` move along ``v``: the same values of the tensor
    :py:func:`pushforward`, without forming it."""
    match_types(probe_corewise_tangent, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_tangent')}, notes=_sample_notes(x.shape, x.N, order, ww=ww))
    _require_right_leg_closed(incoming_right, 'ut3.probe_corewise_tangent')
    z = ut3_sampling.ut3_probe_corewise_tangent(
        _masked(x, masks), ww.array, _masked_at(x, v, masks),
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, x.shape)


def entries_corewise_transpose(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(r,) if left_open]+[(r,) if right_open]')],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        sum_over_samples: bool = True,  # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`entries`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, entries(x)>`` in
    the cores. ``c`` is a value of :py:func:`entries`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample."""
    match_types(entries_corewise_transpose, locals(), notes=_sample_notes(x.shape, x.N, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_transpose(
        _masked(x, masks), uniform_index(index, x.shape), c,
        sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def apply_corewise_transpose(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(r,) if left_open]+[(r,) if right_open]')],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`apply`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, apply(x)>`` in
    the cores. ``c`` is a value of :py:func:`apply`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample.

    >>> import numpy as np
    >>> import t3toolbox.ut3 as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww, c = ut3.PackedVectors.pack([np.random.randn(2, N) for N in x.shape]), np.random.randn(2)
    >>> v = ut3.UT3CorewiseTangentSupercores(tuple(np.random.randn(*A.shape) for A in x.supercores), x.shape)
    >>> g = ut3.apply_corewise_transpose(x, ww, c, masks)
    >>> print(np.isclose(ut3.pair(g, v, masks), c @ ut3.apply_corewise_tangent(x, ww, v, masks)))
    True
    """
    match_types(apply_corewise_transpose, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_transpose')}, notes=_sample_notes(x.shape, x.N, order, ww=ww, c_array=c))
    z = ut3_sampling.ut3_apply_corewise_transpose(
        _masked(x, masks), ww.array, c,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def probe_corewise_transpose(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[
            PackedVectors,
            Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+K+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, tilde

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The transpose of the derivative of :py:func:`probe`: the covector ``v -> <c, J v>`` of the core space, the gradient of ``<c, probe(x)>`` in
    the cores. ``c`` is a value of :py:func:`probe`, with a stack ``K`` if there are several. ``sum_over_samples=False`` gives a covector for each sample."""
    match_types(probe_corewise_transpose, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_transpose')}, notes=_sample_notes(x.shape, x.N, order, ww=ww, c=c))
    _require_right_leg_closed(incoming_right, 'ut3.probe_corewise_transpose')
    z = ut3_sampling.ut3_probe_corewise_transpose(
        _masked(x, masks), ww.array, c.array,
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def entries_corewise_hessian(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        c: Annotated[NDArray, Spec(space='Y', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        sum_over_samples: bool = True,  # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, entries(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(entries_corewise_hessian, locals(), notes=_sample_notes(x.shape, x.N, (), index=index, c_array=c))
    z = ut3_sampling.ut3_entries_corewise_hessian(
        _masked(x, masks), uniform_index(index, x.shape), c, _masked_at(x, v, masks),
        sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def apply_corewise_hessian(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[NDArray, Spec(space='P*', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, apply(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(apply_corewise_hessian, locals(), given={'F': packing._box(order, 'ut3.apply_corewise_hessian')}, notes=_sample_notes(x.shape, x.N, order, ww=ww, c_array=c))
    z = ut3_sampling.ut3_apply_corewise_hessian(
        _masked(x, masks), ww.array, c, _masked_at(x, v, masks),
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


def probe_corewise_hessian(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        c: Annotated[
            PackedVectors,
            Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],
        v: Annotated[
            UT3CorewiseTangentSupercores,
            Spec(name='coordinates.dB', space='X', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='coordinates.dG', space='X', shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',          value='(N[0],...,N[d-1])')
        ],
        masks: Union[UT3Masks, None],  # x's and v's; required; None: every slot is in use

        order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
        sum_over_samples:  bool = True,           # False: W joins the stack

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain, dot, tilde, tilde_dot

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    UT3CorewiseCotangentSupercores,
    Spec(name='coordinates.dB', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(n, N)',    real='(mn[i], N[i])'),
    Spec(name='coordinates.dG', space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
    Spec(name='shape',          value='(N[0],...,N[d-1])')
]:
    """The Hessian of ``<c, probe(x)>`` in the cores of ``x``, applied to ``v``: a covector of the core space. At ``c = M r``, with ``r`` a residual, it is
    the term that the exact Hessian of a least squares fit adds to Gauss-Newton."""
    match_types(probe_corewise_hessian, locals(), given={'F': packing._box(order, 'ut3.probe_corewise_hessian')}, notes=_sample_notes(x.shape, x.N, order, ww=ww, c=c))
    _require_right_leg_closed(incoming_right, 'ut3.probe_corewise_hessian')
    z = ut3_sampling.ut3_probe_corewise_hessian(
        _masked(x, masks), ww.array, c.array, _masked_at(x, v, masks),
        order=order, sum_over_samples=sum_over_samples, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return UT3CorewiseCotangentSupercores(z, x.shape)


if common.jax_available:
    jax.tree_util.register_pytree_node(                # the arrays are traced; the shape is static, a key by value
        UT3Supercores,
        lambda x: (x.supercores, x.shape),
        lambda shape, cores: common._rebuilt(UT3Supercores, cores, dict(tucker_supercore=cores[0], tt_supercore=cores[1], shape=shape)),
    )
    for _cls in (UT3CorewiseTangentSupercores, UT3CorewiseCotangentSupercores):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: (v.coordinates, v.shape),
            (lambda cls: lambda shape, arrays: common._rebuilt(cls, arrays, dict(coordinates=tuple(arrays), shape=shape)))(_cls))
