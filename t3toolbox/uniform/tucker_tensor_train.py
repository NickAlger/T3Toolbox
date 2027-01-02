# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The uniform Tucker tensor train: the arrays, :py:class:`UT3Supercores`, and the functions of them and their masks: conversions, values,
orthogonalization and truncation, ranks, sampling. Use the names from :py:mod:`t3toolbox.uniform`, whose page explains the masks.
"""
import math
import operator
import os
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, BinaryIO, Literal, NoReturn, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_linalg as ut3_linalg
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.ut3_orthogonalization as ut3_orthogonalization
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.sampling.data_preparation as data_preparation
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
import t3toolbox.safety as safety
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, uniform_index
from t3toolbox.uniform.masks import UT3Masks, _all_of, _pieces, _require_a_mode
from t3toolbox.uniform.packed_vectors import PackedVectors, _NO_OPEN_RIGHT_LEG, _sample_notes

if common.jax_available:
    import jax

__all__ = [
    'UT3Supercores', 'UT3Masks', 'PackedVectors', 'from_t3', 'to_t3', 'zeros', 'ones', 'randn',
    'apply_masks', 'to_dense', 'norm', 'inner', 'allclose', 'corewise_equal', 'sum', 'data_size', 'squash_tails', 'compact',
    'down_orthogonalize_tucker_cores', 'up_orthogonalize_tt_cores', 'left_orthogonalize_tt_cores',
    'right_orthogonalize_tt_cores', 'is_left_orthogonal', 'is_right_orthogonal', 't3svd', 'rank_adjustment_sweep',
    'has_shared_tucker_factors', 'minimal_ranks', 'has_minimal_ranks', 'oversampled_ranks', 'continuation_ranks',
    'entries', 'apply', 'probe',
]


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3Supercores(common.ExplicitEquality):
    """The arrays of a uniform Tucker tensor train: all Tucker cores padded and stacked into one array, all TT cores into another. Together with a
    :py:class:`~t3toolbox.uniform.masks.UT3Masks`, which says which rank slots are real, they are a tensor.

    Tensor network diagram, with ``B[i] = tucker_supercore[i]`` and ``G[i] = tt_supercore[i]``. At each edge stands what says which of its slots are real::

          mr[0]       mr[1]       mr[2]       mr[d-1]        mr[d]
        1 ------ G[0] ------ G[1] ------ ... ------- G[d-1] ------ 1
                  |           |                       |
                  | mn[0]     | mn[1]                 | mn[d-1]           mn = masks.tucker_edge_mask
                  |           |                       |                   mr = masks.tt_edge_mask
                 B[0]        B[1]                    B[d-1]
                  |           |                       |
                  | shape[0]  | shape[1]              | shape[d-1]

    The padded widths are one number for all modes: ``N`` for the modes, ``n`` for the Tucker edges, ``r`` for the bonds and the two boundary legs, each at
    least the largest size it has to hold. In mode ``i`` the first ``shape[i]`` of the ``N`` slots are real. The "1" at each end is a vector of ones by
    default (:doc:`/boundary_legs`).

    Limitation: there is at least one mode. An edge of rank 0 is stored as slots that are not real.

    A stack ``C`` of tensors of one shape stands after the mode axis. Its elements may differ in rank, which those of a ragged stack cannot
    (:doc:`/uniform_ranks_and_varieties`).

    The methods are what can be done without the masks. Where the masks change too, they have a method of the same name. ``x * s``, ``x / s`` and ``-x``
    leave the masks as they are; the sum of two tensors is :py:meth:`direct_sum`, and ``+`` raises ``TypeError``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> print(x)
    UT3Supercores(shape=(4, 5, 6), N=6, n=3, r=2)
    >>> print(x.tucker_supercore.shape, x.tt_supercore.shape)
    (3, 3, 6) (3, 2, 3, 2)

    The tensor, contracted by hand once the padding is zero:

    >>> B, G = ut3.apply_masks(x, masks).supercores
    >>> X = np.einsum('iaj,jbk,kcl,au,bv,cw->uvw', *G, *B)[:4, :5, :6]
    >>> print(np.allclose(X, ut3.to_dense(x, masks)))
    True
    """
    tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')]
    tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')]
    shape:             Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    _compare_with = ('ut3.allclose(x, y, x_masks, y_masks) compares the tensors numerically; ut3.corewise_equal(x, y, x_masks, y_masks) the stored '
                     'cores bit by bit')

    def validate(self) -> None:
        """Check that the parts fit together: one ``d``, one stack, one ``n``, and ``shape`` within the padded ``N``. Run when the object is made."""
        match_types(UT3Supercores.validate, locals(), who='UT3Supercores')
        _require_a_mode('UT3Supercores', self.d)

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3Supercores(shape=%s, N=%d, n=%d, r=%d%s)' % (self.shape, self.N, self.n, self.r, ss)

    # ---- structure
    @property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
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
        """The padded Tucker rank. The ranks are ``masks.tucker_ranks``."""
        return self.tucker_supercore.shape[-2]

    @property
    def r(self) -> int:
        """The padded TT rank, the width of the boundary legs too. The ranks are ``masks.tt_ranks``."""
        return self.tt_supercore.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.tucker_supercore.shape[1:-2]

    @property
    def uniform_structure(self) -> Tuple[int, int, int, int, Annotated[Tuple[int, ...], Spec(name='stack_shape', value='C')]]:
        """The padded sizes, ``(d, N, n, r, stack_shape)``."""
        return self.d, self.N, self.n, self.r, self.stack_shape

    @property
    def size(self) -> int:
        """The number of entries of the dense tensor, for one element of the stack. For what the cores store, :py:func:`data_size`."""
        return math.prod(self.shape)

    # ---- numpy and jax
    @cached_property
    def contains_jax(self) -> bool:
        """Whether one of the arrays is a jax array. Functions of ``x`` then compute with jax."""
        return common.tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UT3Supercores':
        """The same with jax arrays. The masks stay as they are: they are numpy arrays on both."""
        return UT3Supercores(*(common.to_jax(A) for A in self.supercores), self.shape)

    def to_numpy(self) -> 'UT3Supercores':
        """The same with numpy arrays."""
        return UT3Supercores(*(common.to_numpy(A) for A in self.supercores), self.shape)

    def copy(self) -> 'UT3Supercores':
        """The same with copies of the arrays."""
        return UT3Supercores(*(A.copy() for A in self.supercores), self.shape)

    # ---- the masks stay the same
    def __mul__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated['UT3Supercores', Spec(properties='orthogonal(tt[d-1]) if self')]:
        """The tensor times a number, or each tensor of a stack times its own: an array ``s`` has the shape of the stack. The masks stay the same.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
        >>> s = np.array([2.0, -1.0, 0.5])
        >>> print(np.allclose(ut3.to_dense(x * s, masks), s[:, None, None, None] * ut3.to_dense(x, masks)))
        True
        """
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.shape(s) not in ((), self.stack_shape):
            raise TypeError('UT3Supercores times a number, or one number per stack element (shape %s); got %s of shape %s. The elementwise product of two '
                            'tensors is x.kronecker(y), with x_masks.kronecker(y_masks) for its masks.' % (self.stack_shape, type(s).__name__, getattr(s, 'shape', None)))
        return UT3Supercores(*ut3_linalg.ut3_scale(self.supercores, s), self.shape)

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * x, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self,
            s: Annotated[Union[float, NDArray], Spec(shape='() | C')],
    ) -> Annotated['UT3Supercores', Spec(properties='orthogonal(tt[d-1]) if self')]:
        """The tensor divided by ``s``, with ``s`` as in ``x * s``. The masks stay the same."""
        match_types(UT3Supercores.__truediv__, locals())
        tk, tt = self.supercores
        xnp, _, _ = common.get_backend(True, common.tree_contains_jax((tk, tt, s)))
        return UT3Supercores(tk, xnp.concatenate([tt[:-1], corewise._divided(tt[-1], s)[None]], axis=0), self.shape)   # the core that x * s scales

    def __neg__(self) -> Annotated['UT3Supercores', Spec(properties='orthogonal(tt[d-1]) if self')]:
        """The tensor times ``-1``. The masks stay the same."""
        return self * (-1.0)

    def _refuse_sum(self, other) -> NoReturn:
        """Refused, ``TypeError``: add uniform T3s with :py:meth:`direct_sum`; the difference is ``x.direct_sum(-y)``."""
        raise TypeError('The sum of two uniform T3s is x.direct_sum(y), with x_masks.direct_sum(y_masks) for its masks, and the difference x.direct_sum(-y): its '
                        'boundary legs are those of both, and ut3.squash_tails closes them (docs/boundary_legs.md). For a vector v of the space of cores, the point x + v is '
                        'ut3.COREWISE.retract(x, v, masks), and the tensor of v ut3.pushforward(x, v, masks).')

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_sum

    def unscale_modes(
            self,
            scales: Annotated[
                PackedVectors,
                Spec(name='array',      shape='(d,)+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # as given to the rescaling, packed at this N
    ) -> 'UT3Supercores':
        """The tensor in the original mode coordinates, from one that was fitted in rescaled ones: entry ``(j_0, ..., j_(d-1))`` is multiplied by
        ``scales[0][j_0] * ... * scales[d-1][j_(d-1)]``. The masks stay the same.

        ``scales`` are the numbers that the coordinates of the samples were multiplied by before the fit, by
        :py:func:`fitting.apply_rescale_modes <t3toolbox.backend.sampling.data_preparation.apply_rescale_modes>`
        or :py:func:`fitting.probe_rescale_modes <t3toolbox.backend.sampling.data_preparation.probe_rescale_modes>`: one vector for each mode, packed at the width
        of ``x``.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> scales = [np.random.rand(N) for N in x.shape]
        >>> y = x.unscale_modes(ut3.PackedVectors.pack(scales, N=x.N))
        >>> print(np.allclose(ut3.to_dense(y, masks), np.einsum('ijk,i,j,k->ijk', ut3.to_dense(x, masks), *scales)))
        True
        """
        match_types(UT3Supercores.unscale_modes, locals(), notes=_notes(self, scales=scales))
        return UT3Supercores(*data_preparation.ut3_unscale_modes(self.supercores, scales.array), self.shape)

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
        """The direct sum of two chains, which is how uniform T3s are added: their bonds and boundary legs joined end to end, the slots of ``x`` first. With its
        legs closed with ones, the default everywhere, it is the sum of the two tensors. The difference is ``x.direct_sum(-y)``.

        The masks: :py:meth:`UT3Masks.direct_sum <t3toolbox.uniform.masks.UT3Masks.direct_sum>`. The widths and ranks add up, those of the
        boundary legs too. :py:func:`squash_tails` closes the legs, and after it :py:func:`t3svd` and :py:meth:`narrowed` make the sum smaller.

        If the legs are closed with other vectors, join the vectors as the legs are joined. Where ``x`` is closed with ``a_x`` on the left and ``y`` with
        ``a_y``, close the sum with ``np.concatenate([a_x, a_y])``, and the same on the right (:doc:`/boundary_legs`).

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> (x, x_masks), (y, y_masks) = (ut3.randn((4, 5, 6), (2, 2, 2), (2, 3, 2, 1)) for _ in range(2))
        >>> z, z_masks = x.direct_sum(y), x_masks.direct_sum(y_masks)
        >>> print(z_masks.tt_ranks, np.allclose(ut3.to_dense(z, z_masks), ut3.to_dense(x, x_masks) + ut3.to_dense(y, y_masks)))
        [4 6 4 2] True
        >>> a = np.random.randn(x.r)                       # what stands to the left of both
        >>> s, s_masks = ut3.squash_tails(z, z_masks, np.concatenate([a, a]))
        >>> print(s_masks.tt_ranks, np.allclose(ut3.to_dense(s, s_masks), ut3.to_dense(x, x_masks, a) + ut3.to_dense(y, y_masks, a)))
        [1 6 4 1] True
        """
        match_types(UT3Supercores.direct_sum, locals())
        N = max(self.N, other.N)
        x, y = ((ut3_operations._widen_modes(z.tucker_supercore, N), z.tt_supercore) for z in (self, other))
        return UT3Supercores(*ut3_linalg.ut3_direct_sum(x, y), self.shape)

    def kronecker(
            self,
            other: Annotated[
                'UT3Supercores',
                Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])'),
                Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
                Spec(name='shape',            value='(N[0],...,N[d-1])')
            ],
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(n*ny, M)',          real='(mn[i]⊗mny[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r*ry, n*ny, r*ry)', real='(mr[i]⊗mry[i], mn[i]⊗mny[i], mr[i+1]⊗mry[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # M = max(N, Ny)
        """The Kronecker product of two chains, which is how uniform T3s are multiplied entry by entry: on every bond, boundary leg and Tucker edge, slot
        ``j ny + k`` is slot ``j`` of ``x`` with slot ``k`` of ``y``. With its legs closed with ones, the default everywhere, it is the elementwise product of
        the two tensors.

        The masks: :py:meth:`UT3Masks.kronecker <t3toolbox.uniform.masks.UT3Masks.kronecker>`. The widths and ranks multiply, those of the boundary legs
        too, so the cores grow fast. :py:func:`compact` and :py:meth:`narrowed` drop padding, and :py:func:`t3svd` lowers the ranks.

        If the legs are closed with other vectors, close the product with their Kronecker products: ``np.kron(a_x, a_y)`` where ``x`` is closed with ``a_x``
        and ``y`` with ``a_y``.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, x_masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
        >>> y, y_masks = ut3.randn((4, 5, 6), (2, 1, 2), (1, 2, 1, 1))
        >>> z, z_masks = x.kronecker(y), x_masks.kronecker(y_masks)
        >>> print(z_masks.tucker_ranks, z_masks.tt_ranks, np.allclose(ut3.to_dense(z, z_masks), ut3.to_dense(x, x_masks) * ut3.to_dense(y, y_masks)))
        [4 3 4] [1 4 2 1] True
        """
        match_types(UT3Supercores.kronecker, locals())
        N = max(self.N, other.N)
        x, y = ((ut3_operations._widen_modes(z.tucker_supercore, N), z.tt_supercore) for z in (self, other))
        return UT3Supercores(*ut3_linalg.ut3_kronecker(x, y), self.shape)

    def direct_sum_stack(
            self,
            axis: Union[int, Sequence[int], None] = None,  # stack axis or axes to sum over. None: the whole stack
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+S+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+S+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # S what is kept of C; m = k n, q = k r, k the elements summed
        """The elements of the stack added up, over one or more of its axes: their :py:meth:`direct_sum`, one after the other, the last axis summed varying
        fastest. With its legs closed with ones, the default everywhere, it is the sum of the tensors. The rest of the stack is kept.

        The masks: :py:meth:`UT3Masks.direct_sum_stack <t3toolbox.uniform.masks.UT3Masks.direct_sum_stack>`. Where one vector ``a`` closes a leg
        of all ``k`` elements, ``np.tile(a, k)`` closes that of the sum.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        >>> y, y_masks = x.direct_sum_stack(axis=1), masks.direct_sum_stack(axis=1)
        >>> print(y.stack_shape, np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks).sum(axis=1)))
        (2,) True
        """
        return UT3Supercores(*ut3_linalg.ut3_direct_sum_stack(self.supercores, axis), self.shape)

    def reverse(self) -> Annotated[
        'UT3Supercores',
        Spec(properties='orthogonal(tt[d-1]) if self is orthogonal(tt[0]), orthogonal(tt[0]) if self is orthogonal(tt[d-1])'),
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(M[0],...,M[d-1])')
    ]:  # M[i] = N[d-1-i]
        """The modes in the opposite order. Left-orthogonal cores become right-orthogonal ones, and conversely. The masks:
        :py:meth:`UT3Masks.reverse <t3toolbox.uniform.masks.UT3Masks.reverse>`.
        """
        return UT3Supercores(*ut3_operations.ut3_reverse(self.supercores), self.shape[::-1])

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3Supercores',
        Spec(properties='orthogonal(tt[0]) if self, orthogonal(tt[e-1]) if self is orthogonal(tt[d-1])'),
        Spec(name='tucker_supercore', shape='(e,)+C+(n, N)',    real='(mm[i], M[i])'),
        Spec(name='tt_supercore',     shape='(e,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            len='e')
    ]:  # e = stop - start; M[i] = N[start+i]
        """The piece of the chain at the modes ``start, ..., stop - 1``, by the rules of a Python slice. A piece without a mode raises ``ValueError``.

        Its boundary legs are the bonds that were cut, so on its own it is usually read with both legs ``'open'`` (:doc:`/boundary_legs`). The widths stay. The
        masks: :py:meth:`UT3Masks.segment <t3toolbox.uniform.masks.UT3Masks.segment>`. The inverse is :py:meth:`concatenate`.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, masks = ut3.randn((4, 5, 6, 7), (2, 3, 2, 3), (1, 3, 2, 3, 1))
        >>> a, b = x.segment(0, 2), x.segment(2, 4)
        >>> a_masks, b_masks = masks.segment(0, 2), masks.segment(2, 4)
        >>> print(a.shape, a_masks.tt_ranks, b.shape, b_masks.tt_ranks)
        (4, 5) [1 3 2] (6, 7) [2 3 1]
        >>> y, y_masks = ut3.UT3Supercores.concatenate([a, b]), ut3.UT3Masks.concatenate([a_masks, b_masks])
        >>> print(np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks)))
        True
        """
        return UT3Supercores(*ut3_operations.ut3_segment(self.supercores, start, stop, 'UT3Supercores.segment'), self.shape[start:stop])

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3Supercores'],  # in order, with one stack and one N, n, r
    ) -> 'UT3Supercores':                       # the joined chain
        """The pieces joined end to end, in order: the inverse of :py:meth:`segment`, which has an example. The pieces have one stack and are stored at one
        set of widths ``N``, ``n``, ``r``, or the join is refused, ``ValueError``; :py:meth:`widened` widens them first, and has an example.

        The masks: :py:meth:`UT3Masks.concatenate <t3toolbox.uniform.masks.UT3Masks.concatenate>`. It raises ``ValueError`` where two legs that
        meet do not have the same real slots. The arrays alone cannot show that, so join the masks too.
        """
        pieces = _pieces(UT3Supercores, pieces, 'UT3Supercores.concatenate')
        return UT3Supercores(*ut3_operations.ut3_concatenate([x.supercores for x in pieces], 'UT3Supercores.concatenate'),
                             tuple(N_i for x in pieces for N_i in x.shape))

    def widened(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at least self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at least self.r (None: self.r)
            N:  Optional[int] = None,  # the padded mode size of the result,    at least self.N (None: self.N)
    ) -> Annotated[
        'UT3Supercores',
        Spec(name='tucker_supercore', shape='(d,)+C+(m, M)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # m = n, q = r, M = N, the widths asked for; orthogonal towards the core that self is, on the slots of the masks widened with it
        """The same tensor at larger padded widths; ``None`` keeps a width. The ranks and the ``shape`` stay. The masks:
        :py:meth:`UT3Masks.widened <t3toolbox.uniform.masks.UT3Masks.widened>`, which has no ``N``, since the modes have no mask.

        T3s of different widths can be stacked or joined once all have the largest ones; :py:meth:`stack` has an example of a stack. A join:

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> (x, x_masks), (y, y_masks) = ut3.randn((4, 5), (2, 3), (1, 3, 2)), ut3.randn((7,), (4,), (2, 1))
        >>> print((x.n, x.r, x.N), (y.n, y.r, y.N))
        (3, 3, 5) (4, 2, 7)
        >>> z = ut3.UT3Supercores.concatenate([x.widened(n=4, r=3, N=7), y.widened(n=4, r=3, N=7)])
        >>> z_masks = ut3.UT3Masks.concatenate([x_masks.widened(n=4, r=3), y_masks.widened(n=4, r=3)])
        >>> X, Y = ut3.to_dense(x, x_masks, right_boundary='open'), ut3.to_dense(y, y_masks, left_boundary='open')
        >>> print(np.allclose(ut3.to_dense(z, z_masks), np.einsum('ija,ak->ijk', X, Y)))
        True
        """
        return UT3Supercores(*ut3_operations.ut3_widened(self.supercores, n=n, r=r, N=N), self.shape)

    def narrowed(
            self,
            n:  Optional[int] = None,  # the padded Tucker width of the result, at most self.n (None: self.n)
            r:  Optional[int] = None,  # the padded TT width of the result,     at most self.r (None: self.r)
    ) -> Annotated[
        'UT3Supercores',
        Spec(properties='orthogonal(tt[0]) if self, orthogonal(tt[d-1]) if self'),
        Spec(name='tucker_supercore', shape='(d,)+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ]:  # m = n, q = r, the widths asked for
        """The same tensor at smaller padded widths, the last slots of every edge dropped; ``None`` keeps a width.

        The functions that lower ranks change the masks and keep the widths, so this is how to get smaller arrays afterwards. The masks:
        :py:meth:`UT3Masks.narrowed <t3toolbox.uniform.masks.UT3Masks.narrowed>`. Dropping a real slot would change the tensor. The
        arrays alone cannot show that, and there is no error here; the masks' method raises ``ValueError``. So narrow both.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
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
        """The elements of the stack, in a nested tuple of its shape. The masks:
        :py:meth:`UT3Masks.unstack <t3toolbox.uniform.masks.UT3Masks.unstack>`. The inverse is :py:meth:`stack`.
        """
        return _map_leaves(lambda cores: UT3Supercores(*cores, self.shape), ut3_operations.ut3_unstack(self.supercores), len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # nested tuples or lists of UT3Supercores, with or without a stack, of one shape and one N, n, r
    ) -> 'UT3Supercores':
        """The elements of a nested tuple as one stack: the inverse of :py:meth:`unstack`. They need one ``shape`` and one ``N``, ``n`` and ``r``; the ranks may
        differ. The masks: :py:meth:`UT3Masks.stack <t3toolbox.uniform.masks.UT3Masks.stack>`.

        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> (x, x_masks), (y, y_masks) = ut3.randn((4, 5, 6), (2, 2, 2), (1, 2, 2, 1)), ut3.randn((4, 5, 6), (4, 4, 4), (1, 3, 3, 1))
        >>> z = ut3.UT3Supercores.stack((x.widened(n=4, r=3), y))
        >>> z_masks = ut3.UT3Masks.stack((x_masks.widened(n=4, r=3), y_masks))
        >>> print(z)
        UT3Supercores(shape=(4, 5, 6), N=6, n=4, r=3, stack_shape=(2,))
        >>> print(np.allclose(ut3.to_dense(z, z_masks), np.stack([ut3.to_dense(x, x_masks), ut3.to_dense(y, y_masks)])))
        True
        """
        layouts = {(x.shape, x.N, x.n, x.r, x.stack_shape) for x in _all_of(UT3Supercores, tree, 'UT3Supercores.stack')}
        if len(layouts) > 1:
            raise ValueError('UT3Supercores.stack: the elements must have one shape, one N, n, r and one stack; got %s. Widen the narrower ones first: x.widened(n=, r=), '
                             'or ut3.from_t3(x, N=) for N.' % sorted(layouts))
        cores = ut3_operations.ut3_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda x: x.supercores, None))
        return UT3Supercores(*cores, *(shape for shape, *_ in layouts))


def _notes(x, order=(), **values):
    """The ways out that refusals of samples end with (:py:func:`_sample_notes`), at the layout of ``x``, a T3, a vector or a frame. None if ``x`` is something else, which the
    match then says."""
    layout = getattr(x, 'frame', x)
    return _sample_notes(layout.shape, layout.N, order, **values) if hasattr(layout, 'shape') and hasattr(layout, 'N') else {}


def _narrower(who, n, r, n0, r0):
    """The widths asked for, checked: between 0 and the present ones."""
    n, r = n0 if n is None else operator.index(n), r0 if r is None else operator.index(r)          # an integer: 2.7 raises TypeError
    if not (0 <= n <= n0 and 0 <= r <= r0):
        raise ValueError('%s: the widths n=%d, r=%d must be between 0 and the present ones, n=%d, r=%d' % (who, n, r, n0, r0))
    return n, r


def _map_leaves(func, tree, levels):
    """``func`` of each leaf of nested tuples ``levels`` deep, whose leaves are tuples themselves."""
    return func(tree) if levels == 0 else tuple(_map_leaves(func, branch, levels - 1) for branch in tree)


def _given(x: UT3Supercores, masks: Union[UT3Masks, None]) -> UT3Masks:
    """The masks, or for ``None`` those on which every slot is real."""
    if masks is not None:
        return masks
    B, G = x.supercores
    return UT3Masks(np.ones(B.shape[:-1], dtype=bool), np.ones((x.d + 1,) + G.shape[1:-3] + (x.r,), dtype=bool))


def _masked(x: UT3Supercores, masks: Union[UT3Masks, None]) -> Tuple[NDArray, NDArray]:
    """The supercores of ``x``, zero at the slots that are not real."""
    return ut3_masking.ut3_apply_masks(x.supercores, x.shape, _given(x, masks).data)


# --------------------------------------------------------------------------------------------------
# Conversions, constructors
# --------------------------------------------------------------------------------------------------
def from_t3(
        x:  't3.TuckerTensorTrain',
        N:  Optional[int] = None,  # padded mode size   (default max(N[i])); pass to force a larger pad
        n:  Optional[int] = None,  # padded Tucker rank (default max(n[i]))
        r:  Optional[int] = None,  # padded TT rank     (default max(r[i]))
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(properties='orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x'),
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[UT3Masks, Spec(properties='squashed if x, minimal ranks(N[i]) if x, prefix masks')],
]:
    """A ragged Tucker tensor train as a uniform one: its arrays, padded with zeros, and its masks. A stack stays a stack.

    ``N``, ``n`` and ``r`` are the padded widths; by default the largest mode size, Tucker rank and TT rank. Nothing is truncated: a width below what it has
    to hold raises ``ValueError``. To lower ranks, truncate first or after (:py:func:`t3svd`). The inverse is :py:func:`to_t3`.

    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> a = t3t.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> x, masks = ut3.from_t3(a)
    >>> print(x, np.allclose(ut3.to_dense(x, masks), a.to_dense()))
    UT3Supercores(shape=(4, 5, 6), N=6, n=3, r=2) True
    >>> print(ut3.from_t3(a, N=8, n=4)[0])
    UT3Supercores(shape=(4, 5, 6), N=8, n=4, r=2)
    """
    match_types(from_t3, locals())
    cores, shape, masks = ut3_conversions.t3_to_ut3(x.data, N=N, n=n, r=r)
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def to_t3(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
):  # a TuckerTensorTrain if C = (), else a nested tuple (shaped like C) of them
    """The ragged :py:class:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain`, the padding cut off: the inverse of :py:func:`from_t3`.

    A stack gives a nested tuple of its shape, one T3 for each element, since their ranks may differ. If they do not,
    ``TuckerTensorTrain.stack`` makes one stacked T3 of it.
    """
    match_types(to_t3, locals())
    return _map_leaves(lambda cores: t3.TuckerTensorTrain(*cores), ut3_conversions.ut3_to_t3(x.supercores, x.shape, _given(x, masks).data), len(x.stack_shape))


def zeros(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d')]] = None,    # None: all 1
        tt_ranks:      Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]] = None,  # None: all 1
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:       bool = False,                                                                # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='prefix masks')]]:
    """The zero tensor at the given ranks, with every core zero. The forms of the ranks, and the padded widths, are those of :py:func:`randn`; ``None`` is rank 1
    on every edge. ``use_jax`` makes the supercores jax arrays.

    In the core space this point is stationary for every objective, since the derivative with respect to one core contains the others: a fit with
    ``COREWISE`` does not leave it. The manifold geometries work from the frame at the zero tensor, and do.
    """
    match_types(zeros, locals())
    cores, masks = ut3_constructors.ut3_zeros(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax, who='ut3.zeros')
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def ones(
        shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:      bool = False,  # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='squashed, minimal ranks(N[i]), prefix masks')]]:
    """The tensor of ones, at ranks 1 and padded rank widths 1. ``use_jax`` makes the supercores jax arrays."""
    match_types(ones, locals())
    cores, masks = ut3_constructors.ut3_ones(shape, tuple(stack_shape), use_jax=use_jax, who='ut3.ones')
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


def randn(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # as in zeros
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  # as in zeros
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:       bool = False,                                               # the supercores' type
) -> Tuple[UT3Supercores, Annotated[UT3Masks, Spec(properties='prefix masks')]]:
    """A uniform T3 whose real core entries are independent standard normal numbers, from numpy's global random state. The entries of the tensor itself are
    not normal.

    The ranks are one number for each edge, or arrays of shapes ``(d,) + stack_shape`` and ``(d+1,) + stack_shape``, which give each
    element of the stack its own. The padded widths are the largest mode size and the largest ranks, a rank width at least 1.
    ``use_jax`` makes the supercores jax arrays.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 6, 7), (3, 4, 2), (1, 3, 2, 1))
    >>> print(x)
    UT3Supercores(shape=(5, 6, 7), N=7, n=4, r=3)

    Two tensors of different ranks in one stack:

    >>> tucker_ranks = np.array([[2, 4], [3, 5], [2, 3]])
    >>> tt_ranks = np.array([[1, 1], [2, 4], [2, 3], [1, 1]])
    >>> y, y_masks = ut3.randn((6, 7, 8), tucker_ranks, tt_ranks, stack_shape=(2,))
    >>> print(y)
    UT3Supercores(shape=(6, 7, 8), N=8, n=5, r=4, stack_shape=(2,))
    >>> print(y_masks.tucker_ranks[:, 0], y_masks.tucker_ranks[:, 1])
    [2 3 2] [4 5 3]
    """
    match_types(randn, locals())
    cores, masks = ut3_constructors.ut3_corewise_randn(shape, tucker_ranks, tt_ranks, tuple(stack_shape), use_jax=use_jax, who='ut3.randn')
    return UT3Supercores(*cores, shape), UT3Masks(*masks)


# --------------------------------------------------------------------------------------------------
# Values
# --------------------------------------------------------------------------------------------------
def apply_masks(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Annotated[UT3Supercores, Spec(properties='orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x')]:
    """The same tensor with zeros in all the padding: at the rank slots that are not real, and past the mode sizes. No function here needs it first; it is
    for reading the raw arrays, for giving them to other code, or for reading them through other masks: with zeros in the padding, the tensor is the same through
    masks with more real slots (:py:meth:`UT3Masks.augmented <t3toolbox.uniform.masks.UT3Masks.augmented>`).
    """
    match_types(apply_masks, locals())
    return UT3Supercores(*_masked(x, masks), x.shape)


def to_dense(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='C+[(kl,) if left_open]+(N[0],...,N[d-1])+[(kr,) if right_open]')]:  # kl, kr: the ranks of the legs; an open leg: C = ()
    """The dense tensor, the network contracted.

    Each boundary leg is closed with ones, or with the vector given, whose entry ``k`` stands at slot ``k`` of the leg; entries at slots that are
    not real are ignored. ``'open'`` leaves a leg as an axis over its real slots, in the order of the slots: the left leg before the modes and the
    right one after them (:doc:`/boundary_legs`).

    The elements of a stack can have legs of different ranks, so a stack with an open leg has no dense array, and raises ``ValueError``: convert
    its elements one at a time with :py:func:`~t3toolbox.tucker_tensor_train.map_over_stack`, as in the last example. With an open leg the shape of
    the result is read from the masks, so they must not be traced.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
    >>> X = ut3.to_dense(x, masks, 'open')                       # the left leg, of rank 2, is the first axis; the right one is closed with ones
    >>> print(ut3.to_dense(x, masks).shape, X.shape, x.r)
    (4, 5, 6) (2, 4, 5, 6) 3
    >>> a = np.random.randn(x.r)                                 # a closing vector has an entry for each slot of the leg, real or not
    >>> print(np.allclose(ut3.to_dense(x, masks, a), np.einsum('a,aijk->ijk', a[masks.tt_edge_mask[0]], X)))
    True

    A stack with an open leg, one element at a time. The result is nested tuples of arrays, shaped like the stack:

    >>> xs, ms = ut3.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1), stack_shape=(2, 3))
    >>> dense = ut3.map_over_stack(lambda x_c, m_c: ut3.to_dense(x_c, m_c, 'open'), xs, ms)
    >>> print(len(dense), len(dense[0]), dense[1][2].shape)
    2 3 (2, 4, 5, 6)
    """
    match_types(to_dense, locals())
    ut3_masking._require_leg_widths('ut3.to_dense', x.stack_shape, left=(left_boundary, x.r), right=(right_boundary, x.r))
    if x.stack_shape and (_is_open(left_boundary) or _is_open(right_boundary)):
        raise ValueError("ut3.to_dense: an open leg is an axis over the leg's real slots, and their number can differ over a stack, so a stack "
                         'with an open leg has no dense array (stack_shape=%s). Convert its elements one at a time: '
                         'ut3.map_over_stack(lambda x_c, m_c: ut3.to_dense(x_c, m_c, ...), x, masks) gives nested tuples of arrays, shaped like '
                         'the stack.' % (x.stack_shape,))
    T = ut3_conversions.ut3_to_dense(_masked(x, masks), x.shape, left_boundary, right_boundary)
    legs = _given(x, masks).tt_edge_mask
    return _open_legs_at_real_slots(T, _is_open(left_boundary), _is_open(right_boundary), legs[0], legs[-1], 0, 'ut3.to_dense')


def _is_open(boundary) -> bool:  # whether a boundary argument is the word 'open'
    return isinstance(boundary, str) and boundary == 'open'


def _open_legs_at_real_slots(
        T:           NDArray,   # some stack axes; then the left leg if it is open, the modes, and the right leg if it is open, each leg at its padded width
        left_open:   bool,      # whether the left leg is an axis of T
        right_open:  bool,      # and the right one
        left_mask:   Annotated[NDArray, Spec(tags='bool', shape='C+(rl,)')],  # the real slots of the left leg; no stack where it is open
        right_mask:  Annotated[NDArray, Spec(tags='bool', shape='C+(rr,)')],  # and of the right one
        lead:        int,       # the number of stack axes of T
        who:         str,       # the caller named in an error
) -> NDArray:  # each open leg an axis over its real slots only, in the order of the slots
    """A dense tensor whose open legs are axes of the padded widths, with each such axis cut to the real slots of its leg."""
    for is_open, mask, axis in ((left_open, left_mask, lead), (right_open, right_mask, -1)):
        if is_open:
            if common.is_traced(mask):
                raise ValueError('%s: with an open leg the shape of the result is read from the masks, so they must not be traced. Under jax.jit, '
                                 'close over the masks' % who)
            T = T.take(np.flatnonzero(np.asarray(mask)), axis=axis)
    return T


def norm(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """The Hilbert-Schmidt (Frobenius) norm of each tensor of the stack: ``np.linalg.norm(ut3.to_dense(x, masks))``, without forming the dense tensor.

    The boundary arguments are those of :py:func:`to_dense`; an open leg counts as one more axis.

    By default a copy is orthogonalized first, which is accurate at any scale, also where the blocks of a core differ much in size, as in the T3 of a very
    small or very large tangent vector. ``use_orthogonalization=False`` is faster, the root of ``<x, x>``, and right
    only where the square of the norm can be represented: in single precision, for norms between about 1e-19 and 1e19. It also loses digits where
    the tensor is a small difference of large terms, as ``x.direct_sum(-y)`` is for ``y`` near ``x``. ``jax.grad`` through either is finite where the
    tensor is not zero; padding does not disturb it.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
    >>> print(np.allclose(ut3.norm(x, masks), [np.linalg.norm(X) for X in ut3.to_dense(x, masks)]))
    True
    """
    match_types(norm, locals())
    ut3_masking._require_leg_widths('ut3.norm', x.stack_shape, left=(left_boundary, x.r), right=(right_boundary, x.r))
    return ut3_linalg.ut3_norm(_masked(x, masks), x.shape, left_boundary, right_boundary, use_orthogonalization=use_orthogonalization)


def inner(
        x: UT3Supercores,
        y: Annotated[
            UT3Supercores,
            Spec(name='tucker_supercore', shape='(d,)+C+(ny, Ny)',     real='(mny[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+C+(ry, ny, ry)', real='(mry[i], mny[i], mry[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],
        x_masks: Union[UT3Masks, None],  # required; None: every slot is real
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is real

        left_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, ry) | C+(r, ry)')]
        ] = 'ones',  # 'open' needs the same real slots in both legs
        right_boundary: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r, ry) | C+(r, ry)')]
        ] = 'ones',  # 'open' needs the same real slots in both legs

        *,
        use_orthogonalization: bool = True,  # for numerical stability
) -> Annotated[NDArray, Spec(shape='C')]:
    """The Hilbert-Schmidt inner product of two tensors of one shape, for each element of the stack, without forming the dense tensors. The ranks and the
    padded widths may differ.

    What stands between the two left legs, and between the two right legs:

    - ``'ones'``: each leg is closed with ones;
    - a matrix ``M``, of shape ``(x.r, y.r)``: the sum of ``M[j, k]`` times the inner product of ``x`` at slot ``j`` of its leg and ``y`` at slot ``k``;
    - ``'open'``: the two legs are contracted, slot ``k`` with slot ``k``. The same slots must then be real in both, ``ValueError`` otherwise.

    ``np.outer(a, b)`` closes the leg of ``x`` with ``a`` and that of ``y`` with ``b`` (:doc:`/boundary_legs`). ``use_orthogonalization=False`` skips
    orthogonalizing both first, as in :py:func:`norm`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 3, 3, 1))
    >>> y, y_masks = ut3.randn((4, 5, 6), (3, 2, 2), (2, 2, 2, 1))
    >>> print(np.allclose(ut3.inner(x, y, x_masks, y_masks), np.sum(ut3.to_dense(x, x_masks) * ut3.to_dense(y, y_masks))))
    True
    >>> a, b = np.random.randn(x.r), np.random.randn(y.r)
    >>> print(np.allclose(ut3.inner(x, y, x_masks, y_masks, np.outer(a, b)), np.sum(ut3.to_dense(x, x_masks, a) * ut3.to_dense(y, y_masks, b))))
    True
    """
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
        x_masks: Union[UT3Masks, None],  # required; None: every slot is real
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  Optional[float] = None,  # None: 0.0

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',  # a vector needs ry = r, a limitation
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | C+(r,)')]] = 'ones',  # as the left one
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:  # reduce with .all()
    """Whether two tensors of one shape are numerically equal, for each element of the stack: ``||x - y|| <= atol + rtol * max(||x||, ||y||)``. Ranks, padded
    widths and cores may differ. Reduce it with ``.all()``.

    By default ``atol`` is zero and ``rtol`` is that of :py:func:`~t3toolbox.safety.comparison_rtol`: 1e-9, or 1e-5 in single precision. The boundary
    arguments are those of :py:func:`to_dense`, one for both tensors; with ``'open'`` the same slots of the leg must be real in both. Limitation: a
    closing vector is as wide as the legs of both, so ``x`` and ``y`` need one padded TT width; :py:meth:`UT3Supercores.widened` brings the narrower to
    that of the other. For equality of the cores themselves, :py:func:`corewise_equal`.

    At the zero tensor a relative comparison has nothing to be relative to: two forms of zero, in different cores, compare equal only with an ``atol``.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> y, y_masks = ut3.left_orthogonalize_tt_cores(x, x_masks)            # other cores, the same tensor
    >>> print(ut3.allclose(x, y, x_masks, y_masks), ut3.corewise_equal(x, y, x_masks, y_masks))
    True False
    """
    match_types(allclose, locals())
    for z in (x, y):
        ut3_masking._require_leg_widths('ut3.allclose', z.stack_shape, left=(left_boundary, z.r), right=(right_boundary, z.r))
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
        x_masks: Union[UT3Masks, None],  # required; None: every slot is real
        y_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='bool', shape='(dy,)+Cy+(ny,)',   value='mny'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(dy+1,)+Cy+(ry,)', value='mry')
            ],
            None
        ],                               # required; None: every slot is real
) -> bool:
    """Whether two uniform T3s are stored alike: the same shape, padded widths and masks, and the same numbers in the cores, bit by bit, at the real slots.
    The padding is not compared. ``False`` where the sizes differ. For equality of the tensors, :py:func:`allclose`, which has an example.
    """
    match_types(corewise_equal, locals())
    if x.shape != y.shape or x.uniform_structure != y.uniform_structure:
        return False
    x_masks, y_masks = _given(x, x_masks).data, _given(y, y_masks).data
    return bool(corewise.corewise_equal(x_masks, y_masks) and corewise.corewise_equal(
        x.supercores, y.supercores, mask=common._supercore_real_slots(ut3_masking.ut3_apply_masks, x.supercores, (x.shape, x_masks))))


def sum(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='C')]:
    """The sum of all entries of each tensor of the stack, its boundary legs closed with ones. For a sum over some of the modes, convert with
    :py:func:`to_t3`. For the sum of the tensors of a stack, :py:meth:`UT3Supercores.direct_sum_stack`.
    """
    match_types(sum, locals())
    return ut3_sampling.ut3_full_sum(_masked(x, masks))


def data_size(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> int:
    """The number of real core entries, added up over the stack: what the ragged cores would store, the padding not counted.

    >>> import t3toolbox.uniform as ut3
    >>> x, masks = ut3.zeros((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> print(ut3.data_size(x, masks), ut3.to_t3(x, masks).data_size, x.tucker_supercore.size + x.tt_supercore.size)
    55 55 90
    """
    match_types(data_size, locals())
    masks = _given(x, masks)
    n, r, N = masks.tucker_ranks, masks.tt_ranks, np.reshape(x.shape, (x.d,) + (1,) * len(x.stack_shape))
    return int(np.sum(n * N) + np.sum(r[:-1] * n * r[1:]))


# --------------------------------------------------------------------------------------------------
# New uniform T3s: the supercores and the masks
# --------------------------------------------------------------------------------------------------
def squash_tails(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real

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
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q = r; a closed end has the one real slot 0, an open one its slots; squashed if both ends are closed
    """The boundary legs closed for good: each closing vector is contracted into the end TT core, and the leg has rank 1 from then on, its slot 0.
    ``squash_tails(x, masks, a, b)`` is the T3 of the tensor ``to_dense(x, masks, a, b)``.

    ``'open'`` leaves an end as it is. The other ranks and the widths stay. Use the masks returned: the old ones still have the legs.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (2, 4, 4, 2))
    >>> a = np.random.randn(x.r)
    >>> y, y_masks = ut3.squash_tails(x, masks, a)               # a on the left, ones on the right
    >>> print(masks.tt_ranks, y_masks.tt_ranks, np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, masks, a)))
    [2 4 4 2] [1 4 4 1] True
    """
    match_types(squash_tails, locals())
    ut3_masking._require_leg_widths('ut3.squash_tails', x.stack_shape, left=(left_boundary, x.r), right=(right_boundary, x.r))
    return (UT3Supercores(*ut3_operations.ut3_squash_tails(_masked(x, masks), left_boundary, right_boundary), x.shape),
            UT3Masks(*ut3_masking.ut3_squash_tails_masks(_given(x, masks).data, left_boundary, right_boundary)))


def compact(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(properties='orthogonal(tt[0]) if x, orthogonal(tt[d-1]) if x'),
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='prefix masks, squashed if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
]:  # mm, mq: as many real slots as the masks of x, the first ones; but mq[0] = mr[0], mq[d] = mr[d]
    """The same tensor with the real slots of every Tucker edge and interior bond moved to the front, in their order.

    The padding comes behind them::

        edge before    * * . * * .              * real slot,  . padding
        edge after     * * * * . .

    The ranks and the widths stay, and no number is computed: slots change places. The boundary legs are not touched, since slot ``k`` of a leg is component
    ``k`` of what stands beyond it (:doc:`/boundary_legs`). Use the masks returned.

    Sums and products leave gaps between the real slots. The functions here read those through the masks, so none of them needs this first. It makes room at
    the end, for :py:meth:`UT3Supercores.narrowed` or :py:meth:`UT3Masks.augmented <t3toolbox.uniform.masks.UT3Masks.augmented>`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> (x, x_masks), (y, y_masks) = (ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)) for _ in range(2))
    >>> z, z_masks = ut3.squash_tails(x.direct_sum(y), x_masks.direct_sum(y_masks))
    >>> w, w_masks = ut3.compact(z, z_masks)
    >>> print(z_masks.tucker_edge_mask[0].astype(int), w_masks.tucker_edge_mask[0].astype(int), ut3.allclose(z, w, z_masks, w_masks))
    [1 1 0 1 1 0] [1 1 1 1 0 0] True
    """
    match_types(compact, locals())
    cores, masks = ut3_masking.ut3_compact(x.supercores, _given(x, masks).data)
    return UT3Supercores(*cores, x.shape), UT3Masks(*masks)


def _orthogonalized(step, x, masks):
    cores, masks = step(x.supercores, x.shape, _given(x, masks).data)
    return UT3Supercores(*cores, x.shape), UT3Masks(*masks)


def down_orthogonalize_tucker_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ],
]:  # at the widths of x; the new Tucker ranks are m[i] = min(N[i], n[i])
    """The same tensor with orthonormal rows in every Tucker core: what is left of each is contracted into the TT core above it. A Tucker rank above its mode
    size drops to it; the widths stay. Use the masks returned.
    """
    match_types(down_orthogonalize_tucker_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_down_orthogonalize_tucker_cores, x, masks)


def up_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mm[i], mr[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')
    ],
]:  # at the widths of x; the new Tucker ranks are m[i] = min(n[i], r[i] r[i+1])
    """The same tensor with every TT core orthonormal as a map from its Tucker edge to its two bonds: what is left of each is contracted into the Tucker core
    below it. A Tucker rank above the product of the two TT ranks beside it drops to that; the widths stay. Use the masks returned.
    """
    match_types(up_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_up_orthogonalize_tt_cores, x, masks)


def left_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q[0] = r[0], q[i+1] = min(q[i] n[i], r[i+1]) for i < d-1, q[d] = r[d]
    """The same tensor with left-orthogonal TT cores, all but the last, which takes up what is left of the others. The Tucker cores stay as they are. A TT rank
    above the product of the other two ranks of the core to its left drops to that. Use the masks returned.

    For a T3 that passes :py:func:`is_left_orthogonal`, orthogonalize the Tucker cores first:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1))
    >>> y, y_masks = ut3.left_orthogonalize_tt_cores(*ut3.down_orthogonalize_tucker_cores(x, masks))
    >>> print(ut3.is_left_orthogonal(y, y_masks), ut3.allclose(x, y, masks, y_masks))
    True True
    """
    match_types(left_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_left_orthogonalize_tt_cores, x, masks)


def right_orthogonalize_tt_cores(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],  # required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # q[d] = r[d], q[i] = min(n[i] q[i+1], r[i]) for i > 0, q[0] = r[0]
    """The same tensor with right-orthogonal TT cores, all but the first, which takes up what is left of the others. As :py:func:`left_orthogonalize_tt_cores`,
    which has an example, from the other end.
    """
    match_types(right_orthogonalize_tt_cores, locals())
    return _orthogonalized(ut3_orthogonalization.ut3_right_orthogonalize_tt_cores, x, masks)


def is_left_orthogonal(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],   # required; None: every slot is real
        atol:   Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether, in each element of the stack, all Tucker cores have orthonormal rows and all TT cores but the last are left-orthogonal. :py:func:`t3svd`
    returns such cores.

    ``atol`` bounds the largest entry of the deviation. By default it is that of :py:func:`~t3toolbox.safety.comparison_rtol`: 1e-9, or 1e-5 in single
    precision.
    """
    match_types(is_left_orthogonal, locals())
    return _is_orthogonal(x, masks, atol, 'left')


def is_right_orthogonal(
        x:      UT3Supercores,
        masks:  Union[UT3Masks, None],   # required; None: every slot is real
        atol:   Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether, in each element of the stack, all Tucker cores have orthonormal rows and all TT cores but the first are right-orthogonal. This is what
    ``t3svd(..., assume_orthogonal=True)`` asks for. ``atol`` as in :py:func:`is_left_orthogonal`.
    """
    match_types(is_right_orthogonal, locals())
    return _is_orthogonal(x, masks, atol, 'right')


def _is_orthogonal(x, masks, atol, side):
    atol = safety.comparison_rtol(x.supercores) if atol is None else atol
    return ut3_orthogonalization.ut3_orthogonality_residual(x.supercores, x.shape, _given(x, masks).data, side) <= atol


def t3svd(
        x:      Annotated[UT3Supercores, Spec(properties='tied if sharing, orthogonal(tt[0]) if assume_orthogonal')],
        masks:  Union[UT3Masks, None],  # required; None: every slot is real

        *,
        max_tucker_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d')]
        ] = None,  # one cap, one per mode, or one per mode and stack element, (d,)+C
        max_tt_ranks: Union[
            None, int, Annotated[Union[Sequence[Union[None, int, NDArray]], NDArray], Spec(len='d+1')]
        ] = None,  # one cap, one per bond, or one per bond and stack element, (d+1,)+C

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
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:  # the new masks have their real slots first, but on the boundary legs, which keep theirs
    """The T3-SVD: the same tensor in left-orthogonal cores, or its approximation at lower ranks. Returns the new supercores, their masks, and the singular
    values at the Tucker edges and at the bonds.

    - ``max_tucker_ranks``, ``max_tt_ranks``: one cap for all edges, one for each edge, or one for each edge and stack element, of shape ``(d,) + C`` or
      ``(d+1,) + C``. ``None`` is no cap. Ranks are chosen by caps alone and not by a tolerance, so that they do not depend on the numbers.
    - ``assume_orthogonal=True`` skips the first sweep. ``x`` must be right-orthogonal (:py:func:`is_right_orthogonal`), which is checked in safe mode.
    - ``sharing``, a label for each mode, truncates the modes of equal label together, to one common basis. Their Tucker factors must be tied, which is
      checked in safe mode, and their caps equal. Each of them reports the singular values of the group (:doc:`/sharing`).

    Read the result, the singular values included, through the masks returned. The masks of ``x`` fit the widths too and give a wrong number. The widths do
    not change; :py:meth:`UT3Supercores.narrowed` gives smaller arrays.

    After a truncation the singular values at an edge are those of the tensor as truncated so far in the sweep: the input's at the left leg, the result's at the
    right one. So they are not the spectra of one tensor, and condition numbers taken from them depend on the direction of the sweep. Rank continuation
    (:py:func:`continuation_ranks`) reads the spectra of the full tensor instead.

    The rounding error is relative to the norm of the tensor, also where the blocks of a core differ much in size, as in the T3 of a very small or very
    large tangent vector.

    Capped ranks can be more than the tensor needs; :py:func:`rank_adjustment_sweep` removes the surplus (:doc:`/t3svd_minimal_ranks`). A boundary leg is
    never truncated, and what is approximated is the tensor with its legs. To approximate the closed tensor, call :py:func:`squash_tails` first
    (:doc:`/boundary_legs`).

    Examples
    --------
    Without caps, the singular values at an edge are those of the tensor unfolded there:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((6, 7, 8), (4, 5, 4), (1, 3, 4, 1))
    >>> y, y_masks, ss_tucker, ss_tt = ut3.t3svd(x, masks)
    >>> print(ut3.is_left_orthogonal(y, y_masks), ut3.allclose(x, y, masks, y_masks))
    True True
    >>> s = ss_tt[1][y_masks.tt_edge_mask[1]]                     # at the bond between modes 0 and 1
    >>> print(np.allclose(s, np.linalg.svd(ut3.to_dense(x, masks).reshape(6, 7 * 8), compute_uv=False)[:3]))
    True

    With a cap, the new ranks are in the new masks:

    >>> z, z_masks, _, _ = ut3.t3svd(x, masks, max_tt_ranks=2)
    >>> print(z_masks.tt_ranks, z.r, z.narrowed(r=2).r)
    [1 2 2 1] 4 2
    """
    match_types(t3svd, locals())
    safety.check_numerical_properties(t3svd, locals())
    cores, new_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(
        x.supercores, x.shape, _given(x, masks).data, max_tucker_ranks=max_tucker_ranks, max_tt_ranks=max_tt_ranks,
        assume_orthogonal=assume_orthogonal, sharing=sharing)
    return UT3Supercores(*cores, x.shape), UT3Masks(*new_masks), ss_tucker, ss_tt


def rank_adjustment_sweep(
        x:          Annotated[UT3Supercores, Spec(properties='tied if sharing')],
        masks:      Union[UT3Masks, None],                                # required; None: every slot is real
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
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mq')
    ],
]:  # mq[0] = mr[0], mq[d] = mr[d]; if the Tucker cores of x are orthonormal, right-orthogonal after 'right_to_left' and left-orthogonal after the other
    """The same tensor without ranks that its structure cannot use, by one sweep over the chain. A :py:func:`t3svd` with caps can leave such ranks.

    **The direction matters.** All surplus ranks go if ``x`` is orthogonal the other way round: ``'right_to_left'``, the default, for a left-orthogonal
    ``x``, as :py:func:`t3svd` returns it, and ``'left_to_right'`` for a right-orthogonal one. Otherwise some may stay, without an error;
    :py:func:`has_minimal_ranks` tells.

    If the Tucker cores of ``x`` have orthonormal rows, the result is right-orthogonal after ``'right_to_left'`` and left-orthogonal after
    ``'left_to_right'``. The new ranks are in the masks returned, and the widths stay (:py:meth:`UT3Supercores.narrowed`). The boundary legs are kept.

    ``sharing``, a label for each mode, keeps the factors of modes of equal label tied and drops only what none of them can use. The factors must be tied,
    which is checked in safe mode (:doc:`/sharing`). Why there are surplus ranks: :doc:`/t3svd_minimal_ranks`.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((10, 10, 10), (9, 9, 9), (1, 9, 9, 1))
    >>> y, y_masks, _, _ = ut3.t3svd(x, x_masks, max_tucker_ranks=[9, 1, 9], max_tt_ranks=[1, 9, 2, 1])
    >>> print(ut3.has_minimal_ranks(y, y_masks))
    False
    >>> z, z_masks = ut3.rank_adjustment_sweep(y, y_masks)
    >>> print(ut3.has_minimal_ranks(z, z_masks), ut3.allclose(y, z, y_masks, z_masks))
    True True
    >>> w, w_masks = ut3.rank_adjustment_sweep(y, y_masks, 'left_to_right')            # WRONG direction after t3svd
    >>> print(ut3.has_minimal_ranks(w, w_masks), ut3.allclose(y, w, y_masks, w_masks))
    False True
    """
    match_types(rank_adjustment_sweep, locals())
    safety.check_numerical_properties(rank_adjustment_sweep, locals())
    cores, new_masks = ut3_svd.ut3_rank_adjustment_sweep(x.supercores, x.shape, _given(x, masks).data, direction, sharing=sharing)
    return UT3Supercores(*cores, x.shape), UT3Masks(*new_masks)


def has_shared_tucker_factors(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],               # required; None: every slot is real
        sharing:  Annotated[Sequence, Spec(len='d')],  # a hashable group label per mode
        rtol:     Optional[float] = None,              # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the Tucker cores are equal within every group of modes, for each element of the stack. ``sharing`` is a label for each mode, and modes of equal
    label are a group (:doc:`/sharing`).

    ``rtol`` is relative to the size of the cores; by default it is that of :py:func:`~t3toolbox.safety.comparison_rtol`, 1e-9, or 1e-5 in single
    precision. A group whose modes differ in size or in their masks raises ``ValueError``. To tie the factors of a T3, use the ``base_point`` of a
    :py:func:`~t3toolbox.uniform.manifold.shared` geometry.

    >>> import dataclasses
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((5, 5, 6), (2, 2, 2), (1, 2, 2, 1))
    >>> tied = dataclasses.replace(x, tucker_supercore=x.tucker_supercore[[0, 0, 2]])
    >>> print(ut3.has_shared_tucker_factors(x, masks, (0, 0, 1)), ut3.has_shared_tucker_factors(tied, masks, (0, 0, 1)))
    False True
    """
    match_types(has_shared_tucker_factors, locals())
    rtol = safety.comparison_rtol(x.supercores) if rtol is None else rtol
    return sharing_module.ut3_tucker_factors_shared(x.supercores, x.shape, _given(x, masks).data, sharing, rtol=rtol)


# --------------------------------------------------------------------------------------------------
# Ranks, which depend on the masks and on the shape
# --------------------------------------------------------------------------------------------------
def minimal_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is real
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_ranks', tags='int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt_ranks',     tags='int', shape='(d+1,)+C')],
]:
    """The ranks that the structure can use: the present ones, lowered until no edge is larger than the product of the other edges of a core it belongs to. A
    tensor with larger ranks has a representation with these.

    They follow from the ranks and the shape, and the numbers in the cores are not read. The boundary legs keep their sizes. With ``sharing``, a label for
    each mode, they are the ranks that tied Tucker factors can use (:doc:`/sharing`). :py:func:`t3svd` without caps brings a T3 to them.

    >>> import t3toolbox.uniform as ut3
    >>> x, masks = ut3.zeros((4, 5, 6), (4, 5, 6), (1, 9, 9, 1))
    >>> tucker_ranks, tt_ranks = ut3.minimal_ranks(x, masks)
    >>> print(tucker_ranks, tt_ranks)
    [4 5 6] [1 4 6 1]
    """
    match_types(minimal_ranks, locals())
    masks = _given(x, masks)
    return ranks.compute_minimal_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, sharing=sharing, use_jax=False)


def has_minimal_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is real
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the ranks are the :py:func:`minimal_ranks`, for each element of the stack. ``sharing`` as there. No function here needs minimal ranks;
    :py:func:`rank_adjustment_sweep` brings a T3 to them, and has an example.
    """
    match_types(has_minimal_ranks, locals())
    masks = _given(x, masks)
    return ranks.has_minimal_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, sharing=sharing)


def oversampled_ranks(
        x:        UT3Supercores,
        masks:    Union[UT3Masks, None],                                # required; None: every slot is real
        p:        int,                                                  # the rank increment, p >= 0
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_ranks', tags='int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt_ranks',     tags='int', shape='(d+1,)+C')],
]:
    """The present ranks plus ``p``, as far as the structure can use them, and never below the present ones: ranks to go on with when a fit at the
    present ones is not enough (:doc:`/rank_continuation`).

    The boundary legs keep their sizes. With ``sharing``, a label for each mode, they are ranks for tied Tucker factors (:doc:`/sharing`).

    They may be larger than the padded widths, ``x.n`` and ``x.r``. Then make room first, with ``x.widened(n=, r=)`` and ``masks.widened(n=, r=)``.

    >>> import t3toolbox.uniform as ut3
    >>> x, masks = ut3.zeros((4, 6, 5), (2, 3, 2), (1, 2, 2, 1))
    >>> tucker_ranks, tt_ranks = ut3.oversampled_ranks(x, masks, 3)
    >>> print(tucker_ranks, tt_ranks)                            # the first Tucker rank stops at its mode size, 4
    [4 6 5] [1 4 5 1]
    """
    match_types(oversampled_ranks, locals())
    masks = _given(x, masks)
    return ranks.oversampled_ranks(x.shape, masks.tucker_ranks, masks.tt_ranks, p, sharing)


def continuation_ranks(
        x:      Annotated[UT3Supercores, Spec(properties='tied if sharing', limitations='C=()')],
        masks:  Union[UT3Masks, None],  # required; None: every slot is real

        tau:          float = 10.0,             # grow an edge only if kappa_i < kappa_max / tau  (tau > 1)
        n_chunk:      int   = 1,                # rank increment added to each grown edge
        kappa_guard:  float = 1e12,             # absolute safety cap: never grow an edge with kappa_i >= this
        max_grow:     Optional[int] = None,     # cap on #edges grown per call (None = all eligible)

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='new Tucker ranks', value='(m[0],...,m[d-1])')],
    Annotated[Tuple[int, ...], Spec(name='new TT ranks',     value='(q[0],...,q[d])')],
]:
    """The ranks to go on with when a fit at the present ones is done, chosen from the condition numbers of the edges. How, and what the options do, is explained at the
    ragged function, :py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.continuation_ranks`, which gives the same ranks.

    The edges with room are those whose spectrum is well conditioned beside the worst one, and they grow by ``n_chunk``. If nothing grows there is
    nothing to go on with: the ranks are maximal, or every edge is worse conditioned than ``kappa_guard``. That is so exactly if no new rank is
    larger than that of the masks: minimal ranks then come back unchanged, and surplus ranks lower. The boundary legs keep their sizes.

    To pad ``x`` with zeros to the new ranks, set its padding to zero with :py:func:`apply_masks`, and read it through ``masks.augmented(tucker_ranks, tt_ranks)``
    (:py:meth:`UT3Masks.augmented <t3toolbox.uniform.masks.UT3Masks.augmented>`, also for ranks that need larger widths). :py:func:`~t3toolbox.fitting.augmented_start` makes a better
    start for the next fit.

    It is a decision on the host: the masks must not be traced.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> i, j, k = np.ogrid[1:7, 1:7, 1:7]
    >>> a = t3t.TuckerTensorTrain.t3svd_dense(1.0 / (i + 2 * j + 4 * k), max_tucker_ranks=2, max_tt_ranks=2)[0]
    >>> x, masks = ut3.from_t3(a, n=4, r=4)                                  # room to grow
    >>> tucker_ranks, tt_ranks = ut3.continuation_ranks(x, masks, tau=1.5)
    >>> print(tucker_ranks, tt_ranks)
    (2, 3, 3) (1, 2, 3, 1)
    >>> y, y_masks = ut3.apply_masks(x, masks), masks.augmented(tucker_ranks, tt_ranks)
    >>> print(y_masks.tucker_ranks, np.allclose(ut3.to_dense(y, y_masks), a.to_dense()))
    [2 3 3] True
    """
    match_types(continuation_ranks, locals(), notes={'x': 'The elements of a stack could continue to different ranks. Take them one at a time, '
                                                          'with ut3.map_over_stack.'})
    safety.check_numerical_properties(continuation_ranks, locals(), sharing=sharing)
    return ut3_svd.ut3_continuation_ranks(x.supercores, x.shape, _given(x, masks).data, tau, n_chunk, kappa_guard, max_grow, sharing)


# --------------------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------------------
def entries(
        x: UT3Supercores,
        index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """Entries of the tensor, without forming it: ``to_dense(x, masks)[i_0, ..., i_(d-1)]`` for each column ``(i_0, ..., i_(d-1))`` of ``index``.

    ``index`` is one array of integers with the modes on its first axis; ``np.stack(idx)`` makes it from numpy's multi-index ``idx``. A negative coordinate
    counts from the end of its mode. One out of range raises ``IndexError``, but not in a jax array. More ways to ask: :doc:`/entries_apply_probe`.

    ``incoming_left`` and ``incoming_right`` close the boundary legs: with ones, with one vector, or with one for each sample and stack element. ``'open'``
    leaves a leg as an axis at the end of the result, the left one first (:doc:`/boundary_legs`).

    ``compiled`` matters for jax arrays only: the call is one compiled program, or runs operation by operation (:doc:`/sampling_variables`).

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> idx = (np.array([3, 0, 9]), np.array([5, 1, 10]), np.array([7, 2, 11]))         # three entries
    >>> print(np.allclose(ut3.entries(x, np.stack(idx), masks), ut3.to_dense(x, masks)[idx]))
    True
    """
    match_types(entries, locals(), notes=_notes(x, (), index=index))
    z = ut3_sampling.ut3_entries(
        _masked(x, masks), uniform_index(index, x.shape, 'entries'),
        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return z


def apply(
        x: UT3Supercores,
        ww: Annotated[
            PackedVectors,
            Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
            Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
        ],  # input jets
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+C+[(r,) if left_open]+[(r,) if right_open]')]:
    """The tensor contracted with a vector in every mode, without forming it: a number for each sample.

    ``ww`` holds the vectors, one for each mode, with the axes of the samples in front. Pack them at the width of ``x``:
    ``ut3.PackedVectors.pack(vectors, N=x.N)``. The boundary arguments and ``compiled`` are those of :py:func:`entries`.

    With ``order``, a tuple of degrees, the vectors are polynomials in ``len(order)`` variables, and so is the result. Their Taylor coefficients stand on
    leading axes, up to these degrees (:doc:`/entries_apply_probe`). ``order=(1,)`` with a point and a direction gives the value and its derivative.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> X = ut3.to_dense(x, masks)
    >>> ww = [np.random.randn(7, N) for N in x.shape]                                    # seven samples
    >>> z = ut3.apply(x, ut3.PackedVectors.pack(ww, N=x.N), masks)
    >>> print(z.shape, np.allclose(z, np.einsum('ijk,wi,wj,wk->w', X, *ww)))
    (7,) True

    The derivative along ``dw``:

    >>> dw = [np.random.randn(7, N) for N in x.shape]
    >>> jets = [np.stack([w, v]) for w, v in zip(ww, dw)]
    >>> value, slope = ut3.apply(x, ut3.PackedVectors.pack(jets, N=x.N), masks, order=(1,))
    >>> by_hand = np.sum([np.einsum('ijk,wi,wj,wk->w', X, *ww[:i], dw[i], *ww[i+1:]) for i in range(3)], axis=0)
    >>> print(np.allclose(value, z), np.allclose(slope, by_hand))
    True True
    """
    s = match_types(apply, locals(), given={'F': packing._box(order, 'apply')}, notes=_notes(x, order, ww=ww))
    packing._require_jet_slots(s['F_in'], 'ww', 'apply')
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
        masks: Union[UT3Masks, None],  # x's; required; None: every slot is real

        order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

        incoming_left: Union[
            Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain
        incoming_right: Union[
            Literal['ones'], Annotated[NDArray, Spec(shape='(r,) | W+C+(r,)')], BoundaryMessage
        ] = 'ones',  # reads of a message: plain; not 'open': a PackedVectors has no place for an open right leg, a limitation

        compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
) -> Annotated[
    PackedVectors,
    Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+C+[(r,) if left_open]+(N,)', real='(N[i],)'),
    Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
]:
    """The tensor contracted with a vector in every mode but one, for each mode in turn, without forming it: for each sample, ``d`` vectors of the mode sizes.

    The arguments are those of :py:func:`apply`, which explains ``ww`` and ``order``. The vector of mode ``i`` is not used in result ``i``. The result is a
    :py:class:`~t3toolbox.uniform.packed_vectors.PackedVectors`; its ``.unpack()`` gives the ``d`` arrays.

    An open left leg is an axis before the mode. The right leg cannot be ``'open'``, a limitation: a ``PackedVectors`` has the mode last. The backend's
    :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_probe` can leave it open.

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))
    >>> ww = [np.random.randn(7, N) for N in x.shape]                                    # seven samples
    >>> z = ut3.probe(x, ut3.PackedVectors.pack(ww, N=x.N), masks).unpack()
    >>> print([a.shape for a in z])
    [(7, 10), (7, 11), (7, 12)]
    >>> print(np.allclose(z[0], np.einsum('ijk,wj,wk->wi', ut3.to_dense(x, masks), ww[1], ww[2])))
    True
    """
    s = match_types(probe, locals(), given={'F': packing._box(order, 'probe')}, notes={**_notes(x, order, ww=ww), 'incoming_right': _NO_OPEN_RIGHT_LEG})
    packing._require_jet_slots(s['F_in'], 'ww', 'probe')
    z = ut3_sampling.ut3_probe(
        _masked(x, masks), ww.array,
        order=order, incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
    return PackedVectors(z, x.shape)


if common.jax_available:
    jax.tree_util.register_pytree_node(                # the arrays are traced; the shape is static, a key by value
        UT3Supercores,
        lambda x: (x.supercores, x.shape),
        lambda shape, cores: common._rebuilt(UT3Supercores, cores, dict(tucker_supercore=cores[0], tt_supercore=cores[1], shape=shape)),
    )
