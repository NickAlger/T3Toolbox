# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames, points, tangent vectors and covectors on the uniform layer.

All of them are read through one set of masks, the frame's: a :py:class:`~t3toolbox.uniform.masks.UT3FrameMasks`. The arrays are

- :py:class:`UT3FrameSupercores`, a frame;
- :py:class:`UT3BasePointSupercores`, a point with a frame at it;
- :py:class:`UT3TangentSupercores`, a tangent vector at a frame, or a stack of them;
- :py:class:`UT3CotangentSupercores`, a covector at a frame, or a stack of them.

:py:func:`orthogonal_representations` puts a frame at a point. The metric, the Riesz map, the projections and the retraction are methods of the
geometry, :py:class:`~t3toolbox.uniform.manifold.UT3ManifoldGeometry`. The public names are in :py:mod:`t3toolbox.uniform`."""
from dataclasses import dataclass
from functools import cached_property
from typing import Annotated, Literal, NoReturn, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.base.common as common
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.safety as safety
import t3toolbox.tangent_vectors as bvf
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform.masks import UT3FrameMasks, _require_a_mode
from t3toolbox.uniform.tucker_tensor_train import (UT3Masks, UT3Supercores, _all_of, _pieces, _given as _given_of_t3, _is_open, _map_leaves,
                                                   _open_legs_at_real_slots, randn, t3svd)

if common.jax_available:
    import jax

__all__ = [
    'UT3FrameSupercores', 'UT3FrameMasks', 'UT3BasePointSupercores', 'UT3TangentSupercores', 'UT3CotangentSupercores',
    'from_t3frame', 'to_t3frame', 'from_t3basepoint', 'to_t3basepoint', 'from_t3tangent', 'to_t3tangent',
    'from_t3cotangent', 'to_t3cotangent', 'orthogonal_representations', 't3svd_orthogonal_representations',
    'random_orthogonal_frame', 'random_orthogonal_frame_like', 'base_point_to_ut3', 'base_point_consistency_residual', 'base_point_is_consistent',
    'frame_apply_masks', 'frame_orthogonality_residual', 'frame_is_orthogonal', 'frame_allclose', 'base_point_allclose',
    'frame_orthonormal_ranks', 'frame_has_orthonormal_ranks', 'frame_minimal_ranks', 'frame_has_minimal_ranks',
    'tangent_space_dimension', 'frame_has_tangent_space_ranks', 'frame_orthonormalized', 'frame_squash_tails',
    'base_point_squash_tails', 'base_point_orthonormalized', 'tangent_apply_masks', 'tangent_unit', 'tangent_squash_tails',
    'tangent_orthonormalized', 'tangent_to_ut3',
    'tangent_to_ut3_boundaries', 'tangent_to_ut3_fixed_environment', 'tangent_to_dense', 'tangent_add', 'stack_tangents', 'gauged', 'gauge_residual',
    'is_gauged', 'tangent_coordinate_dot', 'tangent_coordinate_norm', 'normalized', 'tangent_allclose', 'tangent_pair',
    'ambient_to_cotangent', 'cotangent_add', 'cotangent_coordinate_dot', 'cotangent_allclose',
]


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3FrameSupercores(common.ExplicitEquality):
    """The arrays of a uniform frame: four families of cores ``D, U, L, R``, one core of each for every mode, padded and stacked into four supercores.

    With its masks, a :py:class:`~t3toolbox.uniform.masks.UT3FrameMasks`, a frame is a linear map from coordinates to tensors. Each mode has
    two slots for coordinates, ``H[i]`` among the TT cores and ``V[i]`` among the Tucker cores. One coordinate in its slot, and cores of the frame
    everywhere else, make a tensor. The slots ``H[1]`` and ``V[1]``, for three modes::

                 left[0]      left[1]       right[2]      right[3]
            1 ----------- L0 --------- (H1) --------- R2 ----------- 1
                          |             |             |
                          | down[0]     | down[1]     | down[2]
                          |             |             |
                          D0            D1            D2
                          |             |             |
                          | N0          | N1          | N2

                 left[0]      left[1]       right[2]      right[3]
            1 ----------- L0 ---------- U1 ---------- R2 ----------- 1
                          |             |             |
                          | down[0]     | up[1]       | down[2]
                          |             |             |
                          D0           (V1)           D2
                          |             |             |
                          | N0          | N1          | N2

    Left of the slot stand left cores, right of it right cores, and below them down cores. At a Tucker slot the up core takes the place of the TT
    core. So an edge is of one of four kinds, each with its mask and its padded width: ``left`` (``rL``), ``right`` (``rR``), ``down`` (``nD``) and
    ``up`` (``nU``). The ``1`` at each end closes a boundary leg with ones; the boundary legs are ``left[0]`` and ``right[d]``
    (:doc:`/boundary_legs`). The last left core and the first right core stand in none of these networks. What passes through them is a change of what
    stands beyond the legs (:py:func:`tangent_to_ut3`).

    Limitation: there is at least one mode. An edge of rank 0 is stored as slots that are not real.

    A frame is orthonormal when each of its cores, as a matrix from the edge towards the slot to its other edges, is an isometry
    (:py:func:`frame_orthogonality_residual`). The gauge and the metric need that. :py:func:`orthogonal_representations` makes an orthonormal frame at
    a point. More on frames: :doc:`/frame_variations`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> frame = p.frame
    >>> print(frame)
    UT3FrameSupercores(shape=(5, 6, 7), N=7, nD=3, nU=3, rL=2, rR=2)
    >>> print(frame.left_tt_supercore.shape, masks.left_ranks)      # (d, rL, nD, rL), and the real slots on each bond
    (3, 2, 3, 2) [1 2 2 1]
    >>> print(ut3.frame_is_orthogonal(frame, masks))
    True
    """
    down_tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')]
    up_tt_supercore:        Annotated[NDArray, Spec(shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')]
    left_tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')]
    right_tt_supercore:     Annotated[NDArray, Spec(shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')]
    shape:                  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]

    _compare_with = 'ut3.frame_allclose(frame, other, masks) compares the cores numerically'

    def validate(self) -> None:
        """Check that the arrays fit together: one ``d``, one stack, one width for each kind of edge, and a ``shape`` within ``N``. Runs when one is
        made."""
        match_types(UT3FrameSupercores.validate, locals(), who='UT3FrameSupercores')
        _require_a_mode('UT3FrameSupercores', self.d)

    def __post_init__(self):
        self.validate()
        object.__setattr__(self, 'shape', tuple(int(N) for N in self.shape))         # Python ints: a static key

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return 'UT3FrameSupercores(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)' % (self.shape, self.N, self.nD, self.nU, self.rL, self.rR, ss)

    @property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ]:
        """The four arrays, ``(down, up, left, right)``, as the backend's functions take them."""
        return self.down_tucker_supercore, self.up_tt_supercore, self.left_tt_supercore, self.right_tt_supercore

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.down_tucker_supercore.shape[0]

    @property
    def N(self) -> int:
        """The padded mode size."""
        return self.down_tucker_supercore.shape[-1]

    @property
    def nD(self) -> int:
        """The padded down rank."""
        return self.down_tucker_supercore.shape[-2]

    @property
    def nU(self) -> int:
        """The padded up rank."""
        return self.up_tt_supercore.shape[-2]

    @property
    def rL(self) -> int:
        """The padded left rank."""
        return self.left_tt_supercore.shape[-1]

    @property
    def rR(self) -> int:
        """The padded right rank."""
        return self.right_tt_supercore.shape[-1]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The stack ``C``; ``()`` if there is none."""
        return self.down_tucker_supercore.shape[1:-2]

    @property
    def coordinate_shapes(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='tucker_coordinates', value='(d, nU, N)')],
        Annotated[Tuple[int, ...], Spec(name='tt_coordinates',     value='(d, rL, nD, rR)')],
    ]:
        """The shapes of the coordinates ``(V, H)`` of a vector at this frame, without the stack, whose axes go after the first."""
        return (self.d, self.nU, self.N), (self.d, self.rL, self.nD, self.rR)

    @cached_property
    def contains_jax(self) -> bool:
        """Whether any of the arrays is a jax array."""
        return common.tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UT3FrameSupercores':
        """The same frame with jax arrays."""
        return UT3FrameSupercores(*(common.to_jax(A) for A in self.supercores), self.shape)

    def to_numpy(self) -> 'UT3FrameSupercores':
        """The same frame with numpy arrays."""
        return UT3FrameSupercores(*(common.to_numpy(A) for A in self.supercores), self.shape)

    def copy(self) -> 'UT3FrameSupercores':
        """The same frame with arrays of its own."""
        return UT3FrameSupercores(*(A.copy() for A in self.supercores), self.shape)

    # ---- the masks have the same method
    def reverse(self) -> Annotated[
        'UT3FrameSupercores',
        Spec(properties='orthonormal frame if self'),
        Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)',  real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 value='(M[0],...,M[d-1])')
    ]:  # M[i] = N[d-1-i], mD = nD, mU = nU, sL = rR, sR = rL
        """The frame of the tensors with their modes in the opposite order. The left cores become the right ones and the reverse, so an orthonormal
        frame stays orthonormal. Its masks are ``masks.reverse()``."""
        return UT3FrameSupercores(*ufv_operations.ufv_frame_reverse(self.supercores), self.shape[::-1])

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3FrameSupercores',
        Spec(properties='orthonormal frame if self'),
        Spec(name='down_tucker_supercore', shape='(e,)+C+(mD, M)',  real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',       shape='(e,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(e,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(e,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 len='e')
    ]:  # e = stop - start; M[i] = N[start+i]; the widths stay
        """The piece at the modes ``start, ..., stop - 1``. Its boundary legs are the bonds that were cut. Its masks are
        ``masks.segment(start, stop)``, and :py:meth:`concatenate` is the inverse.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> a, b = p.frame.segment(0, 1), p.frame.segment(1)
        >>> print(a.shape, b.shape, masks.segment(1).left_ranks)
        (5,) (6, 7) [2 2 1]
        >>> joined = ut3.UT3FrameSupercores.concatenate([a, b])
        >>> joined_masks = ut3.UT3FrameMasks.concatenate([masks.segment(0, 1), masks.segment(1)])
        >>> print(joined_masks == masks, ut3.frame_allclose(joined, p.frame, masks))
        True True
        """
        return UT3FrameSupercores(*ufv_operations.ufv_segment(self.supercores, start, stop, 'UT3FrameSupercores.segment'), self.shape[start:stop])

    @staticmethod
    def concatenate(
            pieces: Sequence['UT3FrameSupercores'],  # in order, with one stack and one nD, nU, rL, rR, N
    ) -> 'UT3FrameSupercores':                       # the joined frame
        """The pieces joined end to end; the inverse of :py:meth:`segment`, which has an example. The pieces are stored at one set of widths, or the join
        is refused, ``ValueError``; :py:meth:`widened` widens them first.

        At a seam slot ``k`` of one piece meets slot ``k`` of the next, so the same slots must be real in both. The arrays cannot tell;
        :py:meth:`UT3FrameMasks.concatenate <t3toolbox.uniform.masks.UT3FrameMasks.concatenate>`, which gives the masks of the result,
        raises if they are not."""
        pieces = _pieces(UT3FrameSupercores, pieces, 'UT3FrameSupercores.concatenate')
        return UT3FrameSupercores(*ufv_operations.ufv_concatenate([f.supercores for f in pieces], 'UT3FrameSupercores.concatenate'),
                                  tuple(N_i for f in pieces for N_i in f.shape))

    def widened(
            self,
            nD:  Optional[int] = None,  # the padded down width of the result,  at least the present one (None: the present one)
            nU:  Optional[int] = None,  # the padded up width of the result,    at least the present one (None: the present one)
            rL:  Optional[int] = None,  # the padded left width of the result,  at least the present one (None: the present one)
            rR:  Optional[int] = None,  # the padded right width of the result, at least the present one (None: the present one)
            N:   Optional[int] = None,  # the padded mode size of the result,   at least the present one (None: the present one)
    ) -> Annotated[
        'UT3FrameSupercores',
        Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)',      real='(mmD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ]:  # mD = nD, mU = nU, sL = rL, sR = rR, M = N, the widths asked for; orthonormal if self is, on the slots of the masks widened with it
        """The same frame at larger padded widths; ``None`` keeps a width. The ranks and the ``shape`` stay. Its masks are
        ``masks.widened(nD, nU, rL, rR)``. Frames of different widths can be stacked or joined once all have the largest ones.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> frame, masks = ut3.random_orthogonal_frame((5, 6, 7), (2, 3, 2), (1, 2, 3, 1))
        >>> wide, wide_masks = frame.widened(nD=4, rL=6, N=8), masks.widened(nD=4, rL=6)
        >>> print(wide)
        UT3FrameSupercores(shape=(5, 6, 7), N=8, nD=4, nU=3, rL=6, rR=3)
        >>> print(ut3.frame_is_orthogonal(wide, wide_masks))
        True
        """
        return UT3FrameSupercores(*ufv_operations.ufv_widened(self.supercores, nD, nU, rL, rR, N), self.shape)

    def unstack(self):  # a nested tuple shaped like C of UT3FrameSupercores without a stack
        """The frames of the stack ``C``, in a nested tuple of its shape. Their masks are ``masks.unstack()``."""
        return _map_leaves(lambda cores: UT3FrameSupercores(*cores, self.shape), ufv_operations.ufv_unstack(self.supercores), len(self.stack_shape))

    @staticmethod
    def stack(
            tree,  # nested tuples or lists of UT3FrameSupercores, with or without a stack, of one shape and one N, nD, nU, rL, rR
    ) -> 'UT3FrameSupercores':
        """One frame with a stack ``C``, from a nested tuple of frames; the inverse of :py:meth:`unstack`. The elements must have one ``shape`` and
        the same padded widths, but the ranks may differ. The masks are stacked the same way.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> f, f_masks = ut3.random_orthogonal_frame((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> g, g_masks = ut3.random_orthogonal_frame((5, 6, 7), (3, 2, 1), (1, 2, 1, 1))
        >>> frames, masks = ut3.UT3FrameSupercores.stack((f, g)), ut3.UT3FrameMasks.stack((f_masks, g_masks))
        >>> print(frames.stack_shape, masks.left_ranks.tolist())        # for each bond, the rank of each frame
        (2,) [[1, 1], [2, 2], [2, 1], [1, 1]]
        """
        shape = _one_layout(UT3FrameSupercores, tree, 'UT3FrameSupercores.stack')
        return UT3FrameSupercores(*ufv_operations.ufv_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda f: f.supercores, None)), shape)


def _one_layout(cls, tree, who):
    """The shape that the elements of a stack share, objects of ``cls``: checked with their class, widths and stacks."""
    frames = [(getattr(x, 'frame', x), x.stack_shape) for x in _all_of(cls, tree, who)]
    layouts = {(f.shape, f.N, f.nD, f.nU, f.rL, f.rR, f.stack_shape, stack) for f, stack in frames}
    if len(layouts) > 1:
        raise ValueError('%s: the elements must have one shape, one N, nD, nU, rL, rR and one stack; got (shape, N, nD, nU, rL, rR, stack of the frame, stack) = %s'
                         % (who, sorted(layouts)))
    return next(iter(layouts))[0]


class _AtFrame(common.ExplicitEquality):
    """A frame's arrays, and a pair of arrays in its ``2d`` slots: what a point, a vector and a covector share. The masks of all of it are the frame's. Not
    public. Each method that returns one returns one of its own class."""
    _pair_name = 'coordinates'  # the field that holds the pair

    @property
    def _pair(self) -> Tuple[NDArray, NDArray]:
        return getattr(self, self._pair_name)

    def __post_init__(self):
        if isinstance(self._pair, list):
            object.__setattr__(self, self._pair_name, tuple(self._pair))
        self.validate()

    @property
    def d(self) -> int:
        """The number of modes."""
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        """The mode sizes of the tensor."""
        return self.frame.shape

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='S')]:
        """The whole stack: the stack ``K`` of vectors or covectors at one frame, then the stack ``C`` of frames. For a point it is ``C``."""
        return self._pair[0].shape[1:-2]

    @cached_property
    def contains_jax(self) -> bool:
        """Whether any of the arrays is a jax array, the frame's included."""
        return common.tree_contains_jax((self.frame.supercores, self._pair))

    def to_jax(self) -> '_AtFrame':  # of this class
        """The same with jax arrays."""
        return type(self)(self.frame.to_jax(), tuple(common.to_jax(A) for A in self._pair))

    def to_numpy(self) -> '_AtFrame':  # of this class
        """The same with numpy arrays."""
        return type(self)(self.frame.to_numpy(), tuple(common.to_numpy(A) for A in self._pair))

    def copy(self) -> '_AtFrame':  # of this class
        """The same with arrays of its own, the frame's included."""
        return type(self)(self.frame.copy(), tuple(A.copy() for A in self._pair))

    @classmethod
    def concatenate(
            cls,
            pieces: Sequence,  # of this class, in order, with one stack and one nD, nU, rL, rR, N
    ) -> '_AtFrame':  # of this class
        """The pieces joined end to end; the inverse of ``segment``. The pieces are stored at one set of widths, or the join is refused,
        ``ValueError``; ``widened`` widens them first. The masks are joined with
        :py:meth:`UT3FrameMasks.concatenate <t3toolbox.uniform.masks.UT3FrameMasks.concatenate>`, which raises if the pieces do not fit.

        Vectors that were gauged as pieces are in general not gauged once joined, and pieces of different points in general do not join to a
        consistent one."""
        pieces = _pieces(cls, pieces, cls.__name__ + '.concatenate')
        frame, pair = utv_operations.utv_concatenate([(v.frame.supercores, v._pair) for v in pieces], cls.__name__ + '.concatenate')
        return cls(UT3FrameSupercores(*frame, tuple(N_i for v in pieces for N_i in v.shape)), pair)

    def unstack(self):  # a nested tuple shaped like C
        """The elements of the stack ``C`` of frames, in a nested tuple of its shape; each keeps its stack ``K``. The masks of the elements are
        ``masks.unstack()``."""
        return _map_leaves(lambda leaf: type(self)(UT3FrameSupercores(*leaf[0], self.shape), leaf[1]),
                           utv_operations.utv_unstack_frame_stack(self.frame.supercores, self._pair), len(self.frame.stack_shape))

    @classmethod
    def stack(
            cls,
            tree,  # nested tuples or lists of objects of this class, with or without a stack C, of one shape, one N, nD, nU, rL, rR and one K
    ) -> '_AtFrame':  # of this class
        """One object with a stack ``C`` of frames, from a nested tuple of objects at different frames; the inverse of :py:meth:`unstack`. The
        elements must have one ``shape``, the same padded widths and the same ``K``, but the ranks may differ. The masks are stacked with
        :py:meth:`UT3FrameMasks.stack <t3toolbox.uniform.masks.UT3FrameMasks.stack>`. For vectors at one frame there is
        :py:func:`stack_tangents`."""
        shape = _one_layout(cls, tree, cls.__name__ + '.stack')
        frame, pair = utv_operations.utv_stack_frame_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda v: (v.frame.supercores, v._pair), None))
        return cls(UT3FrameSupercores(*frame, shape), pair)


@dataclass(frozen=True, eq=False, repr=False)
class _Coordinates(_AtFrame):
    """What a vector and a covector share: a stack ``K`` of them at one frame, and the operations of a vector space that need no masks. Not public."""
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _sum = None  # the name of the function that adds two

    def __repr__(self) -> str:
        return '%s(%r, tangent_stack_shape=%s)' % (type(self).__name__, self.frame, self.tangent_stack_shape)

    @property
    def tangent_stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K')]:
        """The stack ``K`` of vectors or covectors at each frame; ``()`` if there is none."""
        return self.stack_shape[:len(self.stack_shape) - len(self.frame.stack_shape)]

    @property
    def tucker_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(nU, N)', real='(mnU[i], N[i])')]:
        """``V``, the first of the two ``coordinates``."""
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')]:
        """``H``, the second of the two ``coordinates``."""
        return self.coordinates[1]

    @classmethod
    def zeros(
            cls,
            frame:  Annotated[UT3FrameSupercores, Spec(frame='F')],
            stack:  Annotated[Sequence[int], Spec(value='K')] = (),
    ) -> Annotated['_Coordinates', Spec(frame='F')]:  # of this class
        """Zero at ``frame``, or a stack ``K`` of zeros."""
        match_types(_Coordinates.zeros, locals(), who='%s.zeros' % cls.__name__)
        xnp, _, _ = common.get_backend(True, frame.contains_jax)
        full = (frame.d,) + tuple(stack) + frame.stack_shape
        return cls(frame, tuple(xnp.zeros(full + slot, dtype=frame.up_tt_supercore.dtype) for slot in ((frame.nU, frame.N), (frame.rL, frame.nD, frame.rR))))

    @classmethod
    def zeros_like(
            cls,
            other: '_Coordinates',  # a vector or a covector
    ) -> '_Coordinates':  # of this class
        """Zero at the frame of ``other``, with its stack ``K``."""
        if not isinstance(other, _Coordinates):
            raise TypeError('%s.zeros_like takes a tangent vector or a covector; got a %s. At a frame there is zeros(frame, stack)'
                            % (cls.__name__, type(other).__name__))
        return cls.zeros(other.frame, other.tangent_stack_shape)

    # ---- the frame and the masks stay the same
    def __mul__(
            self:  Annotated['_Coordinates', Spec(frame='F')],
            s:     Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ) -> Annotated['_Coordinates', Spec(frame='F')]:  # of this class
        """Times a number, or each vector of the stack times its own: an array ``s`` has the shape ``K + C`` of the whole stack."""
        if not (np.isscalar(s) or common.is_ndarray(s)) or np.shape(s) not in ((), self.stack_shape):
            raise TypeError('%s times a number, or one number for each vector of the stack (shape %s); got %s of shape %s'
                            % (type(self).__name__, self.stack_shape, type(s).__name__, getattr(s, 'shape', None)))
        return type(self)(self.frame, utv_operations.utv_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self:  Annotated['_Coordinates', Spec(frame='F')],
            s:     Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ) -> Annotated['_Coordinates', Spec(frame='F')]:  # of this class
        """Divided by a number, or each vector of the stack by its own, with ``s`` as in ``v * s``."""
        match_types(_Coordinates.__truediv__, locals(), who='%s / s' % type(self).__name__)
        return type(self)(self.frame, corewise._divided(self.coordinates, s if np.ndim(s) == 0 else s[None]))

    def __neg__(
            self: Annotated['_Coordinates', Spec(frame='F')],
    ) -> Annotated['_Coordinates', Spec(frame='F')]:  # of this class
        """Times ``-1``."""
        return self * (-1.0)

    def _refuse_sum(self, other: object) -> NoReturn:
        raise TypeError('The sum of two is ut3.%s(u, v, masks), and the difference ut3.%s(u, -v, masks): they must be at one frame, and the masks say which slots '
                        'of the two frames are to be equal.' % (self._sum, self._sum))

    __add__ = __radd__ = __sub__ = __rsub__ = _refuse_sum

    def sum_tangents(
            self:  Annotated['_Coordinates', Spec(frame='F')],
            axis:  Union[None, int, Sequence[int]] = None,  # one or several of the axes of K; None: all
    ) -> Annotated[
        '_Coordinates',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='coordinates.V',               shape='(d,)+T+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',               shape='(d,)+T+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ]:  # of this class; T is K+C without the axes summed
        """The sum over the stack ``K``, or over the axes of ``K`` given by ``axis``. The frame and the masks stay the same.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks, (4,))                   # K = (4,)
        >>> print(np.allclose(ut3.tangent_to_dense(v.sum_tangents(), masks), ut3.tangent_to_dense(v, masks).sum(axis=0)))
        True
        """
        return type(self)(self.frame, utv_operations.utv_sum_tangent_stack(self.coordinates, len(self.tangent_stack_shape), axis,
                                                                           '%s.sum_tangents' % type(self).__name__))

    def unstack_tangents(self):  # a nested tuple shaped like K
        """The elements of the stack ``K``, in a nested tuple of its shape, all at the same frame. The inverse is :py:func:`stack_tangents`."""
        return _map_leaves(lambda pair: type(self)(self.frame, pair), utv_operations.utv_unstack_tangent_stack(self.frame.supercores, self.coordinates),
                           len(self.tangent_stack_shape))

    # ---- the masks have the same method
    def reverse(self) -> Annotated[
        '_Coordinates',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(mD, M)',        real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)',   real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)',   real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)',   real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(M[0],...,M[d-1])'),
        Spec(name='coordinates.V',               shape='(d,)+K+C+(mU, M)',        real='(mmU[i], M[i])'),
        Spec(name='coordinates.H',               shape='(d,)+K+C+(sL, mD, sR)',   real='(msL[i], mmD[i], msR[i+1])')
    ]:  # of this class; M[i] = N[d-1-i], mD = nD, mU = nU, sL = rR, sR = rL
        """The same with the modes in the opposite order, at :py:meth:`the reversed frame <UT3FrameSupercores.reverse>`. The masks are
        ``masks.reverse()``."""
        return type(self)(self.frame.reverse(), ufv_operations.ufv_coordinates_reverse(self._pair))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        '_Coordinates',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_supercore', shape='(e,)+C+(mD, M)',        real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(e,)+C+(sL, mU, sR)',   real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(e,)+C+(sL, mD, sL)',   real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(e,)+C+(sR, mD, sR)',   real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 len='e'),
        Spec(name='coordinates.V',               shape='(e,)+K+C+(mU, M)',        real='(mmU[i], M[i])'),
        Spec(name='coordinates.H',               shape='(e,)+K+C+(sL, mD, sR)',   real='(msL[i], mmD[i], msR[i+1])')
    ]:  # of this class; e = stop - start; M[i] = N[start+i]; the widths stay
        """The piece at the modes ``start, ..., stop - 1``, at :py:meth:`that piece of the frame <UT3FrameSupercores.segment>`. The masks are
        ``masks.segment(start, stop)``."""
        frame, pair = utv_operations.utv_segment(self.frame.supercores, self._pair, start, stop, type(self).__name__ + '.segment')
        return type(self)(UT3FrameSupercores(*frame, self.shape[start:stop]), pair)

    def widened(
            self,
            nD:  Optional[int] = None,  # the padded down width of the result,  at least the present one (None: the present one)
            nU:  Optional[int] = None,  # the padded up width of the result,    at least the present one (None: the present one)
            rL:  Optional[int] = None,  # the padded left width of the result,  at least the present one (None: the present one)
            rR:  Optional[int] = None,  # the padded right width of the result, at least the present one (None: the present one)
            N:   Optional[int] = None,  # the padded mode size of the result,   at least the present one (None: the present one)
    ) -> Annotated[
        '_Coordinates',
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(mD, M)',      real='(mmD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='coordinates.V',               shape='(d,)+K+C+(mU, M)',      real='(mmU[i], N[i])'),
        Spec(name='coordinates.H',               shape='(d,)+K+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # of this class; mD = nD, mU = nU, sL = rL, sR = rR, M = N, the widths asked for
        """The same at larger padded widths, the frame's and with them the coordinates'; ``None`` keeps a width. The masks are
        ``masks.widened(nD, nU, rL, rR)``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks, (4,))                   # K = (4,)
        >>> w, w_masks = v.widened(nU=4, rR=5, N=9), masks.widened(nU=4, rR=5)
        >>> print(v.tt_coordinates.shape, w.tt_coordinates.shape, np.allclose(ut3.tangent_to_dense(w, w_masks), ut3.tangent_to_dense(v, masks)))
        (3, 4, 2, 3, 2) (3, 4, 2, 3, 5) True
        """
        frame, pair = utv_operations.utv_widened(self.frame.supercores, self._pair, nD, nU, rL, rR, N)
        return type(self)(UT3FrameSupercores(*frame, self.shape), pair)


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3BasePointSupercores(_AtFrame):
    """The arrays of a point ``x`` with a frame at it: the frame's, and the centers ``(Vc, Hc)``.

    There is a center for each of the ``2d`` slots of the frame, and each of them, alone in its slot, gives ``x``. With ``Hc[d-1]`` in the last slot,
    the network is ``x`` in left-canonical form, which :py:func:`base_point_to_ut3` returns::

               left[0]      left[1]         left[d-1]          right[d]
            1 --------- L0 --------- L1 --- ... ------- Hc[d-1] -------- 1
                        |            |                     |
                        | down[0]    | down[1]             | down[d-1]
                        |            |                     |
                        D0           D1                  D[d-1]
                        |            |                     |
                        | N0         | N1                  | N[d-1]

    A center has the shape of the coordinate of a tangent vector in its slot, and is read through the same masks, the frame's.

    :py:func:`orthogonal_representations` and :py:meth:`MANIFOLD.base_point <t3toolbox.uniform.manifold.UT3ManifoldGeometry.base_point>` make a point
    from a :py:class:`~t3toolbox.uniform.tucker_tensor_train.UT3Supercores`. If you assemble one yourself, nothing checks that the centers describe
    one point; :py:func:`base_point_is_consistent` does when asked.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> print(ut3.frame_is_orthogonal(p.frame, masks), ut3.base_point_is_consistent(p, masks))
    True True

    A center alone in its slot is ``x``:

    >>> V, H = (np.zeros_like(A) for A in p.centers)
    >>> V[1] = p.centers[0][1]
    >>> print(np.allclose(ut3.tangent_to_dense(ut3.UT3TangentSupercores(p.frame, (V, H)), masks), ut3.to_dense(x, x_masks)))
    True
    """
    frame: UT3FrameSupercores
    centers: Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',  real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _pair_name = 'centers'
    _compare_with = 'ut3.base_point_allclose(p, q, masks) compares the frames and the centers numerically'

    @property
    def tucker_centers(self) -> Annotated[NDArray, Spec(shape='(d,)+C+(nU, N)', real='(mnU[i], N[i])')]:
        """``Vc``, the first of the two ``centers``."""
        return self.centers[0]

    @property
    def tt_centers(self) -> Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')]:
        """``Hc``, the second of the two ``centers``."""
        return self.centers[1]

    def validate(self) -> None:
        """Check that the centers fit the slots of the frame, with the frame's stack ``C``. Runs when one is made."""
        match_types(UT3BasePointSupercores.validate, locals(), who='UT3BasePointSupercores')

    def __repr__(self) -> str:
        return 'UT3BasePointSupercores(%r)' % (self.frame,)

    # ---- the masks have the same method
    def reverse(self) -> Annotated[
        'UT3BasePointSupercores',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(mD, M)',        real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)',   real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)',   real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)',   real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(M[0],...,M[d-1])'),
        Spec(name='centers.Vc',                  shape='(d,)+C+(mU, M)',        real='(mmU[i], M[i])'),
        Spec(name='centers.Hc',                  shape='(d,)+C+(sL, mD, sR)',   real='(msL[i], mmD[i], msR[i+1])')
    ]:  # M[i] = N[d-1-i], mD = nD, mU = nU, sL = rR, sR = rL
        """The point with the modes in the opposite order, at :py:meth:`the reversed frame <UT3FrameSupercores.reverse>`. The masks are
        ``masks.reverse()``."""
        return type(self)(self.frame.reverse(), ufv_operations.ufv_coordinates_reverse(self._pair))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3BasePointSupercores',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_supercore', shape='(e,)+C+(mD, M)',        real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(e,)+C+(sL, mU, sR)',   real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(e,)+C+(sL, mD, sL)',   real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(e,)+C+(sR, mD, sR)',   real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 len='e'),
        Spec(name='centers.Vc',                  shape='(e,)+C+(mU, M)',        real='(mmU[i], M[i])'),
        Spec(name='centers.Hc',                  shape='(e,)+C+(sL, mD, sR)',   real='(msL[i], mmD[i], msR[i+1])')
    ]:  # e = stop - start; M[i] = N[start+i]; the widths stay
        """The piece at the modes ``start, ..., stop - 1``, at :py:meth:`that piece of the frame <UT3FrameSupercores.segment>`. The masks are
        ``masks.segment(start, stop)``. The boundary legs are the bonds that were cut, so the tensor of the piece is read with them open."""
        frame, pair = utv_operations.utv_segment(self.frame.supercores, self._pair, start, stop, type(self).__name__ + '.segment')
        return type(self)(UT3FrameSupercores(*frame, self.shape[start:stop]), pair)

    def widened(
            self,
            nD:  Optional[int] = None,  # the padded down width of the result,  at least the present one (None: the present one)
            nU:  Optional[int] = None,  # the padded up width of the result,    at least the present one (None: the present one)
            rL:  Optional[int] = None,  # the padded left width of the result,  at least the present one (None: the present one)
            rR:  Optional[int] = None,  # the padded right width of the result, at least the present one (None: the present one)
            N:   Optional[int] = None,  # the padded mode size of the result,   at least the present one (None: the present one)
    ) -> Annotated[
        'UT3BasePointSupercores',
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(mD, M)',      real='(mmD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='centers.Vc',                  shape='(d,)+C+(mU, M)',      real='(mmU[i], N[i])'),
        Spec(name='centers.Hc',                  shape='(d,)+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # mD = nD, mU = nU, sL = rL, sR = rR, M = N, the widths asked for
        """The same point at larger padded widths, the frame's and with them the centers'; ``None`` keeps a width. The masks are
        ``masks.widened(nD, nU, rL, rR)``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
        >>> q, q_masks = p.widened(nD=4, rL=3), masks.widened(nD=4, rL=3)
        >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(q, q_masks)), ut3.to_dense(x, x_masks)))
        True
        """
        frame, pair = utv_operations.utv_widened(self.frame.supercores, self._pair, nD, nU, rL, rR, N)
        return type(self)(UT3FrameSupercores(*frame, self.shape), pair)

    def as_tangent(
            self: Annotated['UT3BasePointSupercores', Spec(frame='F')],
    ) -> Annotated['UT3TangentSupercores', Spec(frame='F', properties='gauged')]:
        """The point as a tangent vector at its own frame, in gauged coordinates: ``Hc[d-1]`` in the last slot and zeros in the others. It is how to
        form ``x + v``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.uniform as ut3
        >>> np.random.seed(0)
        >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = ut3.MANIFOLD.randn(p.frame, masks)
        >>> x_plus_v = ut3.tangent_add(p.as_tangent(), v, masks)
        >>> x = ut3.to_dense(*ut3.base_point_to_ut3(p, masks))
        >>> print(np.allclose(ut3.tangent_to_dense(x_plus_v, masks), x + ut3.tangent_to_dense(v, masks)))
        True
        """
        return UT3TangentSupercores(self.frame, ufv_operations.ufv_point_coordinates(self.centers))


@dataclass(frozen=True, eq=False, repr=False)
class UT3TangentSupercores(_Coordinates):
    """The arrays of a uniform tangent vector: a frame's, and coordinates ``(V, H)`` in its slots.

    Its tensor is the sum of ``2d`` networks, each with one coordinate in its slot and cores of the frame everywhere else::

        v  =   sum over i of  1 --- L[0] ... L[i-1] --- (H[i]) --- R[i+1] ... R[d-1] --- 1
                                     |         |          |          |          |
                                    D[0]     D[i-1]      D[i]      D[i+1]     D[d-1]
                                     |         |          |          |          |

             + sum over i of  1 --- L[0] ... L[i-1] ---- U[i] ---- R[i+1] ... R[d-1] --- 1
                                     |         |          |          |          |
                                    D[0]     D[i-1]     (V[i])     D[i+1]     D[d-1]
                                     |         |          |          |          |

    ``V[i]`` stands on the edge ``up[i]``, and ``H[i]`` on ``left[i]``, ``down[i]`` and ``right[i+1]``. So a vector has no masks of its own: it is
    read through the frame's, and so is a stack ``K`` of vectors at that frame.

    **Different coordinates can be the same vector.** Any arrays of the right shapes are the coordinates of a vector, and two of them are the same
    vector when they differ by a gauge direction, along which the tensor does not change. :py:func:`gauged` picks those with ``V[i]``
    orthogonal to ``D[i]``, and ``H[i]`` to ``L[i]`` for every ``i`` but the last. At an orthonormal frame, the dot of gauged coordinates is the inner
    product of the tensors, and that of others in general is not;
    :py:meth:`MANIFOLD.inner <t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner>` gauges first.

    **The same coordinates at another frame are another vector.** So two vectors are added at one frame, with :py:func:`tangent_add`.

    The tensors of all coordinates at one frame form a linear space, the span of the frame, and a "tangent" is a vector of it. Where the frame is that of a
    T3 ``x`` of minimal ranks, the span is the tangent space at ``x`` of the manifold of T3s with those ranks. At other frames (an augmented frame, a frame at
    the zero tensor, cores given by hand) it need not be the tangent space of any manifold; the operations are those of the linear space either way
    (:doc:`/tangent_space_dimension`, :py:func:`tangent_space_dimension`, :py:func:`frame_has_tangent_space_ranks`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)      # any coordinates, not gauged
    >>> w = ut3.gauged(v, masks)                                    # other coordinates, the same vector
    >>> print(np.allclose(v.coordinates[0], w.coordinates[0]), ut3.tangent_allclose(v, w, masks))
    False True
    >>> size = np.linalg.norm(ut3.tangent_to_dense(v, masks))
    >>> print([bool(np.isclose(ut3.tangent_coordinate_norm(u, masks), size)) for u in (v, w)])
    [False, True]
    """
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _sum = 'tangent_add'
    _compare_with = 'ut3.tangent_allclose(u, v, masks) compares the vectors numerically, whatever their gauges'

    def validate(self) -> None:
        """Check that the coordinates fit the slots of the frame, with a stack ``K + C`` that ends in the frame's. Runs when one is made."""
        match_types(UT3TangentSupercores.validate, locals(), who='UT3TangentSupercores')


@dataclass(frozen=True, eq=False, repr=False)
class UT3CotangentSupercores(_Coordinates):
    """The arrays of a covector at a uniform frame, such as the derivative of a function of the tensor: a frame's, and coordinates ``(V, H)`` in its
    slots.

    A covector ``g`` is a linear function of the tangent vectors at its frame (:py:func:`tangent_pair`)::

        v  ->  (the coordinates of g) . (the gauged coordinates of v)

    Two arrays are the same covector when they differ by something orthogonal to all gauged coordinates. The masks are the frame's, for a whole stack
    ``K`` of covectors there.

    The transposes of the sampling functions return covectors, for example :py:func:`~t3toolbox.uniform.tangent_sampling.tangent_apply_transpose`. A
    covector has no tensor. The vector that represents it in the metric, for a derivative the gradient, is
    :py:meth:`MANIFOLD.riesz(g, masks) <t3toolbox.uniform.manifold.UT3ManifoldGeometry.riesz>`.

    The tangent vectors at a frame form a linear space, the span of the frame, and a "cotangent" is a linear functional on it. Where the frame is that of a T3
    ``x`` of minimal ranks, the span is the tangent space at ``x`` of the manifold of T3s with those ranks. At other frames it need not be the tangent space of
    any manifold; the operations are those of the linear space either way (:py:class:`UT3TangentSupercores`, :doc:`/tangent_space_dimension`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in (5, 6, 7)])
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, np.ones(4), masks)        # v -> the sum of four samples of v
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), np.sum(ut3.tangent_apply(v, ww, masks))))
    True
    >>> gradient = ut3.MANIFOLD.riesz(g, masks)
    >>> print(np.isclose(ut3.tangent_pair(g, v, masks), ut3.MANIFOLD.inner(gradient, v, masks)))
    True
    """
    frame: UT3FrameSupercores
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _sum = 'cotangent_add'
    _compare_with = 'ut3.cotangent_allclose(g, h, masks) compares the covectors numerically'

    def validate(self) -> None:
        """Check that the coordinates fit the slots of the frame, with a stack ``K + C`` that ends in the frame's. Runs when one is made."""
        match_types(UT3CotangentSupercores.validate, locals(), who='UT3CotangentSupercores')


def _given(frame: UT3FrameSupercores, masks: Union[UT3FrameMasks, None]) -> UT3FrameMasks:
    """The masks, or for ``None`` those on which every slot is real."""
    if masks is not None:
        return masks
    d, C = frame.d, frame.stack_shape
    return UT3FrameMasks(*(np.ones((length,) + C + (width,), dtype=bool)
                           for length, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def _masked(x: _AtFrame, masks: Union[UT3FrameMasks, None]):
    """The frame's four supercores and the pair of arrays at it, zero at the slots that are not real."""
    return utv_operations.utv_apply_masks(x.frame.supercores, x._pair, x.shape, _given(x.frame, masks).data)


def _require_equal_frames(frame_a, masks_a, frame_b, masks_b, who):
    """Safe mode: the two frames, of one structure (the parse), are equal at the real slots."""
    if frame_a is frame_b and all(a is b for a, b in zip(masks_a, masks_b)):
        return
    if not safety.frames_equal_or_skip(*(ufv_masking.ufv_apply_frame_masks(f.supercores, f.shape, m) for f, m in ((frame_a, masks_a), (frame_b, masks_b)))):
        raise ValueError('%s: the two are at different frames. Coordinates combine at the same frame; run inside safety.unsafe() to skip this '
                         'numerical check.' % who)


def _require_orthogonal_frame(frame, masks, who):
    """Safe mode: the frame is orthonormal at the real slots, every element of the stack."""
    if safety.checks_active(frame.supercores):
        residual = ufv_operations.ufv_frame_orthogonality_residual(frame.supercores, frame.shape, masks)
        safety.require((residual <= safety.effective_rtol(frame.supercores)).all(),
                       '%s requires an orthonormal frame, and at the slots that the masks say are real this one is not (the largest deviation is %.1e). Are '
                       'the masks those of this frame? ut3.orthogonal_representations(x, masks) makes an orthonormal one. To skip this check, run in unsafe mode (safety.unsafe()).' % (who, residual.max()))


# --------------------------------------------------------------------------------------------------
# Ragged and uniform
# --------------------------------------------------------------------------------------------------
def from_t3frame(
        frame:  'bvf.T3Frame',
        N:      Optional[int] = None,  # padded mode size  (default max(N[i]))
        nD:     Optional[int] = None,  # padded down rank  (default max(nD[i]))
        nU:     Optional[int] = None,  # padded up rank    (default max(nU[i]))
        rL:     Optional[int] = None,  # padded left rank  (default max(rL[i], rR[d]))
        rR:     Optional[int] = None,  # padded right rank (default max(rR[i]))
) -> Tuple[
    Annotated[UT3FrameSupercores, Spec(properties='orthonormal frame if frame')],
    Annotated[UT3FrameMasks, Spec(properties='squashed if frame, prefix masks')],
]:
    """A ragged frame as a uniform one, with its masks. On every edge the real slots come first.

    ``N``, ``nD``, ``nU``, ``rL``, ``rR`` are the padded sizes, by default the largest of each kind, and for ``rL`` at least ``rR[d]``; one that is too
    small raises ``ValueError``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> a = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
    >>> frame, masks = ut3.from_t3frame(a, rL=4)
    >>> print(frame, masks.left_ranks)
    UT3FrameSupercores(shape=(5, 6, 7), N=7, nD=3, nU=3, rL=4, rR=2) [1 2 2 1]
    >>> print(ut3.to_t3frame(frame, masks).allclose(a))
    True
    """
    match_types(from_t3frame, locals())
    supercores, shape, masks = ufv_conversions.t3frame_to_ut3frame(frame.data, N=N, nD=nD, nU=nU, rL=rL, rR=rR)
    return UT3FrameSupercores(*supercores, shape), UT3FrameMasks(*masks)


def to_t3frame(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
):  # a T3Frame if C = (), else a nested tuple (shaped like C) of them
    """The ragged frame: the real slots, in ascending order. For a stack ``C``, whose elements may have different ranks, a nested tuple of ragged
    frames of the shape ``C``. The inverse of :py:func:`from_t3frame`, which has an example."""
    match_types(to_t3frame, locals())
    return _map_leaves(lambda cores: bvf.T3Frame(*cores), ufv_conversions.ut3frame_to_t3frame(frame.supercores, frame.shape, _given(frame, masks).data),
                       len(frame.stack_shape))


def _from_ragged(cls, x, pair, widths):
    """A ragged point, vector or covector, whose arrays at its frame are ``pair``, as an object of ``cls`` and masks."""
    frame, pair, shape, masks = ufv_conversions.t3tangent_to_ut3tangent(x.frame.data, pair, **widths)
    return cls(UT3FrameSupercores(*frame, shape), pair), UT3FrameMasks(*masks)


def _to_ragged(cls, x, masks):
    """The ragged object of ``cls``, or for a stack ``K + C`` a nested tuple of them."""
    tree = ufv_conversions.ut3tangent_to_t3tangent(x.frame.supercores, x._pair, x.shape, _given(x.frame, masks).data)
    return _map_leaves(lambda leaf: cls(bvf.T3Frame(*leaf[0]), leaf[1]), tree, len(x.stack_shape))


def from_t3basepoint(
        p:      'bvf.T3BasePoint',
        N:      Optional[int] = None,  # padded mode size  (default max(N[i]))
        nD:     Optional[int] = None,  # padded down rank  (default max(nD[i]))
        nU:     Optional[int] = None,  # padded up rank    (default max(nU[i]))
        rL:     Optional[int] = None,  # padded left rank  (default max(rL[i], rR[d]))
        rR:     Optional[int] = None,  # padded right rank (default max(rR[i]))
) -> Tuple[
    Annotated[UT3BasePointSupercores, Spec(properties='orthonormal frame if p')],
    Annotated[UT3FrameMasks, Spec(properties='squashed if p, prefix masks')],
]:
    """A ragged point as a uniform one, with the masks of its frame. On every edge the real slots come first.

    ``N``, ``nD``, ``nU``, ``rL``, ``rR`` are the padded sizes, by default the largest of each kind, and for ``rL`` at least ``rR[d]``; one that is too
    small raises ``ValueError``.
    :py:func:`from_t3tangent` has an example."""
    match_types(from_t3basepoint, locals())
    return _from_ragged(UT3BasePointSupercores, p, p.centers, dict(N=N, nD=nD, nU=nU, rL=rL, rR=rR))


def to_t3basepoint(
        p:      UT3BasePointSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
):  # a T3BasePoint if unstacked, else a nested tuple (shaped like the stack) of them
    """The ragged point: the real slots, in ascending order. For a stack ``C``, a nested tuple of ragged ones of that shape, each without a stack.
    The inverse of :py:func:`from_t3basepoint`."""
    match_types(to_t3basepoint, locals())
    return _to_ragged(bvf.T3BasePoint, p, masks)


def from_t3tangent(
        v:      'bvf.T3Tangent',
        N:      Optional[int] = None,  # padded mode size  (default max(N[i]))
        nD:     Optional[int] = None,  # padded down rank  (default max(nD[i]))
        nU:     Optional[int] = None,  # padded up rank    (default max(nU[i]))
        rL:     Optional[int] = None,  # padded left rank  (default max(rL[i], rR[d]))
        rR:     Optional[int] = None,  # padded right rank (default max(rR[i]))
) -> Tuple[
    Annotated[UT3TangentSupercores, Spec(properties='orthonormal frame if v')],
    Annotated[UT3FrameMasks, Spec(properties='squashed if v, prefix masks')],
]:
    """A ragged tangent vector as a uniform one, with the masks of its frame. On every edge the real slots come first.

    ``N``, ``nD``, ``nU``, ``rL``, ``rR`` are the padded sizes, by default the largest of each kind, and for ``rL`` at least ``rR[d]``; one that is too
    small raises ``ValueError``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> a = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> b = t3t.MANIFOLD.randn(a.frame)
    >>> v, masks = ut3.from_t3tangent(b)
    >>> print(np.allclose(ut3.tangent_to_dense(v, masks), b.to_dense()))
    True
    >>> print(ut3.to_t3tangent(v, masks).allclose(b))
    True
    """
    match_types(from_t3tangent, locals())
    return _from_ragged(UT3TangentSupercores, v, v.coordinates, dict(N=N, nD=nD, nU=nU, rL=rL, rR=rR))


def to_t3tangent(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
):  # a T3Tangent if unstacked, else a nested tuple (shaped like the stack) of them
    """The ragged tangent vector: the real slots, in ascending order. For a stack ``K + C``, a nested tuple of ragged ones of that shape, each
    without a stack. The inverse of :py:func:`from_t3tangent`, which has an example."""
    match_types(to_t3tangent, locals())
    return _to_ragged(bvf.T3Tangent, v, masks)


def from_t3cotangent(
        g:      'bvf.T3Cotangent',
        N:      Optional[int] = None,  # padded mode size  (default max(N[i]))
        nD:     Optional[int] = None,  # padded down rank  (default max(nD[i]))
        nU:     Optional[int] = None,  # padded up rank    (default max(nU[i]))
        rL:     Optional[int] = None,  # padded left rank  (default max(rL[i], rR[d]))
        rR:     Optional[int] = None,  # padded right rank (default max(rR[i]))
) -> Tuple[
    Annotated[UT3CotangentSupercores, Spec(properties='orthonormal frame if g')],
    Annotated[UT3FrameMasks, Spec(properties='squashed if g, prefix masks')],
]:
    """A ragged covector as a uniform one, with the masks of its frame. On every edge the real slots come first.

    ``N``, ``nD``, ``nU``, ``rL``, ``rR`` are the padded sizes, by default the largest of each kind, and for ``rL`` at least ``rR[d]``; one that is too
    small raises ``ValueError``.
    :py:func:`from_t3tangent` has an example."""
    match_types(from_t3cotangent, locals())
    return _from_ragged(UT3CotangentSupercores, g, g.coordinates, dict(N=N, nD=nD, nU=nU, rL=rL, rR=rR))


def to_t3cotangent(
        g:      UT3CotangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
):  # a T3Cotangent if unstacked, else a nested tuple (shaped like the stack) of them
    """The ragged covector: the real slots, in ascending order. For a stack ``K + C``, a nested tuple of ragged ones of that shape, each without a
    stack. The inverse of :py:func:`from_t3cotangent`."""
    match_types(to_t3cotangent, locals())
    return _to_ragged(bvf.T3Cotangent, g, masks)


# --------------------------------------------------------------------------------------------------
# Points and their frames
# --------------------------------------------------------------------------------------------------
def orthogonal_representations(
        x:      Annotated[UT3Supercores, Spec(point='X', properties='orthogonal(tt[d-1]) if already_left_orthogonal')],
        masks:  Union[UT3Masks, None],           # x's; required; None: every slot is real

        already_left_orthogonal:  bool = False,  # x's TT cores are left-orthogonal and its Tucker cores orthonormal, as t3svd returns it
) -> Tuple[
    Annotated[UT3BasePointSupercores, Spec(point='X', properties='orthonormal frame')],
    Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
]:  # at the widths of x: nD = nU = n, rL = rR = r
    """The point ``x`` with an orthonormal frame at it, and the masks of the frame.

    The masks returned read everything at the point: its centers, and the tangent vectors and covectors there. They are another object than the masks
    of ``x``, which read ``x`` only. Keep them with the point: the masks of another frame, if the widths fit, can give a wrong number and no error.

    In them the real slots come first on every edge, except on the boundary legs, which keep the slots of ``x``. A rank of ``x`` that the rest of
    the network cannot fill comes out smaller on one side of its edge, or on both (:py:func:`frame_has_minimal_ranks`).

    Every core of the frame is orthonormal, the two end cores too: ``L[d-1]`` is the TT center ``Hc[d-1]`` made left-orthogonal, and ``R[0]`` is ``Hc[0]``
    made right-orthogonal. The tensor of a tangent uses neither of the two.

    ``already_left_orthogonal=True`` skips the first sweep. It is for an ``x`` whose Tucker cores are orthonormal and whose TT cores are
    left-orthogonal, as :py:func:`~t3toolbox.uniform.tucker_tensor_train.t3svd` returns it.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.orthogonal_representations(x, x_masks)
    >>> print(ut3.frame_is_orthogonal(p.frame, masks), masks.down_ranks, masks.left_ranks)
    True [2 3 2] [1 2 2 1]
    >>> print(ut3.allclose(x, ut3.base_point_to_ut3(p, masks)[0], x_masks, ut3.base_point_to_ut3(p, masks)[1]))
    True
    """
    match_types(orthogonal_representations, locals())
    safety.check_numerical_properties(orthogonal_representations, locals())
    frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(
        x.supercores, x.shape, _given_of_t3(x, masks).data, already_left_orthogonal=already_left_orthogonal)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, x.shape), centers), UT3FrameMasks(*frame_masks)


def t3svd_orthogonal_representations(
        x:               UT3Supercores,
        masks:           Union[UT3Masks, None],  # x's; required; None: every slot is real
        **t3svd_kwargs,                          # passed to t3svd: max_tucker_ranks, max_tt_ranks, assume_orthogonal, sharing
) -> Tuple[
    Annotated[UT3BasePointSupercores, Spec(properties='orthonormal frame')],
    Annotated[UT3FrameMasks, Spec(properties='prefix masks, squashed if masks')],
    Annotated[NDArray, Spec(name='ss_tucker', shape='(d,)+C+(n,)',   real='(mm[i],)')],
    Annotated[NDArray, Spec(name='ss_tt',     shape='(d+1,)+C+(r,)', real='(mq[i],)')],
]:  # the singular values as t3svd returns them; mm, mq the masks of its T3
    """The T3-SVD of ``x``, with an orthonormal frame at it: the point, the masks of the frame, and the singular values of the Tucker edges and of the
    bonds.

    The keywords are those of :py:func:`~t3toolbox.uniform.tucker_tensor_train.t3svd`. ``max_tucker_ranks`` and ``max_tt_ranks`` truncate, and then
    the point is the truncated tensor. Where nothing is truncated, the down cores of the frame are the singular basis of each mode, and its left cores
    give that of each bond.

    Read the singular values through the masks returned: ``ss_tucker`` through ``down_mask``, and ``ss_tt`` through ``frame_left_mask`` at the bonds
    ``0, ..., d-1`` and through ``frame_right_mask`` at bond ``d``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((6, 7, 8), (4, 5, 4), (1, 4, 4, 1))
    >>> p, masks, ss_tucker, ss_tt = ut3.t3svd_orthogonal_representations(x, x_masks, max_tt_ranks=2)
    >>> print(masks.left_ranks, ss_tt.shape)                       # the singular values of every bond, padded
    [1 2 2 1] (4, 4)
    >>> y, y_masks = ut3.t3svd(x, x_masks, max_tt_ranks=2)[:2]
    >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(y, y_masks)))
    True
    """
    match_types(t3svd_orthogonal_representations, locals())
    y, y_masks, ss_tucker, ss_tt = t3svd(x, masks, **t3svd_kwargs)
    return (*orthogonal_representations(y, y_masks, already_left_orthogonal=True), ss_tucker, ss_tt)


def random_orthogonal_frame(
        shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # per mode, or (d,)+C
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  # per bond, or (d+1,)+C
        stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:       bool = False,                                               # the supercores' type
) -> Tuple[
    Annotated[
        UT3FrameSupercores,
        Spec(properties='orthonormal frame'),
        Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, N)',      real='(mmD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='prefix masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(sR,)', value='msR')
    ],
]:  # at most the ranks given; the boundary legs have them. N = max(N[i])
    """A random orthonormal frame, that of a random T3 of the given ranks (:py:func:`~t3toolbox.uniform.tucker_tensor_train.randn`), from numpy's
    global state.

    A rank that an orthonormal core cannot have comes out smaller: a down rank is at most the mode size, for one.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((4, 5, 6), (9, 2, 2), (1, 2, 2, 1))
    >>> print(ut3.frame_is_orthogonal(frame, masks), masks.down_ranks)
    True [4 2 2]
    """
    match_types(random_orthogonal_frame, locals())
    p, masks = orthogonal_representations(*randn(shape, tucker_ranks, tt_ranks, stack_shape, use_jax=use_jax))
    return p.frame, masks


def random_orthogonal_frame_like(
        frame:  UT3FrameSupercores,          # any cores, of any ranks
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3FrameSupercores,
        Spec(properties='orthonormal frame'),
        Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mqL[i], mmU[i], mqR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mqL[i], mmD[i], mqL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mqR[i], mmD[i], mqR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mqL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mqR')
    ],
]:  # the masks given if an orthonormal frame can have their ranks; else the first real slots of each, frame_orthonormal_ranks of them
    """A random orthonormal frame that can stand wherever ``frame`` stands, and its masks: the same shape, stack, stored widths and masks, boundary legs
    included, with new numbers. What fits ``frame`` fits it slot for slot, and coordinates at one have the layout of those at the other.

    ``frame`` may have any cores and any ranks. Where no orthonormal frame can have its ranks (:py:func:`frame_has_orthonormal_ranks`), the last real slots of
    a store become padding, down to :py:func:`frame_orthonormal_ranks`; otherwise the masks returned are those given. The boundary legs always stay.

    The cores are independent standard normal draws from numpy's global random state, made orthonormal (:py:func:`frame_orthonormalized`). The frame of a
    random T3 is :py:func:`random_orthogonal_frame`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((4, 5, 6), (2, 3, 2), (2, 2, 3, 1)))
    >>> frame, new_masks = ut3.random_orthogonal_frame_like(p.frame, masks)
    >>> print(new_masks == masks, ut3.frame_is_orthogonal(frame, new_masks))
    True True
    """
    match_types(random_orthogonal_frame_like, locals())
    supercores = (common.randn(*S.shape, use_jax=frame.contains_jax) for S in frame.supercores)
    return frame_orthonormalized(UT3FrameSupercores(*supercores, frame.shape), masks)


def base_point_to_ut3(
        p:      Annotated[UT3BasePointSupercores, Spec(point='X')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(point='X'),
        Spec(name='tucker_supercore', shape='(d,)+C+(nD, N)',    real='(mnD[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+C+(q, nD, q)', real='(mq[i], mnD[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks'),
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nD,)',  value='mnD'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')
    ],
]:  # mq[i] = mrL[i] for i < d, mq[d] = mrR[d]; q = max(rL, rR)
    """The point as a uniform T3 and its masks, in left-canonical form: the down cores, the left cores, and the center ``Hc[d-1]`` as the last TT
    core. :py:class:`UT3BasePointSupercores` draws it. The masks returned are those of the T3, for functions such as
    :py:func:`~t3toolbox.uniform.tucker_tensor_train.to_dense`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> y, y_masks = ut3.base_point_to_ut3(*ut3.MANIFOLD.base_point(x, x_masks))
    >>> print(ut3.allclose(x, y, x_masks, y_masks), ut3.is_left_orthogonal(y, y_masks))
    True True
    """
    match_types(base_point_to_ut3, locals())
    return (UT3Supercores(*ufv_operations.ufv_point_cores(p.frame.supercores, p.centers), p.shape),
            UT3Masks(*ufv_masking.ufv_point_cores_masks(_given(p.frame, masks).data)))


def base_point_consistency_residual(
        p:      UT3BasePointSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='C')]:
    """How far the ``2d`` centers are from describing one point: the largest ``||T - x||``, for each element of the stack.

    ``x`` is the tensor of :py:func:`base_point_to_ut3`, and ``T`` is that of any other center alone in its slot, both with their boundary legs as
    axes. It is an absolute error, to be judged against the norm of ``x``, as :py:func:`base_point_is_consistent` does.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> norm = ut3.norm(*ut3.base_point_to_ut3(p, masks))
    >>> print(ut3.base_point_consistency_residual(p, masks) < 1e-12 * norm)
    True
    >>> Vc, Hc = p.centers
    >>> q = ut3.UT3BasePointSupercores(p.frame, (1.5 * Vc, Hc))     # the Tucker centers of another point
    >>> print(np.isclose(ut3.base_point_consistency_residual(q, masks), 0.5 * norm))
    True
    """
    match_types(base_point_consistency_residual, locals())
    return ufv_operations.ufv_centers_consistency_residual(p.frame.supercores, p.centers, p.shape, _given(p.frame, masks).data)[0]


def base_point_is_consistent(
        p:      UT3BasePointSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the ``2d`` centers describe one point ``x``, for each element of the stack: ``||T - x|| <= atol + rtol * ||x||`` for the tensor ``T`` of
    every center (:py:func:`base_point_consistency_residual`). ``rtol=None`` goes by the precision of the arrays, 1e-9, or 1e-5 in single precision.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.MANIFOLD.base_point(1e-10 * x, x_masks)      # a small point is judged like any other
    >>> Vc, Hc = p.centers
    >>> q = ut3.UT3BasePointSupercores(p.frame, (1.5 * Vc, Hc))     # the Tucker centers of another point
    >>> print(ut3.base_point_is_consistent(p, masks), ut3.base_point_is_consistent(q, masks))
    True False
    """
    match_types(base_point_is_consistent, locals())
    error, norm = ufv_operations.ufv_centers_consistency_residual(p.frame.supercores, p.centers, p.shape, _given(p.frame, masks).data)
    return error <= atol + (safety.comparison_rtol(p.frame.supercores + p.centers) if rtol is None else rtol) * norm


# --------------------------------------------------------------------------------------------------
# Frames
# --------------------------------------------------------------------------------------------------
def frame_apply_masks(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> UT3FrameSupercores:
    """The frame with zeros in every slot that is not real, and past the real mode sizes. The functions here do this themselves; it is for reading
    the raw arrays.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> down = p.frame.down_tucker_supercore
    >>> junk = np.where(masks.down_mask[..., None], down, 7.0)      # something else in the slots that are not real
    >>> frame = ut3.UT3FrameSupercores(junk, *p.frame.supercores[1:], p.frame.shape)
    >>> print(np.any(junk == 7.0), np.any(ut3.frame_apply_masks(frame, masks).down_tucker_supercore == 7.0))
    True False
    """
    match_types(frame_apply_masks, locals())
    return UT3FrameSupercores(*ufv_masking.ufv_apply_frame_masks(frame.supercores, frame.shape, _given(frame, masks).data), frame.shape)


def frame_orthogonality_residual(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='C')]:
    """The largest deviation of a core of the frame from orthonormal, for each element of the stack: the largest absolute entry, over all ``i``, of

    - ``einsum('jo,ko->jk', D[i], D[i]) - I``,
    - ``einsum('ajb,akb->jk', U[i], U[i]) - I``,
    - ``einsum('ajb,ajc->bc', L[i], L[i]) - I``,
    - ``einsum('ajb,cjb->ac', R[i], R[i]) - I``,

    at the real slots.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> print(ut3.frame_orthogonality_residual(p.frame, masks) < 1e-12)
    True
    >>> D, U, L, R = p.frame.supercores
    >>> frame = ut3.UT3FrameSupercores(2.0 * D, U, L, R, p.frame.shape)
    >>> print(np.isclose(ut3.frame_orthogonality_residual(frame, masks), 3.0))                  # 2 * 2 - 1
    True
    """
    match_types(frame_orthogonality_residual, locals())
    return ufv_operations.ufv_frame_orthogonality_residual(frame.supercores, frame.shape, _given(frame, masks).data)


def frame_is_orthogonal(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
        atol:   Optional[float] = None,      # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the frame is orthonormal, for each element of the stack: :py:func:`frame_orthogonality_residual`, which has the definition and an
    example, is at most ``atol``. ``atol=None`` goes by the precision of the arrays, 1e-9, or 1e-5 in single precision
    (:py:func:`~t3toolbox.safety.comparison_rtol`)."""
    match_types(frame_is_orthogonal, locals())
    return frame_orthogonality_residual(frame, masks) <= (safety.comparison_rtol(frame.supercores) if atol is None else atol)


def frame_allclose(
        f:      UT3FrameSupercores,
        g:      UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # of both; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether two frames have numerically equal cores at the real slots, for each element of the stack:
    ``||f - g|| <= atol + rtol * max(||f||, ||g||)``, the norm over all four families together.

    It compares cores, not what they stand for: two frames at one point need not be close. Both are read through the one ``masks``. ``rtol=None`` goes
    by the precision of the arrays, 1e-9, or 1e-5 in single precision.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> print([bool(ut3.frame_allclose(p.frame, ut3.MANIFOLD.base_point(s * x, x_masks)[0].frame, masks)) for s in (2.0, -1.0)])
    [True, False]
    """
    match_types(frame_allclose, locals())
    rtol = safety.comparison_rtol(f.supercores + g.supercores) if rtol is None else rtol
    a, b = (frame_apply_masks(frame, masks).supercores for frame in (f, g))
    return ufv_operations.ufv_supercores_allclose(a, b, len(f.stack_shape), rtol, atol)


def base_point_allclose(
        p:      UT3BasePointSupercores,
        q:      UT3BasePointSupercores,
        masks:  Union[UT3FrameMasks, None],  # of both frames; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether two points have numerically equal frames and centers at the real slots, for each element of the stack. Both are read through the one
    ``masks``; ``rtol`` and ``atol`` are as in :py:func:`frame_allclose`. The frames are compared at the size of the frames, and the centers at that of
    the centers.

    The same tensor can have another frame. To compare the tensors, use :py:func:`~t3toolbox.uniform.tucker_tensor_train.allclose` on their
    :py:func:`base_point_to_ut3`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> Vc, Hc = p.centers
    >>> q = ut3.UT3BasePointSupercores(p.frame, (2.0 * Vc, 2.0 * Hc))                          # the point 2 x
    >>> print(ut3.base_point_allclose(p, p.copy(), masks), ut3.base_point_allclose(p, q, masks))
    True False
    """
    match_types(base_point_allclose, locals())
    rtol = safety.comparison_rtol(p.frame.supercores + p.centers + q.frame.supercores + q.centers) if rtol is None else rtol
    a, b = (_masked(x, masks)[1] for x in (p, q))
    return frame_allclose(p.frame, q.frame, masks, rtol, atol) & ufv_operations.ufv_supercores_allclose(a, b, len(p.stack_shape), rtol, atol)


def _frame_ranks(masks):
    """The four families of ranks of a frame, as the backend's functions of them take them."""
    return masks.down_ranks, masks.up_ranks, masks.left_ranks, masks.right_ranks


def frame_orthonormal_ranks(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[NDArray, Spec(name='down_ranks',  tags='int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='up_ranks',    tags='int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='left_ranks',  tags='int', shape='(d+1,)+C')],
    Annotated[NDArray, Spec(name='right_ranks', tags='int', shape='(d+1,)+C')],
]:
    """The largest ranks ``(down, up, left, right)``, within those of the frame, that an orthonormal frame can have.

    No core can have more orthonormal vectors than the space they lie in: ``down[i] <= N[i]``, ``left[i+1] <= left[i] * down[i]``,
    ``right[i] <= down[i] * right[i+1]`` and ``up[i] <= left[i] * right[i+1]``. Each family is reduced as far as these ask, and no further; the ranks of
    a T3 are smaller in general (:py:func:`frame_minimal_ranks`). The boundary legs keep their sizes.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))
    >>> print(ut3.frame_has_orthonormal_ranks(frame, masks))
    True
    >>> all_up = ut3.UT3FrameMasks(masks.down_mask, np.ones_like(masks.up_mask), masks.frame_left_mask, masks.frame_right_mask)
    >>> print(all_up.up_ranks, ut3.frame_orthonormal_ranks(frame, all_up)[1])                  # beside bonds 1 and 2, no more than 2 fit
    [4 4 4] [2 4 2]
    """
    match_types(frame_orthonormal_ranks, locals())
    return ranks.compute_orthonormal_frame_ranks(frame.shape, *_frame_ranks(_given(frame, masks)))


def frame_has_orthonormal_ranks(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether no family of the frame has a rank that its cores cannot fill, for each element of the stack: the ranks are their own
    :py:func:`frame_orthonormal_ranks`. An orthonormal frame always has them. It reads the ranks and not the cores: whether the cores are orthonormal is
    :py:func:`frame_is_orthogonal`."""
    match_types(frame_has_orthonormal_ranks, locals())
    return ranks.frame_has_orthonormal_ranks(frame.shape, *_frame_ranks(_given(frame, masks)))


def frame_minimal_ranks(
        frame:    UT3FrameSupercores,
        masks:    Union[UT3FrameMasks, None],                           # the frame's; required; None: every slot is real
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_ranks', tags='int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt_ranks',     tags='int', shape='(d+1,)+C')],
]:
    """The ranks ``(tucker_ranks, tt_ranks)`` of the largest T3 that can be a base point at the frame. They are minimal, and at the frame of a T3 they are
    the T3's own minimal ranks (:py:func:`~t3toolbox.uniform.tucker_tensor_train.minimal_ranks`).

    They are the ranks of the manifold whose tangent space the frame's can be (:py:func:`frame_has_tangent_space_ranks`).

    ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors are tied (:doc:`/sharing`). Limitation: with it, the frame must
    have the ranks of the frame of a T3, as one made at a T3 does; ``ValueError`` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))         # Tucker rank 4, beside bonds 1 and 2
    >>> print(masks.down_ranks, masks.up_ranks)
    [4 4 4] [2 4 2]
    >>> print(ut3.frame_minimal_ranks(frame, masks)[0], ut3.frame_has_minimal_ranks(frame, masks))
    [2 4 2] False
    """
    match_types(frame_minimal_ranks, locals())
    return ranks.compute_frame_minimal_ranks(frame.shape, *_frame_ranks(_given(frame, masks)), sharing=sharing)


def frame_has_minimal_ranks(
        frame:    UT3FrameSupercores,
        masks:    Union[UT3FrameMasks, None],                           # the frame's; required; None: every slot is real
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the ranks of the frame are minimal, for each element of the stack: those of the orthonormal frame at a T3 of minimal ranks. Without
    sharing, ``down`` then agrees with ``up``, and ``left`` with ``right`` on every interior bond. An example is at :py:func:`frame_minimal_ranks`.

    It is a diagnostic: no function here asks for minimal ranks. ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors
    are tied (:doc:`/sharing`)."""
    match_types(frame_has_minimal_ranks, locals())
    return ranks.frame_has_minimal_ranks(frame.shape, *_frame_ranks(_given(frame, masks)), sharing=sharing)


def tangent_space_dimension(
        frame:    UT3FrameSupercores,
        masks:    Union[UT3FrameMasks, None],                           # the frame's; required; None: every slot is real
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
) -> Union[int, Annotated[NDArray, Spec(tags='int', shape='C')]]:  # an int where C = ()
    """The dimension of the space of tangents at the frame, an integer, or one for each element of the stack: of the span of their tensors, boundary legs
    open (:doc:`/boundary_legs`).

    It is counted from the ranks, for a frame whose cores have full rank within them, as those of an orthonormal frame and generic cores do
    (:doc:`/tangent_space_dimension`). At the frame of a T3 it is the dimension of the manifold of Tucker tensor trains of its
    :py:func:`frame_minimal_ranks`. At another frame it can be larger, and :py:func:`frame_has_tangent_space_ranks` tells.

    With ``sharing`` it is the dimension of the tied vectors. ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors are
    tied (:doc:`/sharing`). Limitation: with it, the frame must have the ranks of the frame of a T3, as one made at a T3 does; ``ValueError`` otherwise.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((4, 4, 3), (2, 2, 2), (1, 2, 2, 1))
    >>> v = ut3.MANIFOLD.randn(frame, masks, (50,))                 # more vectors than the dimension
    >>> print(ut3.tangent_space_dimension(frame, masks), np.linalg.matrix_rank(ut3.tangent_to_dense(v, masks).reshape(50, -1)))
    18 18
    """
    match_types(tangent_space_dimension, locals())
    return ranks.compute_tangent_space_dim(frame.shape, *_frame_ranks(_given(frame, masks)), sharing=sharing)


def frame_has_tangent_space_ranks(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
    """Whether the space of tangents at the frame is, as far as the ranks can tell, the tangent space at a T3, for each element of the stack: its dimension
    (:py:func:`tangent_space_dimension`) is that of the manifold of T3s with the frame's :py:func:`frame_minimal_ranks`. It is never smaller.

    True at the frame of any T3, whether or not its ranks are minimal (:py:func:`frame_has_minimal_ranks`). Where it is False, the space is the tangent space
    of no such manifold. The ranks do not show a frame that has the right ranks and is the frame of no T3 of those ranks, such as one at the zero tensor, or
    an augmented frame at a zero-padded point.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))         # Tucker ranks to spare
    >>> print(ut3.frame_has_tangent_space_ranks(frame, masks), ut3.frame_has_minimal_ranks(frame, masks))
    True False
    """
    match_types(frame_has_tangent_space_ranks, locals())
    return ranks.frame_has_tangent_space_ranks(frame.shape, *_frame_ranks(_given(frame, masks)))


def frame_orthonormalized(
        frame:  UT3FrameSupercores,          # any cores, of any ranks
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3FrameSupercores,
        Spec(properties='orthonormal frame'),
        Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mqL[i], mmU[i], mqR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mqL[i], mmD[i], mqL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mqR[i], mmD[i], mqR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mqL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mqR')
    ],
]:  # the ranks are frame_orthonormal_ranks; each mask has the first real slots of the one given
    """An orthonormal frame whose space contains that of ``frame``, and its masks: every tangent at ``frame`` is a tangent at the new one too. The space of a
    frame is that of the tensors of its tangents, boundary legs open (:doc:`/tangent_space_dimension`).

    The spaces are equal where the cores of ``frame`` have full rank within their ranks, as generic cores do. Otherwise vectors are added in the place of those that
    depend on others, and the new space is larger. The first vectors of each store span what they spanned before, if they are independent, and an orthonormal frame comes back
    as it is, up to rounding.

    The widths stay, and so do the masks, unless a store has more vectors than can be orthonormal: then the last ones go (:py:func:`frame_orthonormal_ranks`).
    What stands at the frame is taken along by :py:func:`tangent_orthonormalized` and :py:func:`base_point_orthonormalized`. A covector is not: orthonormalize the frame
    first, and make the vectors and covectors at the new one.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> frame, masks = ut3.random_orthogonal_frame((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> D, U, L, R = frame.supercores
    >>> scaled = ut3.UT3FrameSupercores(D, 3.0 * U, 1.5 * L, R, frame.shape)                 # the same space
    >>> new, new_masks = ut3.frame_orthonormalized(scaled, masks)
    >>> print(ut3.frame_is_orthogonal(scaled, masks), ut3.frame_is_orthogonal(new, new_masks), ut3.frame_allclose(new, frame, masks))
    False True True
    """
    match_types(frame_orthonormalized, locals())
    supercores, new_masks, _, _, _ = ufv_operations.ufv_orthonormalized(frame.supercores, frame.shape, _given(frame, masks).data)
    return UT3FrameSupercores(*supercores, frame.shape), UT3FrameMasks(*new_masks)


def frame_squash_tails(
        frame:  UT3FrameSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[
        UT3FrameSupercores,
        Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',       real='(mnD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)',  real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)',  real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)',  real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='msR')
    ],
]:  # msL, msR are mrL, mrR, but at a closed left end msL[0] has the one slot 0, and at a closed right end msR[d]
    """The frame with its boundary legs ``left[0]`` and ``right[d]`` closed, and its masks.

    Each of ``left_boundary`` and ``right_boundary`` is ``'ones'``, a vector whose entry ``k`` closes slot ``k``, one for all or one per frame, or
    ``'open'``, which leaves the leg as it is. A closed leg has one real slot, slot 0. In general the frame does not stay orthonormal
    (:doc:`/boundary_legs`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))          # a left leg of size 3
    >>> frame, new_masks = ut3.frame_squash_tails(p.frame, masks)
    >>> print(masks.left_ranks, new_masks.left_ranks)
    [3 2 2 1] [1 2 2 1]
    >>> print(ut3.frame_is_orthogonal(p.frame, masks), ut3.frame_is_orthogonal(frame, new_masks))
    True False
    """
    match_types(frame_squash_tails, locals())
    ut3_masking._require_leg_widths('ut3.frame_squash_tails', frame.stack_shape, left=(left_boundary, frame.rL), right=(right_boundary, frame.rR))
    masks = _given(frame, masks)
    supercores = ufv_operations.ufv_squash_tails(frame_apply_masks(frame, masks).supercores, left_boundary, right_boundary)
    return UT3FrameSupercores(*supercores, frame.shape), UT3FrameMasks(*ufv_masking.ufv_squash_tails_masks(masks.data, left_boundary, right_boundary))


def base_point_squash_tails(
        p:      UT3BasePointSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[
        UT3BasePointSupercores,
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',       real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)',  real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)',  real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)',  real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='centers.Vc',                  shape='(d,)+C+(nU, N)',       real='(mnU[i], N[i])'),
        Spec(name='centers.Hc',                  shape='(d,)+C+(rL, nD, rR)',  real='(msL[i], mnD[i], msR[i+1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='msR')
    ],
]:  # msL, msR are mrL, mrR, but at a closed left end msL[0] has the one slot 0, and at a closed right end msR[d]
    """The point with its boundary legs closed, in the frame and in the centers, and the new masks. Its tensor is that of ``p``, closed.

    The boundary arguments are those of :py:func:`frame_squash_tails`, and as there the frame does not stay orthonormal in general. For an orthonormal
    one at the closed point, apply :py:func:`orthogonal_representations` to its :py:func:`base_point_to_ut3`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))          # a left leg of size 3
    >>> a = np.array([1.0, 2.0, 3.0])
    >>> q, q_masks = ut3.base_point_squash_tails(p, masks, left_boundary=a)
    >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(q, q_masks)), ut3.to_dense(*ut3.base_point_to_ut3(p, masks), a)))
    True
    """
    match_types(base_point_squash_tails, locals())
    ut3_masking._require_leg_widths('ut3.base_point_squash_tails', p.frame.stack_shape, left=(left_boundary, p.frame.rL), right=(right_boundary, p.frame.rR))
    return _squashed(p, masks, left_boundary, right_boundary)


def base_point_orthonormalized(
        p:      Annotated[UT3BasePointSupercores, Spec(point='X')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3BasePointSupercores,
        Spec(point='X', properties='orthonormal frame'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mqL[i], mmU[i], mqR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mqL[i], mmD[i], mqL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mqR[i], mmD[i], mqR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='centers.Vc',                  shape='(d,)+C+(nU, N)',      real='(mmU[i], N[i])'),
        Spec(name='centers.Hc',                  shape='(d,)+C+(rL, nD, rR)', real='(mqL[i], mmD[i], mqR[i+1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mqL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mqR')
    ],
]:  # the ranks are frame_orthonormal_ranks; each mask has the first real slots of the one given
    """The same point at :py:func:`frame_orthonormalized` of its frame, and the masks: the centers are taken along, and each still stands for the tensor it stood for.

    Its frame contains the space of the frame of ``p``. :py:func:`orthogonal_representations` of its :py:func:`base_point_to_ut3` gives the point at the frame of its own
    cores instead. A covector is not taken along: orthonormalize first, and make the vectors and covectors at the new frame.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1))                       # a left leg of size 3
    >>> p, masks = ut3.base_point_squash_tails(*ut3.MANIFOLD.base_point(x, x_masks))     # closed: no longer orthonormal
    >>> q, q_masks = ut3.base_point_orthonormalized(p, masks)
    >>> print(ut3.frame_is_orthogonal(p.frame, masks), ut3.frame_is_orthogonal(q.frame, q_masks))
    False True
    >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(q, q_masks)), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(base_point_orthonormalized, locals())
    return _orthonormalized(p, masks)


def _orthonormalized(x, masks):
    """What stands at a frame, at the orthonormalized frame, and the new masks."""
    supercores, new_masks, pair, _, _ = ufv_operations.ufv_orthonormalized(x.frame.supercores, x.shape, _given(x.frame, masks).data, x._pair)
    return type(x)(UT3FrameSupercores(*supercores, x.shape), pair), UT3FrameMasks(*new_masks)


def _squashed(x, masks, left_boundary, right_boundary):
    """What stands at a frame, with the legs closed, and the new masks."""
    frame, pair = utv_operations.utv_squash_tails(*_masked(x, masks), left_boundary, right_boundary)
    return (type(x)(UT3FrameSupercores(*frame, x.shape), pair),
            UT3FrameMasks(*ufv_masking.ufv_squash_tails_masks(_given(x.frame, masks).data, left_boundary, right_boundary)))


# --------------------------------------------------------------------------------------------------
# Tangent vectors
# --------------------------------------------------------------------------------------------------
def tangent_apply_masks(
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[UT3TangentSupercores, Spec(frame='F')]:
    """The vector and its frame with zeros in every slot that is not real, and past the real mode sizes. The functions here do this themselves; it
    is for reading the raw arrays, or giving them to another library.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True, zero_padding=False)      # it fills all the slots
    >>> w = ut3.tangent_apply_masks(v, masks)
    >>> raw_norm = lambda u: np.sqrt(sum(np.sum(A ** 2) for A in u.coordinates))
    >>> print([bool(np.isclose(raw_norm(u), ut3.tangent_coordinate_norm(v, masks))) for u in (v, w)])
    [False, True]
    """
    match_types(tangent_apply_masks, locals())
    frame, coordinates = _masked(v, masks)
    return UT3TangentSupercores(UT3FrameSupercores(*frame, v.shape), coordinates)


def tangent_unit(
        frame:  Annotated[UT3FrameSupercores, Spec(frame='F')],
        index:  Tuple[bool, int, Sequence[int]],  # whether a TT coordinate, the site i, the index within the padded slot
        masks:  Union[UT3FrameMasks, None],       # the frame's; required; None: every slot is real
) -> Annotated[UT3TangentSupercores, Spec(frame='F')]:
    """The vector with one coordinate equal to 1 and the others 0, for every element of the stack.

    ``index = (True, i, (a, j, b))`` is the entry ``(a, j, b)`` of ``H[i]``, and ``index = (False, i, (j, o))`` the entry ``(j, o)`` of ``V[i]``. The
    site and the entry are counted from 0, in the padded arrays, and one that is not real raises ``ValueError``, a negative one too.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> e = ut3.tangent_unit(p.frame, (True, 1, (0, 2, 1)), masks)
    >>> print(np.argwhere(e.coordinates[1]).tolist(), np.any(e.coordinates[0]))
    [[1, 0, 2, 1]] False
    >>> ut3.tangent_unit(p.frame, (False, 0, (2, 0)), masks) # Error! only 2 slots are real on this edge  # doctest: +IGNORE_EXCEPTION_DETAIL
    Traceback (most recent call last):
        ...
    ValueError
    """
    match_types(tangent_unit, locals())
    return UT3TangentSupercores(frame, ufv_operations.ufv_coordinates_unit(frame.supercores, frame.shape, _given(frame, masks).data, index, who='tangent_unit'))


def tangent_squash_tails(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[
        UT3TangentSupercores,
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',         real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)',    real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)',    real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)',    real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='coordinates.V',               space='X', shape='(d,)+K+C+(nU, N)',       real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',               space='X', shape='(d,)+K+C+(rL, nD, rR)',  real='(msL[i], mnD[i], msR[i+1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='msL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='msR')
    ],
]:  # msL, msR are mrL, mrR, but at a closed left end msL[0] has the one slot 0, and at a closed right end msR[d]
    """The vector with its boundary legs closed, at the frame with them closed, and the new masks. Its tensor is
    ``tangent_to_dense(v, masks, left_boundary, right_boundary)``.

    The boundary arguments are those of :py:func:`frame_squash_tails`, and as there the frame does not stay orthonormal in general. To go on at an
    orthonormal frame, see :doc:`/howdoi/closing_tangents`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))          # a left leg of size 3
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> a = np.array([1.0, 2.0, 3.0])
    >>> w, w_masks = ut3.tangent_squash_tails(v, masks, left_boundary=a)
    >>> print(np.allclose(ut3.tangent_to_dense(w, w_masks), ut3.tangent_to_dense(v, masks, a)))
    True
    """
    match_types(tangent_squash_tails, locals())
    ut3_masking._require_leg_widths('ut3.tangent_squash_tails', v.frame.stack_shape, left=(left_boundary, v.frame.rL), right=(right_boundary, v.frame.rR))
    return _squashed(v, masks, left_boundary, right_boundary)


def tangent_orthonormalized(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3TangentSupercores,
        Spec(properties='orthonormal frame'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mqL[i], mmU[i], mqR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mqL[i], mmD[i], mqL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mqR[i], mmD[i], mqR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='coordinates.V',               space='X', shape='(d,)+K+C+(nU, N)',      real='(mmU[i], N[i])'),
        Spec(name='coordinates.H',               space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mqL[i], mmD[i], mqR[i+1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(properties='squashed if masks, prefix masks if masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mqL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mqR')
    ],
]:  # the ranks are frame_orthonormal_ranks; each mask has the first real slots of the one given
    """The same vector at :py:func:`frame_orthonormalized` of its frame, and the masks: its coordinates are taken along, and its tensor does not change. They are
    not gauged in general (:py:func:`gauged`). A covector is not taken along: orthonormalize the frame first, and make the vectors and covectors at the new one.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))   # a left leg of size 3
    >>> v, masks = ut3.tangent_squash_tails(ut3.MANIFOLD.randn(p.frame, masks), masks)       # closed: the frame is no longer orthonormal
    >>> w, w_masks = ut3.tangent_orthonormalized(v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(w, w_masks), ut3.tangent_to_dense(v, masks)))
    True
    >>> print(np.isclose(ut3.MANIFOLD.norm(w, w_masks), np.linalg.norm(ut3.tangent_to_dense(v, masks))))
    True
    """
    match_types(tangent_orthonormalized, locals())
    return _orthonormalized(v, masks)


def tangent_to_ut3(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(m, N)',    real='(mnD[i]⊕mnU[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, m, q)', real='(mrL[i]⊕mrR[i], mnD[i]⊕mnU[i], mrL[i+1]⊕mrR[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mnD⊕mnU'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mrL⊕mrR')
    ],
]:  # m = nD+nU, q = rL+rR
    """The tensor of a tangent vector as a uniform T3, and its masks. The ranks are doubled.

    Every TT core is ``[[L, H], [0, R]]`` over the edge ``down``, and ``[[0, U], [0, 0]]`` over the edge ``up``; the Tucker cores are ``[D; V]``. A
    bond is thus ``left`` and ``right`` side by side, and so is a boundary leg. With ``dX`` the tensor of the vector, the result is the coefficient of
    ``ε`` in ``(a + ε a')(X + ε dX)(b + ε b')``, where the chains of the frame stand for ``X``. Closed with ``(a, a')`` and ``(b', b)`` it is::

        a dX b  +  a' (R[0] ... R[d-1]) b  +  a (L[0] ... L[d-1]) b'          the down cores under every L and R

    The T3 of a piece of the vector is the piece of its T3.

    **To close it as the vector is closed, use the vectors** ``(a, 0)`` **and** ``(0, b)`` **of** :py:func:`tangent_to_ut3_boundaries`; without arguments they
    are those for ones. Ones on the whole leg, the default of :py:func:`~t3toolbox.uniform.tucker_tensor_train.to_dense`, would add the other two terms.
    For a T3 with the legs of the point: :py:func:`tangent_to_ut3_fixed_environment`. More: :doc:`/boundary_legs`.

    Examples
    --------
    The point plus the vector, as one T3. Each boundary leg has a slot for a message of order 1 and a slot for one of order ``ε``:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> y, y_masks = ut3.tangent_to_ut3(ut3.tangent_add(p.as_tangent(), v, masks), masks)
    >>> print(y_masks.tucker_ranks, y_masks.tt_ranks)
    [4 6 4] [2 4 4 2]
    >>> x = ut3.to_dense(*ut3.base_point_to_ut3(p, masks))
    >>> left, right = ut3.tangent_to_ut3_boundaries(v)
    >>> print(np.allclose(ut3.to_dense(y, y_masks, left, right), x + ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_to_ut3, locals())
    return (UT3Supercores(*utv_operations.utv_to_ut3(*_masked(v, masks)), v.shape),
            UT3Masks(*utv_operations.utv_to_ut3_masks(_given(v.frame, masks).data, v.tangent_stack_shape)))


def tangent_to_ut3_fixed_environment(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Tuple[
    Annotated[
        UT3Supercores,
        Spec(name='tucker_supercore', shape='(d,)+K+C+(m, N)',    real='(mnD[i]⊕mnU[i], N[i])'),
        Spec(name='tt_supercore',     shape='(d,)+K+C+(q, m, q)', real='(mq[i], mnD[i]⊕mnU[i], mq[i+1])'),
        Spec(name='shape',            value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3Masks,
        Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(m,)',   value='mnD⊕mnU'),
        Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ],
]:  # m = nD+nU, q = rL+rR; mq[i] = mrL[i]⊕mrR[i] for 0 < i < d, but mq[0] = mrL[0]⊕False and mq[d] = mrR[d]⊕False
    """The tensor of a tangent vector as a uniform T3, with the environment held fixed, and its masks: it has the boundary legs of the point ``x``, and is the T3 to add to ``x``.

    It is :py:func:`tangent_to_ut3` with ``[I, 0]`` contracted into the left leg and ``[0; I]`` into the right one: slot ``k`` of each leg is slot ``k`` of
    the leg of ``x``. What closes ``x`` closes it, with anything appended to a vector to make it ``q`` long. :py:func:`tangent_to_ut3` has a second block on
    each leg, for a message of order ``ε`` (:doc:`/boundary_legs`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1))                          # a left leg of size 3
    >>> p, masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> y, y_masks = ut3.tangent_to_ut3_fixed_environment(v, masks)
    >>> print(y_masks.tt_ranks)
    [3 4 4 1]
    >>> z, z_masks = x.direct_sum(y), x_masks.direct_sum(y_masks)                           # x + v
    >>> print(np.allclose(ut3.to_dense(z, z_masks), ut3.to_dense(x, x_masks) + ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_to_ut3_fixed_environment, locals())
    y, y_masks = tangent_to_ut3(v, masks)
    rL = v.frame.left_tt_supercore.shape[-1]
    return (UT3Supercores(*ut3_operations.ut3_fixed_environment(y.supercores, rL), v.shape),
            UT3Masks(*ut3_masking.ut3_fixed_environment_masks(y_masks.data, rL)))


def tangent_to_ut3_boundaries(
        v: UT3TangentSupercores,

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(rL,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(rR,) if right_open]+(q,)')],  # (0, b); open: (0, I)
]:  # q = rL+rR
    """The vectors that close the T3 of :py:func:`tangent_to_ut3` where ``left_boundary`` and ``right_boundary``, ``a`` and ``b``, close the tangent
    vector: ``(a, 0)`` and ``(0, b)``. By default ``a`` and ``b`` are ones. The zeros stand in real slots of the legs, those for a message of order ``ε``.

    ``'open'`` gives a matrix, ``(I, 0)`` or ``(0, I)``. Its row ``k`` closes the T3 where slot ``k`` of the vector's leg is meant, so it joins the T3
    to something that stands on that leg (:doc:`/boundary_legs`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))          # a left leg of size 3
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> a = np.array([1.0, 2.0, 3.0])
    >>> left, right = ut3.tangent_to_ut3_boundaries(v, left_boundary=a)
    >>> print(left, right)
    [1. 2. 3. 0. 0. 0.] [0. 0. 0. 1. 1. 1.]
    >>> print(np.allclose(ut3.to_dense(*ut3.tangent_to_ut3(v, masks), left, right), ut3.tangent_to_dense(v, masks, a)))
    True
    """
    match_types(tangent_to_ut3_boundaries, locals())
    ut3_masking._require_leg_widths('ut3.tangent_to_ut3_boundaries', v.frame.stack_shape, left=(left_boundary, v.frame.rL), right=(right_boundary, v.frame.rR))
    return utv_operations.utv_to_ut3_boundaries(v.frame.supercores, v.coordinates, left_boundary, right_boundary)


def tangent_to_dense(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(kl,) if left_open]+(N[0],...,N[d-1])+[(kr,) if right_open]')]:  # kl, kr: the ranks of the legs; an open leg: C = ()
    """The dense tensor of a tangent vector, the sum of the ``2d`` networks that :py:class:`UT3TangentSupercores` draws.

    The boundary legs are the frame's, ``left[0]`` and ``right[d]``. ``'ones'`` closes a leg with ones, and a vector closes slot ``k`` with its entry
    ``k``, one vector for all or one per frame. ``'open'`` makes the leg an axis over its real slots, in the order of the slots (:doc:`/boundary_legs`).

    The frames of a stack can have legs of different ranks, so with an open leg a stack of frames has no dense array, and raises ``ValueError``:
    convert the vectors at one frame at a time, ``ut3.map_over_stack(lambda v_c, m_c: ut3.tangent_to_dense(v_c, m_c, 'open'), v, masks)``
    (:py:func:`~t3toolbox.tucker_tensor_train.map_over_stack`). A stack ``K`` of vectors at one frame is fine. With an open leg the shape of the
    result is read from the masks, so they must not be traced.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1)))          # a left leg of size 3
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, (2,))              # K = (2,)
    >>> T = ut3.tangent_to_dense(v, masks, left_boundary='open')
    >>> print(T.shape)
    (2, 3, 5, 6, 7)
    >>> print(np.allclose(T.sum(axis=1), ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_to_dense, locals())
    ut3_masking._require_leg_widths('ut3.tangent_to_dense', v.frame.stack_shape, left=(left_boundary, v.frame.rL), right=(right_boundary, v.frame.rR))
    if v.frame.stack_shape and (_is_open(left_boundary) or _is_open(right_boundary)):
        raise ValueError("ut3.tangent_to_dense: an open leg is an axis over the leg's real slots, and their number can differ over a stack of frames, "
                         'so with an open leg a stack of frames has no dense array (the frame has stack_shape=%s). Convert the vectors at one frame '
                         'at a time: ut3.map_over_stack(lambda v_c, m_c: ut3.tangent_to_dense(v_c, m_c, ...), v, masks) gives nested tuples of '
                         'arrays, shaped like that stack.' % (v.frame.stack_shape,))
    frame, coordinates = _masked(v, masks)
    T = utv_operations.utv_to_dense(frame, coordinates, v.shape, left_boundary, right_boundary)
    masks = _given(v.frame, masks)
    return _open_legs_at_real_slots(T, _is_open(left_boundary), _is_open(right_boundary), masks.frame_left_mask[0], masks.frame_right_mask[-1],
                                    len(v.stack_shape), 'ut3.tangent_to_dense')



def tangent_add(
        u:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[UT3TangentSupercores, Spec(frame='F')]:
    """The sum of two tangent vectors at one frame, or of two stacks of them, element by element. The result is at that frame, and the masks stay the
    same. The difference is ``tangent_add(u, -v, masks)``.

    In safe mode, the default (:py:mod:`t3toolbox.safety`), vectors at different frames raise ``ValueError``. Only the real slots are compared.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> u, v = (ut3.MANIFOLD.randn(p.frame, masks) for _ in range(2))
    >>> w = ut3.tangent_add(u, 2.0 * v, masks)
    >>> print(np.allclose(ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(u, masks) + 2.0 * ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(tangent_add, locals())
    safety.check_numerical_properties(tangent_add, locals())
    return UT3TangentSupercores(u.frame, corewise.corewise_add(u.coordinates, v.coordinates))


def stack_tangents(
        tree,                                # nested tuples or lists of vectors, or of covectors, all at one frame and of one stack
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
):  # of the class of the leaves
    """Tangent vectors at one frame, or covectors, as one object with a stack ``K`` of the shape of the nested tuple ``tree``. The inverse is the
    method ``unstack_tangents``.

    In safe mode, the default (:py:mod:`t3toolbox.safety`), elements at different frames raise ``ValueError``; for those, use
    :py:meth:`UT3TangentSupercores.stack`, which stacks the frames too.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> u, v = (ut3.MANIFOLD.randn(p.frame, masks) for _ in range(2))
    >>> both = ut3.stack_tangents((u, v), masks)
    >>> print(both.tangent_stack_shape, ut3.MANIFOLD.norm(both, masks).shape)
    (2,) (2,)
    """
    first = tree
    while isinstance(first, (tuple, list)) and first:
        first = first[0]
    if isinstance(first, (tuple, list)):
        raise ValueError('stack_tangents needs at least one element in each tuple; got none')
    if not isinstance(first, _Coordinates):
        raise TypeError('stack_tangents takes a nested tuple of UT3TangentSupercores or of UT3CotangentSupercores; got a %s in it' % type(first).__name__)
    for v in _all_of(type(first), tree, 'stack_tangents'):
        _require_at(first.frame, v, masks)
        if v.stack_shape != first.stack_shape:
            raise ValueError('stack_tangents: the elements have one stack; got %s and %s' % (first.stack_shape, v.stack_shape))
    return type(first)(first.frame, utv_operations.utv_stack_tangent_stack(stacking.apply_func_to_leaf_subtrees(tree, lambda v: v.coordinates, None)))


def _require_at(
        frame:  Annotated[UT3FrameSupercores, Spec(frame='F')],
        v:      Annotated[Union[UT3TangentSupercores, UT3CotangentSupercores], Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],
) -> None:
    """An element of :py:func:`stack_tangents` is at the frame of the first."""
    match_types(_require_at, locals(), who='stack_tangents')
    safety.check_numerical_properties(_require_at, locals(), who='stack_tangents')


def gauged(
        v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged')]:
    """The same tangent vector in gauged coordinates: those in which

    - ``einsum('jo,ko->jk', D[i], V[i]) = 0`` for every ``i``,
    - ``einsum('ajb,ajc->bc', L[i], H[i]) = 0`` for every ``i`` but the last.

    At an orthonormal frame, which the function needs, they are the coordinates whose dot is the inner product of the tensors. The projection is along
    the gauge directions, so the tensor does not change; the orthogonal projection, which changes it, is what
    :py:meth:`MANIFOLD.riesz <t3toolbox.uniform.manifold.UT3ManifoldGeometry.riesz>` does with a covector. See :doc:`/frame_variations`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)      # any coordinates, not gauged
    >>> w = ut3.gauged(v, masks)
    >>> print(ut3.is_gauged(v, masks), ut3.is_gauged(w, masks))
    False True
    >>> print(np.allclose(ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(v, masks)))
    True
    """
    match_types(gauged, locals())
    safety.check_numerical_properties(gauged, locals())
    return UT3TangentSupercores(v.frame, utv_operations.utv_oblique_gauge_projection(
        v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data, who='gauged'))


def gauge_residual(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """How far the coordinates are from gauged, for each vector: the largest absolute entry of the products that are zero where :py:func:`gauged`
    holds, divided by the norm of the coordinates. A zero vector has residual 0.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)
    >>> print(ut3.gauge_residual(v, masks) > 0.1, ut3.gauge_residual(ut3.gauged(v, masks), masks) < 1e-12)
    True True
    """
    match_types(gauge_residual, locals())
    return utv_operations.utv_gauge_residual(v.frame.supercores, v.coordinates, v.shape, _given(v.frame, masks).data, who='gauge_residual')


def is_gauged(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
        atol:   Optional[float] = None,      # None: by the precision of the arrays (safety.comparison_rtol)
) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
    """Whether the coordinates are gauged, for each vector: :py:func:`gauge_residual` is at most ``atol``. ``atol=None`` goes by the precision of the
    arrays, 1e-9, or 1e-5 in single precision (:py:func:`~t3toolbox.safety.comparison_rtol`). An example is at :py:func:`gauged`."""
    match_types(is_gauged, locals())
    return gauge_residual(v, masks) <= (safety.comparison_rtol(v.frame.supercores + v.coordinates) if atol is None else atol)


def _over_stack(x, masks):
    """The masks of the four kinds of edges the coordinates of ``x`` stand on, over its stack ``K + C``."""
    return ufv_masking.ufv_coordinate_masks_over_stack(_given(x.frame, masks).data, x.frame.stack_shape, x.stack_shape)


def _dot(u, v, masks):
    """The dot of the coordinates at the real slots, for each element of the stack."""
    return utv_operations.utv_corewise_inner(u.coordinates, v.coordinates, u.shape, _over_stack(u, masks), len(u.stack_shape))


def tangent_coordinate_dot(
        u:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The dot of the coordinates of two tangent vectors at one frame, for each element of the stack.

    It is the inner product of the tensors, with their boundary legs as axes, where the frame is orthonormal and both vectors are gauged. The metric
    is :py:meth:`MANIFOLD.inner <t3toolbox.uniform.manifold.UT3ManifoldGeometry.inner>`, which gauges first; this is the cheaper one for vectors known
    to be gauged.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> u, v = (ut3.MANIFOLD.randn(p.frame, masks, entrywise=True) for _ in range(2))           # not gauged
    >>> inner = np.sum(ut3.tangent_to_dense(u, masks) * ut3.tangent_to_dense(v, masks))
    >>> print(np.isclose(ut3.tangent_coordinate_dot(u, v, masks), inner))
    False
    >>> print(np.isclose(ut3.tangent_coordinate_dot(ut3.gauged(u, masks), ut3.gauged(v, masks), masks), inner))
    True
    """
    match_types(tangent_coordinate_dot, locals())
    safety.check_numerical_properties(tangent_coordinate_dot, locals())
    return _dot(u, v, masks)


def tangent_coordinate_norm(
        v:      UT3TangentSupercores,
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The norm of the coordinates of a tangent vector, for each element of the stack.

    It is the norm of the tensor, with its boundary legs as axes, where the frame is orthonormal and the vector gauged.
    :py:meth:`MANIFOLD.norm <t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm>` gauges first. :py:class:`UT3TangentSupercores` has an example."""
    match_types(tangent_coordinate_norm, locals())
    return utv_operations._utv_corewise_norm(v.coordinates, v.shape, _over_stack(v, masks), len(v.stack_shape))


def normalized(
        v:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[UT3TangentSupercores, Spec(frame='F', properties='gauged if v')]:
    """Each vector divided by the norm of its tensor, as :py:meth:`MANIFOLD.norm <t3toolbox.uniform.manifold.UT3ManifoldGeometry.norm>` gives it. The
    coordinates are only scaled: they are gauged afterwards if they were before. A zero vector gives nan.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> v = ut3.normalized(ut3.MANIFOLD.randn(p.frame, masks, (2,)), masks)
    >>> print([bool(np.isclose(np.linalg.norm(T), 1.0)) for T in ut3.tangent_to_dense(v, masks)])
    [True, True]
    """
    match_types(normalized, locals())
    safety.check_numerical_properties(normalized, locals())
    return UT3TangentSupercores(v.frame, corewise._divided(v.coordinates, tangent_coordinate_norm(gauged(v, masks), masks)[None]))


def tangent_allclose(
        u:      Annotated[UT3TangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
    """Whether two are the same tangent vector, for each element of the stack: ``||u - v|| <= atol + rtol * max(||u||, ||v||)`` in the norms of the
    tensors.

    The coordinates are gauged before they are compared, so other coordinates of the same vector are close. :py:class:`UT3TangentSupercores` has an
    example. ``rtol=None`` goes by the precision of the arrays, 1e-9, or 1e-5 in single precision."""
    match_types(tangent_allclose, locals())
    safety.check_numerical_properties(tangent_allclose, locals())
    project = lambda w: utv_operations.utv_oblique_gauge_projection(w.frame.supercores, w.coordinates, w.shape, _given(w.frame, masks).data)
    return _coordinates_allclose(project(u), project(v), u.stack_shape, rtol, atol)


def _coordinates_allclose(a, b, stack, rtol, atol):
    """Closeness of gauged coordinates, which the projections return masked."""
    return ufv_operations.ufv_supercores_allclose(a, b, len(stack), safety.comparison_rtol(a + b) if rtol is None else rtol, atol)


# --------------------------------------------------------------------------------------------------
# Covectors
# --------------------------------------------------------------------------------------------------
def tangent_pair(
        g:      Annotated[UT3CotangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The value ``g(v)`` of a covector at a tangent vector, for each element of the stack: the dot of the coordinates of ``g`` with the gauged
    coordinates of ``v``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> ww = [np.random.randn(4, N) for N in (5, 6, 7)]
    >>> c = np.random.randn(4, 2)
    >>> g = ut3.tangent_apply_transpose(p.frame, ut3.PackedVectors.pack(ww), c, masks)          # K = (2,): v -> sum over w of c[w, k] v(ww[w])
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, (2,), entrywise=True)                           # not gauged
    >>> T = ut3.tangent_to_dense(v, masks)
    >>> print(np.allclose(ut3.tangent_pair(g, v, masks), np.einsum('wk,kabc,wa,wb,wc->k', c, T, *ww)))      # one value for each pair
    True
    """
    match_types(tangent_pair, locals())
    safety.check_numerical_properties(tangent_pair, locals())
    return _dot(g, gauged(v, masks), masks)


def ambient_to_cotangent(
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],  # any frame, orthonormal or not
        z: Annotated[
            UT3Supercores,
            Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],  # an axis of size 1 in ~C: one z for that axis of the frames
        masks: Union[UT3FrameMasks, None],  # of the frame; required; None: every slot is real
        z_masks: Union[
            Annotated[
                UT3Masks,
                Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ'),
                Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')
            ],
            None
        ],  # z's; required; None: every slot is real

        left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
        right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',
) -> Annotated[UT3CotangentSupercores, Spec(frame='F')]:
    """The covector ``v -> <v, z>`` that a tensor ``z`` gives on the tangent vectors at ``frame``.

    Of the ambient gradient of a function it is the derivative of the function on the tangent space. At an orthonormal frame its Riesz image is the projection of ``z``::

        MANIFOLD.project_ambient(frame, z, masks, z_masks)  =  MANIFOLD.riesz(ambient_to_cotangent(frame, z, masks, z_masks), masks)

    The coordinates of the covector are its values on the vectors of the frame, as those of the transposes of the sampling maps are
    (:py:func:`~t3toolbox.uniform.tangent_sampling.tangent_apply_transpose`). So their dot with any coordinates of ``v``, gauged or not, is ``<v, z>``.

    ``masks`` are those of the frame and ``z_masks`` those of ``z``, whose ranks and widths are its own. ``left_boundary`` and ``right_boundary`` say how the boundary legs of ``z`` are
    joined to those of the frame, as in :py:meth:`~t3toolbox.uniform.manifold.UT3ManifoldGeometry.project_ambient`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> z, z_masks = ut3.randn((5, 6, 7), (4, 4, 4), (1, 4, 4, 1))
    >>> g = ut3.ambient_to_cotangent(p.frame, z, masks, z_masks)
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> print(np.allclose(ut3.tangent_pair(g, v, masks), np.sum(ut3.tangent_to_dense(v, masks) * ut3.to_dense(z, z_masks))))
    True
    >>> print(ut3.tangent_allclose(ut3.MANIFOLD.riesz(g, masks), ut3.MANIFOLD.project_ambient(p.frame, z, masks, z_masks), masks))
    True
    """
    match_types(ambient_to_cotangent, locals())
    return UT3CotangentSupercores(frame, utv_operations.utv_ut3_to_cotangent(
        frame.supercores, z.supercores, frame.shape, _given(frame, masks).data, _given_of_t3(z, z_masks).data, left_boundary, right_boundary, who='ambient_to_cotangent'))


def cotangent_add(
        g:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        h:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[UT3CotangentSupercores, Spec(frame='F')]:
    """The sum of two covectors at one frame, or of two stacks of them, element by element; :py:func:`tangent_add` for covectors.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in (5, 6, 7)])
    >>> g, h = (ut3.tangent_apply_transpose(p.frame, ww, np.random.randn(4), masks) for _ in range(2))
    >>> v = ut3.MANIFOLD.randn(p.frame, masks)
    >>> total = ut3.tangent_pair(ut3.cotangent_add(g, h, masks), v, masks)
    >>> print(np.isclose(total, ut3.tangent_pair(g, v, masks) + ut3.tangent_pair(h, v, masks)))
    True
    """
    match_types(cotangent_add, locals())
    safety.check_numerical_properties(cotangent_add, locals())
    return UT3CotangentSupercores(g.frame, corewise.corewise_add(g.coordinates, h.coordinates))


def cotangent_coordinate_dot(
        g:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        v:      Annotated[UT3TangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """The dot of the coordinates of a covector with those of a tangent vector at the same frame, for each element of the stack.

    It is ``g(v)`` where ``v`` is gauged, or where ``g`` is the transpose of a sampling function: moving ``v`` along a gauge direction does not change
    its dot with such a ``g``. In general, use :py:func:`tangent_pair`, which gauges ``v`` first and needs an orthonormal frame.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in (5, 6, 7)])
    >>> g = ut3.tangent_apply_transpose(p.frame, ww, np.ones(4), masks)
    >>> v = ut3.MANIFOLD.randn(p.frame, masks, entrywise=True)      # not gauged
    >>> print(np.isclose(ut3.cotangent_coordinate_dot(g, v, masks), ut3.tangent_pair(g, v, masks)))
    True
    >>> h = ut3.UT3CotangentSupercores(p.frame, v.coordinates)      # some covector, not from a transpose
    >>> print(np.isclose(ut3.cotangent_coordinate_dot(h, v, masks), ut3.tangent_pair(h, v, masks)))
    False
    """
    match_types(cotangent_coordinate_dot, locals())
    safety.check_numerical_properties(cotangent_coordinate_dot, locals())
    return _dot(g, v, masks)


def cotangent_allclose(
        g:      Annotated[UT3CotangentSupercores, Spec(frame='F', properties='orthonormal frame')],
        h:      Annotated[UT3CotangentSupercores, Spec(frame='F')],
        masks:  Union[UT3FrameMasks, None],  # the frame's; required; None: every slot is real

        rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
        atol:  float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
    """Whether two are the same covector, for each element of the stack: ``||g - h|| <= atol + rtol * max(||g||, ||h||)`` in the dual norm, that of
    the vectors that represent them. So it compares their values, not their coordinates. ``rtol=None`` goes by the precision of the arrays, 1e-9,
    or 1e-5 in single precision.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> p, masks = ut3.MANIFOLD.base_point(*ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
    >>> g = ut3.UT3CotangentSupercores(p.frame, ut3.MANIFOLD.randn(p.frame, masks, entrywise=True).coordinates)
    >>> h = ut3.UT3CotangentSupercores(p.frame, ut3.MANIFOLD.riesz(g, masks).coordinates)      # other coordinates, the same values
    >>> print(np.allclose(g.coordinates[0], h.coordinates[0]), ut3.cotangent_allclose(g, h, masks))
    False True
    """
    match_types(cotangent_allclose, locals())
    safety.check_numerical_properties(cotangent_allclose, locals())
    project = lambda w: utv_operations.utv_orthogonal_gauge_projection(w.frame.supercores, w.coordinates, w.shape, _given(w.frame, masks).data)
    return _coordinates_allclose(project(g), project(h), g.stack_shape, rtol, atol)


if common.jax_available:
    jax.tree_util.register_pytree_node(                # the arrays are traced; the shape is static, a key by value
        UT3FrameSupercores,
        lambda f: (f.supercores, f.shape),
        lambda shape, cores: common._rebuilt(UT3FrameSupercores, cores, dict(
            down_tucker_supercore=cores[0], up_tt_supercore=cores[1], left_tt_supercore=cores[2], right_tt_supercore=cores[3], shape=shape)),
    )
    for _cls in (UT3BasePointSupercores, UT3TangentSupercores, UT3CotangentSupercores):
        jax.tree_util.register_pytree_node(
            _cls, lambda v: ((v.frame, v._pair), None),
            (lambda cls: lambda _, parts: common._rebuilt(cls, jax.tree_util.tree_leaves(parts), {'frame': parts[0], cls._pair_name: parts[1]}))(_cls))
