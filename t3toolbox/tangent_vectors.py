# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The objects at a frame: ``T3Frame``, ``T3BasePoint``, ``T3Tangent``, ``T3Cotangent``.

A frame is four stores of cores ``(D, U, L, R)``; a base point is a frame with the point's centers; a tangent and a
cotangent are a frame with coordinates ``(V, H)`` in its slots, read as a vector and as a covector. ``.data`` is plain
arrays in the backend's order. The geometries that act on them are in :py:mod:`t3toolbox.manifold`.
"""
import math
import numbers
import numpy as np
from typing import Annotated, Any, Callable, Collection, List, Literal, Optional, Sequence, Tuple, Union
import t3toolbox.backend.base.common as common
import t3toolbox.safety as safety
import functools as ft
from dataclasses import dataclass

import t3toolbox.backend.algebra.t3_conversions as t3_conversions
import t3toolbox.backend.algebra.t3_operations as t3_operations
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.sampling.apply as apply
import t3toolbox.backend.sampling.entries as entries
import t3toolbox.backend.sampling.packing as packing
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.augmented_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                             ALIGN_TOL, ALIGN_ALTERNATE)
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, class_pattern, match_types
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage


__all__ = [
    'T3Frame',
    'T3BasePoint',
    'T3Tangent',
    'T3Cotangent',
    't3_orthogonal_representations',
    't3svd_orthogonal_representations',
    'fv_aligned_augmented_frame',
]


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class T3Frame(common.ExplicitEquality):
    """A frame: four stores of cores ``(D, U, L, R)``, one core of each per site ``i = 0, ..., d-1``.

    A frame fixes a linear map from coordinates ``(V, H)`` to tensors. Each site has two slots, a TT slot ``H[i]``
    and a Tucker slot ``V[i]``; a slot alone in the network below gives one tensor, and the coordinates' tensor is
    the sum of all ``2d`` of them. The TT slot at site ``i`` (here ``i = 1``, ``d = 3``)::

              rL0        rL1        rR2        rR3
          1 ------ L0 ------ (H1) ------ R2 ------ 1
                   |          |          |
                   | nD0      | nD1      | nD2
                   |          |          |
                   D0         D1         D2
                   |          |          |
                   | N0       | N1       | N2

    and the Tucker slot at site ``i``::

              rL0        rL1        rR2        rR3
          1 ------ L0 ------- U1 ------- R2 ------ 1
                   |          |          |
                   | nD0      | nU1      | nD2
                   |          |          |
                   D0        (V1)        D2
                   |          |          |
                   | N0       | N1       | N2

    Left of the slot the left cores ``L``, right of it the right cores ``R``, below every site the down core ``D``;
    at the Tucker slot the up core ``U[i]`` takes the TT core's place at site ``i``, above ``V[i]``. The ``1`` at each
    end closes a boundary leg with ones. The stores, after the frame stack ``C``:

    - ``down_tucker_cores``: ``D[i]``, shape ``(nD[i], N[i])``
    - ``up_tt_cores``: ``U[i]``, shape ``(rL[i], nU[i], rR[i+1])``
    - ``left_tt_cores``: ``L[i]``, shape ``(rL[i], nD[i], rL[i+1])``
    - ``right_tt_cores``: ``R[i]``, shape ``(rR[i], nD[i], rR[i+1])``

    The slots have the shapes ``V[i]: (nU[i], N[i])`` and ``H[i]: (rL[i], nD[i], rR[i+1])``
    (:py:attr:`coordinate_shapes`). The legs ``rL[0]`` and ``rR[d]`` are the tensor's boundary legs.

    A frame is **orthonormal** when every core is an isometry on the legs that face the slot: ``D[i]`` has
    orthonormal rows; ``L[i]`` over its left and mode legs, ``R[i]`` over its mode and right legs, and ``U[i]`` over
    its two bond legs are each the identity (:py:meth:`is_orthogonal`). The coordinate metric, the Riesz map and the
    gauge need an orthonormal frame, and are those of the tensors with their boundary legs (:doc:`/boundary_legs`).

    The last left core ``L[d-1]`` and the first right core ``R[0]`` appear in no slot's network, so no value of a tangent reads
    them. They are what a message from a neighbouring piece passes through, where that piece holds the varied core: they stand in
    the T3 of a tangent (:py:meth:`T3Tangent.to_t3`), and their outer legs ``rL[d]`` and ``rR[0]`` are the second block of its
    boundary legs, which may be smaller than the tensor's own leg (:doc:`/boundary_legs`). In
    a frame made by :py:func:`t3_orthogonal_representations` they are orthonormal like the others. At boundary size
    1 the left chain ``D, L[0], ..., L[d-1]``, closed, is ``x / ||x||``, as is the right chain; so scaling the cores of
    ``x`` by a positive number gives the same frame, and negating them negates these two cores only.

    The point with its frame is a :py:class:`T3BasePoint`, made by :py:func:`t3_orthogonal_representations`. Two
    tangents at one frame combine (:py:class:`T3Tangent`). :py:meth:`squash_tails` closes the boundary legs;
    :py:meth:`segment` and :py:meth:`concatenate` cut and join. The orthogonal representations and the gauge conditions:
    :doc:`/frame_variations`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tangent_vectors as bvf
    >>> ss = (2, 3)                                       # frame stack C, shared by every core
    >>> down_tucker_cores = (np.ones(ss+(10, 14)), np.ones(ss+(11, 15)), np.ones(ss+(12, 16)))
    >>> up_tt_cores = (np.ones(ss+(1, 9, 4)), np.ones(ss+(2, 8, 5)), np.ones(ss+(3, 7, 1)))
    >>> left_tt_cores = (np.ones(ss+(1, 10, 2)), np.ones(ss+(2, 11, 3)), np.ones(ss+(3, 12, 5)))
    >>> right_tt_cores = (np.ones(ss+(2, 10, 4)), np.ones(ss+(4, 11, 5)), np.ones(ss+(5, 12, 1)))
    >>> frame = bvf.T3Frame(down_tucker_cores, up_tt_cores, left_tt_cores, right_tt_cores)
    >>> print(frame.structure)   # (shape, down_ranks, up_ranks, left_ranks, right_ranks, stack_shape)
    ((14, 15, 16), (10, 11, 12), (9, 8, 7), (1, 2, 3, 5), (2, 4, 5, 1), (2, 3))
    >>> print(frame.coordinate_shapes)   # the slots (V, H) that coordinates at this frame fill
    (((9, 14), (8, 15), (7, 16)), ((1, 10, 4), (2, 11, 5), (3, 12, 1)))
    """
    down_tucker_cores:  Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(nD[i], N[i])')]
    up_tt_cores:        Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')]
    left_tt_cores:      Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')]
    right_tt_cores:     Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')]

    @ft.cached_property
    def d(self) -> int:
        return len(self.down_tucker_cores)

    @ft.cached_property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        return tuple([D.shape[-1] for D in self.down_tucker_cores])

    @ft.cached_property
    def down_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(nD[0],...,nD[d-1])')]:
        return tuple([D.shape[-2] for D in self.down_tucker_cores])

    @ft.cached_property
    def up_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(nU[0],...,nU[d-1])')]:
        return tuple([G.shape[-2] for G in self.up_tt_cores])

    @ft.cached_property
    def left_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(rL[0],...,rL[d])')]:
        return tuple([G.shape[-3] for G in self.left_tt_cores]) + (self.left_tt_cores[-1].shape[-1],)

    @ft.cached_property
    def right_ranks(self) -> Annotated[Tuple[int, ...], Spec(value='(rR[0],...,rR[d])')]:
        return tuple([G.shape[-3] for G in self.right_tt_cores]) + (self.right_tt_cores[-1].shape[-1],)

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The frame stack ``C``: a batch of frames, on every core."""
        return self.down_tucker_cores[0].shape[:-2]

    @ft.cached_property
    def structure(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',       value='(N[0],...,N[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='down_ranks',  value='(nD[0],...,nD[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='up_ranks',    value='(nU[0],...,nU[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='left_ranks',  value='(rL[0],...,rL[d])')],
        Annotated[Tuple[int, ...], Spec(name='right_ranks', value='(rR[0],...,rR[d])')],
        Annotated[Tuple[int, ...], Spec(name='stack_shape', value='C')],
    ]:
        return (
            self.shape,
            self.down_ranks, self.up_ranks,
            self.left_ranks, self.right_ranks,
            self.stack_shape,
        )

    @ft.cached_property
    def coordinate_shapes(self) -> Tuple[
        Annotated[Tuple[Tuple[int, ...], ...], Spec(name='Tucker slots', len='d', elm_value='(nU[i], N[i])')],
        Annotated[Tuple[Tuple[int, ...], ...], Spec(name='TT slots',     len='d', elm_value='(rL[i], nD[i], rR[i+1])')],
    ]:
        '''The shapes of the slots ``(V, H)`` at this frame, without the stack.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> x = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1)))
        >>> tucker_slots, tt_slots = x.frame.coordinate_shapes
        >>> print(tucker_slots)   # (nU[i], N[i])
        ((3, 14), (5, 15), (2, 16))
        >>> print(tt_slots)       # (rL[i], nD[i], rR[i+1])
        ((1, 4, 3), (3, 5, 2), (2, 6, 1))
        '''
        tucker_shapes = tuple([(nU, N) for nU, N in zip(self.up_ranks, self.shape)])
        tt_shapes = tuple([
            (rL, nD, rR) for rL, nD, rR
            in zip(self.left_ranks[:-1], self.down_ranks, self.right_ranks[1:])])
        return tucker_shapes, tt_shapes

    @ft.cached_property
    def data(self) -> Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
    ]:
        return self.down_tucker_cores, self.up_tt_cores, self.left_tt_cores, self.right_tt_cores

    def to_jax(self) -> 'T3Frame':
        """Copy with all frame cores converted to jax arrays."""
        return T3Frame(*[tuple(to_jax(c) for c in fam) for fam in self.data])

    def to_numpy(self) -> 'T3Frame':
        """Copy with all frame cores converted to numpy arrays."""
        return T3Frame(*[tuple(to_numpy(c) for c in fam) for fam in self.data])

    def copy(self) -> 'T3Frame':
        """Deep copy (copies every frame core)."""
        return T3Frame(*[tuple(c.copy() for c in fam) for fam in self.data])

    @ft.cached_property
    def contains_jax(self) -> bool:
        """True if any frame core is a jax array."""
        return tree_contains_jax(self.data)

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of a tensor at this frame (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored core entries (size on disk)."""
        return sum(int(c.size) for fam in self.data for c in fam)

    def __repr__(self) -> str:
        ss = f", stack_shape={self.stack_shape}" if self.stack_shape else ""
        return (f"T3Frame(shape={self.shape}, down_ranks={self.down_ranks}, "
                f"left_ranks={self.left_ranks}{ss})")

    @ft.cached_property
    def orthogonality_residual(self) -> Annotated[NDArray, Spec(shape='C')]:
        '''The largest deviation of the cores from orthonormal, per stack element (cached).

        The quantity :py:meth:`is_orthogonal` thresholds. It is cached, so a frame checked again and again is
        contracted once.'''
        return fv_operations.fv_frame_orthogonality_residual(self.data)

    def is_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        '''True, per stack element, where the frame is orthonormal to within ``atol``.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        Checks every core, each as a deviation from the identity:

        - ``D[i]``: ``einsum('...io,...jo->...ij', D, D) = I``
        - ``U[i]``: ``einsum('...iaj,...ibj->...ab', U, U) = I``
        - ``L[i]``: ``einsum('...iaj,...iak->...jk', L, L) = I``
        - ``R[i]``: ``einsum('...iaj,...kaj->...ik', R, R) = I``

        Reduce the result with ``.all()`` for one verdict.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
        >>> print(x.frame.is_orthogonal())
        True

        Stacked, one verdict per frame:

        >>> good = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((5, 6), (2, 2), (1, 2, 1))).frame
        >>> bad = bvf.T3Frame(tuple(np.ones_like(D) for D in good.down_tucker_cores),
        ...                   good.up_tt_cores, good.left_tt_cores, good.right_tt_cores)
        >>> print(bvf.T3Frame.stack([good, bad]).is_orthogonal())
        [ True False]
        '''
        if atol is None:
            atol = safety.comparison_rtol(self.data)
        return self.orthogonality_residual <= atol

    def orthonormal_ranks(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='down_ranks',  value='(mD[0],...,mD[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='up_ranks',    value='(mU[0],...,mU[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='left_ranks',  value='(qL[0],...,qL[d])')],
        Annotated[Tuple[int, ...], Spec(name='right_ranks', value='(qR[0],...,qR[d])')],
    ]:
        """The largest ranks ``(down, up, left, right)``, within this frame's, that an orthonormal frame can have
        (:py:func:`~t3toolbox.backend.algebra.ranks.compute_orthonormal_frame_ranks`).

        No core can have more orthonormal vectors than the space they lie in: ``nD[i] <= N[i]``,
        ``rL[i+1] <= rL[i] * nD[i]``, ``rR[i] <= nD[i] * rR[i+1]`` and ``nU[i] <= rL[i] * rR[i+1]``. Each family is
        reduced as far as these ask, and no further; the ranks of a T3 are smaller in general (:py:meth:`minimal_ranks`).
        The boundary legs keep their sizes (:doc:`/boundary_legs`). Computed from the ranks and the shape, not the cores.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tangent_vectors as bvf
        >>> down, up = (np.ones((2, 3)), np.ones((2, 4))), (np.ones((1, 1, 1)), np.ones((3, 2, 1)))
        >>> left, right = (np.ones((1, 2, 3)), np.ones((3, 2, 1))), (np.ones((1, 2, 1)), np.ones((1, 2, 1)))
        >>> frame = bvf.T3Frame(down, up, left, right)
        >>> frame.left_ranks, frame.orthonormal_ranks()[2]      # 3 left vectors in 1 * 2 dimensions
        ((1, 3, 1), (1, 2, 1))
        """
        match_types(T3Frame.orthonormal_ranks, locals())
        return ranks.compute_orthonormal_frame_ranks(self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks)

    def has_orthonormal_ranks(self) -> bool:
        """True if no family of the frame has a rank that its cores cannot fill: the ranks are their own
        :py:meth:`orthonormal_ranks`. An orthonormal frame always has them. It reads the ranks and not the cores:
        whether the cores are orthonormal is :py:meth:`is_orthogonal`."""
        match_types(T3Frame.has_orthonormal_ranks, locals())
        return bool(ranks.frame_has_orthonormal_ranks(self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks))

    def minimal_ranks(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='tucker ranks', value='(m[0],...,m[d-1])')],
        Annotated[Tuple[int, ...], Spec(name='tt ranks',     value='(q[0],...,q[d])')],
    ]:
        """The Tucker and TT ranks of the largest T3 that can be a base point at this frame. They are minimal, and at the
        frame of a T3 they are the T3's own minimal ranks.

        They are the ranks of the manifold whose tangent space the frame's can be (:py:meth:`has_tangent_space_ranks`).
        Computed from the ranks and the shape, not the cores
        (:py:func:`~t3toolbox.backend.algebra.ranks.compute_frame_minimal_ranks`). The boundary legs keep their sizes
        (:doc:`/boundary_legs`).

        With ``sharing``, for Tucker factors tied within each group (:doc:`/sharing`). Limitation: the frame must then
        have the ranks of the frame of a T3, as one made at a T3 does; ``ValueError`` otherwise.

        Examples
        --------
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> frame = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))).frame
        >>> print(frame.down_ranks, frame.up_ranks, frame.minimal_ranks())
        (4, 4, 4) (2, 4, 2) ((2, 4, 2), (1, 2, 2, 1))
        """
        match_types(T3Frame.minimal_ranks, locals())
        return ranks.compute_frame_minimal_ranks(
            self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks, sharing=sharing)

    def tangent_space_dimension(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> int:
        """The dimension of the space of tangents at this frame: of the span of their tensors, boundary legs open
        (:doc:`/boundary_legs`).

        It is counted from the ranks, for a frame whose cores have full rank within them, as those of an orthonormal frame
        and generic cores do (:py:func:`~t3toolbox.backend.algebra.ranks.compute_tangent_space_dim`,
        :doc:`/tangent_space_dimension`). At the frame of a T3 it is the dimension of the manifold of Tucker tensor trains
        of its :py:meth:`minimal_ranks`. At another frame it can be larger, and :py:meth:`has_tangent_space_ranks` tells.

        With ``sharing``, for Tucker factors tied within each group (:doc:`/sharing`): the tangent space
        of ``shared(MANIFOLD, sharing)``, whose vectors are tied. Limitation: the frame must then have the ranks of the
        frame of a T3, as one made at a T3 does; ``ValueError`` otherwise.

        Examples
        --------
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = bvf.t3_orthogonal_representations(x).frame
        >>> print(frame.tangent_space_dimension())
        49
        >>> bvf.t3_orthogonal_representations(x.squash_tails()).frame.tangent_space_dimension()    # the legs closed with ones
        37
        """
        match_types(T3Frame.tangent_space_dimension, locals())
        return ranks.compute_tangent_space_dim(
            self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks, sharing=sharing)

    def has_tangent_space_ranks(self) -> bool:
        """True if the space of tangents at this frame is, as far as the ranks can tell, the tangent space at a T3: its
        dimension (:py:meth:`tangent_space_dimension`) is that of the manifold of T3s with the frame's
        :py:meth:`minimal_ranks`. It is never smaller.

        True at the frame of any T3, whether or not its ranks are minimal (:py:meth:`has_minimal_ranks`). Where it is False,
        the space is the tangent space of no such manifold. The ranks do not show a frame that has the right ranks and is the frame of
        no T3 of those ranks, such as one at the zero tensor, or an augmented frame at a zero-padded point.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> x = t3.TuckerTensorTrain.randn((6, 6, 6), (4, 4, 4), (1, 2, 2, 1))      # Tucker ranks to spare
        >>> frame = bvf.t3_orthogonal_representations(x).frame
        >>> print(frame.has_tangent_space_ranks(), frame.has_minimal_ranks())
        True False

        Two left vectors beside one right vector, which no T3 gives:

        >>> down, up = (np.eye(2, 3), np.eye(2, 4)), (np.eye(1).reshape(1, 1, 1), np.eye(2).reshape(2, 2, 1))
        >>> left, right = (np.eye(2).reshape(1, 2, 2), np.eye(4, 1).reshape(2, 2, 1)), (np.eye(1, 2).reshape(1, 2, 1),) * 2
        >>> frame = bvf.T3Frame(down, up, left, right)
        >>> print(frame.is_orthogonal(), frame.tangent_space_dimension(), frame.minimal_ranks(), frame.has_tangent_space_ranks())
        True 9 ((1, 1), (1, 1, 1)) False
        """
        match_types(T3Frame.has_tangent_space_ranks, locals())
        return bool(ranks.frame_has_tangent_space_ranks(self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks))

    def has_minimal_ranks(
            self,
            sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode
    ) -> bool:
        '''True if the frame's ranks are structurally minimal.

        That is: ``left_ranks == right_ranks`` (at a boundary bond, where the two sizes may differ: as in the frame of a T3 of these ranks),
        ``down_ranks == up_ranks``, and those ranks are minimal for a Tucker tensor train of this shape
        (:py:meth:`minimal_ranks`). With ``sharing``, minimal for Tucker factors tied within each group (:doc:`/sharing`), where an up rank may be
        smaller than the shared down rank: what the one mode can fill. Integer arithmetic on the ranks; :py:meth:`has_numerically_minimal_ranks` also
        asks that the cores be orthonormal. Minimal rank is a precondition of no operation
        (``docs/numerical_contracts.md``). See :doc:`/t3svd_minimal_ranks`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1)))
        >>> print(x.frame.has_minimal_ranks())
        True
        >>> x2 = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1)))
        >>> print(x2.frame.has_minimal_ranks())     # Tucker rank 4 > 1*3
        False
        '''
        match_types(T3Frame.has_minimal_ranks, locals())
        return bool(ranks.frame_has_minimal_ranks(
            self.shape, self.down_ranks, self.up_ranks, self.left_ranks, self.right_ranks, sharing=sharing))

    def has_numerically_minimal_ranks(
            self,
            atol:            Optional[float] = None,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        '''True, per stack element, if the frame is orthonormal and its ranks are structurally minimal
        (:py:meth:`has_minimal_ranks`).

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`).

        The cores of an orthonormal frame have full rank, so the two together certify numerical minimality without
        an SVD. A frame that is not orthonormal gives ``False``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> f = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((6, 7, 5), (2, 2, 2), (1, 2, 2, 1))).frame
        >>> print(f.has_numerically_minimal_ranks())
        True
        '''
        match_types(T3Frame.has_numerically_minimal_ranks, locals())
        if atol is None:
            atol = safety.comparison_rtol(self.data)
        return self.is_orthogonal(atol=atol) & self.has_minimal_ranks()

    def validate(self) -> None:
        '''Check that the cores fit together: four stores of ``d`` cores each, at least one site, one stack ``C`` on
        every core, and each rank shared by the cores that meet at it. A misfit raises ``ValueError`` (``TypeError``
        for a wrong container) naming the cores.'''
        down, up, left, right = class_pattern(T3Frame).body.patterns
        s = match_types('T3Frame', down_tucker_cores=(self.down_tucker_cores, down), up_tt_cores=(self.up_tt_cores, up),
                        left_tt_cores=(self.left_tt_cores, left), right_tt_cores=(self.right_tt_cores, right))
        if s['d'] < 1:
            raise ValueError('T3Frame: the four stores are empty; a frame has at least one site.')

    def __post_init__(self):
        self.validate()

    def unstack(self):  # a T3Frame if C = (), else a nested tuple of them, shaped like C
        """Unstack over the stack ``C`` into a nested tuple of frames, shaped like ``C``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        >>> frame = bvf.t3_orthogonal_representations(x).frame
        >>> S = frame.unstack()
        >>> print(len(S), len(S[0]), S[1][2].stack_shape)
        2 3 ()
        >>> print(bool(np.array_equal(S[1][2].down_tucker_cores[0], frame.down_tucker_cores[0][1, 2])))
        True
        """
        return stacking.apply_func_to_leaf_subtrees(
            stacking.basic_ragged_unstack(self.data, 2),
            lambda x: T3Frame(*x),
            self.data, # leaf_structure
        )

    @staticmethod
    def stack(
            xx,  # nested tuples of T3Frame
    ) -> 'T3Frame':  # the frames stacked, the tree's levels before their own stack
        """Stack a nested tuple of frames into one frame; the inverse of :py:meth:`unstack`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1), stack_shape=(2, 3))
        >>> frame = bvf.t3_orthogonal_representations(x).frame
        >>> print(bool(bvf.T3Frame.stack(frame.unstack()).allclose(frame, rtol=0.0).all()))
        True
        """
        stacking.require_no_empty_branch(xx, 'T3Frame.stack')
        leaves = []                                     # (how the user writes it, the frame), in order

        def _data(xs, path):
            if isinstance(xs, T3Frame):
                leaves.append((path, xs))
                return xs.data
            return tuple([_data(x, '%s[%d]' % (path, k)) for k, x in enumerate(xs)])
        xx_data = _data(xx, 'xx')
        match_types('T3Frame.stack', **{path: (x.data, class_pattern(T3Frame)) for path, x in leaves})
        return T3Frame(*stacking.basic_ragged_stack(xx_data))

    @staticmethod
    def random_orthogonal(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],
            tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> Annotated[
        'T3Frame',
        Spec(properties='orthonormal frame'),
        Spec(name='down_tucker_cores', len='d', elm_shape='C+(mD[i], N[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])')
    ]:  # at most the ranks given: mD, mU <= n and sL, sR <= r; the legs have them, sL[0] = r[0] and sR[d] = r[d]
        """A random orthonormal frame: the frame of ``TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)``.

        A rank above what the rest of the network can support does not raise: the frame then carries it as slack
        between its four stores (``tucker_ranks=(4,4,4)`` with ``tt_ranks=(1,2,2,1)`` gives ``down_ranks=(4,4,4)``
        and ``up_ranks=(2,4,2)``), and only :py:meth:`has_minimal_ranks` reports ``False``.

        Examples
        --------
        >>> import t3toolbox.tangent_vectors as bvf
        >>> frame = bvf.T3Frame.random_orthogonal((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> print(frame.down_ranks, bool(frame.is_orthogonal()))
        (2, 3, 2) True
        """
        match_types(T3Frame.random_orthogonal, locals())
        x = t3.TuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks, stack_shape=stack_shape, use_jax=use_jax)
        return t3_orthogonal_representations(x).frame

    @staticmethod
    def random_orthogonal_like(
            frame: 'T3Frame',
    ) -> Annotated[
        'T3Frame',
        Spec(properties='orthonormal frame'),
        Spec(name='down_tucker_cores', len='d', elm_shape='C+(mD[i], N[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])')
    ]:  # (mD, mU, sL, sR) = frame.orthonormal_ranks(): frame's own ranks if an orthonormal frame can have them, else smaller
        """A random orthonormal frame that can stand wherever ``frame`` stands: the same shape, stack and ranks, boundary legs
        included, with new numbers. What fits ``frame`` fits it, and coordinates at one have the layout of those at the other.

        ``frame`` may have any cores and any ranks. Ranks that no orthonormal frame can have (:py:meth:`has_orthonormal_ranks`)
        are lowered to its :py:meth:`orthonormal_ranks`; the boundary legs always stay.

        The cores are independent standard normal draws from numpy's global random state, made orthonormal
        (:py:meth:`orthonormalized`). The frame of a random T3 is :py:meth:`random_orthogonal`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox as t3t
        >>> np.random.seed(0)
        >>> x = t3t.TuckerTensorTrain.randn((6, 7, 8), (2, 3, 2), (1, 3, 2, 1))
        >>> frame = t3t.MANIFOLD.base_point(x).frame
        >>> other = t3t.T3Frame.random_orthogonal_like(frame)
        >>> print(other.structure == frame.structure, bool(other.is_orthogonal()))
        True True
        """
        match_types(T3Frame.random_orthogonal_like, locals())
        cores = [tuple(common.randn(*G.shape, use_jax=frame.contains_jax) for G in family) for family in frame.data]
        return T3Frame(*cores).orthonormalized()

    def save(self, file) -> None:
        """Save the frame cores to a ``.npz`` file (load with :py:meth:`load`). A file holds one object: a second one saved into the same
        open file hides the first from ``load``."""
        save_core_families(file, self.data, kind='T3Frame')

    @staticmethod
    def load(
            file,                    # path or file-like (.npz saved by save)
            use_jax: bool = False,
    ) -> 'T3Frame':
        """Load a frame saved by :py:meth:`save`; a file saved by another class raises ``ValueError``."""
        f = load_core_families(file, kind='T3Frame')
        b = T3Frame(f[0], f[1], f[2], f[3])
        return b.to_jax() if use_jax else b

    def reverse(
            self,
    ) -> Annotated[
        'T3Frame',
        Spec(properties='orthonormal frame if self, squashed if self'),
        Spec(name='down_tucker_cores', len='d', elm_shape='C+(mD[i], M[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])')
    ]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """The frame of the mode-reversed tensors: the stores reversed, left and right exchanged.

        Reversing a left-orthogonal chain gives a right-orthogonal one, so the result is orthonormal when ``self``
        is, with no new orthogonalization."""
        return T3Frame(*fv_operations.fv_frame_reverse(self.data))

    def orthonormalized(
            self,
    ) -> Annotated[
        'T3Frame',
        Spec(properties='orthonormal frame, squashed if self'),
        Spec(name='down_tucker_cores', len='d', elm_shape='C+(mD[i], N[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])')
    ]:  # (mD, mU, qL, qR) = self.orthonormal_ranks()
        """An orthonormal frame whose space contains that of this one, which may have any cores and any ranks: every tangent at
        this frame is a tangent at the new one too. The space of a frame is that of the tensors of its tangents, boundary legs open
        (:doc:`/tangent_space_dimension`).

        The spaces are equal where the cores of this frame have full rank within its :py:meth:`orthonormal_ranks`, as generic
        cores do. Otherwise vectors are added in the place of those that depend on others, and the new space is larger. The
        first vectors of each store span what they spanned before, if they are independent, and an orthonormal frame comes
        back as it is, up to rounding.

        What stands at the frame is taken along by :py:meth:`T3Tangent.orthonormalized` and
        :py:meth:`T3BasePoint.orthonormalized`. A covector is not: orthonormalize the frame first, and make the vectors and covectors
        at the new one.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1))
        >>> frame = t3m.MANIFOLD.base_point(x).frame.squash_tails()       # a leg of 3 closed: no longer orthonormal
        >>> new = frame.orthonormalized()
        >>> print(bool(frame.is_orthogonal()), bool(new.is_orthogonal()), bool(new.orthonormalized().allclose(new)))
        False True True
        """
        match_types(T3Frame.orthonormalized, locals())
        return T3Frame(*fv_operations.fv_orthonormalized(self.data)[0])

    def squash_tails(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'T3Frame',
        Spec(name='down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='C+(sL[i], nU[i], sR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='C+(sL[i], nD[i], sL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='C+(sR[i], nD[i], sR[i+1])')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end, sR[d] = 1 at a closed right end
        """The frame with the closing vectors contracted into every core that carries the tensors' boundary legs:
        ``L[0]`` and ``U[0]`` on the left leg ``rL[0]``, ``R[d-1]`` and ``U[d-1]`` on the right leg ``rR[d]``.

        A closed leg is left with size 1; ``None`` leaves a leg as it is; the far legs ``rR[0]``, ``rL[d]`` are
        untouched. Every tangent ``v`` at this frame, squashed alike (:py:meth:`T3Tangent.squash_tails`), has the same
        closed tensor: ``v.squash_tails(a, b).to_dense() == v.to_dense(a, b)``. On a leg wider than 1 the squashed end
        cores are not orthonormal, so the metric and the gauge no longer hold there: :doc:`/boundary_legs` shows how
        to come back to an orthonormal frame at the closed point.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = t3m.MANIFOLD.base_point(x).frame
        >>> a, b = np.random.randn(2), np.random.randn(3)
        >>> closed = frame.squash_tails(a, b)
        >>> print(frame.left_ranks, frame.right_ranks, '->', closed.left_ranks, closed.right_ranks)
        (2, 2, 2, 3) (2, 2, 2, 3) -> (1, 2, 2, 3) (2, 2, 2, 1)
        >>> print(bool(frame.is_orthogonal()), bool(closed.is_orthogonal()))
        True False
        """
        match_types(T3Frame.squash_tails, locals())
        return T3Frame(*fv_operations.fv_squash_tails(self.data, left_boundary, right_boundary))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'T3Frame',
        Spec(properties='orthonormal frame if self'),
        Spec(name='down_tucker_cores', len='e', elm_shape='C+(mD[i], M[i])'),
        Spec(name='up_tt_cores',       len='e', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='left_tt_cores',     len='e', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='right_tt_cores',    len='e', elm_shape='C+(sR[i], mD[i], sR[i+1])')
    ]:  # e sites, start to stop-1; M[i] = N[start+i], and so on
        """The piece of the frame at the sites ``start, ..., stop - 1``: every store sliced, as
        :py:meth:`TuckerTensorTrain.segment <t3toolbox.tucker_tensor_train.TuckerTensorTrain.segment>`. A piece of an
        orthonormal frame is orthonormal. :py:meth:`concatenate` joins pieces.

        Examples
        --------
        >>> import t3toolbox.tangent_vectors as bvf
        >>> frame = bvf.T3Frame.random_orthogonal((5, 6, 7, 8), (2, 3, 2, 2), (1, 2, 3, 2, 1))
        >>> piece = frame.segment(1, 3)
        >>> print(piece.shape, piece.left_ranks, piece.right_ranks, bool(piece.is_orthogonal()))
        (6, 7) (2, 3, 2) (2, 3, 2) True
        >>> print(bool(bvf.T3Frame.concatenate([frame.segment(0, 1), piece, frame.segment(3)]).allclose(frame)))
        True
        """
        return T3Frame(*fv_operations.fv_segment(self.data, start, stop))

    @staticmethod
    def concatenate(
            frames: Sequence['T3Frame'],  # pieces in order, one stack C
    ) -> 'T3Frame':
        """Join frame pieces end to end: every store concatenated (the inverse of :py:meth:`segment`).

        At each seam both bases must agree in size, the left one (``left_ranks``) and the right one
        (``right_ranks``), and the pieces must have one stack; ``ValueError`` otherwise. Pieces of orthonormal frames
        join into an orthonormal frame."""
        frames = _require_pieces(frames, T3Frame, 'frame.to_t3frame()')
        return T3Frame(*fv_operations.fv_concatenate([f.data for f in frames]))

    def allclose(
            self,
            other: 'T3Frame',

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where the two frames have numerically equal cores.

        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over all cores of the four stores. Frames of
        different core shapes raise ``ValueError``. Whether two base points are the same point is
        ``x.to_t3().allclose(y.to_t3())``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> f = bvf.t3_orthogonal_representations(x).frame
        >>> print(f.allclose(f.copy()), f.allclose(bvf.t3_orthogonal_representations(-x).frame))
        True False
        """
        match_types(T3Frame.allclose, locals())
        return _cores_allclose(self.data, other.data, len(self.stack_shape), rtol, atol)

    def probe_transpose(
            self: Annotated['T3Frame', Spec(frame='F')],
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c: Annotated[
                Sequence[NDArray], Spec(space='P*⊗V_i', len='d', elm_shape='F+W+K+C+[(rL[0],)]+(N[i],)+[(rR[d],)]')
            ],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: keep the sample stack W

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, tilde
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, tilde

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'T3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])'),
        Spec(name='coordinates.V', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(nU[i], N[i])'),
        Spec(name='coordinates.H', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`T3Tangent.probe` at this frame: a covector.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        ``Jᵀ c`` is the covector ``v ↦ <c, J v>``: for every tangent ``v`` at this frame,
        ``(Jᵀ c).pair(v) = Σ <c_i, (J v)_i>``. ``c`` has the shape of ``J v``'s output (probe stack ``W`` outermost,
        an optional tangent stack ``K``, the frame stack ``C`` innermost); no metric is applied to it. With
        ``sum_over_samples=True`` the stack ``W`` is summed; with ``False`` each sample's covector is kept, a stack
        ``W + K``. The Riemannian gradient of a least-squares misfit with residual ``r`` is
        ``MANIFOLD.riesz(frame.probe_transpose(ww, r))``. See :doc:`/batching_and_stacking` §11.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)           # any tangent, not gauged
        >>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]
        >>> c = [np.random.randn(2, N) for N in (10, 11, 12)]
        >>> g = frame.probe_transpose(ww, c)
        >>> lhs = sum(np.sum(a * b) for a, b in zip(c, v.probe(ww)))
        >>> bool(np.isclose(lhs, g.pair(v)))
        True
        >>> print(frame.probe_transpose(ww, c, sum_over_samples=False).tangent_stack_shape)   # W kept
        (2,)
        """
        s = match_types(T3Frame.probe_transpose, locals(), given={'F': packing._box(order, 'T3Frame.probe_transpose')},
                        notes=packing._notes('ragged', None, ww=ww, c=c))
        packing._require_jet_slots(s['F_in'], 'ww', 'T3Frame.probe_transpose')
        V, H = probing.tv_probe_transpose(self.data, ww, c, order=order, sum_over_samples=sum_over_samples,
                                          incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
        return T3Cotangent(self, (V, H))

    def apply_transpose(
            self: Annotated['T3Frame', Spec(frame='F')],
            ww:  Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets
            c:   Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')],

            order:             Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,           # False: keep the sample stack W

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'T3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])'),
        Spec(name='coordinates.V', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(nU[i], N[i])'),
        Spec(name='coordinates.H', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`T3Tangent.apply` at this frame: a covector.

        As :py:meth:`probe_transpose`, for the all-modes contraction: ``(Jᵀ c).pair(v) = Σ c · v.apply(ww)``.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> ww = [np.random.randn(N) for N in (10, 11, 12)]
        >>> bool(np.isclose(frame.apply_transpose(ww, np.asarray(1.7)).pair(v), 1.7 * v.apply(ww)))
        True
        """
        s = match_types(T3Frame.apply_transpose, locals(), given={'F': packing._box(order, 'T3Frame.apply_transpose')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'T3Frame.apply_transpose')
        V, H = apply.tv_apply_transpose(self.data, ww, c, order=order, sum_over_samples=sum_over_samples,
                                        incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
        return T3Cotangent(self, (V, H))

    def entries_transpose(
            self: Annotated['T3Frame', Spec(frame='F')],
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],
            c: Annotated[NDArray, Spec(space='Y', shape='W+K+C+[(rL[0],)]+[(rR[d],)]')],

            sum_over_samples: bool = True,  # False: keep the sample stack W

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        'T3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])'),
        Spec(name='coordinates.V', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(nU[i], N[i])'),
        Spec(name='coordinates.H', space='X*', len='d', elm_shape='[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`T3Tangent.entries` at this frame: a covector.

        As :py:meth:`apply_transpose`, with unit vectors at ``index``: ``(Jᵀ c).pair(v) = Σ c · v.entries(index)``.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).
        """
        match_types(T3Frame.entries_transpose, locals(), notes=packing._notes('ragged', None, index=index))
        V, H = entries.tv_entries_transpose(self.data, index, c, sum_over_samples=sum_over_samples,
                                            incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)
        return T3Cotangent(self, (V, H))


def _tensor_tt_ranks(
        frame,  # a T3Frame or a UT3Frame
) -> Union[
    Annotated[Tuple[int, ...], Spec(value='(q[0],...,q[d])')],
    Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')],
]:  # q[i] = rL[i] for i < d, q[d] = rR[d]
    """The TT ranks of the tensors at a frame: the left basis's at bonds ``0 .. d-1``, the right basis's at ``d``."""
    if isinstance(frame, T3Frame):
        return tuple(frame.left_ranks[:-1]) + tuple(frame.right_ranks[-1:])
    return np.concatenate([np.asarray(frame.left_ranks)[:-1], np.asarray(frame.right_ranks)[-1:]], axis=0)


def _require_pieces(
        pieces:      Sequence,  # what concatenate was given
        cls:         type,      # the class every piece must have
        conversion:  str,       # how to convert a piece of the other layer
) -> List:                      # the pieces, a list
    """Structural, every mode: every piece of a join is of the class ``cls`` (one layer per call)."""
    pieces = list(pieces)
    for piece in pieces:
        if type(piece) is not cls:
            raise TypeError('%s.concatenate joins %s pieces; got a %s. Convert it first (%s)'
                            % (cls.__name__, cls.__name__, type(piece).__name__, conversion))
    return pieces


def _cores_allclose(
        a:        Tuple[Sequence[NDArray], ...],  # a tuple of tuples of arrays, stack n_stack
        b:        Tuple[Sequence[NDArray], ...],  # the same structure, the same shapes
        n_stack:  int,
        rtol:     Optional[float],
        atol:     Optional[float],
) -> Annotated[NDArray, Spec(tags='bool', shape='stack')]:
    """Norm-based closeness of two tuples of cores of the same shapes, per stack element."""
    if rtol is None:
        rtol = safety.comparison_rtol(a, b)
    atol = 0.0 if atol is None else atol
    xnp, _, _ = common.get_backend(False, common.tree_contains_jax((a, b)))
    diff = cw.corewise_sub(a, b)
    dn = cw.corewise_stack_norm(diff, n_stack)
    rn = xnp.maximum(cw.corewise_stack_norm(a, n_stack), cw.corewise_stack_norm(b, n_stack))
    return dn <= atol + rtol * rn


def _require_orthogonal_frame(frame: T3Frame, who: str) -> None:
    """Safe mode: ``who`` needs an orthonormal frame (every stack element); skipped in unsafe mode and under a trace."""
    if safety.checks_active(frame.data):
        atol = safety.effective_rtol(frame.data)
        safety.require(
            frame.is_orthogonal(atol=atol).all(),
            '{} requires an orthonormal frame. Make one with MANIFOLD.base_point(x) or '
            't3_orthogonal_representations(x), or run in unsafe mode (safety.unsafe()).'.format(who))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class T3BasePoint(common.ExplicitEquality):
    """A point ``x`` with an orthonormal frame at it: the frame and the point's centers ``(Vc, Hc)``.

    The centers are ``2d`` arrays in the frame's slots, each of which, alone in its slot, gives ``x``: for every
    site ``i``, the TT center ``Hc[i]`` in the TT slot and the Tucker center ``Vc[i]`` in the Tucker slot
    (:py:class:`T3Frame` draws the two slot networks). With ``Hc[d-1]`` in the last slot that network is ``x`` in
    left-canonical form, which :py:meth:`to_t3` returns::

              rL0       rL1             rL(d-1)  rRd
          1 ------ L0 ------ L1 ---- ... ---- Hc(d-1) ------ 1
                   |         |                |
                   | nD0     | nD1            | nD(d-1)
                   |         |                |
                   D0        D1               D(d-1)
                   |         |                |
                   | N0      | N1             | N(d-1)

    Fields: ``frame``, a :py:class:`T3Frame` with stack ``C``; ``centers = (Vc, Hc)``, with
    ``Vc[i]: C + (nU[i], N[i])`` and ``Hc[i]: C + (rL[i], nD[i], rR[i+1])``, the frame's
    :py:attr:`~T3Frame.coordinate_shapes` with the stack ``C`` exactly. That the ``2d`` centers describe one point
    is not checked at construction: :py:meth:`consistency_residual` measures it.

    Made by :py:func:`t3_orthogonal_representations`, :py:func:`t3svd_orthogonal_representations`,
    ``MANIFOLD.base_point(x)``, :py:meth:`padded` and :py:func:`fv_aligned_augmented_frame`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
    >>> p = bvf.t3_orthogonal_representations(x)
    >>> print(bool(p.frame.is_orthogonal()), bool(p.is_consistent()))
    True True
    >>> print(bool(p.to_t3().allclose(x)))
    True

    Every center alone in its slot is ``x``:

    >>> Vc, Hc = p.centers
    >>> v = bvf.T3Tangent.zeros(p.frame)
    >>> one = bvf.T3Tangent(p.frame, (v.tucker_coordinates[:1] + Vc[1:2] + v.tucker_coordinates[2:], v.tt_coordinates))
    >>> print(bool(np.allclose(one.to_dense(), x.to_dense())))
    True
    """
    frame: T3Frame
    centers: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
    ]

    def __post_init__(self):
        object.__setattr__(self, 'centers', _pair_of_tuples(self.centers))
        self.validate()

    def validate(self) -> None:
        """Check the frame, and that the centers fill its slots with the stack ``C`` exactly; raise otherwise."""
        _validate_at_frame(self, 'centers')

    @property
    def tucker_centers(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(nU[i], N[i])')]:
        return self.centers[0]

    @property
    def tt_centers(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')]:
        return self.centers[1]

    @property
    def d(self) -> int:
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        return self.frame.shape

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        return self.frame.stack_shape

    @ft.cached_property
    def data(self) -> Tuple[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],  # the frame's
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ],
    ]:
        return self.frame.data, self.centers

    def to_jax(self) -> 'T3BasePoint':
        """Copy with every array converted to jax."""
        return T3BasePoint(self.frame.to_jax(), tuple(tuple(to_jax(c) for c in fam) for fam in self.centers))

    def to_numpy(self) -> 'T3BasePoint':
        """Copy with every array converted to numpy."""
        return T3BasePoint(self.frame.to_numpy(), tuple(tuple(to_numpy(c) for c in fam) for fam in self.centers))

    def copy(self) -> 'T3BasePoint':
        """Deep copy."""
        return T3BasePoint(self.frame.copy(), tuple(tuple(c.copy() for c in fam) for fam in self.centers))

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.data)

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of the dense tensor (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries: the frame's cores and the centers."""
        return self.frame.data_size + sum(int(c.size) for fam in self.centers for c in fam)

    def __repr__(self) -> str:
        ss = f", stack_shape={self.stack_shape}" if self.stack_shape else ""
        return (f"T3BasePoint(shape={self.shape}, down_ranks={self.frame.down_ranks}, "
                f"left_ranks={self.frame.left_ranks}{ss})")

    def save(self, file) -> None:
        """Save the frame and the centers to a ``.npz`` file (load with :py:meth:`load`). A file holds one object: a second one saved into
        the same open file hides the first from ``load``."""
        save_core_families(file, self.frame.data + self.centers, kind='T3BasePoint')

    @staticmethod
    def load(
            file,                    # path or file-like (.npz saved by save)
            use_jax: bool = False,
    ) -> 'T3BasePoint':
        """Load a base point saved by :py:meth:`save`; a file saved by another class raises ``ValueError``."""
        f = load_core_families(file, kind='T3BasePoint')
        p = T3BasePoint(T3Frame(f[0], f[1], f[2], f[3]), (f[4], f[5]))
        return p.to_jax() if use_jax else p

    def to_t3(
            self: Annotated['T3BasePoint', Spec(point='X')],
    ) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(point='X', properties='minimal ranks if self'),
        Spec(name='tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='C+(q[i], nD[i], q[i+1])')
    ]:  # q[i] = rL[i] for i < d, q[d] = rR[d]
        """The point, in left-canonical form: Tucker cores ``D``, TT cores ``L[0], ..., L[d-2], Hc[d-1]``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
        >>> y = bvf.t3_orthogonal_representations(x).to_t3()
        >>> print(y.tucker_ranks, y.tt_ranks, bool(y.is_left_orthogonal()))
        (3, 4, 3) (1, 2, 2, 1) True
        >>> print(bool(y.allclose(x)))
        True
        """
        return t3.TuckerTensorTrain(*fv_operations.fv_point_cores(self.frame.data, self.centers))

    def as_tangent(
            self: Annotated['T3BasePoint', Spec(frame='F')],
    ) -> Annotated['T3Tangent', Spec(frame='F', properties='gauged')]:
        """The point as a vector of its own tangent space: zero coordinates except ``Hc[d-1]`` in the last TT slot.

        These coordinates are gauged. ``(x.as_tangent() + v).to_t3()`` is the tensor ``x + v``, closed as in :py:meth:`T3Tangent.to_t3`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> u = x.as_tangent()
        >>> print(bool(np.allclose(u.to_dense(), x.to_t3().to_dense())), bool(u.is_gauged()))
        True True
        """
        return T3Tangent(self.frame, fv_operations.fv_point_coordinates(self.centers))

    @ft.cached_property
    def consistency_residual(self) -> Annotated[NDArray, Spec(shape='C')]:
        """How far the ``2d`` centers are from describing one point ``x``, per stack element (cached).

        Each center alone in its slot is compared with :py:meth:`to_t3`:
        ``max_i ||T_i - x||``, to be judged against ``||x||``, over the ``2d - 1`` other centers' tensors ``T_i``, through the
        cores, with no dense tensor
        (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> p = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1)))
        >>> bool(p.consistency_residual < 1e-12 * p.to_t3().norm())
        True
        >>> Vc, Hc = p.centers
        >>> q = bvf.T3BasePoint(p.frame, (Vc, (1.5 * Hc[0],) + Hc[1:]))    # a center of another point
        >>> bool(np.isclose(q.consistency_residual, 0.5 * p.to_t3().norm()))
        True
        """
        return self._centers_error_and_norm[0]

    @ft.cached_property
    def _centers_error_and_norm(self):
        return fv_operations.fv_centers_consistency_residual(self.frame.data, self.centers)

    def is_consistent(
            self,
            rtol:  Optional[float] = None,  # None: by the precision of the arrays (safety.comparison_rtol)
            atol:  float = 0.0,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """Whether the centers describe one point ``x``, per stack element: :py:attr:`consistency_residual` ``<= atol + rtol * ||x||``.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        if rtol is None:
            rtol = safety.comparison_rtol(self.data)
        return self.consistency_residual <= atol + rtol * self._centers_error_and_norm[1]

    def unstack(self):  # a T3BasePoint if C = (), else a nested tuple of them, shaped like C
        """Unstack over the stack ``C`` into a nested tuple of base points, shaped like ``C``."""
        paired = tv_operations.tv_unstack_frame_stack(self.frame.data, self.centers)
        leaf_structure = (((None,) * self.d,) * 4, ((None,) * self.d,) * 2)
        return stacking.apply_func_to_leaf_subtrees(
            paired, lambda fc: T3BasePoint(T3Frame(*fc[0]), fc[1]), leaf_structure)

    @staticmethod
    def stack(
            xx,  # nested tuples of T3BasePoint
    ) -> 'T3BasePoint':  # the tree's levels before the points' own stack
        """Stack a nested tuple of base points into one; the inverse of :py:meth:`unstack`."""
        stacking.require_no_empty_branch(xx, 'T3BasePoint.stack')
        frame, centers = tv_operations.tv_stack_frame_stack(
            stacking.apply_func_to_leaf_subtrees(xx, lambda p: _of_class(p, T3BasePoint, 'T3BasePoint.stack').data, None))
        return T3BasePoint(T3Frame(*frame), centers)

    def reverse(
            self,
    ) -> Annotated[
        'T3BasePoint',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(mD[i], M[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])'),
        Spec(name='centers.Vc',              len='d', elm_shape='C+(mU[i], M[i])'),
        Spec(name='centers.Hc',              len='d', elm_shape='C+(sL[i], mD[i], sR[i+1])')
    ]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """The base point of the mode-reversed tensor: the frame reversed, ``Vc`` reversed, ``Hc`` reversed with
        each core's bond legs exchanged."""
        Vc, Hc = self.centers
        return T3BasePoint(self.frame.reverse(), (tuple(V.copy() for V in Vc[::-1]), tt_operations.tt_reverse(Hc)))

    def orthonormalized(
            self: Annotated['T3BasePoint', Spec(point='X')],
    ) -> Annotated[
        'T3BasePoint',
        Spec(point='X', properties='orthonormal frame, squashed if self'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(mD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])'),
        Spec(name='centers.Vc',              len='d', elm_shape='C+(mU[i], N[i])'),
        Spec(name='centers.Hc',              len='d', elm_shape='C+(qL[i], mD[i], qR[i+1])')
    ]:  # (mD, mU, qL, qR) = self.frame.orthonormal_ranks()
        """The same point at the orthonormalized frame (:py:meth:`T3Frame.orthonormalized`): the centers are taken along,
        and each still stands for the tensor it stood for.

        Its frame contains the space of this point's frame. ``MANIFOLD.base_point(p.to_t3())`` gives the point at the frame
        of its own cores instead. A covector is not taken along: orthonormalize first, and make the vectors and covectors at the
        new frame.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1))
        >>> p = t3m.MANIFOLD.base_point(x).squash_tails()                 # a leg of 3 closed: no longer orthonormal
        >>> q = p.orthonormalized()
        >>> print(bool(q.frame.is_orthogonal()), bool(q.is_consistent()), np.allclose(q.to_t3().to_dense(), x.to_dense()))
        True True True
        """
        match_types(T3BasePoint.orthonormalized, locals())
        frame, centers = fv_operations.fv_orthonormalized(self.frame.data, self.centers)
        return T3BasePoint(T3Frame(*frame), centers)

    def squash_tails(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'T3BasePoint',
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(sL[i], nU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(sL[i], nD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(sR[i], nD[i], sR[i+1])'),
        Spec(name='centers.Vc',              len='d', elm_shape='C+(nU[i], N[i])'),
        Spec(name='centers.Hc',              len='d', elm_shape='C+(sL[i], nD[i], sR[i+1])')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end, sR[d] = 1 at a closed right end
        """The frame squashed (:py:meth:`T3Frame.squash_tails`), and the centers ``Hc[0]``, ``Hc[d-1]`` with it.

        The centers stay the centers of the closed point: :py:meth:`to_t3` is the point with its legs closed by the
        vectors. The frame is no longer orthonormal on a leg wider than 1; ``MANIFOLD.base_point(p.to_t3())`` is the
        closed point at an orthonormal frame (:doc:`/boundary_legs`)."""
        match_types(T3BasePoint.squash_tails, locals())
        frame, centers = tv_operations.tv_squash_tails(self.frame.data, self.centers, left_boundary, right_boundary)
        return T3BasePoint(T3Frame(*frame), centers)

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'T3BasePoint',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_cores', len='e', elm_shape='C+(mD[i], M[i])'),
        Spec(name='frame.up_tt_cores',       len='e', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='e', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='e', elm_shape='C+(sR[i], mD[i], sR[i+1])'),
        Spec(name='centers.Vc',              len='e', elm_shape='C+(mU[i], M[i])'),
        Spec(name='centers.Hc',              len='e', elm_shape='C+(sL[i], mD[i], sR[i+1])')
    ]:  # e sites, start to stop-1; M[i] = N[start+i], and so on
        """The piece at the sites ``start, ..., stop - 1``: the frame's piece and the centers at those sites.

        A piece's tensors have open boundary legs at the cut. Each piece contains the center at its own sites, so the
        tensors of two pieces overlap at the bond between them, and the pieces' centers are not the centers of any
        one point of the piece. A sharing group that spans the cut has its modes in two pieces: tied factors there
        are tied in no piece alone (the shared geometry sees two groups). :py:meth:`concatenate` joins pieces."""
        frame, centers = tv_operations.tv_segment(self.frame.data, self.centers, start, stop)
        return T3BasePoint(T3Frame(*frame), centers)

    @staticmethod
    def concatenate(
            points: Sequence['T3BasePoint'],  # pieces in order
    ) -> 'T3BasePoint':
        """Join base point pieces end to end: frames and centers concatenated (the inverse of :py:meth:`segment`).

        The frames join as in :py:meth:`T3Frame.concatenate`. The centers of pieces made separately are not the
        centers of the joined point (:py:meth:`is_consistent` says so); ``MANIFOLD.base_point`` of the joined tensor
        makes them."""
        points = _require_pieces(points, T3BasePoint, 'x.to_t3basepoint()')
        frame, centers = tv_operations.tv_concatenate([p.data for p in points])
        return T3BasePoint(T3Frame(*frame), centers)

    def allclose(
            self,
            other: 'T3BasePoint',

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where the frames and the centers are numerically equal (as
        :py:meth:`T3Frame.allclose`, on each). Whether two base points are the same point, in any frame, is
        ``x.to_t3().allclose(y.to_t3())``."""
        match_types(T3BasePoint.allclose, locals())
        n = len(self.stack_shape)
        return (self.frame.allclose(other.frame, rtol=rtol, atol=atol)
                & _cores_allclose(self.centers, other.centers, n, rtol, atol))

    @staticmethod
    def augmented(
            x_old: Annotated[
                't3.TuckerTensorTrain',
                Spec(point='X', properties='tied if sharing', limitations='squashed')
            ],  # rank 0: the zero tensor

            tucker_ranks:  Annotated[Sequence[int], Spec(value='(new_n[0],...,new_n[d-1])')],  # the target's
            tt_ranks:      Annotated[Sequence[int], Spec(value='(new_r[0],...,new_r[d])')],    # the target's; 1 at both ends

            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
            seed:     int = ZERO_FRAME_SEED,                                # the keyed seed streams of the completions
    ) -> Annotated[
        'T3BasePoint',
        Spec(point='X', properties='orthonormal frame, minimal ranks if x_old, tied if sharing')
    ]:  # x_old at the hint-free augmented frame
        """``x_old`` at larger ranks, at its hint-free augmented frame: the start of an alignment.

        At a zero-padded rank increase the point ``x_old`` gains zero slots, and its orthonormal frame needs new
        directions there. This frame keeps ``x_old``'s own frame in the leading slots of every store and fills the new
        slots by a data-independent convention: Gaussian seeds from keyed streams, one stream row per slot, completed
        against the old block (so successive starts never reuse a seed). The centers are ``x_old``'s, zero-padded.
        :py:func:`fv_aligned_augmented_frame` then aligns the new slots with a tangent hint; this is its start, and its
        ``max_passes=0`` result.

        ``x_old`` keeps its ranks, minimal or not. Ranks that no manifold has are lowered to the nearest, but not below
        those of ``x_old``, with a warning (:py:func:`~t3toolbox.backend.algebra.ranks.manifold_ranks`). A structurally
        zero ``x_old`` -- any Tucker rank or interior TT rank 0, e.g.
        ``TuckerTensorTrain.zeros(shape, (0,)*d, (1,)+(0,)*(d-1)+(1,))`` -- is the zero tensor, whose frame is empty. The target ranks must contain ``x_old``'s
        structure; one with more rank than its tensor needs may have to be reduced first (``t3svd``). In safe mode, a shared
        ``x_old`` must have tied factors.

        The start is a function of ``x_old``'s frame as represented, slot signs included: another basis of the same
        frame (at a singular-value tie, or a flipped slot sign) gives another, equally valid start. Do not compare
        hint-free starts across representations or BLAS builds; the aligned frames are comparable. See
        :doc:`/aligned_augmented_frame`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> np.random.seed(0)
        >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
        >>> p = bvf.T3BasePoint.augmented(x_old, (3, 4, 3), (1, 3, 3, 1))
        >>> p.frame.down_ranks, bool(p.frame.is_orthogonal()), bool(p.to_t3().allclose(x_old))
        ((3, 4, 3), True, True)
        """
        match_types(T3BasePoint.augmented, locals(), notes=_X_OLD_NOTES)
        old_frame, old_centers = _old_base_point_data(x_old, sharing, 'T3BasePoint.augmented')
        tucker_ranks, tt_ranks = ranks.manifold_ranks(x_old.shape, tucker_ranks, tt_ranks, sharing, 'T3BasePoint.augmented',
                                                      *_t3_ranks(T3Frame(*old_frame).structure[1:5]))
        frame = augmented_frames.fv_augmented_frame(old_frame, tucker_ranks, tt_ranks, sharing=sharing, seed=seed)
        return T3BasePoint(T3Frame(*frame), augmented_frames.fv_augmented_centers(old_centers, frame))

    def at_augmented_frame(
            self: Annotated['T3BasePoint', Spec(point='X')],
            frame: Annotated[
                T3Frame,
                Spec(frame='F'),
                Spec(name='down_tucker_cores', len='d', elm_shape='C+(new_nD[i], N[i])'),
                Spec(name='up_tt_cores',       len='d', elm_shape='C+(new_rL[i], new_nU[i], new_rR[i+1])'),
                Spec(name='left_tt_cores',     len='d', elm_shape='C+(new_rL[i], new_nD[i], new_rL[i+1])'),
                Spec(name='right_tt_cores',    len='d', elm_shape='C+(new_rR[i], new_nD[i], new_rR[i+1])')
            ],  # holds this point's frame in the leading slots of every store
    ) -> Annotated[
        'T3BasePoint',
        Spec(point='X', frame='F', properties='orthonormal frame if frame'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(new_nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(new_rL[i], new_nU[i], new_rR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(new_rL[i], new_nD[i], new_rL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(new_rR[i], new_nD[i], new_rR[i+1])'),
        Spec(name='centers.Vc',              len='d', elm_shape='C+(new_nU[i], N[i])'),
        Spec(name='centers.Hc',              len='d', elm_shape='C+(new_rL[i], new_nD[i], new_rR[i+1])')
    ]:  # the same point at frame
        """This point at an augmented frame of its own: ``frame``, with the centers zero-padded.

        The precondition: ``frame`` holds this point's frame in the leading slots of every store, as
        :py:meth:`augmented` and :py:func:`fv_aligned_augmented_frame` give it from this point's frame, if that is
        orthonormal (:py:meth:`orthonormalized` makes it so).
        The centers then go to the leading slots and zeros elsewhere
        (:py:func:`~t3toolbox.backend.algebra.augmented_frames.fv_augmented_centers`), and the result is the same point. What
        shapes say is checked: the stack and the mode sizes are this point's, and a store narrower than this frame's
        raises ``ValueError``. The leading slots' numbers are not checked; :py:meth:`is_consistent` measures the
        result.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
        >>> old = t3m.MANIFOLD.base_point(x_old)
        >>> hint = t3.TuckerTensorTrain.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1))
        >>> frame, _ = bvf.fv_aligned_augmented_frame(old.frame, (3, 4, 3), (1, 3, 3, 1), hint, t3m.MANIFOLD.project_ambient)
        >>> start = old.at_augmented_frame(frame)
        >>> start.frame.down_ranks, bool(start.is_consistent()), bool(start.to_t3().allclose(x_old))
        ((3, 4, 3), True, True)
        """
        match_types(T3BasePoint.at_augmented_frame, locals())
        return T3BasePoint(frame, augmented_frames.fv_augmented_centers(self.centers, frame.data))


def _pair_of_tuples(pair):   # (V, H) as two tuples; anything else as it is, for the parse to refuse
    if isinstance(pair, (tuple, list)) and len(pair) == 2:
        return tuple(pair[0]), tuple(pair[1])
    return pair


def _validate_at_frame(
        obj:     Union[T3BasePoint, '_CoordinatesAtFrame'],  # a base point, a tangent or a cotangent
        arrays:  str,                                        # its second field: 'centers' or 'coordinates'
) -> None:
    """A base point, a tangent or a cotangent is built: its frame is a ``T3Frame``, and the arrays fill the frame's
    slots, with the stack of the class's pattern. The refusals name the constructor's arguments."""
    if not isinstance(obj.frame, T3Frame):
        swapped = ('; the frame comes first, %s(frame, %s)' % (type(obj).__name__, arrays)
                   if isinstance(getattr(obj, arrays), T3Frame) else '')
        raise TypeError('%s: frame must be a T3Frame; got a %s%s'
                        % (type(obj).__name__, type(obj.frame).__name__, swapped))
    frame, pair = class_pattern(type(obj)).body.patterns
    match_types(type(obj).__name__, frame=(obj.frame.data, frame), **{arrays: (getattr(obj, arrays), pair)})


def _frame_core_shapes(frame: T3Frame) -> Tuple:
    """The shapes of a frame's cores, store by store."""
    return tuple(tuple(tuple(c.shape) for c in family) for family in frame.data)


def _require_equal_frames(frame_a: T3Frame, frame_b: T3Frame, who: str) -> None:
    """``who`` needs two frames of the same core shapes (its parse) to be the same frame: numerically equal cores
    (``safety.frames_equal_or_skip``), checked in safe mode, with an ``is`` fast path."""
    if frame_a is not frame_b and not safety.frames_equal_or_skip(frame_a.data, frame_b.data):
        raise ValueError('%s: the two are at different frames. Coordinates combine at the same frame; run inside '
                         'safety.unsafe() to skip this numerical check.' % who)


def _of_class(
        x,           # a leaf of a tree
        cls:  type,  # what it must be
        who:  str,   # the caller, for the message
):  # x
    """``x``, which must be a ``cls``: a leaf of a tree about to be stacked."""
    if type(x) is not cls:
        raise TypeError('%s stacks %s objects; got a %s' % (who, cls.__name__, type(x).__name__))
    return x


def _flatten_leaves(tree, cls) -> List:
    """The leaves of a nested tuple of objects of class ``cls``, in row-major order."""
    if isinstance(tree, _CoordinatesAtFrame):
        if not isinstance(tree, cls):
            raise TypeError('expected %s leaves, got a %s' % (cls.__name__, type(tree).__name__))
        return [tree]
    out = []
    for sub in tree:
        out.extend(_flatten_leaves(sub, cls))
    return out


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class _CoordinatesAtFrame(common.ExplicitEquality):
    """A frame and coordinates ``(V, H)`` in its slots: the fields and members :py:class:`T3Tangent` and
    :py:class:`T3Cotangent` share (structure, arithmetic, stacks, flattening, persistence). Not public."""
    frame: T3Frame
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]

    def __post_init__(self):
        object.__setattr__(self, 'coordinates', _pair_of_tuples(self.coordinates))
        self.validate()

    def validate(self) -> None:
        """Check the frame, and that the coordinates fill its slots with a stack ``K + C``; raise otherwise."""
        _validate_at_frame(self, 'coordinates')

    @property
    def tucker_coordinates(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='K+C+(nU[i], N[i])')]:
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[Tuple[NDArray, ...], Spec(len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')]:
        return self.coordinates[1]

    @property
    def d(self) -> int:
        return self.frame.d

    @property
    def shape(self) -> Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]:
        return self.frame.shape

    @property
    def frame_stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The frame stack ``C``, the frame's ``stack_shape``."""
        return self.frame.stack_shape

    @ft.cached_property
    def tangent_stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K')]:
        """The stack ``K`` at each frame: the coordinates' leading axes before ``C``."""
        full = self.coordinates[0][0].shape[:-2]
        return full[:len(full) - len(self.frame_stack_shape)]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K+C')]:
        """``K + C``: the shape of a value per stack member, such as ``coordinate_dot``'s."""
        return self.tangent_stack_shape + self.frame_stack_shape

    @ft.cached_property
    def data(self) -> Tuple[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Tuple[NDArray, ...], Spec(name='right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],  # the frame's
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
    ]:
        return self.frame.data, self.coordinates

    def _like(self, coordinates, frame=None):
        return type(self)(self.frame if frame is None else frame, coordinates)

    def to_jax(self) -> '_CoordinatesAtFrame':  # of this class
        """Copy with every array converted to jax."""
        return self._like(tuple(tuple(to_jax(c) for c in fam) for fam in self.coordinates), self.frame.to_jax())

    def to_numpy(self) -> '_CoordinatesAtFrame':  # of this class
        """Copy with every array converted to numpy."""
        return self._like(tuple(tuple(to_numpy(c) for c in fam) for fam in self.coordinates), self.frame.to_numpy())

    def copy(self) -> '_CoordinatesAtFrame':  # of this class
        """Deep copy."""
        return self._like(tuple(tuple(c.copy() for c in fam) for fam in self.coordinates), self.frame.copy())

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.data)

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of the dense tensor (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries: the frame's cores and the coordinates."""
        return self.frame.data_size + sum(int(c.size) for fam in self.coordinates for c in fam)

    def __repr__(self) -> str:
        return (f"{type(self).__name__}(shape={self.shape}, down_ranks={self.frame.down_ranks}, "
                f"left_ranks={self.frame.left_ranks}, tangent_stack={self.tangent_stack_shape}, "
                f"frame_stack={self.frame_stack_shape})")

    # ---- the same frame -------------------------------------------------------------------------------------------
    def _require_class(self, other, who: str) -> None:
        """``TypeError`` unless ``other`` is of this class: a tangent with a tangent, a cotangent with a cotangent."""
        if type(other) is not type(self):
            raise TypeError('%s takes a %s, not a %s' % (who, type(self).__name__, type(other).__name__))

    def _check_same_frame(
            self,
            other:  '_CoordinatesAtFrame',  # of this class, with the letters of self
            who:    str,
    ) -> None:
        """``other`` of this class, with the frame's sizes and the stack ``K + C`` of ``self``, at the same frame
        (:py:func:`_require_equal_frames`)."""
        self._require_class(other, who)
        match_types(_CoordinatesAtFrame._check_same_frame, locals(), who=who)
        _require_equal_frames(self.frame, other.frame, who)

    # ---- arithmetic -----------------------------------------------------------------------------------------------
    def __add__(
            self:  Annotated['_CoordinatesAtFrame', Spec(frame='F')],
            other: Annotated['_CoordinatesAtFrame', Spec(frame='F')],  # of this class
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """The sum; both at the same frame, with the same stack ``K + C``."""
        self._require_class(other, '+')
        match_types(_CoordinatesAtFrame.__add__, locals(), who='+')
        _require_equal_frames(self.frame, other.frame, '+')
        return self._like(cw.corewise_add(self.coordinates, other.coordinates))

    def __sub__(
            self:  Annotated['_CoordinatesAtFrame', Spec(frame='F')],
            other: Annotated['_CoordinatesAtFrame', Spec(frame='F')],  # of this class
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """The difference; both at the same frame, with the same stack ``K + C``."""
        self._require_class(other, '-')
        match_types(_CoordinatesAtFrame.__sub__, locals(), who='-')
        _require_equal_frames(self.frame, other.frame, '-')
        return self._like(cw.corewise_sub(self.coordinates, other.coordinates))

    def __mul__(
            self: Annotated['_CoordinatesAtFrame', Spec(frame='F')],
            s:    Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Times a number, or each vector of the stack times its own: an array ``s`` has the shape ``K + C`` of the whole stack."""
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('v * s takes a number s, or one for each vector of the stack (shape K + C = %s), for a %s v; got %s of shape %s'
                            % (self.stack_shape, type(self).__name__, type(s).__name__, np.shape(s)))
        return self._like(cw.corewise_stack_scale(self.coordinates, s))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self: Annotated['_CoordinatesAtFrame', Spec(frame='F')],
            s:    Annotated[Union[float, NDArray], Spec(shape='() | K+C')],
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Divided by a number, or each vector of the stack by its own, with ``s`` as in ``v * s``."""
        if np.shape(s) not in ((), self.stack_shape):
            raise TypeError('%s / s takes a number s, or one for each vector of the stack (shape K + C = %s); got %s of shape %s'
                            % (type(self).__name__, self.stack_shape, type(s).__name__, np.shape(s)))
        return self._like(cw._divided(self.coordinates, s))

    def __neg__(
            self: Annotated['_CoordinatesAtFrame', Spec(frame='F')],
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        return self * (-1.0)

    # ---- constructors and flattening -----------------------------------------------------------------------------
    @classmethod
    def zeros(
            cls,
            frame:                Annotated[T3Frame, Spec(frame='F')],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Zero coordinates at ``frame``, with a stack ``K`` (numpy or jax as the frame)."""
        match_types(_CoordinatesAtFrame.zeros, locals(), who='%s.zeros' % cls.__name__)
        full_stack = tuple(tangent_stack_shape) + frame.stack_shape
        return cls(frame, fv_operations.fv_coordinates_zeros(frame.coordinate_shapes, full_stack, frame.contains_jax))

    @classmethod
    def zeros_like(
            cls,
            other: Annotated['_CoordinatesAtFrame', Spec(frame='F')],  # a tangent or a cotangent
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Zero coordinates at ``other``'s frame, with its stack ``K``."""
        match_types(_CoordinatesAtFrame.zeros_like, locals(), who='%s.zeros_like' % cls.__name__)
        return cls.zeros(other.frame, other.tangent_stack_shape)

    @classmethod
    def unit(
            cls,
            frame:  Annotated[T3Frame, Spec(frame='F')],
            index:  Tuple[bool, int, Sequence[int]],  # use_tt_coordinate, the site i, the index within the slot
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class, K = ()
        """Coordinates zero except one entry, 1: in the TT slot ``i`` if ``use_tt_coordinate``, else the Tucker
        slot ``i``, at the index within it. Both are counted from 0; one that is out of range raises ``ValueError``, a negative
        one too. The units are the standard basis of the coordinates."""
        match_types(_CoordinatesAtFrame.unit, locals(), who='%s.unit' % cls.__name__)
        return cls(frame, fv_operations.fv_coordinates_unit(frame.coordinate_shapes, index, frame.stack_shape,
                                                           frame.contains_jax))

    def to_vector(self) -> Annotated[NDArray, Spec(shape='(m,)')]:
        """The coordinates flattened to one vector (the frame is not included); :py:meth:`from_vector` inverts it."""
        return t3_conversions.t3_to_vector(self.coordinates)

    @classmethod
    def from_vector(
            cls,
            flat:                 Annotated[NDArray, Spec(shape='(m,)')],  # from to_vector
            frame:                Annotated[T3Frame, Spec(frame='F')],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ) -> Annotated['_CoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Coordinates at ``frame`` from one flat vector; the inverse of :py:meth:`to_vector`. The vector has exactly
        one entry per coordinate; another length raises ``ValueError``."""
        match_types(_CoordinatesAtFrame.from_vector, locals(), who='%s.from_vector' % cls.__name__)
        return cls(frame, fv_operations.fv_coordinates_from_vector(
            flat, frame.coordinate_shapes, stack_shape=tuple(tangent_stack_shape) + frame.stack_shape))

    def save(self, file) -> None:
        """Save the frame and the coordinates to a ``.npz`` file (load with :py:meth:`load`). A file holds one object: a second one saved
        into the same open file hides the first from ``load``."""
        save_core_families(file, self.frame.data + self.coordinates, kind=type(self).__name__)

    @classmethod
    def load(
            cls,
            file,                    # path or file-like (.npz saved by save)
            use_jax: bool = False,
    ) -> '_CoordinatesAtFrame':  # of this class
        """Load what :py:meth:`save` saved; a file saved by another class raises ``ValueError``."""
        f = load_core_families(file, kind=cls.__name__)
        v = cls(T3Frame(f[0], f[1], f[2], f[3]), (f[4], f[5]))
        return v.to_jax() if use_jax else v

    def reverse(
            self,
    ) -> Annotated[
        '_CoordinatesAtFrame',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(mD[i], M[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(sR[i], mD[i], sR[i+1])'),
        Spec(name='coordinates.V',           len='d', elm_shape='K+C+(mU[i], M[i])'),
        Spec(name='coordinates.H',           len='d', elm_shape='K+C+(sL[i], mD[i], sR[i+1])')
    ]:  # of this class; M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """At the reversed frame (:py:meth:`T3Frame.reverse`): ``V`` reversed, ``H`` reversed with each core's bond
        legs exchanged."""
        V, H = self.coordinates
        return self._like((tuple(a.copy() for a in V[::-1]), tt_operations.tt_reverse(H)), self.frame.reverse())

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        '_CoordinatesAtFrame',
        Spec(properties='orthonormal frame if self'),
        Spec(name='frame.down_tucker_cores', len='e', elm_shape='C+(mD[i], M[i])'),
        Spec(name='frame.up_tt_cores',       len='e', elm_shape='C+(sL[i], mU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='e', elm_shape='C+(sL[i], mD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='e', elm_shape='C+(sR[i], mD[i], sR[i+1])'),
        Spec(name='coordinates.V',           len='e', elm_shape='K+C+(mU[i], M[i])'),
        Spec(name='coordinates.H',           len='e', elm_shape='K+C+(sL[i], mD[i], sR[i+1])')
    ]:  # of this class; e sites, start to stop-1; M[i] = N[start+i], and so on
        """The piece at the sites ``start, ..., stop - 1``: the frame's piece (:py:meth:`T3Frame.segment`) and the
        coordinates at those sites. :py:meth:`concatenate` joins pieces."""
        frame, coordinates = tv_operations.tv_segment(self.frame.data, self.coordinates, start, stop)
        return type(self)(T3Frame(*frame), coordinates)

    @classmethod
    def concatenate(
            cls,
            pieces: Sequence,  # objects of this class, in order, one stack K + C
    ) -> '_CoordinatesAtFrame':  # of this class
        """Join pieces end to end: frames and coordinates concatenated (the inverse of :py:meth:`segment`).

        The frames join as in :py:meth:`T3Frame.concatenate`. The gauge is not kept: pieces gauged separately join
        into coordinates that are not gauged."""
        pieces = _require_pieces(pieces, cls, 'v.to_t3tangent() or g.to_t3cotangent()')
        frame, coordinates = tv_operations.tv_concatenate([v.data for v in pieces])
        return cls(T3Frame(*frame), coordinates)

    # ---- stacks ---------------------------------------------------------------------------------------------------
    def sum_tangents(
            self: Annotated['_CoordinatesAtFrame', Spec(frame='F')],
            axis: Union[None, int, Sequence[int]] = None,  # one or several of the axes of K; None: all
    ) -> Annotated[
        '_CoordinatesAtFrame',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])'),
        Spec(name='coordinates.V',           len='d', elm_shape='T+(nU[i], N[i])'),
        Spec(name='coordinates.H',           len='d', elm_shape='T+(rL[i], nD[i], rR[i+1])')
    ]:  # of this class; T: K + C without the summed axes of K
        """The sum over the stack ``K`` (``axis`` indexes within ``K``; default all of it)."""
        return self._like(cw.corewise_stack_sum(self.coordinates, axis, len(self.tangent_stack_shape)))

    def unstack_tangents(self):  # of this class if K = (), else a nested tuple of them
        """Unstack over ``K`` into a nested tuple shaped like ``K``; every leaf holds the same frame object."""
        tree = tv_operations.tv_unstack_tangent_stack(self.frame.data, self.coordinates)
        leaf_structure = ((None,) * self.d, (None,) * self.d)
        return stacking.apply_func_to_leaf_subtrees(tree, lambda vd: self._like(vd), leaf_structure)

    def unstack_frame(self):  # of this class if C = (), else a nested tuple of them
        """Unstack over ``C`` into a nested tuple shaped like ``C``; the leaves are at different frames."""
        paired = tv_operations.tv_unstack_frame_stack(self.frame.data, self.coordinates)
        leaf_structure = (((None,) * self.d,) * 4, ((None,) * self.d, (None,) * self.d))
        return stacking.apply_func_to_leaf_subtrees(
            paired, lambda fv: type(self)(T3Frame(*fv[0]), fv[1]), leaf_structure)

    @classmethod
    def stack_tangents(
            cls,
            tree: Sequence,  # a nested tuple of objects of this class, at one frame
    ) -> '_CoordinatesAtFrame':  # of this class
        """Stack a nested tuple of objects of this class at one frame over a new outer stack ``K``; the inverse of
        :py:meth:`unstack_tangents`. Every leaf must be at the same frame, with the same ``K``."""
        stacking.require_no_empty_branch(tree, '%s.stack_tangents' % cls.__name__)
        leaves = _flatten_leaves(tree, cls)
        first = leaves[0]
        for t in leaves[1:]:
            first._check_same_frame(t, 'stack_tangents')
        data = tv_operations.tv_stack_tangent_stack(
            stacking.apply_func_to_leaf_subtrees(tree, lambda t: t.coordinates, None))
        return cls(first.frame, data)

    @classmethod
    def stack_frame(
            cls,
            tree: Sequence,  # a nested tuple of objects of this class, at different frames
    ) -> '_CoordinatesAtFrame':  # of this class
        """Stack a nested tuple of objects of this class at different frames over the frame stack ``C``; the inverse of
        :py:meth:`unstack_frame`. The leaves share the structure and the stack ``K``."""
        stacking.require_no_empty_branch(tree, '%s.stack_frame' % cls.__name__)
        leaves = _flatten_leaves(tree, cls)
        v0 = leaves[0]
        for t in leaves[1:]:
            if t.frame.structure != v0.frame.structure or t.tangent_stack_shape != v0.tangent_stack_shape:
                raise ValueError('stack_frame: every leaf must have the same frame structure and the same stack K')
        frame_data, data = tv_operations.tv_stack_frame_stack(
            stacking.apply_func_to_leaf_subtrees(tree, lambda t: (t.frame.data, t.coordinates), None))
        return cls(T3Frame(*frame_data), data)


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class T3Tangent(_CoordinatesAtFrame):
    """A tangent vector: a frame and coordinates ``(V, H)`` in its slots. Its tensor is the sum of the ``2d`` slot
    networks, one per TT slot ``H[i]`` and one per Tucker slot ``V[i]``::

        v  =   sum over i of 1 ------ L0 ... L(i-1) -- (Hi) -- R(i+1) ... R(d-1) ------ 1
                                      |        |        |        |          |
                                      D0     D(i-1)     Di     D(i+1)     D(d-1)
                                      |        |        |        |          |

             + sum over i of 1 ------ L0 ... L(i-1) --- Ui --- R(i+1) ... R(d-1) ------ 1
                                      |        |        |        |          |
                                      D0     D(i-1)    (Vi)    D(i+1)     D(d-1)
                                      |        |        |        |          |

    The cores and legs are those of :py:class:`T3Frame`. Fields: ``frame``, a :py:class:`T3Frame` with stack ``C``;
    ``coordinates = (V, H)``, ``V[i]: K + C + (nU[i], N[i])``, ``H[i]: K + C + (rL[i], nD[i], rR[i+1])``, where ``K``
    is a stack of vectors at each frame (:py:attr:`tangent_stack_shape`, often empty).

    Any arrays of these shapes are the coordinates of a vector. Two arrays give the same vector when they differ by
    a gauge direction; :py:meth:`gauged` gives the representative that satisfies the gauge conditions
    (:py:attr:`gauge_residual`), on which the bare :py:meth:`coordinate_dot` is the inner product of the tensors. The
    metric is the geometry's (:py:meth:`~t3toolbox.manifold.ManifoldGeometry.inner`,
    :py:meth:`~t3toolbox.manifold.ManifoldGeometry.norm`), which gauges first. Two tangents combine
    (``+``, ``-``, :py:meth:`coordinate_dot`, :py:meth:`stack_tangents`) when their frames are the same frame:
    numerically equal cores, checked in safe mode; different core shapes raise in every mode. A tangent does not
    carry its base point. A covector at a frame is a :py:class:`T3Cotangent`.

    The tensors of all coordinates at one frame form a linear space, the span of the frame, and a "tangent" is a vector of
    it. Where the frame is that of a T3 ``x`` of minimal ranks, the span is the tangent space at ``x`` of the manifold of
    T3s with those ranks. At other frames (an augmented frame, a frame at the zero tensor, cores given by hand) it need not
    be the tangent space of any manifold; the operations are those of the linear space either way
    (:doc:`/tangent_space_dimension`, :py:meth:`T3Frame.tangent_space_dimension`,
    :py:meth:`T3Frame.has_tangent_space_ranks`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> v = t3m.MANIFOLD.randn(x.frame, entrywise=True)     # any coordinates: a vector, not gauged
    >>> print(v.shape, v.tangent_stack_shape, bool(v.is_gauged()))
    (10, 11, 12) () False
    >>> w = v.gauged()                                       # the same vector, gauged
    >>> print(bool(np.allclose(w.to_dense(), v.to_dense())), bool(w.is_gauged()))
    True True
    >>> print(bool(np.isclose(t3m.MANIFOLD.norm(v), np.linalg.norm(v.to_dense()))))
    True
    """
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', space='X', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', space='X', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]

    # ---- the tensor -----------------------------------------------------------------------------------------------
    def to_t3(
            self,
    ) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(nD[i]+nU[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(rL[i]+rR[i], nD[i]+nU[i], rL[i+1]+rR[i+1])')
    ]:
        """The vector's tensor as a Tucker tensor train of doubled ranks, with stack ``K + C``. Close it with
        :py:meth:`to_t3_boundaries`.

        With the Tucker cores left out it is a chain with one form of core at every site, whose bonds have two blocks, the varied core
        ``H`` not yet passed and passed::

            [L0, H0] [L1, H1] ... [L(d-1), H(d-1)]
            [ 0, R0] [ 0, R1]     [   0,   R(d-1)]

        The boundary legs have the two blocks as well: the frame's left leg ``rL[0]`` is the first block on the left, and its right
        leg ``rR[d]`` the second block on the right. So where ``a`` and ``b`` close the vector, ``(a, 0)`` and ``(0, b)`` close
        this T3. The other two blocks are for the message of a neighbouring piece, whose core may be the varied one: closed with
        ``(a, a')`` and ``(b', b)``, the T3 is ``a V b + a' (R0 ... R(d-1)) b + a (L0 ... L(d-1)) b'``, with ``V`` the vector's tensor.
        Ones on both blocks, the default of the T3's own ``to_dense``, is therefore not the vector's tensor; where that is all that is
        wanted, :py:meth:`to_dense` of the vector gives it. See :doc:`/boundary_legs`.

        Cut at a bond, it leaves the T3s of the two pieces of the vector: ``v.to_t3().segment(i, j)`` is ``v.segment(i, j).to_t3()``.

        The blocks are those of the frame and of the coordinates as they are. Where these differ much in size, a T3-SVD or an orthogonalized
        ``norm`` of the result loses digits: about ``eps |v|`` for a large vector and ``eps / |v|`` for a small one, relative to the result.
        ``MANIFOLD.norm`` and ``MANIFOLD.retract`` do not.

        The tensor ``x + v`` is ``(x.as_tangent() + v).to_t3()``, with ``x`` the base point, closed the same way. For a T3 with the
        legs of ``x``: :py:meth:`to_t3_fixed_environment`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> v = t3m.MANIFOLD.randn(x.frame)
        >>> z = v.to_t3()
        >>> print(z.tucker_ranks, z.tt_ranks)
        (4, 6, 4) (2, 4, 4, 2)
        >>> print(bool(np.allclose(z.to_dense(*v.to_t3_boundaries()), v.to_dense())))
        True
        >>> y = (x.as_tangent() + v).to_t3().squash_tails(*v.to_t3_boundaries())       # x + v, with legs of size 1
        >>> print(y.tt_ranks, bool(np.allclose(y.to_dense(), x.to_t3().to_dense() + v.to_dense())))
        (1, 4, 4, 1) True
        """
        return t3.TuckerTensorTrain(*tv_operations.tv_to_t3(self.frame.data, self.coordinates))

    def to_t3_fixed_environment(
            self,
    ) -> Annotated[
        't3.TuckerTensorTrain',
        Spec(name='tucker_cores', len='d', elm_shape='K+C+(nD[i]+nU[i], N[i])'),
        Spec(name='tt_cores',     len='d', elm_shape='K+C+(q[i], nD[i]+nU[i], q[i+1])')
    ]:  # q[i] = rL[i] + rR[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]
        """The vector's tensor as a T3, with the environment held fixed: it has the boundary legs of the point ``x``, and is the T3 to add to ``x``.

        It is :py:meth:`to_t3` with ``[I, 0]`` contracted into the left leg and ``[0; I]`` into the right one, so what closes ``x``
        closes it. :py:meth:`to_t3` has a second block on each leg, for the message of a neighbouring piece (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 1))              # a left leg of size 2
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
        >>> dX = v.to_t3_fixed_environment()
        >>> print(dX.tt_ranks)
        (2, 4, 4, 1)
        >>> a = np.array([3.0, 4.0])
        >>> bool(np.allclose((x + dX).to_dense(a), x.to_dense(a) + v.to_dense(a)))
        True
        """
        return t3.TuckerTensorTrain(*t3_operations.t3_fixed_environment(
            tv_operations.tv_to_t3(self.frame.data, self.coordinates), self.frame.left_ranks[0], self.frame.right_ranks[-1]))

    def to_t3_boundaries(
            self,
            left_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]
            ] = 'ones',
    ) -> Tuple[
        Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(rL[0],) if left_open]+(rL[0]+rR[0],)')],   # (a, 0); open: (I, 0)
        Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(rR[d],) if right_open]+(rL[d]+rR[d],)')],  # (0, b); open: (0, I)
    ]:
        """What closes :py:meth:`to_t3`, where ``left_boundary`` and ``right_boundary``, ``a`` and ``b``, close the vector: ``(a, 0)``
        and ``(0, b)``. With no arguments they are ones on the vector's own legs and zeros on the other blocks.

        ``'open'`` gives a matrix, ``(I, 0)`` or ``(0, I)``. Its row ``k`` closes the T3 where slot ``k`` of the vector's leg is meant, so it
        joins the T3 to something that stands on that leg (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 1))              # a left leg of size 2
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame)
        >>> a = np.array([3.0, 4.0])
        >>> left, right = v.to_t3_boundaries(a)
        >>> print(left, right)
        [3. 4. 0. 0.] [0. 1.]
        >>> bool(np.allclose(v.to_t3().to_dense(left, right), v.to_dense(a)))
        True
        """
        match_types(T3Tangent.to_t3_boundaries, locals())
        return tv_operations.tv_to_t3_boundaries(self.frame.data, self.coordinates, left_boundary, right_boundary)

    def to_dense(
            self,
            left_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')]:
        """The vector's dense tensor: the sum of the ``2d`` slot networks.

        Its boundary legs are the frame's ``rL[0]`` and ``rR[d]``, closed or kept as for
        :py:meth:`TuckerTensorTrain.to_dense <t3toolbox.tucker_tensor_train.TuckerTensorTrain.to_dense>`: an open leg is
        an axis, the left leg before the modes and the right leg after (:doc:`/boundary_legs`). A closing vector is one
        for all, ``(r,)``, or one per base point, ``C + (r,)``: the tangents ``K`` at a point share its environment.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = t3m.MANIFOLD.base_point(x).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> V = v.to_dense(left_boundary='open', right_boundary='open')
        >>> print(V.shape, v.to_dense().shape)
        (2, 5, 6, 7, 3) (5, 6, 7)
        >>> bool(np.allclose(v.to_dense(), V.sum(axis=(0, -1))))      # closed with ones
        True
        """
        match_types(T3Tangent.to_dense, locals())
        return tv_operations.tv_to_dense(self.frame.data, self.coordinates, left_boundary, right_boundary)

    # ---- the gauge ------------------------------------------------------------------------------------------------
    def gauged(
            self: Annotated['T3Tangent', Spec(frame='F', properties='orthonormal frame')],
    ) -> Annotated['T3Tangent', Spec(frame='F', properties='gauged')]:
        """The same vector in gauged coordinates (the oblique projection along the gauge directions).

        Needs an orthonormal frame, checked in safe mode.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> g = v.gauged()
        >>> print(type(g).__name__, g.frame is v.frame, float(g.gauge_residual()) < 1e-12, float(v.gauge_residual()) > 0.1)
        T3Tangent True True True
        >>> bool(np.allclose(g.to_dense(), v.to_dense()))       # the same vector
        True
        """
        match_types(T3Tangent.gauged, locals())
        safety.check_numerical_properties(T3Tangent.gauged, locals())
        return T3Tangent(self.frame, tv_operations.tv_oblique_gauge_projection(
            self.frame.data, self.coordinates, who='T3Tangent.gauged'))

    def gauge_residual(
            self,
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The largest violation of the gauge conditions relative to the coordinates' norm, per vector.

        The gauge conditions, at an orthonormal frame:

        - ``einsum('...ia,...ja->...ij', D[i], V[i]) = 0`` for every ``i``;
        - ``einsum('...abi,...abj->...ij', L[i], H[i]) = 0`` for ``i = 0, ..., d-2``.

        A zero vector is gauged. See :doc:`/frame_variations`.
        """
        match_types(T3Tangent.gauge_residual, locals())
        return tv_operations.tv_gauge_residual(self.frame.data, self.coordinates,
                                               who='T3Tangent.gauge_residual')

    def is_gauged(
            self,
            atol:            Optional[float] = None,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per vector, where :py:meth:`gauge_residual` is at most ``atol``.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        match_types(T3Tangent.is_gauged, locals())
        if atol is None:
            atol = safety.comparison_rtol(self.data)
        return self.gauge_residual() <= atol

    # ---- coordinates ----------------------------------------------------------------------------------------------
    def coordinate_dot(
            self:  Annotated['T3Tangent', Spec(frame='F')],
            other: Annotated['T3Tangent', Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare dot of the two coordinate arrays, per vector; both at the same frame.

        At an orthonormal frame it is the inner product of the tensors when both are gauged; the metric is
        :py:meth:`~t3toolbox.manifold.ManifoldGeometry.inner`, which gauges first."""
        match_types(T3Tangent.coordinate_dot, locals())
        safety.check_numerical_properties(T3Tangent.coordinate_dot, locals())
        return cw.corewise_stack_dot(self.coordinates, other.coordinates, len(self.stack_shape))

    def coordinate_norm(self) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare norm of the coordinates, per vector (the tensor's norm when gauged at an orthonormal frame)."""
        return cw.corewise_stack_norm(self.coordinates, len(self.stack_shape))

    def normalized(
            self: Annotated['T3Tangent', Spec(frame='F', properties='orthonormal frame')],
    ) -> Annotated['T3Tangent', Spec(frame='F', properties='gauged if self')]:
        """Each vector scaled to norm 1: divided by the norm of its tensor, the coordinate norm of its gauged
        coordinates (as :py:meth:`~t3toolbox.manifold.ManifoldGeometry.norm`). Needs
        an orthonormal frame, checked in safe mode."""
        match_types(T3Tangent.normalized, locals())
        safety.check_numerical_properties(T3Tangent.normalized, locals())
        norm = cw.corewise_stack_norm(tv_operations.tv_oblique_gauge_projection(
            self.frame.data, self.coordinates, who='T3Tangent.normalized'),
            len(self.stack_shape))
        return T3Tangent(self.frame, cw._divided(self.coordinates, norm))

    def allclose(
            self:  Annotated['T3Tangent', Spec(frame='F', properties='orthonormal frame')],
            other: Annotated['T3Tangent', Spec(frame='F')],

            rtol:            Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:            float = 0.0,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per vector, where the two are the same vector: ``||v - w|| <= atol + rtol * max(||v||, ||w||)``,
        the norms of the tensors.

        Both at the same frame, which must be orthonormal (checked in safe mode): the coordinates are gauged
        before they are compared, so two coordinate arrays that differ by a gauge direction are close.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> print(bool(v.allclose(v.gauged())))
        True
        """
        match_types(T3Tangent.allclose, locals())
        safety.check_numerical_properties(T3Tangent.allclose, locals())
        a = T3Tangent(self.frame, tv_operations.tv_oblique_gauge_projection(
            self.frame.data, self.coordinates, who='T3Tangent.allclose'))
        b = T3Tangent(self.frame, tv_operations.tv_oblique_gauge_projection(
            self.frame.data, other.coordinates, who='T3Tangent.allclose'))
        if rtol is None:
            rtol = safety.comparison_rtol(a.coordinates, b.coordinates)
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax((a.coordinates, b.coordinates)))
        return (a - b).coordinate_norm() <= atol + rtol * xnp.maximum(a.coordinate_norm(), b.coordinate_norm())

    def orthonormalized(
            self,
    ) -> Annotated[
        'T3Tangent',
        Spec(properties='orthonormal frame, squashed if self'),
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(mD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(qL[i], mU[i], qR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(qL[i], mD[i], qL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(qR[i], mD[i], qR[i+1])'),
        Spec(name='coordinates.V',           space='X', len='d', elm_shape='K+C+(mU[i], N[i])'),
        Spec(name='coordinates.H',           space='X', len='d', elm_shape='K+C+(qL[i], mD[i], qR[i+1])')
    ]:  # (mD, mU, qL, qR) = self.frame.orthonormal_ranks()
        """The same vector at the orthonormalized frame (:py:meth:`T3Frame.orthonormalized`): its coordinates are taken along,
        and its tensor does not change. They are not gauged in general (:py:meth:`gauged`). A covector is not taken along:
        orthonormalize the frame first, and make the vectors and covectors at the new one.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (3, 2, 2, 1))
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame).squash_tails()    # the frame is no longer orthonormal
        >>> w = v.orthonormalized()
        >>> print(np.allclose(w.to_dense(), v.to_dense()), np.isclose(t3m.MANIFOLD.norm(w), np.linalg.norm(v.to_dense())))
        True True
        """
        match_types(T3Tangent.orthonormalized, locals())
        frame, coordinates = fv_operations.fv_orthonormalized(self.frame.data, self.coordinates)
        return T3Tangent(T3Frame(*frame), coordinates)

    def squash_tails(
            self,
            left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'T3Tangent',
        Spec(name='frame.down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])'),
        Spec(name='frame.up_tt_cores',       len='d', elm_shape='C+(sL[i], nU[i], sR[i+1])'),
        Spec(name='frame.left_tt_cores',     len='d', elm_shape='C+(sL[i], nD[i], sL[i+1])'),
        Spec(name='frame.right_tt_cores',    len='d', elm_shape='C+(sR[i], nD[i], sR[i+1])'),
        Spec(name='coordinates.V',           space='X', len='d', elm_shape='K+C+(nU[i], N[i])'),
        Spec(name='coordinates.H',           space='X', len='d', elm_shape='K+C+(sL[i], nD[i], sR[i+1])')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end, sR[d] = 1 at a closed right end
        """The vector at the squashed frame (:py:meth:`T3Frame.squash_tails`), with ``H[0]`` and ``H[d-1]`` closed
        alike: the same closed tensor, ``v.squash_tails(a, b).to_dense() == v.to_dense(a, b)``.

        A vector closes the frame, so it is one per frame (shape ``(r,)`` or ``C + (r,)``), shared by the stack
        ``K``. The squashed frame is not orthonormal on a leg wider than 1 and the coordinates are not gauged there; to
        come back to an orthonormal frame at the closed point, transport the squashed vector to that point's frame
        (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (2, 2, 2, 3))
        >>> frame = t3m.MANIFOLD.base_point(x).frame
        >>> v = t3m.MANIFOLD.randn(frame)
        >>> a, b = np.random.randn(2), np.random.randn(3)
        >>> w = v.squash_tails(a, b)
        >>> print(w.tt_coordinates[0].shape, w.tt_coordinates[-1].shape)    # the legs closed: size 1
        (1, 2, 2) (2, 2, 1)
        >>> bool(np.allclose(w.to_dense(), v.to_dense(a, b)))
        True
        """
        match_types(T3Tangent.squash_tails, locals())
        frame, coordinates = tv_operations.tv_squash_tails(self.frame.data, self.coordinates, left_boundary,
                                                           right_boundary)
        return T3Tangent(T3Frame(*frame), coordinates)

    # ---- sampling -------------------------------------------------------------------------------------------------
    def probe(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[
        Tuple[NDArray, ...], Spec(name='z', space='P⊗V_i*', len='d', elm_shape='F+W+K+C+[(rL[0],)]+(N[i],)+[(rR[d],)]')
    ]:
        """Probe the vector's tensor: contract it with ``ww`` in every mode but one, for each mode (``J v``).

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``'open'``): an open leg is an axis of the result, the left one before the value's own axes
        and the right one after. See :doc:`/boundary_legs`.

        The tangent twin of :py:meth:`.TuckerTensorTrain.probe`. The output is stacked ``W + K + C``: the probe stack
        ``W`` of ``ww`` outermost, then ``K``, then ``C``. The adjoint is :py:meth:`T3Frame.probe_transpose`.

        Raises ``TypeError`` if ``ww`` is not a tuple or list of ``d`` arrays, and ``ValueError`` if they are
        inconsistent with each other or with the shape.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, tangent_stack_shape=(3,), entrywise=True)     # K = (3,)
        >>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]
        >>> zz = v.probe(ww)
        >>> print(zz[0].shape)             # W + K + C + (N0,)
        (2, 3, 10)
        >>> ref = np.einsum('kijl,wj,wl->wki', v.to_dense(), ww[1], ww[2])     # dense, mode 0 left free
        >>> print(bool(np.allclose(zz[0], ref)))
        True
        """
        s = match_types(T3Tangent.probe, locals(), given={'F': packing._box(order, 'T3Tangent.probe')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'T3Tangent.probe')
        return probing.tv_probe(self.frame.data, self.coordinates, ww, order=order,
                                incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)

    def apply(
            self,
            ww: Annotated[Sequence[NDArray], Spec(space='P⊗V_i', len='d', elm_shape='F_in[i]+W+(N[i],)')],  # input jets

            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')]:
        """Contract the vector's tensor with ``ww`` in every mode (``J v``); stacked ``W + K + C``.

        The tangent twin of :py:meth:`.TuckerTensorTrain.apply`; the adjoint is :py:meth:`T3Frame.apply_transpose`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> ww = [np.random.randn(N) for N in (10, 11, 12)]
        >>> bool(np.isclose(v.apply(ww), np.einsum('ijk,i,j,k->', v.to_dense(), *ww)))
        True
        """
        s = match_types(T3Tangent.apply, locals(), given={'F': packing._box(order, 'T3Tangent.apply')},
                        notes=packing._notes('ragged', None, ww=ww))
        packing._require_jet_slots(s['F_in'], 'ww', 'T3Tangent.apply')
        return apply.tv_apply(self.frame.data, self.coordinates, ww, order=order,
                              incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)

    def entries(
            self,
            index: Annotated[
                Sequence[Union[NDArray, numbers.Integral]],
                Spec(space='index^d', tags='int', len='d', elm_shape='W')
            ],  # one W exactly (not broadcast)

            incoming_left: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL[0],) | W+C+(rL[0],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot
            incoming_right: Union[
                Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR[d],) | W+C+(rR[d],)')], BoundaryMessage
            ] = 'ones',  # reads of a message: plain, dot

            compiled: bool = True,  # the call on jax arrays as one program, or operation by operation; elsewhere no change
    ) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+K+C+[(rL[0],)]+[(rR[d],)]')]:
        """Entries of the vector's tensor at ``index`` (numpy's multi-index), without forming it; stacked
        ``W + K + C``. The tangent twin of :py:meth:`.TuckerTensorTrain.entries`; the adjoint is
        :py:meth:`T3Frame.entries_transpose`.

        ``compiled``: the call on jax arrays as one program, or operation by operation; no effect on numpy, inside a
        caller's trace or under ``jax.disable_jit()`` (:doc:`/sampling_variables`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> bool(np.isclose(v.entries((3, 5, 7)), v.to_dense()[3, 5, 7]))
        True
        """
        match_types(T3Tangent.entries, locals(), notes=packing._notes('ragged', None, index=index))
        return entries.tv_entries(self.frame.data, self.coordinates, index,
                                  incoming_left=incoming_left, incoming_right=incoming_right, compiled=compiled)

    # ---- augmented frames --------------------------------------------------------------------------------------------
    def align_augmented(
            self: Annotated['T3Tangent', Spec(properties='tied if sharing', limitations='squashed, K=()')],  # tied: of its frame only, one down
                                                                                                             #   core for a group
            old_tucker_ranks:  Annotated[Sequence[int], Spec(value='(old_n[0],...,old_n[d-1])')],  # the zero tensor: (0,)*d
            old_tt_ranks:      Annotated[Sequence[int], Spec(value='(old_r[0],...,old_r[d])')],    # the zero tensor: (1, 0, ..., 0, 1)

            tucker_ranks:  Optional[Annotated[Sequence[int], Spec(value='(new_n[0],...,new_n[d-1])')]] = None,  # output; None =
                                                                                                                #   the frame's own
            tt_ranks:      Optional[Annotated[Sequence[int], Spec(value='(new_r[0],...,new_r[d])')]] = None,    # output; None =
                                                                                                                #   the frame's own

            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
            update:   Collection[str] = ('D', 'U', 'L', 'R'),               # store letters, any order: 'D' down,
                                                                            #   'U' up, 'L' left, 'R' right; the rest
                                                                            #   transported

            old_up_ranks:     Optional[Annotated[Sequence[int], Spec(value='(old_nU[0],...,old_nU[d-1])')]] = None,  # of old blocks that are
            old_right_ranks:  Optional[Annotated[Sequence[int], Spec(value='(old_rR[0],...,old_rR[d])')]] = None,    #   not the frame of a T3
    ) -> Tuple[
        Annotated[
            'T3Frame',
            Spec(properties='orthonormal frame, tied if sharing'),
            Spec(name='down_tucker_cores', len='d', elm_shape='C+(new_nD[i], N[i])'),
            Spec(name='up_tt_cores',       len='d', elm_shape='C+(new_rL[i], new_nU[i], new_rR[i+1])'),
            Spec(name='left_tt_cores',     len='d', elm_shape='C+(new_rL[i], new_nD[i], new_rL[i+1])'),
            Spec(name='right_tt_cores',    len='d', elm_shape='C+(new_rR[i], new_nD[i], new_rR[i+1])')
        ],  # the aligned frame, at the output ranks
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ]:
        """One alignment step of this tangent's augmented frame: every new slot replaced by this tangent's leading new
        directions, the old blocks (``old_*_ranks``) held fixed.

        The frame must be an augmented frame of a point at the old ranks (e.g. the frame of :py:meth:`T3BasePoint.augmented`):
        the old vectors of each core have no part in the new slots beside them (not checked). It need not be orthonormal, nor
        its vectors independent: the step first takes the tangent to an orthonormal frame, as :py:meth:`orthonormalized`
        does, and the new frame is orthonormal. The space of the old blocks, which are a frame of their
        own, is contained in the space of the new frame, and an orthonormal old block stays as it is, up to rounding. With
        ``sharing``, the frame's down cores must be equal within each group (checked in safe mode).

        The old blocks are taken to have the ranks of the frame of a T3 of the old ranks. For those of another frame ``f``, give all
        four: ``f.down_ranks`` and ``f.left_ranks`` as the old Tucker and TT ranks, ``old_up_ranks=f.up_ranks`` and
        ``old_right_ranks=f.right_ranks``. Limitation: the boundary legs have size 1. Under it the two end cores, ``left[d-1]``
        and ``right[0]``, come out as those of the old blocks, as unit vectors, and what they had in the new slots is not kept:
        they enter no tangent, so this one has no better direction for them.

        :py:func:`fv_aligned_augmented_frame` loops this step. The coordinates may be gauged or not:
        every representative of a tangent gives the same subspaces. The movement measures how far the new slots turned (0 at a
        fixed point). ``update`` restricts the step to some stores, transporting the others (``('D', 'L')`` /
        ``('U', 'R')`` are the two colours of the loop); output ranks below the frame's truncate. The old point's
        centers at the result are ``fv_augmented_centers`` of its centers
        (:py:func:`~t3toolbox.backend.algebra.augmented_frames.fv_augmented_centers`). See :doc:`/aligned_augmented_frame`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.tangent_vectors as bvf
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
        >>> F = bvf.T3BasePoint.augmented(x_old, (3, 4, 3), (1, 3, 3, 1)).frame
        >>> v = t3m.MANIFOLD.project_ambient(F, t3.TuckerTensorTrain.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1)))
        >>> F1, movement = v.align_augmented((2, 2, 2), (1, 2, 2, 1))
        >>> F1.down_ranks, bool(F1.is_orthogonal()), float(movement) > 0
        ((3, 4, 3), True, True)
        """
        match_types(T3Tangent.align_augmented, locals())
        if sharing is not None:                                 # of a tangent the property is about more: its coordinates too
            safety._require_tied(self.frame, sharing, 'T3Tangent.align_augmented', 'the frame')
        if (old_up_ranks is None) != (old_right_ranks is None):
            raise ValueError('T3Tangent.align_augmented: give both old_up_ranks and old_right_ranks, or neither')
        old_stores = (ranks.compute_orthogonal_representation_ranks(self.shape, old_tucker_ranks, old_tt_ranks) if old_up_ranks is None else
                      tuple(tuple(k) for k in (old_tucker_ranks, old_up_ranks, old_tt_ranks, old_right_ranks)))
        if tucker_ranks is not None and tt_ranks is not None:
            tucker_ranks, tt_ranks = ranks.manifold_ranks(self.shape, tucker_ranks, tt_ranks, sharing, 'T3Tangent.align_augmented',
                                                          *_t3_ranks(old_stores))
        frame, coordinates = fv_operations.fv_orthonormalized(self.frame.data, self.coordinates, old_stores)
        frame, movement = augmented_frames.tv_align_augmented_frame(
            frame, coordinates, old_tucker_ranks, old_tt_ranks, tucker_ranks, tt_ranks,
            sharing=sharing, update=update, old_up_ranks=old_up_ranks, old_right_ranks=old_right_ranks)
        return T3Frame(*frame), movement



@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class T3Cotangent(_CoordinatesAtFrame):
    """A covector at a frame: coordinates ``γ = (V, H)`` in the frame's slots.

    It is the linear functional on the tangent vectors at that frame (:py:meth:`pair`)::

        v  ↦  γ · (the gauged coordinates of v)

    The slots are :py:class:`T3Frame`'s::

        γ  =  ( V0, ..., V(d-1) ;  H0, ..., H(d-1) )      V[i]: K + C + (nU[i], N[i])
                                                           H[i]: K + C + (rL[i], nD[i], rR[i+1])

    with a stack ``K`` of covectors at each frame. Any arrays of these shapes are the coordinates of a covector; two
    arrays give the same covector when they differ by something orthogonal to the gauged coordinates. The Riesz map
    (:py:meth:`~t3toolbox.manifold.ManifoldGeometry.riesz`) turns a covector into the vector it represents. The transposes of the sampling maps return
    covectors (:py:meth:`T3Frame.probe_transpose`), whose coordinates annihilate the gauge directions, so for them
    the bare :py:meth:`coordinate_dot` with any representative of ``v`` is :py:meth:`pair`.

    A covector has no tensor of its own: it has no ``to_t3``, ``to_dense`` or ``gauged``. Arithmetic, stacks and
    constructors are those of :py:class:`T3Tangent`, and two cotangents combine when their frames are the same.

    The tangent vectors at a frame form a linear space, the span of the frame, and a "cotangent" is a linear functional on
    it. Where the frame is that of a T3 ``x`` of minimal ranks, the span is the tangent space at ``x`` of the manifold of
    T3s with those ranks. At other frames it need not be the tangent space of any manifold; the operations are those of the
    linear space either way (:py:class:`T3Tangent`, :doc:`/tangent_space_dimension`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
    >>> g = bvf.T3Cotangent(frame, t3m.MANIFOLD.randn(frame, entrywise=True).coordinates)   # white noise, read as a covector
    >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)                 # a vector, not gauged
    >>> bool(np.isclose(g.pair(v), g.coordinate_dot(v.gauged())))
    True
    >>> bool(np.isclose(g.pair(v), t3m.MANIFOLD.inner(t3m.MANIFOLD.riesz(g), v)))   # the Riesz image represents g
    True
    """
    coordinates: Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='V', space='X*', len='d', elm_shape='K+C+(nU[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='H', space='X*', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
    ]

    def pair(
            self: Annotated['T3Cotangent', Spec(frame='F', properties='orthonormal frame')],
            v:    Annotated[T3Tangent, Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The covector applied to the vector ``v``: ``v`` gauged, then the coordinate dot. Both at the same frame,
        which must be orthonormal (checked in safe mode).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
        >>> ww = [np.random.randn(4, N) for N in (5, 6, 7)]
        >>> c = np.random.randn(4, 2)                           # W + K
        >>> g = frame.apply_transpose(ww, c)                    # two covectors, v -> sum over w of c[w] v(ww[w])
        >>> v = t3m.MANIFOLD.randn(frame, (2,), entrywise=True) # two vectors, not gauged
        >>> print(type(g).__name__, g.pair(v).shape)            # one value per pair
        T3Cotangent (2,)
        >>> bool(np.allclose(g.pair(v), np.sum(v.apply(ww) * c, axis=0)))   # v.apply(ww): W + K
        True
        """
        match_types(T3Cotangent.pair, locals())
        safety.check_numerical_properties(T3Cotangent.pair, locals())
        gauged = tv_operations.tv_oblique_gauge_projection(self.frame.data, v.coordinates, who='T3Cotangent.pair')
        return cw.corewise_stack_dot(self.coordinates, gauged, len(self.stack_shape))

    def coordinate_dot(
            self: Annotated['T3Cotangent', Spec(frame='F')],
            v:    Annotated[T3Tangent, Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare dot of the coordinates with ``v``'s, per vector; equal to :py:meth:`pair` when ``v`` is gauged
        or the covector came from a transpose."""
        match_types(T3Cotangent.coordinate_dot, locals())
        safety.check_numerical_properties(T3Cotangent.coordinate_dot, locals())
        return cw.corewise_stack_dot(self.coordinates, v.coordinates, len(self.stack_shape))

    def allclose(
            self:  Annotated['T3Cotangent', Spec(frame='F', properties='orthonormal frame')],
            other: Annotated['T3Cotangent', Spec(frame='F')],

            rtol:            Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:            float = 0.0,
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per covector, where the two are the same covector: their Riesz images are close as vectors
        (``||Π(g - h)|| <= atol + rtol * max(||Π g||, ||Π h||)``). Both at the same frame, which must be
        orthonormal (checked in safe mode)."""
        match_types(T3Cotangent.allclose, locals())
        safety.check_numerical_properties(T3Cotangent.allclose, locals())
        a = tv_operations.tv_orthogonal_gauge_projection(self.frame.data, self.coordinates, who='T3Cotangent.allclose')
        b = tv_operations.tv_orthogonal_gauge_projection(self.frame.data, other.coordinates, who='T3Cotangent.allclose')
        if rtol is None:
            rtol = safety.comparison_rtol(a, b)
        n = len(self.stack_shape)
        xnp, _, _ = common.get_backend(False, common.tree_contains_jax((a, b)))
        dn = cw.corewise_stack_norm(cw.corewise_sub(a, b), n)
        return dn <= atol + rtol * xnp.maximum(cw.corewise_stack_norm(a, n), cw.corewise_stack_norm(b, n))


def t3_orthogonal_representations(
        x: Annotated[t3.TuckerTensorTrain, Spec(point='X', properties='orthogonal(tt[d-1]) if already_left_orthogonal')],
        already_left_orthogonal:  bool = False,  # x's TT cores are left-orthogonal and its Tucker cores orthonormal
) -> Annotated[T3BasePoint, Spec(point='X', properties='orthonormal frame')]:  # x at an orthonormal frame
    '''``x`` with an orthonormal frame at it: the frame and ``x``'s centers.

    Computed by sweeps: the Tucker cores down, a left sweep, a right sweep, then the up cores. Every core of the
    frame is orthonormal (:py:meth:`T3Frame.is_orthogonal`), and every center alone in its slot of the networks of
    :py:class:`T3Frame` is ``x`` (:py:meth:`T3BasePoint.is_consistent`). The frame depends on how ``x`` is
    represented, but not on a positive scale: ``2 x`` has the same frame as ``x``. At boundary size 1, ``-x`` has the
    frame with the two end cores ``L[d-1]``, ``R[0]`` negated; an end core at a wider leg comes from an SVD,
    and there ``-x`` gives the same core.

    The boundary legs are kept: it is a frame of the tensor with its legs (:doc:`/boundary_legs`). ``already_left_orthogonal=True``
    skips the left sweep and keeps the input's Tucker basis, for a T3-SVD result (:py:func:`t3svd_orthogonal_representations`). Safe mode checks that ``x``
    is left-orthogonal (:py:meth:`~t3toolbox.tucker_tensor_train.TuckerTensorTrain.is_left_orthogonal`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1), stack_shape=(2, 3))
    >>> p = bvf.t3_orthogonal_representations(x)
    >>> print(p.frame.is_orthogonal().all(), p.is_consistent().all(), p.stack_shape)
    True True (2, 3)
    >>> print(bool(p.to_t3().allclose(x).all()))
    True

    The left chain is ``x / ||x||``:

    >>> L_chain = t3.TuckerTensorTrain(p.frame.down_tucker_cores, p.frame.left_tt_cores)
    >>> print(bool(np.allclose(L_chain.to_dense() * x.norm()[..., None, None, None], x.to_dense())))
    True

    A wide left leg is kept:

    >>> y = t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (3, 3, 2, 1))
    >>> q = bvf.t3_orthogonal_representations(y)
    >>> print(q.frame.left_ranks, bool(q.frame.is_orthogonal().all()))
    (3, 3, 2, 1) True
    >>> print(bool(np.allclose(q.to_t3().to_dense(left_boundary='open'), y.to_dense(left_boundary='open'))))
    True
    '''
    match_types(t3_orthogonal_representations, locals())
    safety.check_numerical_properties(t3_orthogonal_representations, locals())
    frame, centers = fv_conversions.t3_orthogonal_representations(
        x.data, already_left_orthogonal=already_left_orthogonal,
    )
    return T3BasePoint(T3Frame(*frame), centers)


def t3svd_orthogonal_representations(
        x:               't3.TuckerTensorTrain',
        **t3svd_kwargs,  # passed to TuckerTensorTrain.t3svd (max_*_ranks, rtol, atol, sharing, ...)
) -> Tuple[
    Annotated[
        T3BasePoint,
        Spec(properties='orthonormal frame')
    ],  # the T3-SVD of x at an orthonormal frame in the T3-SVD's gauge (its Tucker basis the singular one)
    Annotated[Tuple[NDArray, ...], Spec(name='ss_tucker', len='d',   elm_shape='C+(m[i],)')],
    Annotated[Tuple[NDArray, ...], Spec(name='ss_tt',     len='d+1', elm_shape='C+(k[i],)')],
]:  # the singular values, as t3svd returns them; m and k the ranks of the T3-SVD
    '''The T3-SVD of ``x`` at an orthonormal frame whose Tucker basis is the singular basis, with the singular values.

    ``x.t3svd(**t3svd_kwargs)``, then :py:func:`t3_orthogonal_representations`
    with ``already_left_orthogonal=True``. The flag matters: a T3-SVD result is left-orthogonal, and the default sweep
    would re-SVD its orthonormal Tucker factors, whose spectrum is degenerate, and return a Tucker basis rotated by an
    arbitrary orthogonal matrix. Weighing coordinates by singular values (:doc:`/weighting`) means something only in the
    singular basis.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (3, 3, 3), (1, 3, 3, 1))
    >>> p, ss_tucker, ss_tt = bvf.t3svd_orthogonal_representations(x)
    >>> xs, _, _ = x.t3svd()
    >>> print(all(np.allclose(D, B) for D, B in zip(p.frame.down_tucker_cores, xs.tucker_cores)))  # same gauge
    True
    '''
    match_types(t3svd_orthogonal_representations, locals())
    xs, tucker_svals, tt_svals = x.t3svd(**t3svd_kwargs)
    p = t3_orthogonal_representations(xs, already_left_orthogonal=True)
    return p, tuple(tucker_svals), tuple(tt_svals)


if jax_available:
    import jax

    # jax pytrees: the arrays are the leaves (the frame of a base point, tangent or cotangent is a node), no aux. A
    # tangent that crosses a jit boundary does not recompile when its frame changes; the same-frame guard is
    # numerical and skips under a trace.
    jax.tree_util.register_pytree_node(
        T3Frame,
        lambda x: (x.data, None),
        lambda aux_data, children: T3Frame(*children),
    )
    for _cls in (T3BasePoint, T3Tangent, T3Cotangent):
        jax.tree_util.register_pytree_node(
            _cls,
            lambda x: ((x.frame, x.centers if isinstance(x, T3BasePoint) else x.coordinates), None),
            (lambda cls: lambda aux_data, children: cls(children[0], children[1]))(_cls),
        )


# --------------------------------------------------------------------------------------------------
# The aligned augmented frame (frontend twins of backend.algebra.augmented_frames)
# --------------------------------------------------------------------------------------------------
def _structurally_zero(
        tucker_ranks:  Annotated[Sequence[int], Spec(len='d')],
        tt_ranks:      Annotated[Sequence[int], Spec(len='d+1')],
) -> bool:
    """Any Tucker rank or interior TT rank 0: the zero tensor."""
    return any(int(n) == 0 for n in tucker_ranks) or any(int(r) == 0 for r in tt_ranks[1:-1])


def _t3_ranks(
        stores: Tuple[
            Annotated[Tuple[int, ...], Spec(name='down',  value='(nD[0],...,nD[d-1])')],
            Annotated[Tuple[int, ...], Spec(name='up',    value='(nU[0],...,nU[d-1])')],
            Annotated[Tuple[int, ...], Spec(name='left',  value='(rL[0],...,rL[d])')],
            Annotated[Tuple[int, ...], Spec(name='right', value='(rR[0],...,rR[d])')],
        ],
) -> Tuple[Annotated[Tuple[int, ...], Spec(name='tucker', len='d')], Annotated[Tuple[int, ...], Spec(name='tt', len='d+1')]]:
    """The least ranks of a T3 whose frame can hold a frame of these ranks: at each edge the larger of its two. At the frame of a T3 they are those of the T3."""
    down, up, left, right = stores
    return tuple(map(max, down, up)), left[:1] + tuple(map(max, left[1:-1], right[1:-1])) + right[-1:]


# A uniform old point: the way out, beside its refusal.
_X_OLD_NOTES = {'x_old': 'A UniformTuckerTensorTrain becomes a TuckerTensorTrain with x_old.to_t3().'}


def _old_base_point_data(
        x_old:    't3.TuckerTensorTrain',
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],
        who:      str,
) -> Tuple[
    Tuple[
        Annotated[Tuple[NDArray, ...], Spec(name='down_tucker_cores', len='d', elm_shape='C+(nD[i], N[i])')],
        Annotated[Tuple[NDArray, ...], Spec(name='up_tt_cores',       len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='left_tt_cores',     len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
        Annotated[Tuple[NDArray, ...], Spec(name='right_tt_cores',    len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
    ],  # the frame's; the empty frame for a structurally zero x_old
    Optional[
        Tuple[
            Annotated[Tuple[NDArray, ...], Spec(name='Vc', len='d', elm_shape='C+(nU[i], N[i])')],
            Annotated[Tuple[NDArray, ...], Spec(name='Hc', len='d', elm_shape='C+(rL[i], nD[i], rR[i+1])')],
        ]
    ],  # the centers; None for a structurally zero x_old
]:
    """The old point at its frame, at its own ranks: checked, orthogonalized."""
    if not isinstance(x_old, t3.TuckerTensorTrain):
        hint = ' (convert a UniformTuckerTensorTrain with .to_t3())' if hasattr(x_old, 'to_t3') else ''
        raise TypeError('%s: x_old must be a TuckerTensorTrain, got %s%s' % (who, type(x_old).__name__, hint))
    if _structurally_zero(x_old.tucker_ranks, x_old.tt_ranks):
        return augmented_frames.fv_empty_frame(x_old.shape, x_old.stack_shape,
                                            use_jax=common.tree_contains_jax(x_old.data)), None
    if sharing is not None and safety.checks_active(*x_old.data[0]):
        safety.require(bool(np.all(x_old.has_shared_tucker_factors(sharing))),
                       '%s: x_old does not have tied Tucker factors under sharing=%r (share it first: '
                       'x_old.share(sharing))' % (who, tuple(sharing)))
    return t3_orthogonal_representations(x_old).data


def fv_aligned_augmented_frame(
        old_frame: Annotated[
            T3Frame,
            Spec(properties='tied if sharing'),
            Spec(name='down_tucker_cores', len='d', elm_shape='(old_nD[i], N[i])'),
            Spec(name='up_tt_cores',       len='d', elm_shape='(old_rL[i], old_nU[i], old_rR[i+1])'),
            Spec(name='left_tt_cores',     len='d', elm_shape='(old_rL[i], old_nD[i], old_rL[i+1])'),
            Spec(name='right_tt_cores',    len='d', elm_shape='(old_rR[i], old_nD[i], old_rR[i+1])')
        ],  # of the old point, orthonormal or not. Of any ranks. Limitations: no stack, and legs of size 1
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1
        hint:          Any,                                                        # opaque: handed to `project` unread
        project:       Callable,                                                   # project(frame, hint) -> a T3Tangent at
                                                                                   #   frame, e.g. MANIFOLD.project_ambient

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared

        oversampling:        int   = ALIGN_OVERSAMPLING,          # the backend's named defaults
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                       # jax inputs: a memoized jitted step in the host loop
) -> Tuple[
    Annotated[
        T3Frame,
        Spec(properties='orthonormal frame, tied if sharing'),
        Spec(name='down_tucker_cores', len='d', elm_shape='(nD[i], N[i])'),
        Spec(name='up_tt_cores',       len='d', elm_shape='(rL[i], nU[i], rR[i+1])'),
        Spec(name='left_tt_cores',     len='d', elm_shape='(rL[i], nD[i], rL[i+1])'),
        Spec(name='right_tt_cores',    len='d', elm_shape='(rR[i], nD[i], rR[i+1])')
    ],  # the aligned augmented frame at the target ranks, (nD, nU, rL, rR) = compute_orthogonal_representation_ranks(N, n, r)
    Tuple[float, ...],  # the movement of each pass
]:
    """An orthonormal frame at larger ranks whose space contains that of the old frame, and whose new directions are aligned
    with a hint: the frontend twin of :py:func:`~t3toolbox.backend.algebra.augmented_frames.fv_aligned_augmented_frame`.

    **Purpose.** At a zero-padded rank increase the old point gains zero slots, and its orthonormal frame needs new
    directions in every rank store (the four families of frame cores; see :doc:`/frame_variations`, "Four rank
    stores"). Any completion represents the same point, but the tangent space -- and so the first Newton step from it --
    depends on the choice. This function biases the completion toward a HINT: a tensor whose tangent projection should
    be as large as possible. ``fitting.augmented_start`` uses the misfit gradient as the hint; here the hint is yours.
    The user guide is :doc:`/aligned_augmented_frame`.

    **Method.** A fixed-point iteration on projections. It starts from the hint-free augmented frame
    (:py:meth:`T3BasePoint.augmented`). Each pass projects the hint onto the current frame's tangent space and, at every
    store, replaces the new slots by the leading new directions of that projection's content there, given the other
    stores' current completions, with the old slots held fixed (:py:meth:`T3Tangent.align_augmented` is one pass). The
    schedule:

    - ``oversampled_passes`` passes at the target ranks plus ``oversampling``;
    - one truncating pass to the target;
    - then two-colour pairs: a ``('D', 'L')`` pass (the down and left stores) and a ``('U', 'R')`` pass (the up and
      right stores), the other colour transported. A simultaneous update can cycle with period 2, which the pairs avoid.

    The loop stops after a pair whose two movements are both below ``tol``, or at ``max_passes`` in all. The movement
    of a pass is how far the new slots turned: the largest, over the stores, of ``‖g_old − P⁺P⁺ᵀ g_old‖_F``.

    **What the fixed point satisfies.** At a fixed point, every store's completion spans the leading new directions of
    its own content, given the other stores' completions, so one more pass moves nothing. The completions are then a
    stationary point of the captured hint energy ``‖Π_{T(F)} hint‖²`` (proved for matrices, measured on T3s) but
    generally not a maximum of it: rotating one store's completion alone never lowers that energy and generically raises
    it at second order. In measurements on small trees, they are a strict local maximum of the cone merit, one of many.
    Updating any single store alone moves nothing either; the first example shows both. The cone merit is the share of
    the hint's normal part that the new directions represent on one side of every edge; its best value does not depend
    on which side. See the math note ``docs/padded_frame_cone.pdf``.

    **Properties.**

    - **No global guarantee.** The merit has many strict local maxima in the measurements (an excursion across several
      edges is captured only when every edge it crosses is aligned with it), and the one reached depends on the start
      and the schedule.
      Oversampling sees such excursions through each edge and usually helps (see the second example).
    - **Representation dependence.** The hint-free start is a function of the old frame AS REPRESENTED, slot signs
      included: its Gaussian seeds do not flip with a slot's sign, and bases chosen differently at singular-value
      ties (a ``t3svd`` output, a shared point) give different starts. Different BLAS builds can therefore give
      different hint-free starts. The aligned output does not have this dependence, up to ``tol``.
    - **Uninformative hints.** Where the hint has no content at an edge (its projection there has rank below the new
      slots), the remaining directions are an arbitrary valid completion.
    - **The old frame's space is kept**: every tangent at the old frame is a tangent at the new one. In the old slots is
      :py:meth:`T3Frame.orthonormalized` of the old frame, which is the old frame itself, up to rounding, if that is
      orthonormal. The old point at the new frame then has its centers zero-padded (:py:meth:`T3BasePoint.at_augmented_frame`);
      from a frame that is not orthonormal, take the point's :py:meth:`T3BasePoint.orthonormalized` there.

    **Parameters.**

    - ``old_frame``: the frame of the old point (``MANIFOLD.base_point(x_old).frame``; the empty frame ``fv_empty_frame``
      for the zero tensor). It need not be orthonormal, and may have any ranks, with the left and the right ones
      different, or the up and the down ones. Ranks above its :py:meth:`T3Frame.orthonormal_ranks` are lowered to those
      first; each must then be at most that of the frame of a T3 of the target ranks at the same place, ``ValueError``
      otherwise. Limitation: its boundary legs have size 1. With ``sharing``, its down cores must be equal within each group (checked in safe mode). No stack: the loop stops on a
      tolerance, so each element needs its own number of passes; align the elements one at a time.
    - ``hint`` and ``project``: each pass calls ``project(frame, hint)`` at its frame, a :py:class:`T3Frame`, for a
      :py:class:`T3Tangent` there: ONE fixed tensor projected at each frame. For a ``TuckerTensorTrain`` or a dense
      hint, ``MANIFOLD.project_ambient``.
    - ``oversampling`` and ``oversampled_passes``: passes at wider working ranks before the truncation. The phase is
      skipped when the working ranks give the target's stores.
    - ``max_passes``: the cap, the truncating pass included. ``0`` returns the hint-free start.
    - ``tol``: the pair stop. The default ``0.05`` is a coarse alignment; with a small ``tol`` the cap is often the
      effective stop.
    - ``alternate``: the two-colour switch. ``False`` runs simultaneous all-store passes, stopping on one movement.
    - ``seed``: the hint-free start's seed streams.
    - ``use_jit``: see the gotchas.
    - Returns ``(frame, movements)``: the aligned frame and one movement per pass run. When the target adds nothing to
      the old structure, the frame is the old one, made orthonormal, and there are no passes.

    **Gotchas.**

    - **Eager jax is expensive.** On jax arrays without ``use_jit``, every new structure compiles hundreds of
      operations one by one: about 22 s for the first step at d = 4, and 8,000–9,500 process memory mappings per
      alignment. A rank continuation that aligns eagerly at every level can reach Linux's ``vm.max_map_count`` after
      about seven levels and abort inside XLA. With jax inputs, pass ``use_jit=True``: each step becomes a memoized
      jitted program, two to four per level. numpy inputs need nothing.
    - ``max_passes`` counts the truncating pass. The stop is tested on pairs only, never on the truncating pass; with
      ``alternate=False``, on every pass from the truncating one on.
    - A NaN movement never stops the loop.

    Examples
    --------
    Align an augmented frame with a hint, and check what the fixed point satisfies:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.tangent_vectors as bvf
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> shape, old, target = (5, 6, 5, 6), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((3, 4, 4, 3), (1, 3, 4, 3, 1))
    >>> x_old = t3.TuckerTensorTrain.randn(shape, *old)
    >>> hint = t3.TuckerTensorTrain.randn(shape, (5, 6, 5, 6), (1, 5, 25, 6, 1))
    >>> captured = lambda F: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(F, hint)))   # ‖Π_T(F) hint‖
    >>> old_frame = t3m.MANIFOLD.base_point(x_old).frame
    >>> F, movements = bvf.fv_aligned_augmented_frame(old_frame, *target, hint, t3m.MANIFOLD.project_ambient,
    ...                                            tol=1e-10, max_passes=300)
    >>> F.down_ranks, len(movements) < 300                        # stopped on tol, not on the cap
    ((3, 4, 4, 3), True)

    One more pass moves nothing, and neither does a pass updating any one store alone (``align_augmented`` is one pass;
    the stores not in ``update`` are transported): each completion already spans the leading directions of its
    content.

    >>> tangent = t3m.MANIFOLD.project_ambient(F, hint)
    >>> bool(float(tangent.align_augmented(*old)[1]) < 1e-8)
    True
    >>> [bool(float(tangent.align_augmented(*old, update=(store,))[1]) < 1e-8) for store in ('D', 'U', 'L', 'R')]
    [True, True, True, True]

    The aligned frame's tangent space holds far more of the hint than the hint-free start's:

    >>> captured(F) > 2 * captured(bvf.T3BasePoint.augmented(x_old, *target).frame)
    True

    Oversampling helps at an equal (small) number of passes. Here, on a d = 5 point and a low-rank hint, two passes with
    the first one oversampled capture well over 1.2 times what two passes at the target ranks capture (the margin
    held for every start seed tried):

    >>> np.random.seed(0)
    >>> y_old = t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5,) * 5, (2,) * 5, (1, 2, 2, 2, 2, 1))).frame
    >>> y_hint = t3.TuckerTensorTrain.randn((5,) * 5, (4,) * 5, (1, 4, 6, 6, 4, 1))
    >>> y_target = ((3,) * 5, (1, 3, 3, 3, 3, 1))
    >>> y_captured = lambda F: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(F, y_hint)))
    >>> align = lambda p: bvf.fv_aligned_augmented_frame(y_old, *y_target, y_hint, t3m.MANIFOLD.project_ambient,
    ...                                               oversampling=p, max_passes=2, tol=0.0)[0]
    >>> y_captured(align(5)) > 1.2 * y_captured(align(0))
    True
    """
    match_types(fv_aligned_augmented_frame, locals())
    safety.check_numerical_properties(fv_aligned_augmented_frame, locals())
    old_frame = (old_frame.to_numpy() if use_jit else old_frame).orthonormalized()    # under use_jit on the host: its small steps
                                                                                      #   would each be compiled
    tucker_ranks, tt_ranks = ranks.manifold_ranks(old_frame.shape, tucker_ranks, tt_ranks, sharing, 'fv_aligned_augmented_frame',
                                                  *_t3_ranks(old_frame.structure[1:5]))
    frame, movements = augmented_frames.fv_aligned_augmented_frame(
        old_frame.data, tucker_ranks, tt_ranks, hint, lambda F, z: project(T3Frame(*F), z).coordinates,
        sharing=sharing, oversampling=oversampling, oversampled_passes=oversampled_passes, max_passes=max_passes,
        tol=tol, alternate=alternate, seed=seed, use_jit=use_jit)
    return T3Frame(*frame), movements
