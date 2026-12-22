# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The uniform objects at a frame: ``UT3Frame``, ``UT3BasePoint``, ``UT3Tangent``, ``UT3Cotangent``.

The uniform twins of :py:mod:`t3toolbox.tangent_vectors`: the same objects, each store of cores padded into one
supercore with a leading site axis, and host boolean masks marking the real entries. The masks live on the frame;
coordinates and centers are bare supercores read through the frame's masks. The geometries that act on these objects
are those of :py:mod:`t3toolbox.manifold`, which serve both layers.
"""
import math
import numbers
import numpy as np
from typing import Annotated, Any, Callable, Collection, Dict, List, Literal, Optional, Sequence, Tuple, Union
import t3toolbox.safety as safety_mod
import functools as ft
from dataclasses import dataclass

import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.ufv_masking as masking
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.algebra.utv_operations as utv_operations
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.utv_sampling as utv_sampling
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.augmented_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                             ALIGN_TOL, ALIGN_ALTERNATE)
import t3toolbox.backend.base.common as common
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, TypeMatch, match_types


__all__ = [
    'UT3Frame',
    'UT3BasePoint',
    'UT3Tangent',
    'UT3Cotangent',
    'ut3_orthogonal_representations',
    'ut3svd_orthogonal_representations',
    'UT3FrameWeights',
    'ufv_aligned_augmented_frame',
]


@dataclass(frozen=True, eq=False)  # eq=False -> the mixin's VALUE-based __hash__/__eq__ stand
class UT3FrameMasks(common.ValueHashedMasks):
    """The static rank structure of a :py:class:`UT3Frame`: its four boolean edge masks.

    Slot ``j`` of an edge is real iff its mask is ``True`` there. The real slots are often a prefix, but need not be: in an augmented
    frame's block layout they are gappy. Held as a separate object so it can ride as jax ``aux_data``; hash/eq are **value-based** (the
    :py:class:`~t3toolbox.backend.base.common.ValueHashedMasks` mixin) so a rebuilt-but-identical frame is the *same*
    jit cache key (no per-iteration recompile when the orthogonal frame is rebuilt in an optimization loop). The
    plain-layer :py:class:`~t3toolbox.uniform_tucker_tensor_train.UT3Masks` pattern; see
    ``docs/contributor/uniform_pytree_composition.md``. (The physical ``shape`` is a separate static int tuple on
    :py:class:`UT3Frame` -- not a mask, and value-hashable.)
    """
    down_mask:         Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')]
    up_mask:           Annotated[NDArray, Spec(tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')]
    frame_left_mask:   Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')]
    frame_right_mask:  Annotated[NDArray, Spec(tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')]

    def __post_init__(self):
        # Defensive READ-ONLY copies: the value key is cached on this frozen holder, so an aliased
        # writeable caller array mutated in place would leave a stale jit cache key.
        for _f in ('down_mask', 'up_mask', 'frame_left_mask', 'frame_right_mask'):
            _m = np.array(getattr(self, _f), copy=True)
            _m.setflags(write=False)
            object.__setattr__(self, _f, _m)

    @property
    def data(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ]:
        """The four raw rank-mask arrays, ``(down_mask, up_mask, frame_left_mask, frame_right_mask)``."""
        return self.down_mask, self.up_mask, self.frame_left_mask, self.frame_right_mask


def _frame_of(
        frame_data: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
) -> 'UT3Frame':
    """A uniform frame object from its data."""
    D, U, L, R, shape, masks = frame_data
    return UT3Frame(D, U, L, R, tuple(shape), UT3FrameMasks(*masks))


def _supercores_allclose(
        a:        Tuple[NDArray, ...],  # supercores, each (d,)+stack+core, the padding zeroed
        b:        Tuple[NDArray, ...],  # the same shapes
        n_stack:  int,
        rtol:     Optional[float],
        atol:     Optional[float],
) -> Annotated[NDArray, Spec(tags='bool', shape='stack')]:
    """Norm-based closeness of two tuples of masked supercores, per stack element."""
    if rtol is None:
        rtol = safety_mod.comparison_rtol(a + b)
    atol = 0.0 if atol is None else atol
    xnp, _, _ = common.get_backend(True, common.tree_contains_jax(a + b))
    sq = lambda u, v: cw.corewise_stack_dot(u, v, 1 + n_stack).sum(axis=0)   # (d,)+stack+core -> stack
    diff = cw.corewise_sub(a, b)
    return sq(diff, diff) ** 0.5 <= atol + rtol * xnp.maximum(sq(a, a), sq(b, b)) ** 0.5


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3Frame(common.ExplicitEquality):
    """A uniform frame: the four stores of :py:class:`~t3toolbox.tangent_vectors.T3Frame`, each padded into one
    supercore with a leading site axis, with the static mode sizes ``shape`` and four host boolean masks.

    Store by store, slice ``i`` of the leading axis is the core at site ``i``, padded to common widths::

        down_tucker_supercore   (d,) + C + (nD, N)          D[i]: real on  down[i]  x  shape[i]
        up_tt_supercore         (d,) + C + (rL, nU, rR)     U[i]: real on  left[i]  x  up[i]    x  right[i+1]
        left_tt_supercore       (d,) + C + (rL, nD, rL)     L[i]: real on  left[i]  x  down[i]  x  left[i+1]
        right_tt_supercore      (d,) + C + (rR, nD, rR)     R[i]: real on  right[i] x  down[i]  x  right[i+1]

    where ``down``, ``up`` (``d`` rows) and ``left``, ``right`` (``d + 1`` rows, one per bond) are the masks of
    :py:class:`UT3FrameMasks`, and ``shape[i]`` marks the first ``shape[i]`` of the ``N`` mode slots. An entry is
    real where the mask of every leg is ``True``; the rest is padding, whose values are don't-care. One padded slice,
    ``L[i]`` seen along its two bond legs, each ``rL = 4`` slots wide (its mode leg is masked by ``down[i]`` the same
    way)::

                          left[i+1]:   T   T   F   T
                                     +---------------
            left[i]:   T             | r   r   .   r          r  a real entry
                       F             | .   .   .   .          .  padding
                       T             | r   r   .   r
                       T             | r   r   .   r

    A mask need not be a prefix, as here, and the masks may differ across the stack ``C``, so the ranks of a stack
    may vary. The tensors a frame defines, its orthonormality (of every core, the end cores ``L[d-1]`` and ``R[0]``
    included) and its slots are those of the ragged frame, element by element: the slots ``V[i]: (nU, N)`` and
    ``H[i]: (rL, nD, rR)``, real on ``up[i] x shape[i]`` and ``left[i] x down[i] x right[i+1]``. At each end the two
    bases may differ in size: ``left[0]`` and ``right[d]`` are the tensor's boundary legs, ``right[0]`` and
    ``left[d]`` the end cores' outer legs (:doc:`/boundary_legs`). The point with its frame is a
    :py:class:`UT3BasePoint`; ``to_t3frame`` and ``from_t3frame`` convert to and from the ragged layer.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_tangent_vectors as ubv
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> frame = ubv.ut3_orthogonal_representations(x).frame
    >>> print(frame.left_tt_supercore.shape, frame.left_ranks.tolist())     # (d,) + (rL, nD, rL); a rank per bond
    (3, 2, 4, 2) [1, 2, 2, 1]
    >>> print(frame.coordinate_shapes, bool(frame.is_orthogonal()))         # the padded slots (V, H)
    ((3, 4, 12), (3, 2, 4, 2)) True
    """
    down_tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')]
    up_tt_supercore:        Annotated[NDArray, Spec(shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')]
    left_tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')]
    right_tt_supercore:     Annotated[NDArray, Spec(shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')]
    shape:                  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')]  # the real mode sizes, for all the stack
    masks:                  UT3FrameMasks                                                # static rank structure: four masks

    @ft.cached_property
    def data(self) -> Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ]:
        return (
            self.down_tucker_supercore, self.up_tt_supercore,
            self.left_tt_supercore, self.right_tt_supercore,
            self.shape, self.masks.data,
        )

    @ft.cached_property
    def d(self) -> int:
        return self.down_tucker_supercore.shape[0]

    @ft.cached_property
    def N(self) -> int:
        return self.down_tucker_supercore.shape[-1]

    @ft.cached_property
    def nD(self) -> int:
        return self.down_tucker_supercore.shape[-2]

    @ft.cached_property
    def nU(self) -> int:
        return self.up_tt_supercore.shape[-2]

    @ft.cached_property
    def rL(self) -> int:
        return self.left_tt_supercore.shape[-1]

    @ft.cached_property
    def rR(self) -> int:
        return self.right_tt_supercore.shape[-1]

    @ft.cached_property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='C')]:
        """The frame stack ``C``: a batch of frames, on every supercore after the site axis."""
        return self.down_tucker_supercore.shape[1:-2]

    @ft.cached_property
    def uniform_structure(self) -> Tuple[
        int, int, int, int, int, int, Annotated[Tuple[int, ...], Spec(name='stack_shape', value='C')]
    ]:  # d and the padded widths N, nD, nU, rL, rR, then the stack
        return self.d, self.N, self.nD, self.nU, self.rL, self.rR, self.stack_shape

    @ft.cached_property
    def coordinate_shapes(self) -> Tuple[
        Tuple[int, int, int],       # the Tucker slots' supercore: d, then the padded widths nU and N
        Tuple[int, int, int, int],  # the TT slots' supercore:     d, then the padded widths rL, nD and rR
    ]:
        """The padded shapes of the coordinate supercores ``(V, H)`` at this frame, without the stack."""
        return (self.d, self.nU, self.N), (self.d, self.rL, self.nD, self.rR)

    @ft.cached_property
    def down_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.down_mask.sum(axis=-1)

    @ft.cached_property
    def up_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')]:
        return self.masks.up_mask.sum(axis=-1)

    @ft.cached_property
    def left_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')]:
        return self.masks.frame_left_mask.sum(axis=-1)

    @ft.cached_property
    def right_ranks(self) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')]:
        return self.masks.frame_right_mask.sum(axis=-1)

    @ft.cached_property
    def structure(self) -> Tuple[
        Annotated[Tuple[int, ...], Spec(name='shape',       value='(N[0],...,N[d-1])')],
        Annotated[NDArray, Spec(name='down_ranks',  tags='HOST int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='up_ranks',    tags='HOST int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='left_ranks',  tags='HOST int', shape='(d+1,)+C')],
        Annotated[NDArray, Spec(name='right_ranks', tags='HOST int', shape='(d+1,)+C')],
        Annotated[Tuple[int, ...], Spec(name='stack_shape', value='C')],
    ]:
        return (
            self.shape, self.down_ranks, self.up_ranks,
            self.left_ranks, self.right_ranks,
            self.stack_shape,
        )

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of a tensor at this frame (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored supercore entries, the padding included."""
        return sum(int(sc.size) for sc in self.supercores)

    def apply_masks(self) -> 'UT3Frame':
        """The same frame with its padding set to zero."""
        down_sc, up_sc, left_sc, right_sc = masking.ufv_apply_frame_masks(self.data)
        return UT3Frame(
            down_sc, up_sc, left_sc, right_sc,
            self.shape, self.masks,
        )

    # ------------------------------------------------------------- validity checkers (per stack element)
    @ft.cached_property
    def orthogonality_residual(self) -> Annotated[NDArray, Spec(shape='C')]:
        """The largest deviation of the real entries from orthonormal, per stack element (cached): the ragged
        :py:attr:`~t3toolbox.tangent_vectors.T3Frame.orthogonality_residual`, element by element
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_frame_orthogonality_residual`)."""
        return ufv_operations.ufv_frame_orthogonality_residual(self.data)

    def is_orthogonal(self, atol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where the frame is orthonormal to within ``atol``: the checks of
        :py:meth:`T3Frame.is_orthogonal <t3toolbox.tangent_vectors.T3Frame.is_orthogonal>`, on the real
        entries. Reduce with ``.all()`` for one verdict.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        if atol is None:
            atol = safety_mod.comparison_rtol(self.data)
        return self.orthogonality_residual <= atol

    def minimal_ranks(
            self,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Tuple[
        Annotated[NDArray, Spec(name='tucker ranks', tags='HOST int', shape='(d,)+C')],
        Annotated[NDArray, Spec(name='tt ranks',     tags='HOST int', shape='(d+1,)+C')],
    ]:
        """Structural minimal ranks ``(min_tucker_ranks, min_tt_ranks)`` for this frame's shape and ranks, per stack
        element (the ranks may vary across the stack). Host integers. The boundary arguments are those of
        :py:meth:`T3Frame.minimal_ranks <t3toolbox.tangent_vectors.T3Frame.minimal_ranks>`."""
        s = match_types(UT3Frame.minimal_ranks, locals())
        _require_legs_open_or_size_one('UT3Frame.minimal_ranks', s, self)
        return ranks.compute_minimal_ranks(self.shape, self.down_ranks, bvf._tensor_tt_ranks(self),
                                           left_boundary=left_boundary, right_boundary=right_boundary)

    def has_minimal_ranks(
            self,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, if the frame's ranks are structurally minimal: ``left == right`` (not compared at
        an open boundary bond), ``down == up``, and those ranks minimal for the shape (:py:meth:`minimal_ranks`,
        with the boundary arguments). Integer arithmetic on the masks; minimal rank is a precondition of no
        operation."""
        s = match_types(UT3Frame.has_minimal_ranks, locals())
        _require_legs_open_or_size_one('UT3Frame.has_minimal_ranks', s, self)
        down, up = np.asarray(self.down_ranks), np.asarray(self.up_ranks)        # (d,)+stack
        left, right = np.asarray(self.left_ranks), np.asarray(self.right_ranks)  # (d+1,)+stack
        mn_tk, mn_tt = self.minimal_ranks(left_boundary, right_boundary)
        first = 1 if left_boundary is None else 0                                # the bonds whose two sizes agree
        last = self.d if right_boundary is None else self.d + 1
        return (np.all(left[first:last] == right[first:last], axis=0) & np.all(down == up, axis=0)
                & np.all(down == np.asarray(mn_tk), axis=0)
                & np.all(bvf._tensor_tt_ranks(self) == np.asarray(mn_tt), axis=0))

    def has_numerically_minimal_ranks(
            self,
            atol:            Optional[float] = None,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, if the frame is orthonormal and its ranks are structurally minimal
        (``is_orthogonal(atol) & has_minimal_ranks(...)``: orthonormal cores have full rank, so no SVD is
        needed).

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        s = match_types(UT3Frame.has_numerically_minimal_ranks, locals())
        if atol is None:
            atol = safety_mod.comparison_rtol(self.data)
        _require_legs_open_or_size_one('UT3Frame.has_numerically_minimal_ranks', s, self)
        return self.is_orthogonal(atol=atol) & self.has_minimal_ranks(left_boundary, right_boundary)

    def tangent_space_dimension(
            self,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Union[int, Annotated[NDArray, Spec(tags='HOST int', shape='C')]]:  # an int where C = ()
        """The dimension of the tangent space at this frame, per stack element: that of the manifold of Tucker
        tensor trains of the frame's shape and ranks, after their reduction to minimal ranks
        (:py:func:`~t3toolbox.backend.algebra.ranks.compute_manifold_dim`). Host integers. The boundary arguments are
        those of :py:meth:`T3Frame.tangent_space_dimension
        <t3toolbox.tangent_vectors.T3Frame.tangent_space_dimension>`."""
        s = match_types(UT3Frame.tangent_space_dimension, locals())
        _require_legs_open_or_size_one('UT3Frame.tangent_space_dimension', s, self)
        down = np.asarray(self.down_ranks)    # (d,)   + C
        left = bvf._tensor_tt_ranks(self)     # (d+1,) + C: the tensors' TT ranks

        def dim_at(idx):  # idx: an index tuple into C
            sel = (slice(None),) + idx
            return ranks.compute_manifold_dim(self.shape, tuple(int(n) for n in down[sel]),
                                              tuple(int(r) for r in left[sel]), left_boundary=left_boundary,
                                              right_boundary=right_boundary)

        if self.stack_shape == ():
            return dim_at(())
        out = np.empty(self.stack_shape, dtype=int)
        for idx in np.ndindex(*self.stack_shape):
            out[idx] = dim_at(idx)
        return out

    def allclose(
            self,
            other: 'UT3Frame',  # of the same padded widths and masks

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where the two frames have numerically equal cores: their real entries, with
        ``||self - other|| <= atol + rtol * max(||self||, ||other||)`` over the four stores. The padding is not
        compared. Frames of other padded shapes, mode sizes or masks raise ``ValueError``. Whether two base points
        are the same point is ``x.to_ut3().allclose(y.to_ut3())``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))
        >>> f = ubv.ut3_orthogonal_representations(x).frame
        >>> print(f.allclose(f.copy()), f.allclose(ubv.ut3_orthogonal_representations(-x).frame))
        True False
        """
        match_types(UT3Frame.allclose, locals())
        a = masking.ufv_apply_frame_masks(self.data)
        b = masking.ufv_apply_frame_masks(other.data)
        return _supercores_allclose(tuple(a), tuple(b), len(self.stack_shape), rtol, atol)

    # ------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3frame(
            frame:  bvf.T3Frame,
            N:      Optional[int] = None,  # padded mode size  (default max(N[i]))
            nD:     Optional[int] = None,  # padded down rank  (default max(nD[i]))
            nU:     Optional[int] = None,  # padded up rank    (default max(nU[i]))
            rL:     Optional[int] = None,  # padded left rank  (default max(rL[i]))
            rR:     Optional[int] = None,  # padded right rank (default max(rR[i]))
    ) -> Annotated['UT3Frame', Spec(properties='orthonormal frame if frame, prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.tangent_vectors.T3Frame` into a uniform frame.

        A ragged frame's ranks are shared across its stack ``C``, so the masks are the same on every stack element.
        A padded size below the object's size raises ``ValueError``."""
        match_types(UT3Frame.from_t3frame, locals())
        c_down, c_up, lc, rc, shape, masks = ufv_conversions.t3frame_to_ut3frame(
            frame.data, N=N, nD=nD, nU=nU, rL=rL, rR=rR)
        return UT3Frame(c_down, c_up, lc, rc, shape, UT3FrameMasks(*masks))

    def to_t3frame(self):  # -> T3Frame, or a nested tuple (shaped like C) of them if stacked
        """The ragged :py:class:`~t3toolbox.tangent_vectors.T3Frame`; stacked, a nested tuple of them shaped
        like ``C`` (the ranks may vary across the stack)."""
        result = ufv_conversions.ut3frame_to_t3frame(self.apply_masks().data)
        return stacking.apply_func_to_leaf_subtrees(
            result,
            lambda c: bvf.T3Frame(*c),
            ((None,) * self.d,) * 4,  # leaf_structure: 4 core-families, each a length-d tuple
        )

    def reverse(
            self,
    ) -> Annotated[
        'UT3Frame',
        Spec(properties='orthonormal frame if self, squashed if self, prefix masks if self'),
        Spec(name='down_tucker_supercore',  shape='(d,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',        shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',      shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',     shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                  value='(M[0],...,M[d-1])'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')
    ]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """The frame of the mode-reversed tensors: the stores reversed, left and right exchanged (masks too)."""
        return _frame_of(ufv_operations.ufv_frame_reverse(self.data))

    def squash_tails(
            self,
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'UT3Frame',
        Spec(properties='prefix masks if self'),
        Spec(name='down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='up_tt_supercore',        shape='(d,)+C+(sL, nU, sR)', real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',      shape='(d,)+C+(sL, nD, sL)', real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',     shape='(d,)+C+(sR, nD, sR)', real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end (its one real slot slot 0), sR[d] likewise
        """The uniform twin of :py:meth:`T3Frame.squash_tails <t3toolbox.tangent_vectors.T3Frame.squash_tails>`.
        A closing vector has the leg's real length and closes its real slots in order, as for a uniform T3; a closed
        leg is left with one real slot, slot 0 (:doc:`/boundary_legs`)."""
        match_types(UT3Frame.squash_tails, locals())
        return _frame_of(ufv_operations.ufv_squash_tails(self.data, left_boundary, right_boundary))

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3Frame',
        Spec(properties='orthonormal frame if self, prefix masks if self'),
        Spec(name='down_tucker_supercore',  shape='(e,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='up_tt_supercore',        shape='(e,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',      shape='(e,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',     shape='(e,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                  len='e'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(e,)+C+(mD,)',   value='mmD'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(e,)+C+(mU,)',   value='mmU'),
        Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(e+1,)+C+(sL,)', value='msL'),
        Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(e+1,)+C+(sR,)', value='msR')
    ]:  # e sites, start to stop-1, at the same padded widths; M[i] = N[start+i], and so on
        """The piece at the sites ``start, ..., stop - 1``, at the same padded widths.

        The uniform twin of :py:meth:`T3Frame.segment <t3toolbox.tangent_vectors.T3Frame.segment>`."""
        return _frame_of(ufv_operations.ufv_segment(self.data, start, stop))

    @staticmethod
    def concatenate(
            frames: Sequence['UT3Frame'],  # pieces in order, one stack C
    ) -> 'UT3Frame':                   # the joined frame, at the largest padded widths
        """Join pieces end to end, padded to common widths.

        The uniform twin of :py:meth:`T3Frame.concatenate <t3toolbox.tangent_vectors.T3Frame.concatenate>`. At
        each seam the left and the right masks must agree slot by slot (``ValueError`` otherwise).

        Examples
        --------
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> frame = ubv.UT3Frame.random_orthogonal((5, 6, 7, 8), (2, 3, 2, 2), (1, 2, 3, 2, 1))
        >>> a, b = frame.segment(0, 2), frame.segment(2)
        >>> joined = ubv.UT3Frame.concatenate([a, b])
        >>> print(joined.left_ranks.tolist(), bool(joined.allclose(frame)))
        [1, 2, 3, 2, 1] True
        """
        frames = bvf._require_pieces(frames, UT3Frame, 'UT3Frame.from_t3frame(frame)')
        return _frame_of(ufv_operations.ufv_concatenate([f.data for f in frames]))

    @staticmethod
    def random_orthogonal(
            shape:         Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
            tucker_ranks:  Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d')]],    # one, per mode, or (d,)+C
            tt_ranks:      Union[int, Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]],  # one, per bond, or (d+1,)+C
            stack_shape:   Annotated[Sequence[int], Spec(value='C')] = (),
            use_jax:       bool = False,
    ) -> Annotated['UT3Frame', Spec(properties='orthonormal frame, prefix masks')]:
        """A random orthonormal frame: the frame of ``UniformTuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks)``.

        Examples
        --------
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> frame = ubv.UT3Frame.random_orthogonal((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
        >>> print(frame.down_ranks.tolist(), bool(frame.is_orthogonal()))
        [2, 3, 2] True
        """
        match_types(UT3Frame.random_orthogonal, locals())
        x = ut3.UniformTuckerTensorTrain.randn(shape, tucker_ranks, tt_ranks,
                                               stack_shape=tuple(stack_shape), use_jax=use_jax)
        return ut3_orthogonal_representations(x, left_boundary=None, right_boundary=None).frame

    @staticmethod
    def random_orthogonal_like(
            frame: 'UT3Frame',
    ) -> Annotated[
        'UT3Frame',
        Spec(properties='orthonormal frame, prefix masks'),
        Spec(name='down_tucker_supercore',  shape='(d,)+C+(mD, N)',      real='(mmD[i], N[i])'),
        Spec(name='up_tt_supercore',        shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='left_tt_supercore',      shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='right_tt_supercore',     shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')
    ]:  # the ranks of an orthogonal representation: frame's own if it is one, else smaller
        """A random orthonormal frame with the shape, ranks, boundary legs and stack of ``frame``: the frame, with its
        legs open, of a random tensor of the ranks of ``frame``'s tensors."""
        match_types(UT3Frame.random_orthogonal_like, locals())
        x = ut3.UniformTuckerTensorTrain.randn(frame.shape, frame.down_ranks, bvf._tensor_tt_ranks(frame),
                                               stack_shape=tuple(frame.stack_shape), use_jax=frame.contains_jax)
        return ut3_orthogonal_representations(x, left_boundary=None, right_boundary=None).frame

    # ------------------------------------------------------------- save / load
    def save(self, file) -> None:
        """Save the four supercores, ``shape`` and the masks to a ``.npz`` file (load with :py:meth:`load`)."""
        ufv_operations.ufv_save(file, self.data, kind='UT3Frame')

    @staticmethod
    def load(file, use_jax: bool = False) -> 'UT3Frame':
        """Load a frame saved by :py:meth:`save`. The supercores follow ``use_jax``; the masks stay host numpy. A file
        saved by another class raises ``ValueError``."""
        return _frame_of(ufv_operations.ufv_load(file, use_jax=use_jax, kind='UT3Frame'))

    # ------------------------------------------------------------- dtype / copy / repr
    @ft.cached_property
    def supercores(self) -> Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ]:
        """The four padded supercores ``(down, up, left, right)`` (the data; masks ride separately)."""
        return (self.down_tucker_supercore, self.up_tt_supercore,
                self.left_tt_supercore, self.right_tt_supercore)

    @ft.cached_property
    def contains_jax(self) -> bool:
        """True if any supercore is a jax array (the masks are always host numpy)."""
        return tree_contains_jax(self.supercores)

    def to_jax(self) -> 'UT3Frame':
        """Copy with the supercores converted to jax; the masks stay host numpy (a jax mask is a tracer under jit)."""
        return UT3Frame(*(to_jax(sc) for sc in self.supercores), self.shape, self.masks)

    def to_numpy(self) -> 'UT3Frame':
        """Copy with the supercores converted to numpy."""
        return UT3Frame(*(to_numpy(sc) for sc in self.supercores), self.shape, self.masks)

    def copy(self) -> 'UT3Frame':
        """Deep copy of the supercores; the static ``shape`` and masks are shared (immutable)."""
        return UT3Frame(*(sc.copy() for sc in self.supercores), self.shape, self.masks)

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        return ('UT3Frame(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)'
                % (self.shape, self.N, self.nD, self.nU, self.rL, self.rR, ss))

    def validate(self) -> None:
        """Check that the parts fit together: the supercores and the masks have one ``d``, one stack and one padded
        width for each of ``nD``, ``nU``, ``rL`` and ``rR``, the masks are boolean numpy arrays, and ``shape`` has ``d``
        mode sizes within the padded ``N``. A misfit raises ``ValueError`` (``TypeError`` for a wrong container) naming
        the part."""
        match_types(UT3Frame.validate, locals(), who='UT3Frame')

    def __post_init__(self):
        self.validate()

    def unstack(self):  # an array-like tree (shaped like C) of unstacked frames
        """Unstack over the stack ``C`` into a nested tuple of frames, shaped like ``C``."""
        return stacking.apply_func_to_leaf_subtrees(
            ufv_operations.ufv_unstack(self.data, 4),
            _frame_of,
            ufv_operations.ufv_leaf_structure(self.d, 4),
        )

    @staticmethod
    def stack(
            xx,  # an array-like tree of UT3Frames
    ) -> 'UT3Frame':
        """Stack a nested tuple of frames into one frame; the inverse of :py:meth:`unstack`. The masks may differ
        across the stack; the padded widths and ``shape`` may not."""
        data_tree = stacking.apply_func_to_leaf_subtrees(xx, lambda b: b.data, None)
        return _frame_of(ufv_operations.ufv_stack(data_tree, 4))

    # ------------------------------------------------------------- the sampling transposes
    def probe_transpose(
            self: Annotated['UT3Frame', Spec(frame='F')],
            ww: Annotated[
                'ut3.PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            c: Annotated[
                'ut3.PackedVectors',
                Spec(name='array',      space='P*⊗V_i', shape='(d,)+F+W+K+C+[(rL[0],)]+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],
            order:             Tuple[int, ...] = (),       # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,                # False: keep the sample stack W

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',  # not None: PackedVectors has no place for an open right leg, a limitation
    ) -> Annotated[
        'UT3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR'),
        Spec(name='coordinates.V',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`UT3Tangent.probe` at this frame: a covector.

        With a boundary leg open, ``c`` carries it as the value does, and the result contracts it; a closed leg takes
        its vector as the value does. See :doc:`/boundary_legs`.

        The uniform twin of :py:meth:`T3Frame.probe_transpose <t3toolbox.tangent_vectors.T3Frame.probe_transpose>`:
        ``(Jᵀ c).pair(v) = Σ <c_i, (J v)_i>`` for every tangent ``v`` at this frame. ``ww`` and ``c`` are
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of the frame's mode sizes and ``N``, refused
        otherwise as in :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> frame = t3m.MANIFOLD.base_point(x).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)               # any tangent, not gauged
        >>> ww = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])
        >>> c = ut3.PackedVectors.pack([np.random.randn(2, N) for N in (10, 11, 12)])
        >>> g = frame.probe_transpose(ww, c)
        >>> lhs = sum(np.sum(a * b) for a, b in zip(c.unpack(), v.probe(ww).unpack()))
        >>> print(type(g).__name__, bool(np.isclose(lhs, g.pair(v))))
        UT3Cotangent True
        """
        match_types(UT3Frame.probe_transpose, locals(), given={'F': packing._box(order, 'UT3Frame.probe_transpose')},
                    notes={**ut3._sample_notes(self.shape, self.N, order, ww=ww, c=c),
                           'right_boundary': ut3._NO_OPEN_RIGHT_LEG})
        coordinates = utv_sampling.utv_probe_transpose(self.data, ww.array, c.array, order=order,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
        return UT3Cotangent(self, tuple(coordinates))

    def apply_transpose(
            self: Annotated['UT3Frame', Spec(frame='F')],
            ww: Annotated[
                'ut3.PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            c:                 Annotated[NDArray, Spec(space='P*', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')],
            order:             Tuple[int, ...] = (),       # the jet shape; F=tuple(n+1 for n in order)
            sum_over_samples:  bool = True,                # False: keep the sample stack W

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'UT3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR'),
        Spec(name='coordinates.V',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`UT3Tangent.apply` at this frame: a covector,
        ``(Jᵀ c).pair(v) = Σ c · v.apply(ww)``. As :py:meth:`probe_transpose`."""
        match_types(UT3Frame.apply_transpose, locals(), given={'F': packing._box(order, 'UT3Frame.apply_transpose')},
                    notes=ut3._sample_notes(self.shape, self.N, order, ww=ww, c_array=c))
        coordinates = utv_sampling.utv_apply_transpose(self.data, ww.array, c, order=order,
                                                       sum_over_samples=sum_over_samples,
                                                       left_boundary=left_boundary, right_boundary=right_boundary)
        return UT3Cotangent(self, tuple(coordinates))

    def entries_transpose(
            self: Annotated['UT3Frame', Spec(frame='F')],
            index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool
            c:     Annotated[NDArray, Spec(space='Y',       shape='W+K+C+[(rL[0],)]+[(rR[d],)]')],

            sum_over_samples: bool = True,  # False: keep the sample stack W

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[
        'UT3Cotangent',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR'),
        Spec(name='coordinates.V',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',                space='X*', shape='(d,)+[W if not sum_over_samples]+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ]:
        """The transpose ``Jᵀ c`` of :py:meth:`UT3Tangent.entries` at this frame: a covector,
        ``(Jᵀ c).pair(v) = Σ c · v.entries(index)``. ``index`` is one integer array, as for
        :py:meth:`UT3Tangent.entries`."""
        match_types(UT3Frame.entries_transpose, locals(),
                    notes=ut3._sample_notes(self.shape, self.N, (), index=index, c_array=c))
        coordinates = utv_sampling.utv_entries_transpose(self.data, index, c, sum_over_samples=sum_over_samples,
                                                         left_boundary=left_boundary, right_boundary=right_boundary)
        return UT3Cotangent(self, tuple(coordinates))


def _require_legs_open_or_size_one(
        who:    str,        # the function that needs it
        s:      TypeMatch,  # a parse of both boundary arguments
        frame:  UT3Frame,
) -> None:
    """Each boundary leg of the frame open, or of size 1: a leg's size is its largest number of real slots over the
    stack."""
    why = bvf._RANKS_NEED_OPEN_LEG
    tt_operations.require_open_or_size_one(who, 'left', s['left_open'],
                                           int(np.max(frame.left_ranks[0], initial=0)), why.format(side='left'))
    tt_operations.require_open_or_size_one(who, 'right', s['right_open'],
                                           int(np.max(frame.right_ranks[-1], initial=0)), why.format(side='right'))


def _require_equal_frames(frame_a: UT3Frame, frame_b: UT3Frame, who: str) -> None:
    """``who`` needs two frames of the same shapes and masks (its parse) to be the same frame: numerically equal real entries
    (``safety.frames_equal_or_skip`` on the masked supercores), checked in safe mode, with an ``is`` fast path."""
    if frame_a is not frame_b and not safety_mod.frames_equal_or_skip(masking.ufv_apply_frame_masks(frame_a.data),
                                                                      masking.ufv_apply_frame_masks(frame_b.data)):
        raise ValueError('%s: the two are at different frames. Coordinates combine at the same frame; run inside '
                         'safety.unsafe() to skip this numerical check.' % who)


def _require_orthogonal_frame(frame: UT3Frame, who: str) -> None:
    """Safe mode: ``who`` needs an orthonormal frame (every stack element); skipped in unsafe mode and under a trace."""
    if safety_mod.checks_active(frame.data[:4]):
        atol = safety_mod.effective_rtol(frame.data[:4])
        safety_mod.require(
            frame.is_orthogonal(atol=atol).all(),
            '{} requires an orthonormal frame. Make one with MANIFOLD.base_point(x) or '
            'ut3_orthogonal_representations(x), or run in unsafe mode (safety.unsafe()).'.format(who))


def _coordinate_masks(
        frame: UT3Frame,
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
    Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
    Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
]:
    """The masks the coordinates at ``frame`` are read through: the frame's gauge-shifted masks, broadcast over ``K``."""
    return masking.ufv_coordinate_masks_over_stack(frame.masks.data, frame.stack_shape,
                                                   tuple(coordinates[0].shape[1:-2]))


def _ut3_from_data(
        data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                ],
                Spec(name='masks')
            ],
        ],
) -> 'ut3.UniformTuckerTensorTrain':
    return ut3.UniformTuckerTensorTrain(data[0], data[1], tuple(data[2]), ut3.UT3Masks(*data[3]))


def _noise(
        frame:  UT3Frame,
        K:      Annotated[Sequence[int], Spec(value='K')],
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # i.i.d. N(0, 1) supercores at frame, padding included
    full = (frame.d,) + tuple(K) + frame.stack_shape
    (_, nU, N), (_, rL, nD, rR) = frame.coordinate_shapes
    return (common.randn(*(full + (nU, N)), use_jax=frame.contains_jax),
            common.randn(*(full + (rL, nD, rR)), use_jax=frame.contains_jax))


def _with_padding(
        v:        '_UniformCoordinatesAtFrame',        # a UT3Tangent or a UT3Cotangent: the real entries
        padding:  Optional[Tuple[NDArray, NDArray]],   # the padding to put back; None: zero
):                                                     # of v's class, at v's frame (the same object)
    """``v``'s real entries, with zero padding or the padding of ``padding``."""
    masks = v._coordinate_masks
    real = common._supercore_real_slots(
        lambda c: masking.ufv_apply_coordinates_masks(c, v.frame.shape, masks), v.coordinates)
    xnp, _, _ = common.get_backend(True, common.tree_contains_jax(tuple(v.coordinates)
                                                                  + (() if padding is None else tuple(padding))))
    pad = tuple(xnp.zeros((), dtype=c.dtype) for c in v.coordinates) if padding is None else padding
    return type(v)(v.frame, tuple(xnp.where(m, c, p) for m, c, p in zip(real, v.coordinates, pad)))


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class UT3BasePoint(common.ExplicitEquality):
    """A point ``x`` with an orthonormal frame at it: the uniform twin of
    :py:class:`~t3toolbox.tangent_vectors.T3BasePoint`, a :py:class:`UT3Frame` and the point's centers.

    The centers are two supercores in the frame's slots, one slice per site, read through the frame's masks::

        Vc   (d,) + C + (nU, N)          Vc[i]: real on  up[i]   x  shape[i]
        Hc   (d,) + C + (rL, nD, rR)     Hc[i]: real on  left[i] x  down[i]  x  right[i+1]

    Element by element they are the ragged centers: each ``Vc[i]`` alone in the Tucker slot ``i``, and each
    ``Hc[i]`` alone in the TT slot ``i``, gives ``x``. With ``Hc[d-1]`` in the last slot that network is ``x`` in
    left-canonical form, which :py:meth:`to_ut3` returns::

              rL0       rL1             rL(d-1)  rRd
          1 ------ L0 ------ L1 ---- ... ---- Hc(d-1) ------ 1
                   |         |                |
                   | nD0     | nD1            | nD(d-1)
                   |         |                |
                   D0        D1               D(d-1)
                   |         |                |
                   | N0      | N1             | N(d-1)

    Each size is a real size of one stack element: on the supercores, leg ``rL[i]`` is padded to ``rL``, ``nD[i]``
    to ``nD`` and ``N[i]`` to ``N``, and its real slots are those of the mask of that leg.

    Fields: ``frame``, with stack ``C``; ``centers = (Vc, Hc)``, of the frame's padded
    :py:attr:`~UT3Frame.coordinate_shapes` with the stack ``C`` exactly. Their padding is don't-care. That the
    centers describe one point is not checked at construction: :py:meth:`consistency_residual` measures it. Made by
    :py:func:`ut3_orthogonal_representations`, ``MANIFOLD.base_point(x)``, :py:meth:`padded` and
    :py:func:`ufv_aligned_augmented_frame`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_tangent_vectors as ubv
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1)))
    >>> p = ubv.ut3_orthogonal_representations(x)
    >>> print(type(p).__name__, p.tt_centers.shape)                       # (d,) + (rL, nD, rR)
    UT3BasePoint (3, 2, 4, 2)
    >>> print(bool(p.frame.is_orthogonal()), bool(p.is_consistent()), bool(p.to_ut3().allclose(x)))
    True True True
    """
    frame: UT3Frame
    centers: Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    def __post_init__(self):
        Vc, Hc = self.centers
        object.__setattr__(self, 'centers', (Vc, Hc))
        self.validate()

    def validate(self) -> None:
        """Check the frame, and that the centers fill its slots with the stack ``C`` exactly; raise otherwise."""
        match_types(UT3BasePoint.validate, locals(), who='UT3BasePoint')

    @property
    def tucker_centers(self) -> Annotated[NDArray, Spec(shape='(d,)+C+(nU, N)', real='(mnU[i], N[i])')]:
        return self.centers[0]

    @property
    def tt_centers(self) -> Annotated[NDArray, Spec(shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')]:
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
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],  # the frame's
        Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
    ]:
        return self.frame.data, self.centers

    def to_jax(self) -> 'UT3BasePoint':
        """Copy with every array converted to jax (the masks stay host numpy)."""
        return UT3BasePoint(self.frame.to_jax(), tuple(to_jax(c) for c in self.centers))

    def to_numpy(self) -> 'UT3BasePoint':
        """Copy with every array converted to numpy."""
        return UT3BasePoint(self.frame.to_numpy(), tuple(to_numpy(c) for c in self.centers))

    def copy(self) -> 'UT3BasePoint':
        """Deep copy."""
        return UT3BasePoint(self.frame.copy(), tuple(c.copy() for c in self.centers))

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.frame.supercores + self.centers)

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of the dense tensor (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries: the frame's supercores and the centers, the padding included."""
        return self.frame.data_size + sum(int(c.size) for c in self.centers)

    def __repr__(self) -> str:
        ss = ', stack_shape=%s' % (self.stack_shape,) if self.stack_shape else ''
        f = self.frame
        return 'UT3BasePoint(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d%s)' % (f.shape, f.N, f.nD, f.nU, f.rL, f.rR, ss)

    def save(self, file) -> None:
        """Save the frame and the centers to a ``.npz`` file (load with :py:meth:`load`)."""
        f = self.frame
        ufv_operations.ufv_save(file, f.supercores + self.centers + (f.shape, f.masks.data), kind='UT3BasePoint')

    @staticmethod
    def load(file, use_jax: bool = False) -> 'UT3BasePoint':
        """Load a base point saved by :py:meth:`save`; a file saved by another class raises ``ValueError``."""
        *sc, shape, masks = ufv_operations.ufv_load(file, use_jax=use_jax, kind='UT3BasePoint')
        return UT3BasePoint(_frame_of(tuple(sc[:4]) + (shape, masks)), (sc[4], sc[5]))

    def to_ut3(
            self: Annotated['UT3BasePoint', Spec(point='X')],
    ) -> Annotated[
        'ut3.UniformTuckerTensorTrain',
        Spec(point='X', properties='minimal ranks if self, prefix masks if self'),
        Spec(name='tucker_supercore',       shape='(d,)+C+(nD, N)',    real='(mnD[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+C+(q, nD, q)', real='(mq[i], mnD[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+C+(nD,)',  value='mnD'),
        Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+C+(q,)', value='mq')
    ]:  # q[i] = rL[i] for i < d, q[d] = rR[d]; padded to max(rL, rR)
        """The point, in left-canonical form: Tucker supercore ``D``, TT cores ``L[0], ..., L[d-2], Hc[d-1]``
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> np.random.seed(0)
        >>> x = t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))
        >>> y = ubv.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x)).to_ut3()
        >>> print(y.tucker_ranks.tolist(), y.tt_ranks.tolist(), bool(np.allclose(y.to_dense(), x.to_dense())))
        [3, 4, 3] [1, 2, 2, 1] True
        """
        D, G, shape, (tucker_mask, tt_mask) = ufv_operations.ufv_point_cores(self.frame.data, self.centers)
        return ut3.UniformTuckerTensorTrain(D, G, tuple(shape), ut3.UT3Masks(tucker_mask, tt_mask))

    def as_tangent(
            self: Annotated['UT3BasePoint', Spec(frame='F')],
    ) -> Annotated['UT3Tangent', Spec(frame='F', properties='gauged')]:
        """The point as a vector of its own tangent space: zero coordinates except ``Hc[d-1]`` in the last TT slot.

        These coordinates are gauged. ``(x.as_tangent() + v).to_ut3()`` is the tensor ``x + v``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))))
        >>> u = x.as_tangent()
        >>> print(bool(np.allclose(u.to_dense(), x.to_ut3().to_dense())), bool(u.is_gauged()))
        True True
        """
        return UT3Tangent(self.frame, ufv_operations.ufv_point_coordinates(self.centers))

    @ft.cached_property
    def consistency_residual(self) -> Annotated[NDArray, Spec(shape='C')]:
        """How far the ``2d`` centers are from describing one point, relative, per stack element (cached): the ragged
        :py:attr:`~t3toolbox.tangent_vectors.T3BasePoint.consistency_residual` on the real entries
        (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_centers_consistency_residual`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1)))
        >>> p = ubv.ut3_orthogonal_representations(x)
        >>> bool(p.consistency_residual < 1e-12)
        True
        >>> Vc, Hc = p.centers
        >>> print(round(float(ubv.UT3BasePoint(p.frame, (1.5 * Vc, Hc)).consistency_residual), 6))   # another point's
        0.5
        """
        return ufv_operations.ufv_centers_consistency_residual(self.frame.data, self.centers)

    def is_consistent(self, rtol: Optional[float] = None) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where :py:attr:`consistency_residual` is at most ``rtol``.

        ``rtol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        if rtol is None:
            rtol = safety_mod.comparison_rtol(self.data)
        return self.consistency_residual <= rtol

    def unstack(self):  # an array-like tree (shaped like C) of unstacked base points
        """Unstack over the stack ``C`` into a nested tuple of base points, shaped like ``C``."""
        paired = utv_operations.utv_unstack_frame_stack(self.frame.data, self.centers)
        leaf_structure = (ufv_operations.ufv_leaf_structure(self.d, 4), (None, None))
        return stacking.apply_func_to_leaf_subtrees(
            paired, lambda fc: UT3BasePoint(_frame_of(fc[0]), tuple(fc[1])), leaf_structure)

    @staticmethod
    def stack(
            xx,  # an array-like tree of UT3BasePoints
    ) -> 'UT3BasePoint':
        """Stack a nested tuple of base points into one; the inverse of :py:meth:`unstack`."""
        frame_data, centers = utv_operations.utv_stack_frame_stack(stacking.apply_func_to_leaf_subtrees(
            xx, lambda p: bvf._of_class(p, UT3BasePoint, 'UT3BasePoint.stack') and (p.frame.data, p.centers), None))
        return UT3BasePoint(_frame_of(frame_data), tuple(centers))

    def reverse(
            self,
    ) -> Annotated[
        'UT3BasePoint',
        Spec(properties='orthonormal frame if self, prefix masks if self'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                  value='(M[0],...,M[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR'),
        Spec(name='centers.Vc',                   shape='(d,)+C+(mU, M)',      real='(mmU[i], M[i])'),
        Spec(name='centers.Hc',                   shape='(d,)+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """The base point of the mode-reversed tensor: the frame reversed, ``Vc`` reversed, ``Hc`` reversed with each
        slice's bond legs exchanged."""
        return UT3BasePoint(self.frame.reverse(), tuple(ufv_operations.ufv_coordinates_reverse(self.centers)))

    def squash_tails(
            self,
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'UT3BasePoint',
        Spec(properties='prefix masks if self'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(sL, nU, sR)', real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(sL, nD, sL)', real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(sR, nD, sR)', real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR'),
        Spec(name='centers.Vc',                   shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='centers.Hc',                   shape='(d,)+C+(sL, nD, sR)', real='(msL[i], mnD[i], msR[i+1])')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end (its one real slot slot 0), sR[d] likewise
        """The frame squashed (:py:meth:`UT3Frame.squash_tails`), and the centers with it.

        The uniform twin of :py:meth:`T3BasePoint.squash_tails
        <t3toolbox.tangent_vectors.T3BasePoint.squash_tails>`."""
        match_types(UT3BasePoint.squash_tails, locals())
        frame, centers = utv_operations.utv_squash_tails(self.frame.data, self.centers, left_boundary, right_boundary)
        return UT3BasePoint(_frame_of(frame), centers)

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        'UT3BasePoint',
        Spec(properties='orthonormal frame if self, prefix masks if self'),
        Spec(name='frame.down_tucker_supercore',  shape='(e,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(e,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(e,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(e,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                  len='e'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(e,)+C+(mD,)',   value='mmD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(e,)+C+(mU,)',   value='mmU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(e+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(e+1,)+C+(sR,)', value='msR'),
        Spec(name='centers.Vc',                   shape='(e,)+C+(mU, M)',      real='(mmU[i], M[i])'),
        Spec(name='centers.Hc',                   shape='(e,)+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # e sites, start to stop-1, at the same padded widths; M[i] = N[start+i], and so on
        """The piece at the sites ``start, ..., stop - 1``: the frame's piece and the centers there.

        The uniform twin of :py:meth:`T3BasePoint.segment <t3toolbox.tangent_vectors.T3BasePoint.segment>`,
        which says what a piece of a base point is."""
        frame, centers = utv_operations.utv_segment(self.frame.data, self.centers, start, stop)
        return UT3BasePoint(_frame_of(frame), centers)

    @staticmethod
    def concatenate(
            points: Sequence['UT3BasePoint'],  # pieces in order, one stack C
    ) -> 'UT3BasePoint':                   # the joined point, at the largest padded widths
        """Join pieces end to end, the frames as in :py:meth:`UT3Frame.concatenate`.

        The uniform twin of :py:meth:`T3BasePoint.concatenate
        <t3toolbox.tangent_vectors.T3BasePoint.concatenate>`."""
        points = bvf._require_pieces(points, UT3BasePoint, 'UT3BasePoint.from_t3basepoint(x)')
        frame, centers = utv_operations.utv_concatenate([p.data for p in points])
        return UT3BasePoint(_frame_of(frame), centers)

    def allclose(
            self,
            other: 'UT3BasePoint',  # of the same padded widths and masks

            rtol:  Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:  Optional[float] = None,  # None: 0.0
    ) -> Annotated[NDArray, Spec(tags='bool', shape='C')]:
        """True, per stack element, where the frames and the centers are numerically equal on their real entries (as
        :py:meth:`UT3Frame.allclose`, on each). Whether two base points are the same point, in any frame, is
        ``x.to_ut3().allclose(y.to_ut3())``."""
        match_types(UT3BasePoint.allclose, locals())
        frames = self.frame.allclose(other.frame, rtol=rtol, atol=atol)
        a = masking.ufv_apply_coordinates_masks(self.centers, self.frame.shape,
                                                _coordinate_masks(self.frame, self.centers))
        b = masking.ufv_apply_coordinates_masks(other.centers, other.frame.shape,
                                                _coordinate_masks(other.frame, other.centers))
        return frames & _supercores_allclose(tuple(a), tuple(b), len(self.stack_shape), rtol, atol)

    # ------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3basepoint(
            x:   bvf.T3BasePoint,
            N:   Optional[int] = None,  # padded mode size  (default max(N[i]))
            nD:  Optional[int] = None,  # padded down rank  (default max(nD[i]))
            nU:  Optional[int] = None,  # padded up rank    (default max(nU[i]))
            rL:  Optional[int] = None,  # padded left rank  (default max(rL[i]))
            rR:  Optional[int] = None,  # padded right rank (default max(rR[i]))
    ) -> Annotated['UT3BasePoint', Spec(properties='orthonormal frame if x, prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.tangent_vectors.T3BasePoint` into a uniform one; the frame and
        the centers are padded to the same widths. A padded size below the object's size raises ``ValueError``."""
        match_types(UT3BasePoint.from_t3basepoint, locals())
        frame, pad = _packed_frame(x.frame, N, nD, nU, rL, rR)
        return UT3BasePoint(frame, tuple(ufv_conversions.t3coordinates_to_ut3coordinates(x.centers, **pad)))

    def to_t3basepoint(self):  # a T3BasePoint if C = (), else a nested tree (shaped like C) of them
        """The ragged :py:class:`~t3toolbox.tangent_vectors.T3BasePoint`; stacked, a nested tuple of them
        shaped like ``C`` (the ranks may vary across the stack)."""
        if self.stack_shape:
            return stacking.apply_func_to_leaf_subtrees(self.unstack(), lambda p: p.to_t3basepoint(), None)
        return bvf.T3BasePoint(self.frame.to_t3frame(), _ragged_coordinates(self.frame, self.centers))

    @staticmethod
    def augmented(
            x_old: Annotated[
                'ut3.UniformTuckerTensorTrain',
                Spec(point='X', properties='tied if sharing', limitations='squashed')
            ],  # rank 0: the zero tensor

            tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # target: per mode, or HOST int (d,)+C
            tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  # target: per bond, or HOST int (d+1,)+C

            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
            seed:     int = ZERO_FRAME_SEED,                                # the keyed seed streams of the completions
    ) -> Tuple[
        Annotated[
            'UT3BasePoint',
            Spec(point='X', properties='orthonormal frame, minimal ranks, tied if sharing')
        ],  # x_old at the hint-free augmented frame, in block layout, at the target ranks
        Tuple[int, int],  # split (Na, Rb), for UT3Tangent.align_augmented
    ]:
        """``x_old`` at larger ranks, at its hint-free augmented frame in block layout: the uniform twin of
        :py:meth:`T3BasePoint.augmented <t3toolbox.tangent_vectors.T3BasePoint.augmented>`.

        Every rank slot is ``[old block | new block]``: ``x_old``'s own frame as its orthogonal representation gives
        it, then the completion, each with its own mask (gappy patterns are fine). The centers are ``x_old``'s in the
        old blocks, zero elsewhere. The split ``(Na, Rb)`` -- the old block's Tucker and bond widths -- is what
        :py:meth:`UT3Tangent.align_augmented` needs. Target ranks may vary per stack element. ``x_old`` keeps
        its ranks, minimal or not; one that is structurally zero is the zero tensor (empty frame). Ranks that no manifold has are
        lowered to the nearest, with a warning.

        The completions use the same Gaussian, slot-indexed seeds as the ragged twin, so a start is a function of the
        old frame's representation, slot signs included. The uniform and ragged representations of one point can
        pick different signs, so their starts can differ, while the aligned loop's output agrees to its tolerance.
        See :doc:`/aligned_augmented_frame`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> np.random.seed(0)
        >>> x_old = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        >>> p, split = ubv.UT3BasePoint.augmented(x_old, (3, 4, 3), (1, 3, 3, 1))
        >>> split, p.frame.down_ranks.tolist(), bool(p.frame.is_orthogonal()), bool(p.to_ut3().allclose(x_old))
        ((2, 2), [3, 4, 3], True, True)
        """
        match_types(UT3BasePoint.augmented, locals(), notes=_X_OLD_NOTES)
        old_frame, old_centers = _old_base_point_data(x_old, sharing, 'UT3BasePoint.augmented')
        tucker_ranks, tt_ranks = _manifold_ranks(x_old.shape, tucker_ranks, tt_ranks, x_old.stack_shape, sharing, 'UT3BasePoint.augmented')
        frame, split = uniform_augmented_frames.ufv_augmented_frame(old_frame, tucker_ranks, tt_ranks, sharing=sharing,
                                                              seed=seed)
        old_masks = None if old_centers is None else masking.ufv_coordinate_masks(old_frame[5])
        return UT3BasePoint(_frame_of(frame), uniform_augmented_frames.ufv_augmented_centers(old_centers, old_masks,
                                                                                       frame)), split

    def at_augmented_frame(
            self: Annotated['UT3BasePoint', Spec(point='X')],
            frame: Annotated[
                UT3Frame,
                Spec(frame='F'),
                Spec(name='down_tucker_supercore',  shape='(d,)+C+(new_nD, new_N)',          real='(mnew_nD[i], N[i])'),
                Spec(name='up_tt_supercore',        shape='(d,)+C+(new_rL, new_nU, new_rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])'),
                Spec(name='left_tt_supercore',      shape='(d,)+C+(new_rL, new_nD, new_rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])'),
                Spec(name='right_tt_supercore',     shape='(d,)+C+(new_rR, new_nD, new_rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])'),
                Spec(name='shape',                  value='(N[0],...,N[d-1])'),
                Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(new_nD,)',   value='mnew_nD'),
                Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(new_nU,)',   value='mnew_nU'),
                Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(new_rL,)', value='mnew_rL'),
                Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(new_rR,)', value='mnew_rR')
            ],  # holds this point's frame in its leading real slots of every store
    ) -> Annotated[
        'UT3BasePoint',
        Spec(point='X', frame='F', properties='orthonormal frame if frame, prefix masks if frame'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(new_nD, new_N)',          real='(mnew_nD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(new_rL, new_nU, new_rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(new_rL, new_nD, new_rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(new_rR, new_nD, new_rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(new_nD,)',   value='mnew_nD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(new_nU,)',   value='mnew_nU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(new_rL,)', value='mnew_rL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(new_rR,)', value='mnew_rR'),
        Spec(name='centers.Vc',                   shape='(d,)+C+(new_nU, new_N)',          real='(mnew_nU[i], N[i])'),
        Spec(name='centers.Hc',                   shape='(d,)+C+(new_rL, new_nD, new_rR)', real='(mnew_rL[i], mnew_nD[i], mnew_rR[i+1])')
    ]:  # the same point at frame
        """This point at an augmented frame of its own: the uniform twin of
        :py:meth:`T3BasePoint.at_augmented_frame <t3toolbox.tangent_vectors.T3BasePoint.at_augmented_frame>`, the centers
        by :py:func:`~t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_centers`.

        ``frame`` holds this point's frame in its leading real slots of every store, as :py:meth:`padded` (block
        layout) and :py:func:`ufv_aligned_augmented_frame` (compacted) give it. What the structure says is checked: the
        stack and the mode sizes, and a store with fewer real slots than this frame's raises ``ValueError``.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> import t3toolbox.manifold as t3m
        >>> from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
        >>> np.random.seed(0)
        >>> x_old = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        >>> old = t3m.MANIFOLD.base_point(x_old)
        >>> hint = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1)))
        >>> frame, _ = ubv.ufv_aligned_augmented_frame(old.frame, (3, 4, 3), (1, 3, 3, 1), hint, t3m.MANIFOLD.project_ambient,
        ...                                         ufv_frame_widths(x_old.N, 4, 3))
        >>> start = old.at_augmented_frame(frame)
        >>> bool(start.is_consistent()), bool(start.to_ut3().allclose(x_old))
        (True, True)
        """
        match_types(UT3BasePoint.at_augmented_frame, locals())
        return UT3BasePoint(frame, uniform_augmented_frames.ufv_augmented_centers(
            self.centers, masking.ufv_coordinate_masks(self.frame.data[5]), frame.data))


def _packed_frame(
        frame:  bvf.T3Frame,
        N:      Optional[int],
        nD:     Optional[int],
        nU:     Optional[int],
        rL:     Optional[int],
        rR:     Optional[int],
) -> Tuple['UT3Frame', Dict[str, int]]:  # the uniform frame, and the widths, for packing coordinates alike
    """A ragged frame packed at widths derived from it where not given, and those widths."""
    pad = dict(N=max(frame.shape) if N is None else N,
               nD=int(max(frame.down_ranks)) if nD is None else nD,
               nU=int(max(frame.up_ranks)) if nU is None else nU,
               rL=int(max(frame.left_ranks)) if rL is None else rL,
               rR=int(max(frame.right_ranks)) if rR is None else rR)
    return UT3Frame.from_t3frame(frame, **pad), pad


def _ragged_coordinates(
        frame: UT3Frame,  # unstacked: C = ()
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='V', len='d', elm_shape='(nU[i], N[i])')],
    Annotated[Tuple[NDArray, ...], Spec(name='H', len='d', elm_shape='(rL[i], nD[i], rR[i+1])')],
]:  # the real entries, ragged
    """The real entries of unstacked coordinates, as ragged arrays."""
    V, H = ufv_conversions.ut3coordinates_to_t3coordinates(coordinates, frame.shape,
                                                           _coordinate_masks(frame, coordinates))
    return tuple(V), tuple(H)


def _flatten_leaves(tree, cls) -> List:
    """The leaves of a nested tuple of objects of class ``cls``, in row-major order."""
    if isinstance(tree, _UniformCoordinatesAtFrame):
        if not isinstance(tree, cls):
            raise TypeError('expected %s leaves, got a %s' % (cls.__name__, type(tree).__name__))
        return [tree]
    out = []
    for sub in tree:
        out.extend(_flatten_leaves(sub, cls))
    return out


@dataclass(frozen=True, eq=False)   # eq=False -> the ExplicitEquality mixin stands
class _UniformCoordinatesAtFrame(common.ExplicitEquality):
    """A uniform frame and coordinates ``(V, H)`` in its slots: the fields and members :py:class:`UT3Tangent` and
    :py:class:`UT3Cotangent` share (structure, arithmetic, stacks, persistence). Not public."""
    frame: UT3Frame
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _ragged_class = None   # the ragged twin, set on the subclasses

    def __post_init__(self):
        V, H = self.coordinates
        object.__setattr__(self, 'coordinates', (V, H))
        self.validate()

    def validate(self) -> None:
        """Check the frame, and that the coordinates fill its slots with a stack ``K + C``; raise otherwise."""
        match_types(_UniformCoordinatesAtFrame.validate, locals(), who=type(self).__name__)

    @property
    def tucker_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(nU, N)', real='(mnU[i], N[i])')]:
        return self.coordinates[0]

    @property
    def tt_coordinates(self) -> Annotated[NDArray, Spec(shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')]:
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
        """The stack ``K`` at each frame: the coordinates' stack axes before ``C``."""
        full = tuple(self.coordinates[0].shape[1:-2])
        return full[:len(full) - len(self.frame_stack_shape)]

    @property
    def stack_shape(self) -> Annotated[Tuple[int, ...], Spec(value='K+C')]:
        """``K + C``: the shape of a value per stack member, such as ``coordinate_dot``'s."""
        return self.tangent_stack_shape + self.frame_stack_shape

    @ft.cached_property
    def data(self) -> Tuple[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],  # the frame's
        Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
    ]:
        return self.frame.data, self.coordinates

    @ft.cached_property
    def _coordinate_masks(self) -> Tuple[
        Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+K+C+(nD,)', value='mnD')],
        Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+K+C+(nU,)', value='mnU')],
        Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+K+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
    ]:  # the frame's slot masks over K + C, for the backend
        return _coordinate_masks(self.frame, self.coordinates)

    def _like(self, coordinates, frame=None):
        return type(self)(self.frame if frame is None else frame, tuple(coordinates))

    def to_jax(self) -> '_UniformCoordinatesAtFrame':  # of this class
        """Copy with every array converted to jax (the masks stay host numpy)."""
        return self._like(tuple(to_jax(c) for c in self.coordinates), self.frame.to_jax())

    def to_numpy(self) -> '_UniformCoordinatesAtFrame':  # of this class
        """Copy with every array converted to numpy."""
        return self._like(tuple(to_numpy(c) for c in self.coordinates), self.frame.to_numpy())

    def copy(self) -> '_UniformCoordinatesAtFrame':  # of this class
        """Deep copy."""
        return self._like(tuple(c.copy() for c in self.coordinates), self.frame.copy())

    @ft.cached_property
    def contains_jax(self) -> bool:
        return tree_contains_jax(self.frame.supercores + self.coordinates)

    @ft.cached_property
    def size(self) -> int:
        """Number of entries of the dense tensor (``prod(shape)``)."""
        return math.prod(self.shape)

    @ft.cached_property
    def data_size(self) -> int:
        """Number of stored entries: the frame's supercores and the coordinates, the padding included."""
        return self.frame.data_size + sum(int(c.size) for c in self.coordinates)

    def __repr__(self) -> str:
        f = self.frame
        return ('%s(shape=%s, N=%d, nD=%d, nU=%d, rL=%d, rR=%d, tangent_stack=%s, frame_stack=%s)'
                % (type(self).__name__, f.shape, f.N, f.nD, f.nU, f.rL, f.rR, self.tangent_stack_shape,
                   self.frame_stack_shape))

    # ---- the same frame -------------------------------------------------------------------------------------------
    def _check_same_frame(
            self,
            other:       '_UniformCoordinatesAtFrame',  # of the class other_type, with the letters of self
            who:         str,
            other_type:  Optional[type] = None,         # None: this class
    ) -> None:
        """``other`` of the class ``other_type`` (default this one), at the same frame (:py:func:`_require_equal_frames`),
        with the same stack ``K + C``."""
        other_type = type(self) if other_type is None else other_type
        if type(other) is not other_type:
            raise TypeError('%s takes a %s, not a %s' % (who, other_type.__name__, type(other).__name__))
        match_types(_UniformCoordinatesAtFrame._check_same_frame, locals(), who=who)
        _require_equal_frames(self.frame, other.frame, who)

    # ---- arithmetic -----------------------------------------------------------------------------------------------
    def __add__(
            self:  Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            other: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],  # of this class
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """The sum; both at the same frame, with the same stack ``K + C``."""
        self._check_same_frame(other, '+')
        return self._like(cw.corewise_add(self.coordinates, other.coordinates))

    def __sub__(
            self:  Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            other: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],  # of this class
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """The difference; both at the same frame, with the same stack ``K + C``."""
        self._check_same_frame(other, '-')
        return self._like(cw.corewise_sub(self.coordinates, other.coordinates))

    def __mul__(
            self:    Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            scalar:  Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Scaled by a scalar."""
        if np.ndim(scalar) != 0:
            raise TypeError('v * s takes a scalar s, for a %s v; got %s of shape %s'
                            % (type(self).__name__, type(scalar).__name__, np.shape(scalar)))
        return self._like(cw.corewise_scale(self.coordinates, scalar))

    __rmul__ = __mul__
    __array_ufunc__ = None  # an array on the left, s * v, defers to __rmul__ and is not broadcast by numpy

    def __truediv__(
            self: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            s:    Annotated[Union[float, NDArray], Spec(shape='()')],
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Scaled by ``1/s``, a scalar."""
        if np.ndim(s) != 0:
            raise TypeError('%s / s takes a scalar s; got %s' % (type(self).__name__, type(s).__name__))
        return self * (1.0 / s)

    def __neg__(
            self: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        return self * (-1.0)

    def _coordinate_dot(
            self:  Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            other: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],  # a tangent or a cotangent
    ) -> Annotated[NDArray, Spec(shape='K+C')]:  # the dot of the real entries
        return utv_operations.utv_corewise_inner(self.coordinates, other.coordinates, self.frame.shape,
                                                 self._coordinate_masks, len(self.stack_shape))

    # ---- constructors ---------------------------------------------------------------------------------------------
    @classmethod
    def zeros(
            cls,
            frame:                Annotated[UT3Frame, Spec(frame='F')],
            tangent_stack_shape:  Annotated[Sequence[int], Spec(value='K')] = (),
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Zero coordinates at ``frame``, with a stack ``K`` (numpy or jax as the frame)."""
        match_types(_UniformCoordinatesAtFrame.zeros, locals(), who='%s.zeros' % cls.__name__)
        full = (frame.d,) + tuple(tangent_stack_shape) + frame.stack_shape
        (_, nU, N), (_, rL, nD, rR) = frame.coordinate_shapes
        V, H = np.zeros(full + (nU, N)), np.zeros(full + (rL, nD, rR))
        if frame.contains_jax:
            V, H = to_jax(V), to_jax(H)
        return cls(frame, (V, H))

    @classmethod
    def zeros_like(
            cls,
            other: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],  # a tangent or a cotangent
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class
        """Zero coordinates at ``other``'s frame, with its stack ``K``."""
        match_types(_UniformCoordinatesAtFrame.zeros_like, locals(), who='%s.zeros_like' % cls.__name__)
        return cls.zeros(other.frame, other.tangent_stack_shape)

    @classmethod
    def unit(
            cls,
            frame:  Annotated[UT3Frame, Spec(frame='F')],
            index:  Tuple[bool, int, Sequence[int]],  # use_tt_coordinate, the site i, the index within the padded slot
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')]:  # of this class, K = ()
        """Coordinates zero except one entry, 1: in the TT slot ``i`` if ``use_tt_coordinate``, else the Tucker slot
        ``i``, at the index within the padded slot (on every stack element), which must be a real slot of the frame."""
        match_types(_UniformCoordinatesAtFrame.unit, locals(), who='%s.unit' % cls.__name__)
        z = cls.zeros(frame)
        V, H = (np.array(to_numpy(a)) for a in z.coordinates)
        use_tt, i, within = index
        if len(within) != (3 if use_tt else 2):
            raise ValueError('%s.unit: the index within a %s slot has %d entries, one for each axis; got %r'
                             % ((cls.__name__,) + (('TT', 3, within) if use_tt else ('Tucker', 2, within))))
        (H if use_tt else V)[(i, Ellipsis) + tuple(within)] = 1.0   # i = site (leading axis); ... = stack
        masked = masking.ufv_apply_coordinates_masks((V, H), frame.shape, masking.ufv_coordinate_masks(frame.masks.data))
        if not all(np.array_equal(a, b) for a, b in zip(masked, (V, H))):
            raise ValueError('%s.unit: the index %r is in the padding at some stack element; an entry is a real slot of its frame'
                             % (cls.__name__, index))
        if frame.contains_jax:
            V, H = to_jax(V), to_jax(H)
        return cls(frame, (V, H))

    def save(self, file) -> None:
        """Save the frame and the coordinates to a ``.npz`` file (load with :py:meth:`load`)."""
        f = self.frame
        ufv_operations.ufv_save(file, f.supercores + self.coordinates + (f.shape, f.masks.data),
                                kind=type(self).__name__)

    @classmethod
    def load(
            cls,
            file,                    # path or file-like (.npz saved by save)
            use_jax: bool = False,
    ) -> '_UniformCoordinatesAtFrame':  # of this class
        """Load what :py:meth:`save` saved; a file saved by another class raises ``ValueError``."""
        *sc, shape, masks = ufv_operations.ufv_load(file, use_jax=use_jax, kind=cls.__name__)
        return cls(_frame_of(tuple(sc[:4]) + (shape, masks)), (sc[4], sc[5]))

    def reverse(
            self,
    ) -> Annotated[
        '_UniformCoordinatesAtFrame',
        Spec(properties='orthonormal frame if self, prefix masks if self'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                  value='(M[0],...,M[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(mD,)',   value='mmD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(mU,)',   value='mmU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR'),
        Spec(name='coordinates.V',                shape='(d,)+K+C+(mU, M)',      real='(mmU[i], M[i])'),
        Spec(name='coordinates.H',                shape='(d,)+K+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # of this class; M[i] = N[d-1-i], mD[i] = nD[d-1-i], mU[i] = nU[d-1-i], sL[i] = rR[d-i], sR[i] = rL[d-i]
        """At the reversed frame (:py:meth:`UT3Frame.reverse`): ``V`` reversed, ``H`` reversed with each slice's bond
        legs exchanged."""
        return self._like(ufv_operations.ufv_coordinates_reverse(self.coordinates), self.frame.reverse())

    def segment(
            self,
            start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
            stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
    ) -> Annotated[
        '_UniformCoordinatesAtFrame',
        Spec(properties='orthonormal frame if self, prefix masks if self'),
        Spec(name='frame.down_tucker_supercore',  shape='(e,)+C+(mD, M)',      real='(mmD[i], M[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(e,)+C+(sL, mU, sR)', real='(msL[i], mmU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(e,)+C+(sL, mD, sL)', real='(msL[i], mmD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(e,)+C+(sR, mD, sR)', real='(msR[i], mmD[i], msR[i+1])'),
        Spec(name='frame.shape',                  len='e'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(e,)+C+(mD,)',   value='mmD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(e,)+C+(mU,)',   value='mmU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(e+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(e+1,)+C+(sR,)', value='msR'),
        Spec(name='coordinates.V',                shape='(e,)+K+C+(mU, M)',      real='(mmU[i], M[i])'),
        Spec(name='coordinates.H',                shape='(e,)+K+C+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')
    ]:  # of this class; e sites, start to stop-1, at the same padded widths; M[i] = N[start+i], and so on
        """The piece at the sites ``start, ..., stop - 1``: the frame's piece (:py:meth:`UT3Frame.segment`) and the
        coordinates at those sites."""
        frame, coordinates = utv_operations.utv_segment(self.frame.data, self.coordinates, start, stop)
        return type(self)(_frame_of(frame), coordinates)

    @classmethod
    def concatenate(
            cls,
            pieces: Sequence,  # objects of this class, in order, one stack K + C
    ) -> '_UniformCoordinatesAtFrame':  # of this class, at the largest padded widths
        """Join pieces end to end: the frames as in :py:meth:`UT3Frame.concatenate` (padded to common widths), the
        coordinates padded alike and concatenated. The gauge is not kept across the join."""
        pieces = bvf._require_pieces(pieces, cls, 'UT3Tangent.from_t3tangent(v) or UT3Cotangent.from_t3cotangent(g)')
        frame, coordinates = utv_operations.utv_concatenate([v.data for v in pieces])
        return cls(_frame_of(frame), coordinates)

    # ---- stacks ---------------------------------------------------------------------------------------------------
    def sum_tangents(
            self: Annotated['_UniformCoordinatesAtFrame', Spec(frame='F')],
            axis: Union[None, int, Sequence[int]] = None,  # one or several of the axes of K; None: all
    ) -> Annotated[
        '_UniformCoordinatesAtFrame',
        Spec(frame='F'),
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR'),
        Spec(name='coordinates.V',                shape='(d,)+T+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',                shape='(d,)+T+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ]:  # of this class; T: K + C without the summed axes of K
        """The sum over the stack ``K`` (``axis`` indexes within ``K``; default all of it)."""
        return self._like(utv_operations.utv_sum_tangent_stack(self.coordinates, len(self.tangent_stack_shape), axis))

    def unstack_tangents(self):  # of this class if K = (), else a nested tuple of them
        """Unstack over ``K`` into a nested tuple shaped like ``K``; every leaf holds the same frame object."""
        tree = utv_operations.utv_unstack_tangent_stack(self.frame.data, self.coordinates)
        return stacking.apply_func_to_leaf_subtrees(tree, self._like, (None, None))

    def unstack_frame(self):  # of this class if C = (), else a nested tuple of them
        """Unstack over ``C`` into a nested tuple shaped like ``C``; the leaves are at different frames, whose ranks
        may differ."""
        paired = utv_operations.utv_unstack_frame_stack(self.frame.data, self.coordinates)
        leaf_structure = (ufv_operations.ufv_leaf_structure(self.d, 4), (None, None))
        return stacking.apply_func_to_leaf_subtrees(
            paired, lambda fv: type(self)(_frame_of(fv[0]), tuple(fv[1])), leaf_structure)

    @classmethod
    def stack_tangents(
            cls,
            tree: Sequence,  # a nested tuple of objects of this class, at one frame
    ) -> '_UniformCoordinatesAtFrame':  # of this class
        """Stack a nested tuple of objects of this class at one frame over a new outer stack ``K``; the inverse of
        :py:meth:`unstack_tangents`. Every leaf must be at the same frame, with the same ``K``."""
        leaves = _flatten_leaves(tree, cls)
        first = leaves[0]
        for t in leaves[1:]:
            first._check_same_frame(t, 'stack_tangents')
        coordinates = utv_operations.utv_stack_tangent_stack(
            stacking.apply_func_to_leaf_subtrees(tree, lambda t: t.coordinates, None))
        return cls(first.frame, coordinates)

    @classmethod
    def stack_frame(
            cls,
            tree: Sequence,  # a nested tuple of objects of this class, at different frames
    ) -> '_UniformCoordinatesAtFrame':  # of this class
        """Stack a nested tuple of objects of this class at different frames over the frame stack ``C``; the inverse
        of :py:meth:`unstack_frame`. The leaves share the padded widths, the mode sizes and the stack ``K``; their
        masks may differ."""
        leaves = _flatten_leaves(tree, cls)
        key = lambda t: (t.frame.uniform_structure[:6], t.tangent_stack_shape, t.shape)
        for t in leaves[1:]:
            if key(t) != key(leaves[0]):
                raise ValueError('stack_frame: every leaf must have the same padded widths, mode sizes and stack K')
        frame_data, coordinates = utv_operations.utv_stack_frame_stack(
            stacking.apply_func_to_leaf_subtrees(tree, lambda t: (t.frame.data, t.coordinates), None))
        return cls(_frame_of(frame_data), coordinates)

    # ---- ragged <-> uniform ---------------------------------------------------------------------------------------
    def _to_ragged(self):
        if not self.stack_shape:
            return self._ragged_class(self.frame.to_t3frame(), _ragged_coordinates(self.frame, self.coordinates))
        sub = self.unstack_tangents() if self.tangent_stack_shape else self.unstack_frame()
        return stacking.apply_func_to_leaf_subtrees(sub, lambda leaf: leaf._to_ragged(), None)

    @classmethod
    def _from_ragged(
            cls,
            x:   'bvf._CoordinatesAtFrame',  # of the ragged twin of this class
            N:   Optional[int],
            nD:  Optional[int],
            nU:  Optional[int],
            rL:  Optional[int],
            rR:  Optional[int],
    ) -> Annotated['_UniformCoordinatesAtFrame', Spec(properties='orthonormal frame if x, prefix masks')]:  # of this class
        if not isinstance(x, cls._ragged_class):
            raise TypeError('%s: expected a %s, got %s' % (cls.__name__, cls._ragged_class.__name__, type(x).__name__))
        frame, pad = _packed_frame(x.frame, N, nD, nU, rL, rR)
        return cls(frame, tuple(ufv_conversions.t3coordinates_to_ut3coordinates(x.coordinates, **pad)))


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class UT3Tangent(_UniformCoordinatesAtFrame):
    """A tangent vector at a uniform frame: the uniform twin of :py:class:`~t3toolbox.tangent_vectors.T3Tangent`,
    a :py:class:`UT3Frame` and coordinates ``(V, H)`` in its slots, two supercores with one slice per site::

        V   (d,) + K + C + (nU, N)          V[i]: real on  up[i]   x  shape[i]
        H   (d,) + K + C + (rL, nD, rR)     H[i]: real on  left[i] x  down[i]  x  right[i+1]

    The masks are the frame's, the same for every vector of the stack ``K``; the padding is don't-care. Element by
    element the vector is the ragged one: its tensor is the sum of the ``2d`` slot networks of
    :py:class:`~t3toolbox.tangent_vectors.T3Tangent`. Any supercores of these shapes are the coordinates of a
    vector; two give the same vector when they differ by a gauge direction (:py:meth:`gauged`). The metric is the
    geometry's (``MANIFOLD.inner``, ``MANIFOLD.norm``), which gauges first. Two tangents combine when their frames are
    the same frame: the same supercore shapes, mode sizes and masks, checked in every mode, and numerically equal real
    entries, checked in safe mode. A covector at a frame is a :py:class:`UT3Cotangent`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> x = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (3, 4, 3), (1, 2, 2, 1))))
    >>> v = t3m.MANIFOLD.randn(x.frame, (2,), entrywise=True)   # K = (2,): any coordinates, not gauged
    >>> print(type(v).__name__, v.tt_coordinates.shape, v.is_gauged())
    UT3Tangent (3, 2, 2, 4, 2) [False False]
    >>> w = v.gauged()                                          # the same vectors, gauged
    >>> print(bool(np.allclose(w.to_dense(), v.to_dense())), w.is_gauged())
    True [ True  True]
    """
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _ragged_class = bvf.T3Tangent

    # ---- the tensor -----------------------------------------------------------------------------------------------
    def to_ut3(
            self,
    ) -> Annotated[
        'ut3.UniformTuckerTensorTrain',
        Spec(name='tucker_supercore',       shape='(d,)+K+C+(m, N)',    real='(mm[i], N[i])'),
        Spec(name='tt_supercore',           shape='(d,)+K+C+(q, m, q)', real='(mq[i], mm[i], mq[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')
    ]:  # m[i] = nD[i] + nU[i]; q[i] = rL[i] + rR[i] for 0 < i < d, q[0] = rL[0], q[d] = rR[d]
        """The vector's tensor as a uniform Tucker tensor train of doubled ranks, with stack ``K + C``.

        The tensor ``x + v`` is ``(x.as_tangent() + v).to_ut3()``, with ``x`` the base point
        (:py:func:`~t3toolbox.backend.algebra.utv_operations.utv_to_ut3`)."""
        tk, tt, shape, (tucker_mask, tt_mask) = utv_operations.utv_to_ut3(self.frame.data, self.coordinates)
        return ut3.UniformTuckerTensorTrain(tk, tt, shape, ut3.UT3Masks(tucker_mask, tt_mask))

    def to_dense(
            self,
            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | K+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | K+C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]')]:
        """The vector's dense tensor (``to_ut3().to_dense(left_boundary, right_boundary)``): its boundary legs are the
        frame's ``left[0]`` and ``right[d]``, closed or kept as for a uniform T3 (:doc:`/boundary_legs`); a closing
        vector per frame (``C + (k,)``) is shared by the stack ``K``."""
        match_types(UT3Tangent.to_dense, locals())

        def over(b):   # a closing vector per frame, broadcast over K
            if b is None or isinstance(b, str) or np.ndim(b) <= 1:
                return b
            return common.get_backend(False, is_jax_ndarray(b))[0].broadcast_to(b, self.stack_shape + np.shape(b)[-1:])
        return self.to_ut3().to_dense(left_boundary=over(left_boundary), right_boundary=over(right_boundary))

    def squash_tails(
            self,
            left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],)')]] = 'ones',
            right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],)')]] = 'ones',
    ) -> Annotated[
        'UT3Tangent',
        Spec(name='frame.down_tucker_supercore',  shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',        shape='(d,)+C+(sL, nU, sR)', real='(msL[i], mnU[i], msR[i+1])'),
        Spec(name='frame.left_tt_supercore',      shape='(d,)+C+(sL, nD, sL)', real='(msL[i], mnD[i], msL[i+1])'),
        Spec(name='frame.right_tt_supercore',     shape='(d,)+C+(sR, nD, sR)', real='(msR[i], mnD[i], msR[i+1])'),
        Spec(name='frame.shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='frame.masks.down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='frame.masks.up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame.masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL'),
        Spec(name='frame.masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR'),
        Spec(name='coordinates.V',                space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='coordinates.H',                space='X', shape='(d,)+K+C+(sL, nD, sR)', real='(msL[i], mnD[i], msR[i+1])')
    ]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end (its one real slot slot 0), sR[d] likewise
        """The vector at the squashed frame (:py:meth:`UT3Frame.squash_tails`), with the same closed tensor.

        The uniform twin of :py:meth:`T3Tangent.squash_tails
        <t3toolbox.tangent_vectors.T3Tangent.squash_tails>`."""
        match_types(UT3Tangent.squash_tails, locals())
        frame, coordinates = utv_operations.utv_squash_tails(self.frame.data, self.coordinates, left_boundary,
                                                             right_boundary)
        return UT3Tangent(_frame_of(frame), coordinates)

    # ---- the gauge ------------------------------------------------------------------------------------------------
    def gauged(
            self: Annotated['UT3Tangent', Spec(frame='F', properties='orthonormal frame')],
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated['UT3Tangent', Spec(frame='F', properties='gauged')]:
        """The same vector in gauged coordinates (the oblique projection along the gauge directions). Needs an
        orthonormal frame, checked in safe mode. Each boundary leg must be open (``None``) or of size 1 (``'ones'``,
        the default) (:doc:`/boundary_legs`).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> g = v.gauged()
        >>> print(type(g).__name__, float(g.gauge_residual()) < 1e-12, bool(np.allclose(g.to_dense(), v.to_dense())))
        UT3Tangent True True
        """
        match_types(UT3Tangent.gauged, locals(), notes=tv_operations._METRIC_NOTES)
        safety_mod.check_numerical_properties(UT3Tangent.gauged, locals())
        return self._gauged(left_boundary, right_boundary, 'UT3Tangent.gauged')

    def _gauged(
            self,
            left_boundary:   Union[None, Literal['ones']],
            right_boundary:  Union[None, Literal['ones']],
            who:             str,
    ) -> 'UT3Tangent':
        """:py:meth:`gauged`, naming ``who`` in its errors, at a frame its caller has checked."""
        return UT3Tangent(self.frame, utv_operations.utv_oblique_gauge_projection(
            self.frame.data, self.coordinates, left_boundary, right_boundary, who=who))

    def gauge_residual(
            self,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The largest violation of the gauge conditions relative to the coordinates' norm, per vector: the
        conditions of :py:meth:`T3Tangent.gauge_residual <t3toolbox.tangent_vectors.T3Tangent.gauge_residual>`,
        on the real entries. A zero vector is gauged. The boundary arguments are those of :py:meth:`gauged`."""
        match_types(UT3Tangent.gauge_residual, locals(), notes=tv_operations._METRIC_NOTES)
        return utv_operations.utv_gauge_residual(self.frame.data, self.coordinates, left_boundary=left_boundary,
                                                 right_boundary=right_boundary, who='UT3Tangent.gauge_residual')

    def is_gauged(
            self,
            atol:            Optional[float] = None,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per vector, where :py:meth:`gauge_residual` is at most ``atol``.

        ``atol=None``: by the precision of the arrays, 1e-9 or 1e-5 in single precision (:py:func:`t3toolbox.safety.comparison_rtol`)."""
        match_types(UT3Tangent.is_gauged, locals(), notes=tv_operations._METRIC_NOTES)
        if atol is None:
            atol = safety_mod.comparison_rtol(self.data)
        return self.gauge_residual(left_boundary, right_boundary) <= atol

    # ---- coordinates ----------------------------------------------------------------------------------------------
    def coordinate_dot(
            self:  Annotated['UT3Tangent', Spec(frame='F')],
            other: Annotated['UT3Tangent', Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare dot of the two coordinate arrays' real entries, per vector; both at the same frame. At an
        orthonormal frame it is the inner product of the tensors when both are gauged; the metric is
        ``MANIFOLD.inner``, which gauges first.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        >>> u, v = t3m.MANIFOLD.randn(frame, (3,)), t3m.MANIFOLD.randn(frame, (3,))   # gauged, K = (3,)
        >>> print(u.coordinate_dot(v).shape)
        (3,)
        >>> bool(np.allclose(u.coordinate_dot(v), np.sum(u.to_dense() * v.to_dense(), axis=(1, 2, 3))))
        True
        """
        match_types(UT3Tangent.coordinate_dot, locals())
        safety_mod.check_numerical_properties(UT3Tangent.coordinate_dot, locals())
        return self._coordinate_dot(other)

    def coordinate_norm(self) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare norm of the coordinates' real entries, per vector (the tensor's norm when gauged at an orthonormal
        frame)."""
        xnp, _, _ = get_backend(True, self.contains_jax)
        return xnp.sqrt(self._coordinate_dot(self))

    def normalized(
            self: Annotated['UT3Tangent', Spec(frame='F', properties='orthonormal frame')],
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated['UT3Tangent', Spec(frame='F', properties='gauged if self')]:
        """Each vector scaled to norm 1: divided by the norm of its tensor, the coordinate norm of its gauged
        coordinates (as ``MANIFOLD.norm``, with the same boundary arguments). Needs an orthonormal frame, checked in
        safe mode.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        >>> n = t3m.MANIFOLD.randn(frame, (2,), entrywise=True).normalized()   # not gauged, K = (2,)
        >>> print(np.round(np.linalg.norm(n.to_dense().reshape(2, -1), axis=1), 12))
        [1. 1.]
        """
        match_types(UT3Tangent.normalized, locals(), notes=tv_operations._METRIC_NOTES)
        safety_mod.check_numerical_properties(UT3Tangent.normalized, locals())
        norm = self._gauged(left_boundary, right_boundary, 'UT3Tangent.normalized').coordinate_norm()
        n_stack = len(self.stack_shape)
        scale = lambda sc: sc * (1.0 / norm).reshape((1,) + self.stack_shape + (1,) * (sc.ndim - 1 - n_stack))
        return UT3Tangent(self.frame, tuple(scale(sc) for sc in self.coordinates))

    def allclose(
            self:  Annotated['UT3Tangent', Spec(frame='F', properties='orthonormal frame')],
            other: Annotated['UT3Tangent', Spec(frame='F')],

            rtol:            Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:            float = 0.0,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per vector, where the two are the same vector: ``||v - w|| <= atol + rtol * max(||v||, ||w||)``,
        the norms of the tensors. Both at the same frame, which must be orthonormal (checked in safe mode): the
        coordinates are gauged before their real entries are compared. The boundary arguments are those of
        :py:meth:`gauged`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)
        >>> print(bool(v.allclose(v.gauged())), bool(v.allclose(2 * v)))
        True False
        """
        match_types(UT3Tangent.allclose, locals(), notes=tv_operations._METRIC_NOTES)
        safety_mod.check_numerical_properties(UT3Tangent.allclose, locals())
        a = self._gauged(left_boundary, right_boundary, 'UT3Tangent.allclose')
        b = other._gauged(left_boundary, right_boundary, 'UT3Tangent.allclose')
        if rtol is None:
            rtol = safety_mod.comparison_rtol(a.coordinates + b.coordinates)
        xnp, _, _ = common.get_backend(True, a.contains_jax or b.contains_jax)
        return (a - b).coordinate_norm() <= atol + rtol * xnp.maximum(a.coordinate_norm(), b.coordinate_norm())

    # ---- sampling -------------------------------------------------------------------------------------------------
    def probe(
            self,
            ww: Annotated[
                'ut3.PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',  # not None: PackedVectors has no place for an open right leg, a limitation
    ) -> Annotated[
        'ut3.PackedVectors',
        Spec(name='array',      space='P⊗V_i*', shape='(d,)+F+W+K+C+[(rL[0],)]+(N,)', real='(N[i],)'),
        Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
    ]:  # J v
        """Probe the vector's tensor (``J v``): the uniform twin of
        :py:meth:`T3Tangent.probe <t3toolbox.tangent_vectors.T3Tangent.probe>`, with ``ww`` and the result
        :py:class:`~t3toolbox.uniform_tucker_tensor_train.PackedVectors` of this tangent's mode sizes and its frame's
        ``N``. ``ww`` is refused as in :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.probe`.
        The adjoint is :py:meth:`UT3Frame.probe_transpose`.

        The boundary legs are closed with ones (the default), with a given vector (one per stack element, or one per
        sample), or left open (``None``): an open left leg is an axis of the result before the mode edge. The right
        leg cannot be open here (a ``ValueError``): a :py:class:`~.PackedVectors` keeps the edge last, and the leg
        would follow it; the backend's :py:func:`~t3toolbox.backend.sampling.ut3_sampling.ut3_probe` returns it. See
        :doc:`/boundary_legs`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, entrywise=True)
        >>> ww = [np.random.randn(2, N) for N in (10, 11, 12)]          # probe stack W = (2,)
        >>> zz = v.probe(ut3.PackedVectors.pack(ww))
        >>> print(zz.array.shape, zz.unpack()[0].shape)                 # (d,) + W + (N,); mode 0: W + (N0,)
        (3, 2, 12) (2, 10)
        >>> print(bool(np.allclose(zz.unpack()[0], np.einsum('ijk,wj,wk->wi', v.to_dense(), ww[1], ww[2]))))
        True
        """
        match_types(UT3Tangent.probe, locals(), given={'F': packing._box(order, 'UT3Tangent.probe')},
                    notes={**ut3._sample_notes(self.shape, self.frame.N, order, ww=ww),
                           'right_boundary': ut3._NO_OPEN_RIGHT_LEG})
        z = utv_sampling.utv_probe(self.frame.data, self.coordinates, ww.array, order=order,
                                   left_boundary=left_boundary, right_boundary=right_boundary)
        return ut3.PackedVectors(z, self.shape)

    def apply(
            self,
            ww: Annotated[
                'ut3.PackedVectors',
                Spec(name='array',      space='P⊗V_i', shape='(d,)+F_in[i]+W+(N,)', real='(N[i],)'),
                Spec(name='mode_sizes', value='(N[0],...,N[d-1])')
            ],  # input jets
            order: Tuple[int, ...] = (),  # the jet shape; F=tuple(n+1 for n in order)

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='z', space='P', shape='F+W+K+C+[(rL[0],)]+[(rR[d],)]')]:
        """Contract the vector's tensor with ``ww`` in every mode (``J v``); stacked ``W + K + C``. The uniform twin
        of :py:meth:`T3Tangent.apply <t3toolbox.tangent_vectors.T3Tangent.apply>`, ``ww`` packed as for
        :py:meth:`probe`. The adjoint is :py:meth:`UT3Frame.apply_transpose`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, entrywise=True)
        >>> ww = (np.random.randn(10), np.random.randn(11), np.random.randn(12))
        >>> bool(np.isclose(v.apply(ut3.PackedVectors.pack(ww)), np.einsum('ijk,i,j,k->', v.to_dense(), *ww)))
        True
        """
        match_types(UT3Tangent.apply, locals(), given={'F': packing._box(order, 'UT3Tangent.apply')},
                    notes=ut3._sample_notes(self.shape, self.frame.N, order, ww=ww))
        return utv_sampling.utv_apply(self.frame.data, self.coordinates, ww.array, order=order,
                                      left_boundary=left_boundary, right_boundary=right_boundary)

    def entries(
            self,
            index: Annotated[NDArray, Spec(space='index^d', tags='int', shape='(d,)+W')],  # one array, not bool

            left_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rL[0],) | C+(rL[0],) | W+C+(rL[0],)')]
            ] = 'ones',
            right_boundary: Union[
                None, Literal['ones'], Annotated[NDArray, Spec(shape='(rR[d],) | C+(rR[d],) | W+C+(rR[d],)')]
            ] = 'ones',
    ) -> Annotated[NDArray, Spec(name='z', space='Y*', shape='W+K+C+[(rL[0],)]+[(rR[d],)]')]:
        """Entries of the vector's tensor at ``index`` (one integer array ``(d,) + W``, as for
        :py:meth:`~t3toolbox.uniform_tucker_tensor_train.UniformTuckerTensorTrain.entries`), without forming it. The
        adjoint is :py:meth:`UT3Frame.entries_transpose`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((10, 11, 12), (5, 6, 4), (1, 2, 3, 1)))
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x).frame, entrywise=True)
        >>> bool(np.isclose(v.entries(np.array([3, 5, 7])), v.to_dense()[3, 5, 7]))
        True
        """
        match_types(UT3Tangent.entries, locals(), notes=ut3._sample_notes(self.shape, self.frame.N, (), index=index))
        return utv_sampling.utv_entries(self.frame.data, self.coordinates, index,
                                        left_boundary=left_boundary, right_boundary=right_boundary)

    # ---- augmented frames --------------------------------------------------------------------------------------------
    def align_augmented(
            self: Annotated['UT3Tangent', Spec(limitations='squashed')],
            split: Tuple[int, int],  # the pair Na, Rb that UT3BasePoint.augmented returns

            tucker_ranks: Optional[
                Annotated[Union[Sequence[int], NDArray], Spec(len='d')]
            ] = None,  # output: one per mode, or HOST int (d,)+C; None = the frame's own
            tt_ranks: Optional[
                Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]
            ] = None,  # output: one per bond, or HOST int (d+1,)+C; None = the frame's own

            sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
            update:   Collection[str] = ('D', 'U', 'L', 'R'),               # as T3Tangent.align_augmented
    ) -> Tuple[
        Annotated[
            'UT3Frame',
            Spec(properties='orthonormal frame'),
            Spec(name='down_tucker_supercore',  shape='(d,)+C+(new_nD, N)',              real='(mnew_nD[i], N[i])'),
            Spec(name='up_tt_supercore',        shape='(d,)+C+(new_rL, new_nU, new_rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])'),
            Spec(name='left_tt_supercore',      shape='(d,)+C+(new_rL, new_nD, new_rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])'),
            Spec(name='right_tt_supercore',     shape='(d,)+C+(new_rR, new_nD, new_rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+C+(new_nD,)',   value='mnew_nD'),
            Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+C+(new_nU,)',   value='mnew_nU'),
            Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(new_rL,)', value='mnew_rL'),
            Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(new_rR,)', value='mnew_rR')
        ],  # the aligned frame, block layout, new blocks real-first, at the output ranks and the same padded widths
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ]:
        """One alignment step of this tangent's block-layout augmented frame: the uniform twin of
        :py:meth:`T3Tangent.align_augmented <t3toolbox.tangent_vectors.T3Tangent.align_augmented>`. The old blocks
        are the leading ``split = (Na, Rb)`` slots (:py:meth:`UT3BasePoint.augmented` returns it); the new blocks come out
        real-first at the output counts' widths. It works on block-layout frames only; a compacted frame (the loop
        twin's output) has no split. See :doc:`/aligned_augmented_frame`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> x_old = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1)))
        >>> p, split = ubv.UT3BasePoint.augmented(x_old, (3, 4, 3), (1, 3, 3, 1))
        >>> hint = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1)))
        >>> F1, movement = t3m.MANIFOLD.project_ambient(p.frame, hint).align_augmented(split)
        >>> bool(F1.is_orthogonal()), float(movement) > 0
        (True, True)
        """
        match_types(UT3Tangent.align_augmented, locals())
        if tucker_ranks is not None and tt_ranks is not None:
            tucker_ranks, tt_ranks = _manifold_ranks(self.shape, tucker_ranks, tt_ranks, self.frame_stack_shape, sharing, 'UT3Tangent.align_augmented')
        frame, movement = uniform_augmented_frames.utv_align_augmented_frame(
            self.frame.data, self.coordinates, split, tucker_ranks, tt_ranks, sharing=sharing, update=update)
        return _frame_of(frame), movement

    # ---- edge weights (experimental) ------------------------------------------------------------------------------
    def absorb_weights(
            self:     Annotated['UT3Tangent', Spec(frame='F')],
            weights:  'UT3FrameWeights',  # at this frame: its stack C exactly, its masks the slots'
    ) -> Annotated['UT3Tangent', Spec(frame='F')]:
        """The coordinates with the metric ``weights`` absorbed (``up`` into ``V``; ``down``, ``left``, ``right``
        into ``H``), at the same frame: the uniform twin of
        :py:meth:`T3Tangent.absorb_weights <t3toolbox.tangent_vectors.T3Tangent.absorb_weights>`. Its
        :py:meth:`coordinate_norm` is :py:meth:`weighted_norm`. The result is not gauged in general."""
        match_types(UT3Tangent.absorb_weights, locals())
        return UT3Tangent(self.frame, ufv_operations.ufv_absorb_weights(self.coordinates, self._coordinate_masks,
                                                                        weights.data))

    def weighted_norm(
            self,
            weights: 'UT3FrameWeights',  # at this frame: its stack C exactly, its masks the slots'
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The coordinate norm with the metric ``weights`` absorbed (Grasedyck-Kramer); ``weights`` has the frame
        stack ``C`` exactly (:py:func:`~t3toolbox.backend.algebra.utv_operations.ufv_weighted_norm`)."""
        match_types(UT3Tangent.weighted_norm, locals())
        return utv_operations.ufv_weighted_norm(self.coordinates, self.frame.shape, self._coordinate_masks, weights.data,
                                                len(self.stack_shape))

    def weighted_inner(
            self:  Annotated['UT3Tangent', Spec(frame='F')],
            other: Annotated['UT3Tangent', Spec(frame='F')],
            weights:  'UT3FrameWeights',  # at this frame: its stack C exactly, its masks the slots'
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The coordinate dot with the metric ``weights`` absorbed into both; at the same frame."""
        match_types(UT3Tangent.weighted_inner, locals())
        safety_mod.check_numerical_properties(UT3Tangent.weighted_inner, locals())
        return utv_operations.ufv_weighted_inner(self.coordinates, other.coordinates, self.frame.shape,
                                                 self._coordinate_masks, weights.data, len(self.stack_shape))

    # ---- ragged <-> uniform ---------------------------------------------------------------------------------------
    def to_t3tangent(self):  # a T3Tangent if unstacked, else a nested tree (shaped like the stack) of unstacked ones
        """The ragged :py:class:`~t3toolbox.tangent_vectors.T3Tangent`; stacked, a nested tuple shaped like
        ``K + C`` of unstacked ones (a ragged tangent cannot carry ranks that vary across ``C``).

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.manifold as t3m
        >>> import t3toolbox.uniform_tangent_vectors as ubv
        >>> np.random.seed(0)
        >>> v = t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame)
        >>> u = ubv.UT3Tangent.from_t3tangent(v, N=8)                     # padded to N = 8
        >>> print(u.tucker_coordinates.shape, bool(np.allclose(u.to_t3tangent().to_dense(), v.to_dense())))
        (3, 3, 8) True
        """
        return self._to_ragged()

    @classmethod
    def from_t3tangent(
            cls,
            tangent:  bvf.T3Tangent,
            N:        Optional[int] = None,  # padded mode size  (default max(N[i]))
            nD:       Optional[int] = None,  # padded down rank  (default max(nD[i]))
            nU:       Optional[int] = None,  # padded up rank    (default max(nU[i]))
            rL:       Optional[int] = None,  # padded left rank  (default max(rL[i]))
            rR:       Optional[int] = None,  # padded right rank (default max(rR[i]))
    ) -> Annotated['UT3Tangent', Spec(properties='orthonormal frame if tangent, prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.tangent_vectors.T3Tangent` into a uniform one; the inverse of
        :py:meth:`to_t3tangent` on one tangent. The frame and the coordinates are padded to the same widths. A padded
        size below the object's size raises ``ValueError``."""
        return cls._from_ragged(tangent, N, nD, nU, rL, rR)


@dataclass(frozen=True, eq=False, repr=False)   # restates the coordinates' field with their space
class UT3Cotangent(_UniformCoordinatesAtFrame):
    """A covector at a uniform frame: the uniform twin of
    :py:class:`~t3toolbox.tangent_vectors.T3Cotangent`, coordinates ``γ = (V, H)`` in the frame's slots,
    read as the linear functional ``v ↦ γ · (the gauged coordinates of v)`` (:py:meth:`pair`)::

        V   (d,) + K + C + (nU, N)          V[i]: real on  up[i]   x  shape[i]
        H   (d,) + K + C + (rL, nD, rR)     H[i]: real on  left[i] x  down[i]  x  right[i+1]

    The masks are the frame's; the padding is don't-care. Two coordinate arrays give the same covector when they
    differ by something orthogonal to the gauged coordinates. The Riesz map (``MANIFOLD.riesz``) turns a covector into
    the vector it represents. The transposes of the sampling maps return covectors
    (:py:meth:`UT3Frame.probe_transpose`). A covector has no tensor: no ``to_ut3``, ``to_dense`` or ``gauged``.
    Arithmetic, stacks and constructors are those of :py:class:`UT3Tangent`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.manifold as t3m
    >>> np.random.seed(0)
    >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
    >>> ww = ut3.PackedVectors.pack([np.random.randn(4, N) for N in (5, 6, 7)])
    >>> g = frame.apply_transpose(ww, np.random.randn(4))           # v -> sum over w of c[w] v(ww[w])
    >>> v = t3m.MANIFOLD.randn(frame, entrywise=True)               # a vector, not gauged
    >>> print(type(g).__name__, bool(np.isclose(g.pair(v), t3m.MANIFOLD.inner(t3m.MANIFOLD.riesz(g), v))))
    UT3Cotangent True
    """
    coordinates: Tuple[
        Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ]

    _ragged_class = bvf.T3Cotangent

    def pair(
            self: Annotated['UT3Cotangent', Spec(frame='F', properties='orthonormal frame')],
            v:    Annotated[UT3Tangent, Spec(frame='F')],
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The covector applied to the vector ``v``: ``v`` gauged, then the coordinate dot of the real entries. Both
        at the same frame, which must be orthonormal (checked in safe mode). The boundary arguments are those of
        :py:meth:`UT3Tangent.gauged`.

        Examples
        --------
        >>> import numpy as np
        >>> import t3toolbox.tucker_tensor_train as t3
        >>> import t3toolbox.uniform_tucker_tensor_train as ut3
        >>> import t3toolbox.manifold as t3m
        >>> np.random.seed(0)
        >>> frame = t3m.MANIFOLD.base_point(ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1)))).frame
        >>> ww = [np.random.randn(4, N) for N in (5, 6, 7)]
        >>> c = np.random.randn(4, 2)                                  # W + K
        >>> g = frame.apply_transpose(ut3.PackedVectors.pack(ww), c)   # two covectors, v -> sum over w of c[w] v(ww[w])
        >>> v = t3m.MANIFOLD.randn(frame, (2,), entrywise=True)        # two vectors, not gauged
        >>> print(g.pair(v).shape)                                     # one value per pair
        (2,)
        >>> V = v.to_dense()                                           # K + (5, 6, 7)
        >>> bool(np.allclose(g.pair(v), np.einsum('wk,kabc,wa,wb,wc->k', c, V, *ww)))
        True
        """
        match_types(UT3Cotangent.pair, locals(), notes=tv_operations._METRIC_NOTES)
        safety_mod.check_numerical_properties(UT3Cotangent.pair, locals())
        return self._coordinate_dot(v._gauged(left_boundary, right_boundary, 'UT3Cotangent.pair'))

    def coordinate_dot(
            self: Annotated['UT3Cotangent', Spec(frame='F')],
            v:    Annotated[UT3Tangent, Spec(frame='F')],
    ) -> Annotated[NDArray, Spec(shape='K+C')]:
        """The bare dot of the coordinates' real entries with ``v``'s, per vector; equal to :py:meth:`pair` when ``v``
        is gauged or the covector came from a transpose."""
        match_types(UT3Cotangent.coordinate_dot, locals())
        safety_mod.check_numerical_properties(UT3Cotangent.coordinate_dot, locals())
        return self._coordinate_dot(v)

    def allclose(
            self:  Annotated['UT3Cotangent', Spec(frame='F', properties='orthonormal frame')],
            other: Annotated['UT3Cotangent', Spec(frame='F')],

            rtol:            Optional[float] = None,  # None: the ambient default (safety.comparison_rtol)
            atol:            float = 0.0,
            left_boundary:   Union[None, Literal['ones']] = 'ones',
            right_boundary:  Union[None, Literal['ones']] = 'ones',
    ) -> Annotated[NDArray, Spec(tags='bool', shape='K+C')]:
        """True, per covector, where the two are the same covector: their Riesz images are close as vectors
        (``||Π(g - h)|| <= atol + rtol * max(||Π g||, ||Π h||)``). Both at the same frame, which must be orthonormal
        (checked in safe mode). The boundary arguments are those of :py:meth:`pair`."""
        match_types(UT3Cotangent.allclose, locals(), notes=tv_operations._METRIC_NOTES)
        safety_mod.check_numerical_properties(UT3Cotangent.allclose, locals())
        project = lambda g: UT3Tangent(self.frame, utv_operations.utv_orthogonal_gauge_projection(
            self.frame.data, g.coordinates, left_boundary=left_boundary, right_boundary=right_boundary,
            who='UT3Cotangent.allclose'))
        a, b = project(self), project(other)
        if rtol is None:
            rtol = safety_mod.comparison_rtol(a.coordinates + b.coordinates)
        xnp, _, _ = common.get_backend(True, a.contains_jax or b.contains_jax)
        return (a - b).coordinate_norm() <= atol + rtol * xnp.maximum(a.coordinate_norm(), b.coordinate_norm())

    # ---- ragged <-> uniform ---------------------------------------------------------------------------------------
    def to_t3cotangent(self):  # a T3Cotangent if unstacked, else a nested tree (shaped like the stack) of unstacked ones
        """The ragged :py:class:`~t3toolbox.tangent_vectors.T3Cotangent`; stacked, a nested tuple shaped like
        ``K + C`` of unstacked ones."""
        return self._to_ragged()

    @classmethod
    def from_t3cotangent(
            cls,
            cotangent:  bvf.T3Cotangent,
            N:          Optional[int] = None,  # padded mode size  (default max(N[i]))
            nD:         Optional[int] = None,  # padded down rank  (default max(nD[i]))
            nU:         Optional[int] = None,  # padded up rank    (default max(nU[i]))
            rL:         Optional[int] = None,  # padded left rank  (default max(rL[i]))
            rR:         Optional[int] = None,  # padded right rank (default max(rR[i]))
    ) -> Annotated['UT3Cotangent', Spec(properties='orthonormal frame if cotangent, prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.tangent_vectors.T3Cotangent` into a uniform one; the inverse of
        :py:meth:`to_t3cotangent` on one covector."""
        return cls._from_ragged(cotangent, N, nD, nU, rL, rR)


def ut3_orthogonal_representations(
        x: Annotated[ut3.UniformTuckerTensorTrain, Spec(point='X', properties='orthogonal(tt[d-1]) if already_left_orthogonal')],
        already_left_orthogonal:  bool = False,  # x's TT cores are left-orthogonal and its Tucker cores orthonormal

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Annotated[UT3BasePoint, Spec(point='X', properties='orthonormal frame, prefix masks if x')]:  # x at an orthonormal frame
    '''``x`` with an orthonormal frame at it: the frame and ``x``'s centers. The uniform twin of
    :py:func:`~t3toolbox.tangent_vectors.t3_orthogonal_representations`, element by element, with the same
    boundary arguments (a closing vector has the leg's real length). The masks of the frame are prefix masks from the
    representation's ranks, except the two boundary legs ``left[0]`` and ``right[d]``, which keep ``x``'s masks
    (:py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations`).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_tangent_vectors as ubv
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (2, 3, 2), (1, 2, 2, 1)))
    >>> p = ubv.ut3_orthogonal_representations(x)
    >>> print(type(p).__name__, p.frame.shape, bool(p.frame.is_orthogonal()), bool(p.is_consistent()))
    UT3BasePoint (4, 5, 6) True True
    >>> print(bool(p.to_ut3().allclose(x)))
    True
    '''
    match_types(ut3_orthogonal_representations, locals())
    safety_mod.check_numerical_properties(ut3_orthogonal_representations, locals())
    frame_data, coordinate_data = ufv_conversions.ut3_orthogonal_representations(
        x.data, already_left_orthogonal=already_left_orthogonal, left_boundary=left_boundary,
        right_boundary=right_boundary)
    return UT3BasePoint(_frame_of(frame_data), tuple(coordinate_data[:2]))

# --------------------------------------------------------------------------------------------------
# Edge weights (experimental)
# --------------------------------------------------------------------------------------------------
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
    uniform twin of :py:class:`~t3toolbox.tangent_vectors.T3FrameWeights`.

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
    >>> np.random.seed(0)
    >>> x  = t3.TuckerTensorTrain.randn((6, 7, 8), (2, 2, 2), (1, 2, 2, 1), stack_shape=(2,))
    >>> ux = ut3.UniformTuckerTensorTrain.from_t3(x)
    >>> p, sigma = ubvf.ut3svd_orthogonal_representations(ux)     # the frame the singular values belong to
    >>> frame = p.frame
    >>> v = t3m.MANIFOLD.randn(frame, (3,), entrywise=True)   # 3 tangents at each of 2 base points
    >>> print(frame.stack_shape, v.stack_shape)            # C, then K + C
    (2,) (3, 2)

    The metric is built from the base point's singular values, so it carries ``C`` -- and pairs directly
    with the ``K``-stack of tangents there:

    >>> W = ubvf.UT3FrameWeights.from_ut3weights(sigma).reciprocal()
    >>> print(W.stack_shape)                               # C, NOT K + C
    (2,)
    >>> print(np.asarray(v.weighted_norm(W)).shape)        # one norm per stacked tangent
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
        :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_reciprocal_weights`."""
        return _frame_weights_from_data(ufv_operations.ufv_reciprocal_weights(self.data))

    def sqrt(self) -> Annotated['UT3FrameWeights', Spec(properties='prefix masks if self')]:
        """Elementwise ``sqrt`` on the real slots of all four families; the padding stays a canonical,
        finite zero (masks unchanged)."""
        return _frame_weights_from_data(ufv_operations.ufv_sqrt_weights(self.data))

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
        return _frame_weights_from_data(ufv_operations.ufv_concatenate_weights(self.data, other.data))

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
        return _frame_weights_from_data(ufv_operations.ufv_kronecker_weights(self.data, other.data))

    # ----------------------------------------------------------------- constructors
    @classmethod
    def from_ut3weights(
            cls,
            weights: 'ut3.UT3Weights',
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
        return _frame_weights_from_data(ufv_operations.ufv_weights_from_ut3_weights(weights.data))

    # ----------------------------------------------------------------- ragged <-> uniform conversions
    @staticmethod
    def from_t3frameweights(
            weights:  'bvf.T3FrameWeights',
            nD:       Optional[int] = None,  # padded down rank  (default max); pass to match the tangent's pad
            nU:       Optional[int] = None,  # padded up rank    (default max)
            rL:       Optional[int] = None,  # padded left rank  (default max)
            rR:       Optional[int] = None,  # padded right rank (default max)
    ) -> Annotated['UT3FrameWeights', Spec(properties='prefix masks')]:
        """Pack a ragged :py:class:`~t3toolbox.tangent_vectors.T3FrameWeights` into a uniform one.

        Pass the padded sizes to match the tangent these weights will pair with (e.g. from
        ``frame.uniform_structure``); the defaults pad tightly to the weights' own max ranks.

        Raises
        ------
        ValueError
            If a padded rank is below a rank of the weights.
        """
        match_types(UT3FrameWeights.from_t3frameweights, locals())
        return _frame_weights_from_data(
            ufv_conversions.t3frameweights_to_ut3frameweights(weights.data, nD=nD, nU=nU, rL=rL, rR=rR))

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
            rtol = safety_mod.comparison_rtol(self.supercores + other.supercores)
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
        :py:class:`~t3toolbox.tangent_vectors.T3FrameWeights`. Stacked: a nested tree of them (a
        varying-rank stack has no single stacked ragged weight -- the :py:meth:`UT3Frame.to_t3frame`
        pattern)."""
        def _wrap(res):
            if common.is_ndarray(res[0][0]):   # res = (down, up, left, right) leaf
                return bvf.T3FrameWeights(*res)
            return tuple(_wrap(w) for w in res)

        return _wrap(ufv_conversions.ut3frameweights_to_t3frameweights(self.data))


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


def ut3svd_orthogonal_representations(
        x:               ut3.UniformTuckerTensorTrain,
        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
        **t3svd_kwargs,  # passed to UniformTuckerTensorTrain.t3svd (max_*_ranks, sharing, ...)
) -> Tuple[
    Annotated[
        UT3BasePoint,
        Spec(properties='orthonormal frame, prefix masks')
    ],  # the T3-SVD of x at an orthonormal frame in the T3-SVD's gauge (its Tucker basis the singular one)
    Annotated[
        'ut3.UT3Weights',
        Spec(properties='prefix masks'),
        Spec(name='tucker_weight_supercore', shape='(d,)+C+(m,)',   real='(mm[i],)'),
        Spec(name='tt_weight_supercore',     shape='(d+1,)+C+(k,)', real='(mk[i],)'),
        Spec(name='masks.tucker_edge_mask',  tags='HOST bool', shape='(d,)+C+(m,)',   value='mm'),
        Spec(name='masks.tt_edge_mask',      tags='HOST bool', shape='(d+1,)+C+(k,)', value='mk')
    ],  # the singular values; m and k the ranks of the T3-SVD
]:
    '''The T3-SVD of ``x`` at an orthonormal frame whose Tucker basis is the singular basis, with the singular
    values: the uniform twin of :py:func:`~t3toolbox.tangent_vectors.t3svd_orthogonal_representations`
    (``x.t3svd(left_boundary=..., right_boundary=..., **t3svd_kwargs)``, then :py:func:`ut3_orthogonal_representations`
    with ``already_left_orthogonal=True``).'''
    match_types(ut3svd_orthogonal_representations, locals())
    xs, tucker_svals, tt_svals = x.t3svd(left_boundary=left_boundary, right_boundary=right_boundary, **t3svd_kwargs)
    return (ut3_orthogonal_representations(xs, already_left_orthogonal=True, left_boundary=None, right_boundary=None),
            ut3.UT3Weights(tucker_svals, tt_svals, xs.masks))


if common.jax_available:
    import jax

    # UT3Frame as a jax pytree: the four supercores are the (traced) children; the static aux_data is (shape,
    # UT3FrameMasks), value-hashed, so a rebuilt but identical frame is the same jit cache key
    # (test_mask_rebuild_does_not_recompile). See docs/contributor/uniform_pytree_composition.md.
    jax.tree_util.register_pytree_node(
        UT3Frame,
        lambda x: ((x.down_tucker_supercore, x.up_tt_supercore,
                    x.left_tt_supercore, x.right_tt_supercore),
                   (x.shape, x.masks)),
        lambda aux, children: UT3Frame(children[0], children[1], children[2], children[3],
                                       aux[0], aux[1]),
    )
    # The base point, tangent and cotangent: the frame (a node, its masks in its aux) and the two supercores of
    # centers or coordinates are the children, no aux. A tangent that crosses a jit boundary does not recompile when
    # the frame's values change; the same-frame guard's numerical part skips under a trace.
    for _cls in (UT3BasePoint, UT3Tangent, UT3Cotangent):
        jax.tree_util.register_pytree_node(
            _cls,
            lambda x: ((x.frame, x.centers if isinstance(x, UT3BasePoint) else x.coordinates), None),
            (lambda cls: lambda aux_data, children: cls(children[0], tuple(children[1])))(_cls),
        )
    # UT3FrameWeights: the four weight supercores are traced children (float PARAMETERS), the mask holder
    # is value-hashed static aux (boolean STRUCTURE). No `shape` -- weights have no physical legs.
    jax.tree_util.register_pytree_node(
        UT3FrameWeights,
        lambda w: (w.supercores, w.masks),
        lambda aux, children: UT3FrameWeights(*children, aux),
    )


# --------------------------------------------------------------------------------------------------
# The aligned augmented frame (frontend twins of backend.algebra.uniform_augmented_frames)
# --------------------------------------------------------------------------------------------------

# A ragged old point: the way out, beside its refusal.
_X_OLD_NOTES = {'x_old': 'A TuckerTensorTrain becomes a UniformTuckerTensorTrain with '
                         'UniformTuckerTensorTrain.from_t3(x_old, N=...).'}


def _manifold_ranks(
        shape:         Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # per mode, or HOST int (d,)+C
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  # per bond, or HOST int (d+1,)+C
        stack_shape:   Annotated[Tuple[int, ...], Spec(value='C')],
        sharing:       Optional[Annotated[Sequence, Spec(len='d')]],               # a hashable group label per mode
        who:           str,
) -> Tuple[Union[Sequence[int], NDArray], Union[Sequence[int], NDArray]]:          # in the forms given, if a manifold has them
    """:py:func:`~t3toolbox.backend.algebra.ranks.manifold_ranks` of ranks each given per mode or per mode and stack element."""
    n, r = np.asarray(tucker_ranks), np.asarray(tt_ranks)
    if n.ndim == 1 and r.ndim == 1:
        return ranks.manifold_ranks(shape, tuple(tucker_ranks), tuple(tt_ranks), sharing, who)
    full = lambda a: np.broadcast_to(a.reshape(a.shape + (1,) * (1 + len(stack_shape) - a.ndim)), a.shape[:1] + tuple(stack_shape))
    return ranks.manifold_ranks(shape, full(n), full(r), sharing, who)


def _old_base_point_data(
        x_old:    'ut3.UniformTuckerTensorTrain',
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],
        who:      str,
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rR,)', value='mrR')],
            ],
            Spec(name='masks')
        ],
    ],  # the frame's; the empty frame for a structurally zero x_old
    Optional[
        Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ]
    ],  # the centers; None for a structurally zero x_old
]:
    """The old point at its frame, at its own ranks: checked, orthogonalized."""
    if not isinstance(x_old, ut3.UniformTuckerTensorTrain):
        hint = (' (convert a TuckerTensorTrain with UniformTuckerTensorTrain.from_t3(x_old, N=...))'
                if hasattr(x_old, 'tucker_cores') else '')
        raise TypeError('%s: x_old must be a UniformTuckerTensorTrain, got %s%s' % (who, type(x_old).__name__, hint))
    tucker, tt = np.asarray(x_old.tucker_ranks), np.asarray(x_old.tt_ranks)
    zero = np.any(tucker == 0, axis=0) | np.any(tt[1:-1] == 0, axis=0)
    if np.any(zero):
        if not np.all(zero):
            raise ValueError('%s: the stack mixes structurally zero and nonzero old points; align the elements '
                             'separately' % who)
        return uniform_augmented_frames.ufv_empty_frame(x_old.shape, x_old.N, x_old.stack_shape,
                                                     use_jax=common.tree_contains_jax(x_old.supercores)), None
    if sharing is not None and safety_mod.checks_active(*x_old.supercores):
        safety_mod.require(bool(np.all(x_old.has_shared_tucker_factors(sharing))),
                           '%s: x_old does not have tied Tucker factors under sharing=%r (share it first)'
                           % (who, tuple(sharing)))
    return ufv_conversions.ut3_orthogonal_representations(x_old.data)


@ft.lru_cache(maxsize=None)     # one function per projection: the whole-loop jit keys on it
def _projection_on_data(
        project: Callable,  # project(frame, hint) -> a UT3Tangent at frame
) -> Callable:  # (frame data, hint) -> the tangent's coordinates
    """A projection on frontend objects as the backend loop calls it, on raw data."""
    return lambda frame, hint: project(_frame_of(frame), hint).coordinates


def ufv_aligned_augmented_frame(
        old_frame: Annotated[
            UT3Frame,
            Spec(name='down_tucker_supercore',  shape='(d,)+(old_nD, N)',              real='(mold_nD[i], N[i])'),
            Spec(name='up_tt_supercore',        shape='(d,)+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])'),
            Spec(name='left_tt_supercore',      shape='(d,)+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])'),
            Spec(name='right_tt_supercore',     shape='(d,)+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])'),
            Spec(name='shape',                  value='(N[0],...,N[d-1])'),
            Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+(old_nD,)',   value='mold_nD'),
            Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+(old_nU,)',   value='mold_nU'),
            Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+(old_rL,)', value='mold_rL'),
            Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+(old_rR,)', value='mold_rR')
        ],  # of the old point, whatever its ranks
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1
        hint:          Any,                                                        # opaque: handed to `project` unread
        project:       Callable,                                                   # project(frame, hint) -> a UT3Tangent
                                                                                   #   at frame, e.g.
                                                                                   #   MANIFOLD.project_ambient
        level_widths:  Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared

        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                       # the whole loop as one jax.jit; project must be traceable
) -> Tuple[
    Annotated[
        UT3Frame,
        Spec(properties='orthonormal frame, prefix masks'),
        Spec(name='down_tucker_supercore',  shape='(d,)+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='up_tt_supercore',        shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='left_tt_supercore',      shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='right_tt_supercore',     shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='shape',                  value='(N[0],...,N[d-1])'),
        Spec(name='masks.down_mask',        tags='HOST bool', shape='(d,)+(nD,)',   value='mnD'),
        Spec(name='masks.up_mask',          tags='HOST bool', shape='(d,)+(nU,)',   value='mnU'),
        Spec(name='masks.frame_left_mask',  tags='HOST bool', shape='(d+1,)+(rL,)', value='mrL'),
        Spec(name='masks.frame_right_mask', tags='HOST bool', shape='(d+1,)+(rR,)', value='mrR')
    ],  # the aligned frame at level_widths
    Annotated[NDArray, Spec(name='movements', shape='(passes,)')],  # the movement of each pass
]:
    """The uniform twin of :py:func:`~t3toolbox.tangent_vectors.fv_aligned_augmented_frame`, and the frontend twin of
    :py:func:`~t3toolbox.backend.algebra.uniform_augmented_frames.ufv_aligned_augmented_frame`: an augmented frame of the old
    point whose new directions are aligned with a hint, returned at a level's padded widths.

    **Purpose, method, fixed point, properties** are those of the ragged twin, whose docstring explains them; the user
    guide is :doc:`/aligned_augmented_frame`. In short, it biases the new directions of every rank store toward the hint's tangent
    projection. It does so by a fixed-point iteration (oversampled passes, a truncating pass, then two-colour
    ``(('D', 'L'), ('U', 'R'))`` pairs).

    At a fixed point, every store's completion spans the leading new directions of its own content, given the other
    stores' completions, so one more pass moves nothing. The completions are then a stationary point of the captured
    hint energy ``‖Π_{T(F)} hint‖²`` (proved for matrices, measured on T3s) but generally not a maximum of it: rotating
    one store's completion alone never lowers that energy and generically raises it at second order. In measurements on
    small trees, they are a strict local maximum of the cone merit, one of many.

    The hint-free start depends on the representation, slot signs included, and the aligned output does not, to ``tol``.

    **What is uniform about it.**

    - Internally every rank slot is ``[old block | new block]`` (block layout): the old frame as its masks give it
      (gappy patterns are fine), then the completions. :py:meth:`UT3BasePoint.augmented` returns that layout and its
      split.
      This function returns the frame COMPACTED to ``level_widths``: real slots first, prefix masks. That is the
      structure of the frame ``ut3_orthogonal_representations`` gives a point padded to that level, so Newton can
      start from it without recompiling. The level of a uniform T3 at ranks ``n``, ``r`` with padded mode size ``N``
      is ``ufv_frame_widths(N, max(n), max(r))``
      (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths`).
    - ``project(frame, hint)`` receives a :py:class:`UT3Frame` and returns a :py:class:`UT3Tangent` there; for a
      ``UniformTuckerTensorTrain`` hint, ``MANIFOLD.project_ambient``.
    - Returns ``(frame, movements)``: the aligned frame and one movement per pass run. The old point at the new frame
      has its centers zero-padded (:py:func:`~t3toolbox.backend.algebra.uniform_augmented_frames.ufv_augmented_centers`).

    **Jit.** ``use_jit=True`` runs the WHOLE loop -- the start, every pass, the projections and the compaction -- as one
    ``jax.jit`` program. It compiles once per structure (about 9 s at d = 6 and d = 24); ``tol`` and the hint's
    arrays are traced, so new values do not recompile. ``project`` must then be traceable, and the same function
    object from call to call (a module-level function or a bound method such as ``MANIFOLD.project_ambient``, not a
    new ``lambda``). numpy inputs are converted to jax. Without ``use_jit``, jax inputs run eagerly: their first run at
    a new structure compiles hundreds of operations and adds thousands of process memory mappings (see the ragged twin
    and the user guide). Pass ``use_jit=True`` for jax.

    Examples
    --------
    The two layers' hint-free starts generally differ (their orthogonal representations can pick different slot
    signs), yet the uniform loop reaches the ragged loop's fixed point, with the same captured energy:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.uniform_tangent_vectors as ubv
    >>> import t3toolbox.tangent_vectors as bvf
    >>> import t3toolbox.manifold as t3m
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
    >>> np.random.seed(0)
    >>> shape, old, target = (5, 6, 5, 6), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((3, 4, 4, 3), (1, 3, 4, 3, 1))
    >>> x_old = t3.TuckerTensorTrain.randn(shape, *old)
    >>> hint = t3.TuckerTensorTrain.randn(shape, (5, 6, 5, 6), (1, 5, 25, 6, 1))
    >>> ux_old, uhint = ut3.UniformTuckerTensorTrain.from_t3(x_old), ut3.UniformTuckerTensorTrain.from_t3(hint)
    >>> project = t3m.MANIFOLD.project_ambient
    >>> uF, movements = ubv.ufv_aligned_augmented_frame(t3m.MANIFOLD.base_point(ux_old).frame, *target, uhint, project,
    ...                                              ufv_frame_widths(ux_old.N, 4, 4), tol=1e-10, max_passes=300)
    >>> F, _ = bvf.fv_aligned_augmented_frame(t3m.MANIFOLD.base_point(x_old).frame, *target, hint, project,
    ...                                    tol=1e-10, max_passes=300)
    >>> uniform = float(t3m.MANIFOLD.norm(project(uF, uhint)))
    >>> ragged = float(t3m.MANIFOLD.norm(project(F, hint)))
    >>> bool(abs(uniform - ragged) < 1e-8 * ragged), len(movements) < 300, bool(np.all(movements[-2:] < 1e-10))
    (True, True, True)
    """
    match_types(ufv_aligned_augmented_frame, locals())
    tucker_ranks, tt_ranks = _manifold_ranks(old_frame.shape, tucker_ranks, tt_ranks, (), sharing, 'ufv_aligned_augmented_frame')
    frame, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
        old_frame.data, tucker_ranks, tt_ranks, hint, _projection_on_data(project), level_widths, sharing=sharing,
        oversampling=oversampling, oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol,
        alternate=alternate, seed=seed, use_jit=use_jit)
    return _frame_of(frame), movements

