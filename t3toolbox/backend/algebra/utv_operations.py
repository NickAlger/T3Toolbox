# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Stateless tangent-stack reshuffles for the uniform tangent layer (UT3Tangent).

The uniform mirror of the ragged ``tv_operations`` stack/unstack helpers, for a frame's ``.data``
``(*supercores, shape, masks)`` and bare coordinates ``(V, H)``, each with a leading mode index ``d`` and the stack
at axes ``1 ..``. The coordinates carry no masks: they are read through the frame's. A uniform
tangent's coordinates carry the full ``K + C`` stack (tangent stack ``K`` outermost, frame stack ``C``
inner); the frame carries only ``C``. These functions split that stack into a Python tree of per-element
objects and recombine -- a tree<->array conversion, NOT an axis permutation of the supercores. They are
the backend the UT3Tangent ``unstack_tangents`` / ``unstack_frame`` / ``stack_tangents`` / ``stack_frame``
/ ``sum_tangents`` methods delegate to.

Varying ranks across the frame ``C`` stack are first-class here (the rank-sweep use case): the per-element
masks may differ, and ``utv_stack_frame_stack`` stacks frames of different ranks into one batch (the masks just
ride along). Uniform rank is required only across ``K`` (one shared frame = one tangent space), which
``utv_stack_tangent_stack`` gets for free (the leaves share a frame). See
``docs/uniform_ranks_and_varieties.md``.
"""
import numpy as np
from typing import Annotated, Any, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import _supercore_real_slots, _select_real_slots
from t3toolbox.backend.algebra.algebra_types import UNIFORM_COORDINATES, UNIFORM_FRAME_STORES
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'utv_apply_masks',
    'utv_to_dense',
    'utv_to_ut3',
    'utv_to_ut3_masks',
    'utv_to_ut3_boundaries',
    'utv_retract',
    'utv_corewise_inner',
    'utv_orthogonal_gauge_projection',
    'utv_oblique_gauge_projection',
    'utv_gauge_residual',
    'utv_scale',
    'utv_ut3_to_cotangent',
    'utv_project_ut3_onto_tangent_space',
    'utv_transport',
    'utv_corewise_lift',
    'utv_corewise_lift_transpose',
    'utv_unstack_tangent_stack',
    'utv_stack_tangent_stack',
    'utv_unstack_frame_stack',
    'utv_stack_frame_stack',
    'utv_sum_tangent_stack',
    'utv_squash_tails',
    'utv_segment',
    'utv_concatenate',
    'utv_widened',
]


def _pair_leaves(
        frame_tree:        Tuple[Any, ...],  # C-shaped tree of frames (D, U, L, R),  n_frame levels deep
        coordinates_tree:  Tuple[Any, ...],  # C-shaped tree of (V, H) pairs,         n_frame levels deep
        n_frame:           int,              # frame-stack depth |C|
) -> Tuple[Any, ...]:  # C-shaped tree of (frame, (V, H)) pairs; mirror tv_operations._pair_frame_leaves
    """Pair a tree of frames and a coordinates tree (same ``C``-shaped outer structure, ``n_frame``
    levels deep) leaf-by-leaf into one tree of ``(frame, (V, H))`` pairs. NOT a
    :py:func:`stacking.tree_zip`: the leaves are themselves sequences, so a generic zip would recurse into them -- we stop at the known frame depth ``n_frame``."""
    if n_frame == 0:
        return (frame_tree, coordinates_tree) # a frame and a (V, H) -> one pair
    return tuple(_pair_leaves(b, v, n_frame - 1) for b, v in zip(frame_tree, coordinates_tree))


def _unpair_leaves(
        paired_tree:  Tuple[Any, ...],  # C-shaped tree of (frame, (V, H)) pairs
        n_frame:      int,              # frame-stack depth |C|
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:  # the tree of frames and the tree of coordinates; inverse of _pair_leaves
    """Split a ``C``-shaped tree of ``(frame, (V, H))`` pairs back into
    ``(frame_tree, coordinates_tree)``."""
    if n_frame == 0:
        return paired_tree  # already a single (frame, (V, H)) pair
    split = [_unpair_leaves(p, n_frame - 1) for p in paired_tree]
    return tuple(s[0] for s in split), tuple(s[1] for s in split)


def _depth_to_pair(paired_tree: Tuple[Any, ...]) -> int:  # |C|: nesting levels above a (frame, (V, H)) leaf
    """Count the nesting depth of a ``C``-shaped tree of ``(frame, (V, H))`` pairs.
    A leaf pair is reached when ``node[0][0]`` -- the first frame supercore of ``frame`` -- is an
    ndarray; until then ``node[0]`` is a subtree."""
    depth, node = 0, paired_tree
    while not is_ndarray(node[0][0]):
        node, depth = node[0], depth + 1
    return depth


def utv_unstack_tangent_stack(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[Any, ...]:  # nested tuples, a level per tangent axis; each leaf a pair (V, H) with the stack C
    """Peel the tangent stack ``K`` off the coordinates, returning a ``K``-shaped tree of ``(V, H)`` pairs.

    The frame is shared across ``K``, so the frame is untouched (the caller pairs the same frame with every
    leaf). Inverse of :py:func:`utv_stack_tangent_stack`."""
    s = match_types(utv_unstack_tangent_stack, locals())
    return stacking.unstack(tuple(coordinates), axes=tuple(range(1, 1 + len(s['K']))))


def utv_stack_tangent_stack(
        coordinates_tree: Tuple[Any, ...],  # nested tuples, a level per tangent axis; each leaf a pair (V, H) with the stack C
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """Stack a ``K``-shaped tree of ``(V, H)`` pairs over the tangent stack ``K`` (outermost; ``C`` stays
    inner). Inverse of :py:func:`utv_unstack_tangent_stack`. The leaves share one frame, so ranks are uniform
    across ``K``."""
    stacking.require_no_empty_branch(coordinates_tree, 'utv_stack_tangent_stack')
    n_tangent = stacking.tree_depth(coordinates_tree) - 1   # minus the (V, H) leaf level
    coordinates = stacking.stack(coordinates_tree, tuple(range(1, 1 + n_tangent)))
    match_types('utv_stack_tangent_stack', coordinates=(coordinates, UNIFORM_COORDINATES))
    return coordinates


def utv_unstack_frame_stack(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
) -> Tuple[Any, ...]:  # nested tuples, a level per frame axis; each leaf a pair (frame, (V, H)), the coordinates at that frame
    """Peel the frame stack ``C`` off the frame and the coordinates: a ``C``-shaped tree of pairs ``(frame, (V, H))``, the frame of each
    with no stack and its coordinates with the stack ``K``. The frame stack is the inner part of the coordinates' stack ``K + C``. Inverse
    of :py:func:`utv_stack_frame_stack`. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_unstack_masks`."""
    s = match_types(utv_unstack_frame_stack, locals())
    n_tangent, n_frame = len(s['K']), len(s['C'])
    coordinates_tree = stacking.unstack(tuple(coordinates), axes=tuple(range(1 + n_tangent, 1 + n_tangent + n_frame)))
    return _pair_leaves(ufv_operations.ufv_unstack(frame), coordinates_tree, n_frame)


def utv_stack_frame_stack(
        paired_tree: Tuple[Any, ...],  # nested tuples, a level per frame axis; each leaf a pair (frame, (V, H)), the coordinates at that frame
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
    ],
]:  # the frames stacked over C, and their coordinates over K + C
    """Stack a ``C``-shaped tree of pairs ``(frame, (V, H))`` over the frame stack ``C``, which goes after the coordinates' stack ``K``. Where the
    leaves have a frame stack of their own, the tree's axes come before it, in the frames and in the coordinates.

    The leaves have one set of widths and one ``K``; their masks, and so their ranks, may differ
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_stack_masks`). Inverse of :py:func:`utv_unstack_frame_stack`."""
    stacking.require_no_empty_branch(paired_tree, 'utv_stack_frame_stack')
    n_frame = _depth_to_pair(paired_tree)
    frame_tree, coordinates_tree = _unpair_leaves(paired_tree, n_frame)
    frame = ufv_operations.ufv_stack(frame_tree)
    n_tangent = (stacking.get_first_leaf(coordinates_tree).ndim              # |K|, of a V of shape (d,)+K+C+(nU, N) beside
                 - stacking.get_first_leaf(frame_tree).ndim)                 #   a D of shape (d,)+C+(nD, N)
    coordinates = stacking.stack(coordinates_tree, tuple(range(1 + n_tangent, 1 + n_tangent + n_frame)))
    match_types('utv_stack_frame_stack', frames=(frame, UNIFORM_FRAME_STORES), coordinates=(coordinates, UNIFORM_COORDINATES))
    return frame, coordinates


def utv_sum_tangent_stack(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # S = K + C
        n_tangent:  int,                   # the number of axes of K
        axis:       Union[None, int, Sequence[int]] = None,  # one or several of the axes of K (None: all)
        who:        Optional[str] = None,                    # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+T+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+T+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # T: S without the summed axes of K
    """Sum the coordinates over the tangent stack ``K`` (a batch of tangents at one frame -> their sum;
    corewise == the tangent sum, by linearity). The frame stack ``C`` is preserved, and with it the frame: a
    ``K`` stack shares one frame, so the sum is read through the same masks. ``axis`` indexes within ``K``."""
    match_types(utv_sum_tangent_stack, locals(), who=who)
    who = who or 'utv_sum_tangent_stack'
    tkv, ttv = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((tkv, ttv)))

    if not 0 <= n_tangent <= tkv.ndim - 3:
        raise ValueError('%s: n_tangent = %d, for coordinates with %d stack axes' % (who, n_tangent, tkv.ndim - 3))
    if axis is None:
        k_axes = tuple(range(1, 1 + n_tangent))
    else:
        # numpy semantics within K: a negative axis counts from the last TANGENT axis (the raw `1 + axis`
        # sent axis=-1 to array axis 0, the mode index)
        axes = (axis,) if np.ndim(axis) == 0 else tuple(axis)
        for k in axes:
            if not -n_tangent <= k < n_tangent:
                raise ValueError('%s: axis %d out of range for %d tangent-stack axes' % (who, k, n_tangent))
        k_axes = tuple(1 + k % n_tangent for k in axes)
    new_tkv = xnp.sum(tkv, axis=k_axes)
    new_ttv = xnp.sum(ttv, axis=k_axes)
    return new_tkv, new_ttv


def utv_apply_masks(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(name='frame')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        Spec(name='coordinates')
    ],
]:  # masked
    """A frame and coordinates at it, zero at the slots that are not real: what a function of a tangent vector that takes no masks is to be given."""
    match_types(utv_apply_masks, locals())
    masks = ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, frame[0].shape[1:-2], coordinates[0].shape[1:-2])
    return ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks), ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)


def utv_to_dense(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Annotated[NDArray, Spec(shape='K+C+[(rL,) if left_open]+(N[0],...,N[d-1])+[(rR,) if right_open]')]:
    """The dense tensor of a uniform tangent vector, the uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_to_dense`.

    Every slot is read: for a frame with masks, call :py:func:`utv_apply_masks` first. The boundary legs are the frame's ``left[0]`` and
    ``right[d]``. A closing vector is one for all or one per frame, shared by the stack ``K``; an open leg is an axis."""
    s = match_types(utv_to_dense, locals())
    left_open, right_open, rL = s['left_open'], s['right_open'], frame[2].shape[-1]
    ut3_masking._require_leg_widths('utv_to_dense', s['C'], left=(left_boundary, rL), right=(right_boundary, frame[3].shape[-1]))
    ut3_masking._require_shape_fits('utv_to_dense', shape, frame[0].shape[-1])
    a, b = utv_to_ut3_boundaries(frame, coordinates, 'ones' if left_open else left_boundary, 'ones' if right_open else right_boundary)
    T = ut3_conversions.ut3_to_dense(utv_to_ut3(frame, coordinates), shape, 'open' if left_open else a, 'open' if right_open else b)
    if left_open:                                # the vector's left leg is the first block of the chain's, its right leg the second
        T = T[(slice(None),) * (coordinates[0].ndim - 3) + (slice(rL),)]
    if right_open:
        T = T[..., rL:]
    return T


def utv_to_ut3(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)')],
    ],
    Spec(properties='tied if shared_data')
]:  # n = nD+nU, but nD+max(nD, nU) where modes are tied; r = rL+rR
    """The tensor of a uniform tangent vector, a uniform Tucker tensor train of doubled ranks. The masks: :py:func:`utv_to_ut3_masks`.

    With ``a``, ``b`` the closing vectors of the frame's legs, and the Tucker cores ``[D ; V]`` left out, the vector is::

        a H R R b + a L H R b + a L L H b  =  [a, 0] [L, H] [L, H] [L, H] [0]
                                                     [0, R] [0, R] [0, R] [b]

    so every site, the two end sites included, has the one TT core ``[[L, H], [0, R]]`` at the slots of ``D`` and ``[[0, U], [0, 0]]`` at
    those of ``V``. The first block of a bond stands for "the varied core is not yet passed" and the second for "passed". A leg is a bond
    like any other and has both, so a piece cut from the chain is a chain of the same form: it is the chain of that piece of the vector.

    The chain is the coefficient of ``ε`` in ``(a + ε a')(X + ε dX)(b + ε b')``, with ``dX`` the vector's tensor. Closed with ``(a, a')`` on
    the left and ``(b', b)`` on the right, it is::

        a dX b  +  a' (R ... R) b  +  a (L ... L) b'

    For the vector's tensor closed with ``a``, ``b``, close it with ``(a, 0)`` and ``(0, b)``, which :py:func:`utv_to_ut3_boundaries` gives.
    ``'ones'`` would close both blocks of a leg. To join the chain to another object on the frame's legs, a frame in a projection
    for one, give the matrices ``(I, 0)`` and ``(0, I)`` between the legs: the same function, with ``'open'``. **Every slot is real here**: for
    a frame with masks, mask the frame and the coordinates first.

    The coordinates carry a stack ``K + C``, and the frame, with stack ``C``, is repeated over ``K``.
    For the point plus the tangent, add ``Hc[d-1]`` to the last TT slice of the coordinates first, slice by slice:
    ``ttv[-1] + Hc[-1]`` broadcasts over the tangent stack ``K``, where adding whole supercores would not.

    With ``shared_data`` (the frame's uniform SF-T3 companion), the embedding is built TIED, mirroring
    the ragged branch: per nontrivial group the common gauged ambient direction ``Ddot``
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_ambient_directions`) takes the coordinate slot at EVERY group mode, and the companion's
    center core ``H_i`` replaces ``U_i`` (an exact rewrite of each Tucker term). ``Ddot`` has the DOWN width, so the coordinate
    block is as wide as the wider of the two, zeros appended to the other."""
    s = match_types(utv_to_ut3, locals())
    down_sc, up_sc, left_sc, right_sc = frame
    tkv, ttv = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((frame, coordinates)))

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        ddots = sharing_module.fv_tied_ambient_directions((tkv, ttv), shared_data)
        width = max(down_sc.shape[-2], up_sc.shape[-2])     # the second blocks' Tucker width: V's nU, or a tied one's nD
        rows = lambda a: xnp.concatenate([a, xnp.zeros(a.shape[:-2] + (width - a.shape[-2], a.shape[-1]), dtype=a.dtype)], axis=-2)
        tkv_slices, up_slices = [rows(V) for V in tkv], [rows(U) for U in up_sc]
        for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups)):
            for jj, ii in enumerate(group):
                tkv_slices[ii] = rows(ddots[gi])                       # equal at the modes of the group
                up_slices[ii] = rows(shared_data.centers[gi][jj])         # H_i replaces U_i, C+(rL, nD, rR)
        tkv = xnp.stack(tkv_slices, axis=0)                 # (d,)+K+C+(width, N)
        up_sc = xnp.stack(up_slices, axis=0)                # (d,)+C+(rL, width, rR)

    nD, nU, rL, rR = down_sc.shape[-2], up_sc.shape[-2], left_sc.shape[-1], right_sc.shape[-1]
    d, K, ss = s['d'], s['K'], s['K'] + s['C']

    def over_K(a):  # (d,)+C+core -> (d,)+K+C+core
        return xnp.broadcast_to(a.reshape(a.shape[:1] + (1,) * len(K) + a.shape[1:]), a.shape[:1] + K + a.shape[1:])

    D, U, L, R = map(over_K, (down_sc, up_sc, left_sc, right_sc))
    Z = lambda a, b, c: xnp.zeros((d,) + ss + (a, b, c), dtype=up_sc.dtype)
    block = lambda a, b, c, e: xnp.concatenate([xnp.concatenate([a, b], axis=-1),
                                                xnp.concatenate([c, e], axis=-1)], axis=-3)

    # One block form at every site.
    tucker_supercore = xnp.concatenate([D, tkv], axis=-2)                      # (d,)+ss+(nD+nU, N)
    at_D = block(L, ttv, Z(rR, nD, rL), R)                                     # (d,)+ss+(rL+rR, nD, rL+rR)
    at_V = block(Z(rL, nU, rL), U, Z(rR, nU, rL), Z(rR, nU, rR))               # (d,)+ss+(rL+rR, nU, rL+rR)
    return tucker_supercore, xnp.concatenate([at_D, at_V], axis=-2)            # (d,)+ss+(rL+rR, nD+nU, rL+rR)


def utv_to_ut3_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        K:       Annotated[Tuple[int, ...], Spec(value='K')] = (),  # the stack of the coordinates over the frame's
        groups:  Optional[Tuple[Tuple[int, ...], ...]] = None,      # the modes tied together: the companion's groups; None if none are
        who:     Optional[str] = None,                              # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(n,)',   value='mn')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(r,)', value='mrL⊕mrR')],
]:  # mn[i] = mnD[i]⊕mnU[i], but mnD[i]⊕mnD[i] at a tied mode, each block at utv_to_ut3's width; r = rL+rR
    """The masks of :py:func:`utv_to_ut3`: ``[down | up]`` on a Tucker edge and ``[left | right]`` on a bond, the two legs included.

    Examples
    --------
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_make_frame_masks
    >>> from t3toolbox.backend.algebra.utv_operations import utv_to_ut3_masks
    >>> frame_masks = ufv_make_frame_masks((3, 4, 3), (3, 4, 3), (2, 3, 3, 1), (2, 3, 3, 1), nD=4, nU=4, rL=3, rR=3)
    >>> print(utv_to_ut3_masks(frame_masks)[1][[0, -1]].astype(int).tolist())             # the end masks
    [[1, 1, 0, 1, 1, 0], [1, 0, 0, 1, 0, 0]]
    """
    s = match_types(utv_to_ut3_masks, locals(), who=who)
    C, K = s['C'], tuple(K)
    down, up, left, right = ufv_masking._masks_over_stack(frame_masks, C, K + C)
    xnp = mask_numpy(frame_masks)
    tied = sharing_module.nontrivial_groups(groups) if groups is not None else ()
    if tied:
        sharing_module._validate_group_tucker_rank_masks(frame_masks[0], groups, who or 'utv_to_ut3_masks')     # slot by slot
        width = max(down.shape[-1], up.shape[-1])
        slots = lambda m: xnp.concatenate([m, np.zeros(m.shape[:-1] + (width - m.shape[-1],), dtype=bool)], axis=-1)
        in_a_group = {i for group in tied for i in group}
        up = xnp.stack([slots((down if i in in_a_group else up)[i]) for i in range(len(up))])
    return xnp.concatenate([down, up], axis=-1), xnp.concatenate([left, right], axis=-1)


def utv_to_ut3_boundaries(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)')],
        ],

        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+[(rL,) if left_open]+(q,)')],   # (a, 0); open: (I, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+[(rR,) if right_open]+(q,)')],  # (0, b); open: (0, I)
]:  # q = rL+rR
    """The closing vectors of :py:func:`utv_to_ut3`'s chain, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of the
    frame's legs ``left[0]``, ``right[d]``: closed with them, the chain is the vector's tensor closed with ``a``, ``b``.

    ``'open'`` gives the identity in place of a vector, ``(I, 0)`` or ``(0, I)``: row ``k`` closes the chain where the environment is slot ``k``
    of the leg. It is how the chain is joined to another object on the point's legs, as the matrix between two legs.

    ``'ones'`` is ones on every slot of the leg (:doc:`/boundary_legs`). Of the frame and the coordinates only the TT widths and the stacks are
    read: the vectors have the chain's stack, ``K + C``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.utv_operations as utv_operations
    >>> np.random.seed(0)
    >>> p, frame_masks = ut3.MANIFOLD.base_point(*ut3.randn((4, 5, 6), (3, 4, 3), (2, 3, 3, 1)))
    >>> frame, v = p.frame, ut3.MANIFOLD.randn(p.frame, frame_masks)
    >>> left, right = utv_operations.utv_to_ut3_boundaries(frame.supercores, v.coordinates, np.array([2.0, 3.0, 0.0]))
    >>> print(left.tolist(), right.tolist())
    [2.0, 3.0, 0.0, 0.0, 0.0, 0.0] [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    >>> chain = ut3.UT3Supercores(*utv_operations.utv_to_ut3(frame.supercores, v.coordinates), frame.shape)
    >>> masks = ut3.UT3Masks(*utv_operations.utv_to_ut3_masks(frame_masks.data))
    >>> closed = ut3.to_dense(chain, masks, left, right)
    >>> bool(np.allclose(closed, ut3.tangent_to_dense(v, frame_masks, np.array([2.0, 3.0, 0.0]))))
    True
    """
    s = match_types(utv_to_ut3_boundaries, locals())
    rL, rR = frame[2].shape[-1], frame[3].shape[-1]
    return ut3_operations._two_block_boundaries(left_boundary, right_boundary, rL, rR, s['K'], s['C'], coordinates[1], 'utv_to_ut3_boundaries')


def utv_retract(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],

        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(nD, N)',    real='(mm[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, nD, q)', real='(mq[i], mm[i], mq[i+1])')],
        ],
        Spec(properties='orthogonal(tt[d-1]), tied if shared_data')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(nD,)',  value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(q,)', value='mq')],
        ],
        Spec(properties='prefix masks')
    ],
]:  # q = max(rL, rR); no more real slots than the point: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d, all prefixes;
    #   mq[0] = mrL[0] and mq[d] = mrR[d], the point's legs
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_retract`: ``x + v`` truncated back
    to the point's ranks.

    ``x + v`` is the tangent whose coordinates are ``v``'s with ``Hc[d-1]`` added to the last TT slice (the point's
    coordinates, :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_coordinates`), as a doubled-rank UT3
    (:py:func:`utv_to_ut3`) with its legs reduced to the point's, by ``[I, 0]`` on the left and ``[0; I]`` on the right. It is
    truncated by the mask-truncated uniform T3-SVD to the point's ranks, read off the
    frame masks: the Tucker ``down`` ranks and the interior ``left`` ranks. The boundary legs are kept open, so the
    result has the point's legs, with their masks and slots: ``left[0]`` and ``right[d]`` of the frame. The output is a
    UT3 at the frame's padded widths ``nD`` and
    ``max(rL, rR)`` (the right leg is ``R``'s), one retracted point per stack element.

    **Varying ranks across ``C``** work for free: the per-``C`` frame ranks are the per-element truncation
    targets. **The ``K`` (tangent) stack:** the frame ranks have stack ``C`` while the shifted UT3 has stack
    ``K + C``, so the frame ranks are broadcast over ``K`` (the ``K`` tangents share the frame, hence the same
    truncation targets).

    With ``shared_data``, the SF-T3 tied retraction (mirroring ragged ``tv_retract``): the TIED
    doubled-rank embedding (:py:func:`utv_to_ut3` with ``shared_data``) followed by the GROUPED
    mask-truncated SVD (``ut3svd(sharing=...)``), so the retracted point's factors stay exactly tied."""
    s = match_types(utv_retract, locals())
    masked_frame = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    shifted = ufv_masking.ufv_apply_coordinates_masks(
        _add_point_coordinates(centers, coordinates), shape,
        ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, s['C'], s['K'] + s['C']))
    doubled_masks = utv_to_ut3_masks(frame_masks, s['K'], None if shared_data is None else shared_data.groups, 'utv_retract')     # refuses tied modes at different slots
    doubled = utv_to_ut3(masked_frame, shifted, shared_data)
    D, _U, L, R = frame
    rL, rR = L.shape[-1], R.shape[-1]
    # [I, 0] M[0] ... M[d-1] [0; I] = x + v, on the legs of x: closed by what closes x.
    doubled, doubled_masks = ut3_operations.ut3_fixed_environment(doubled, rL), ut3_masking.ut3_fixed_environment_masks(doubled_masks, rL)
    ss, n_K = s['K'] + s['C'], len(s['K'])            # K + C, the stack of the shifted UT3

    down_mask, _up_mask, frame_left_mask, frame_right_mask = frame_masks
    down_ranks = down_mask.sum(axis=-1)               # (d,)   + C, int
    mnp = mask_numpy(frame_masks)
    tt_ranks = mnp.concatenate([frame_left_mask[:-1].sum(axis=-1),        # bonds 0 .. d-1: the left basis
                               frame_right_mask[-1:].sum(axis=-1)])      # bond d: the right basis (Hc[d-1]'s leg)

    def bcast_over_K(ranks):  # (L,)+C -> (L,)+K+C: the K tangents share the base point's truncation targets
        return mnp.broadcast_to(ranks.reshape(ranks.shape[:1] + (1,) * n_K + ranks.shape[1:]),
                               ranks.shape[:1] + ss)

    sharing_labels = (None if shared_data is None
                      else sharing_module.groups_to_labels(shared_data.groups))
    cores, masks, _ss_tucker, _ss_tt = ut3_svd.ut3svd(
        doubled, shape, doubled_masks, max_tucker_ranks=bcast_over_K(down_ranks), max_tt_ranks=bcast_over_K(tt_ranks),
        sharing=sharing_labels)
    return ut3_operations.ut3_narrowed(cores, masks, n=D.shape[-2], r=max(rL, rR))      # from the doubled widths back to the frame's


def _add_point_coordinates(
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # Hc[d-1] added to the last TT slice
    """The coordinates of ``v + x``: ``Hc[d-1]`` added to the last TT slice, over any tangent stack ``K``. The
    centers have no ``K`` axes, so they are added slice by slice: adding whole supercores would line the leading
    ``d`` axis of the centers up with ``K``."""
    tkv, ttv = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((ttv, centers[1])))
    last = ttv[-1] + centers[1][-1]                   # K+C + C: C innermost, so the center broadcasts over K
    return tkv, xnp.concatenate([ttv[:-1], last[None]], axis=0)


def utv_corewise_inner(
        coordinates_a: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        coordinates_b: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+S+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+S+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+S+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+S+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        n_stack: int,  # how many leading stack axes are kept; 0: a scalar
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of S
    """The raw coordinate (corewise) inner product of two uniform tangents' coordinates -- mask-applied and
    stack-keeping; **not** the Hilbert-Schmidt metric.

    What :py:func:`ut3.tangent_coordinate_dot <t3toolbox.uniform.tangent_vectors.tangent_coordinate_dot>` computes, on raw arrays.
    Masks both coordinate supercores once (by ``masks``, the masks of their legs -- at a frame its gauge-shifted masks
    over ``K``, :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks_over_stack`;
    so the garbage padding is zeroed, never summed into the dot), then sums the elementwise product over the leading mode
    index ``d`` and the trailing core axes, **keeping the first** ``n_stack`` **stack axes** (one dot per
    stacked tangent). Pass ``n_stack = len(stack_shape)`` to keep the whole ``K + C`` stack, or
    ``n_stack = 0`` to collapse to a single scalar -- the unstacked optimizer's coordinate ``⟨·,·⟩``, the
    check-free twin the geometries' ``inner`` binds (it equals Hilbert-Schmidt only on an orthonormal,
    gauged frame). The reduction runs over the real slots only.
    """
    s = match_types(utv_corewise_inner, locals())
    if not 0 <= n_stack <= len(s['S']):
        raise ValueError('utv_corewise_inner: n_stack = %d, for coordinates with %d stack axes' % (n_stack, len(s['S'])))
    use_jax = tree_contains_jax((coordinates_a[0], coordinates_a[1], coordinates_b[0], coordinates_b[1]))
    xnp, _, _ = get_backend(True, use_jax)
    def masked(v):   # (tkv, ttv) masked (stack = K + C)
        real = _supercore_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, masks), v)
        return tuple(xnp.where(m, sc, xnp.zeros((), dtype=sc.dtype)) for sc, m in zip(v, real))
    V_part, H_part = (xnp.sum(sa * sb, axis=(0,) + tuple(range(1 + n_stack, sa.ndim)))
                      for sa, sb in zip(masked(coordinates_a), masked(coordinates_b)))
    return V_part + H_part


def _utv_corewise_norm(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+S+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+S+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+S+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+S+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        n_stack: int,  # how many leading stack axes are kept
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of S
    """The norm of :py:func:`utv_corewise_inner`, right also where its square is not representable: the real entries' norm."""
    xnp, _, _ = get_backend(True, tree_contains_jax(coordinates))
    real = _supercore_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, masks), coordinates)
    return corewise.corewise_stack_norm(tuple(xnp.moveaxis(sc, 0, n_stack) for sc in coordinates), n_stack,    # the sites after S
                                        mask=tuple(mask_numpy(m).moveaxis(m, 0, n_stack) for m in real))


def utv_orthogonal_gauge_projection(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)

        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='gauged V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='gauged H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Orthogonally project the coordinates onto the gauge-satisfying subspace (the uniform mirror of
    :py:func:`tv_operations.tv_orthogonal_gauge_projection`). Removes the component of each Tucker
    coordinate parallel to its down-core ``D`` and of each left-interior TT coordinate parallel to its
    left-core ``L``, which enforces the gauge conditions. The
    represented tangent vector CHANGES (orthogonal, not oblique).

    Mask-once up front (the frame and coordinate padding zeroed, the coordinates through the frame's masks), then
    mask-agnostic einsums vectorized over the leading mode axis ``d`` (a per-core *map*); the last TT coordinate is
    left unchanged (the ``[:-1]`` boundary). The output is at the same frame (gauge preserves the rank structure).

    With ``shared_data`` (the frame's uniform SF-T3 companion,
    :py:func:`~t3toolbox.backend.algebra.sharing.ufv_shared_frame_data`), the tied post-pass fires after the
    gauge loops (``P_tied = P_tied o P_gauge``, tied within gauged), mirroring the ragged threading."""
    s = match_types(utv_orthogonal_gauge_projection, locals(), who=who)
    return _orthogonal_gauge_projection(frame, coordinates, shape, frame_masks, shared_data)


def _coordinate_masks_at(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+K+C+(nD,)', value='mnD')],
    Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+K+C+(nU,)', value='mnU')],
    Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+K+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
]:
    return ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, frame_masks[0].shape[1:-1],
                                                       coordinates[0].shape[1:-2])


def _orthogonal_gauge_projection(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='gauged V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='gauged H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """:py:func:`utv_orthogonal_gauge_projection` after its parse of the arguments."""
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    masks = _coordinate_masks_at(frame_masks, coordinates)
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, tkv, ttv)))

    # TT coordinates: remove the L-parallel component (vectorized over d); keep the last core unchanged.
    gram = xnp.einsum('d...iaj,d...iak->d...jk', left_sc, ttv)                 # (L^L)^T H^L, (d,)+stack+(rL, rR)
    parallel = xnp.einsum('d...iaj,d...jk->d...iak', left_sc, gram)
    new_ttv = xnp.concatenate([(ttv - parallel)[:-1], ttv[-1:]], axis=0)       # last TT coordinate untouched

    # Tucker coordinates: remove the D-parallel component (all d cores).
    gram_tk = xnp.einsum('d...jo,d...ko->d...jk', tkv, down_sc)                  # V D^T, (d,)+stack+(nU, nD)
    new_tkv = tkv - xnp.einsum('d...jk,d...ko->d...jo', gram_tk, down_sc)

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        return sharing_module.ufv_share_tucker_coordinates((new_tkv, new_ttv), shape, masks, shared_data)
    return new_tkv, new_ttv


def _utv_oblique_gauge_step(
        X_prev: Annotated[NDArray, Spec(shape='K+C+(rL, rR)')],  # carry: the previous core's (L^L)^T H^L
        core: Tuple[
            Annotated[NDArray, Spec(name='L', shape='C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='R', shape='C+(rR, nD, rR)')],
            Annotated[NDArray, Spec(name='H', shape='K+C+(rL, nD, rR)')],
        ],  # one slice of each supercore: the sizes are the padded widths
) -> Tuple[
    Annotated[NDArray, Spec(name='next carry', shape='K+C+(rL, rR)')],
    Tuple[
        Annotated[NDArray, Spec(name='projected H', shape='K+C+(rL, nD, rR)')],
        Annotated[NDArray, Spec(name='corrected H', shape='K+C+(rL, nD, rR)')],
    ],
]:
    '''One core of the TT sweep of :py:func:`utv_oblique_gauge_projection`. Closure-free scan body --
    ``docs/contributor/scan_body_principles.md``.'''
    xnp, _, _ = get_backend(True, tree_contains_jax((X_prev, core)))      # only xnp; it ignores the flag
    L, R, H_in = core                                                     # slices: L,R (stack C), H (stack K+C)
    H = H_in + xnp.einsum('...jk,...kbl->...jbl', X_prev, R)              # incoming correction X_prev @ R_ii
    Xi = xnp.einsum('...iaj,...iak->...jk', L, H)                         # (L^L)^T H^L, stack+(rL, rR)
    proj = H - xnp.einsum('...iaj,...jk->...iak', L, Xi)
    return Xi, (proj, H)


def utv_oblique_gauge_projection(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='gauged V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='gauged H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged')
]:
    """Project the coordinates onto the gauge-satisfying subspace while PRESERVING the tangent vector (the
    uniform mirror of :py:func:`tv_operations.tv_oblique_gauge_projection`). The Tucker perturbation is
    made perpendicular to ``D`` (compensating through the up core ``U``), then the TT coordinates are made
    left-perpendicular (compensating through the right core ``R``).

    The Tucker step is independent per core -> vectorized over ``d``. The TT step carries a correction
    forward to the next core (a left-to-right sweep), implemented as an ``xscan`` over ``d`` -- NOT a Python
    loop: an unrolled loop bakes ``d`` copies of the step into the jit graph (compile time superlinear in
    the tensor order ``d``), while a scan compiles the body once. Mask-once up front. Enforces the gauge
    conditions."""
    s = match_types(utv_oblique_gauge_projection, locals(), who=who)
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape,
                                                       _coordinate_masks_at(frame_masks, coordinates))
    xnp, _, xscan = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, right_sc, tkv, ttv)))

    # Make Tucker coordinates perpendicular to D; compensate through the up core U (vectorized over d).
    X = xnp.einsum('d...jo,d...io->d...ji', tkv, down_sc)                      # V D^T, (d,)+stack+(nU, nD)
    new_tkv = tkv - xnp.einsum('d...ji,d...io->d...jo', X, down_sc)
    ttv = ttv + xnp.einsum('d...aib,d...ij->d...ajb', up_sc, X)                # U-compensation into the TT vars

    # Make TT coordinates left-perpendicular; compensate through the right core R. Left-to-right SCAN: the
    # carry is the previous core's X = (L^L)^T H^L (shape stack+(rL, rR)); at core ii it first applies the
    # incoming correction X_prev @ R_ii, then projects. The last core is left un-projected (its emitted
    # H -- the corrected-but-not-projected core -- is used instead of its projection).
    ss = tkv.shape[1:-2]                                                       # coordinate stack K+C
    rL, rR = left_sc.shape[-1], right_sc.shape[-1]

    X0 = xnp.zeros(ss + (rL, rR), dtype=xnp.result_type(left_sc, right_sc, ttv))
    _, (proj_stack, H_stack) = xscan(_utv_oblique_gauge_step, X0, (left_sc, right_sc, ttv))
    new_ttv = xnp.concatenate([proj_stack[:-1], H_stack[-1:]], axis=0)         # last core: un-projected

    return new_tkv, new_ttv


def utv_scale(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)')],
        ],
        s: Annotated[Union[float, NDArray], Spec(shape='() | S')],  # one number, or one for each vector
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)')],
]:
    """A vector times a number, or each vector of a stack times its own number."""
    p = match_types(utv_scale, locals())
    V, H = coordinates
    if p.took['s'] == 'shape=()':
        return V * s, H * s
    return V * s[..., None, None], H * s[..., None, None, None]


def utv_gauge_residual(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        scale:           Union[None, float, NDArray] = None,     # None, a number, or an array that numpy broadcasts
                                                                 #   to the coordinates' stack without growing it
        who:             Optional[str] = None,                   # the caller named in an error; None: this function
) -> Annotated[NDArray, Spec(shape='K+C')]:
    """Max violation of the gauge conditions for a uniform tangent vector, **per stack element** (the
    uniform mirror of :py:func:`tv_operations.tv_gauge_residual`).

    Each Tucker coordinate must be orthogonal to its down-core (``D V^T = 0``) and each left-interior TT
    coordinate orthogonal to its left-core (``(L^L)^T H^L = 0``). Mask-once, then the gauge grams vectorized
    over ``d``, max-abs reduced over the gram axes (keeping the stack), then the max over all checks (the
    last TT core is excluded -- the ``[:-1]`` boundary). **Relative**, like the ragged twin: the max gram is
    divided by the coordinate norm of the whole (masked) tangent per stack element, so the result is
    scale-free, and at an orthonormal frame it is in ``[0, 1]``; a caller thresholds it against a relative tolerance.

    ``scale`` is the **operand scale** of the ragged twin (a tangent formed by cancellation, ``a - b``, is
    measured against ``max(||a||, ||b||)`` rather than its own tiny norm): the grams are divided by
    ``max(||v||, scale)``, a floor that never makes the check stricter; ``None`` (the default) is the
    self-relative residual, unchanged. Per stack element, broadcast against ``K+C`` by the trailing-axis rule
    (a scalar, ``C`` or ``K+C``; any other shape raises); the norms are the MASKED coordinate norms
    (:py:func:`utv_corewise_inner`), padding don't-care. See :py:func:`tv_operations.tv_gauge_residual`."""
    s = match_types(utv_gauge_residual, locals(), who=who)
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape,
                                                       _coordinate_masks_at(frame_masks, coordinates))
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, tkv, ttv, scale)))

    g_tk = xnp.einsum('d...ia,d...ja->d...ij', down_sc, tkv)                   # D V^T,         (d,)+stack+(nD, nU)
    dev_tk = xnp.max(xnp.abs(g_tk), axis=(-2, -1), initial=0.0)                # (d,)+stack; an edge may have width 0
    g_tt = xnp.einsum('d...abi,d...abj->d...ij', left_sc, ttv)                 # (L^L)^T H^L,   (d,)+stack+(rL, rR)
    dev_tt = xnp.max(xnp.abs(g_tt), axis=(-2, -1), initial=0.0)                # (d,)+stack
    # the tangent's coordinate norm per stack element (all cores): the scale the grams are relative to
    own_norm = _utv_corewise_norm(coordinates, shape, _coordinate_masks_at(frame_masks, coordinates),
                                  len(s['K'] + s['C']))
    denominator = xnp.maximum(own_norm, np.finfo(own_norm.dtype).tiny)
    if scale is not None:
        tv_operations._check_gauge_scale_shape(scale, own_norm.shape, 'utv_gauge_residual')
        denominator = xnp.maximum(denominator, scale)                                           # the operands' floor

    devs = xnp.concatenate([dev_tk, dev_tt[:-1]], axis=0)                      # d Tucker + (d-1) interior TT
    return xnp.max(devs, axis=0) / denominator                                 # max over checks, keep the stack; relative


def utv_ut3_to_cotangent(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # any frame, orthonormal or not
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        x_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')],
        ],

        left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
        right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',
        who:             Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """The covector ``v -> <v, x>`` on the tangent vectors at a frame, for a uniform Tucker tensor train ``x``: its values on the real vectors of the frame.

    Each value is the inner product of ``x`` with the frame, where one core is left out::

        V[i, k, o] = <U_k e_o, x>                     H[i, a, n, b] = <L_a D_n R_b, x>

        +---------- x ----------+                     +---------- x ----------+
        |           | o         |                     |           |           |
      left                    right                 left         D[i]       right
      vectors               vectors                 vectors       |        vectors
        |                       |                     |           |           |
        +--------- U[i] --------+                     | a         | n         | b
                    | k

    For a tangent ``v`` with any coordinates, gauged or not, their dot with ``(V, H)`` over the real slots is ``<v, x>``. At an orthonormal frame the gauge projection of these
    values gives the vector that represents the covector, the projection of ``x`` onto the tangent space (:py:func:`utv_project_ut3_onto_tangent_space`).

    The frame and ``x`` stand in one environment, and the boundary arguments say how the legs of ``x`` are attached to it. ``'open'``, the default,
    is an ordinary T3: slot ``k`` of its leg is slot ``k`` of the frame's, so the same slots must be real in its left leg and in ``left[0]``, and in
    its right leg and in ``right[d]`` (``ValueError`` otherwise). A matrix is taken as given: its row ``k`` closes the leg of ``x`` where the
    environment is slot ``k`` of the frame's. The chain of a tangent, :py:func:`utv_to_ut3`, is attached by ``(I, 0)`` and ``(0, I)``,
    which :py:func:`utv_to_ut3_boundaries` gives (:doc:`/boundary_legs`).

    ``x`` has the frame's mode sizes, ``shape``; its padded widths, the mode axis included, may be other than the
    frame's: the narrower one reads as widened."""
    s = match_types(utv_ut3_to_cotangent, locals(), who=who)
    who = who or 'utv_ut3_to_cotangent'
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    # an axis of size 1 in x's stack: one tensor for that axis of the frames
    over = lambda a, n: tv_operations._over_stack(a, a.shape[:1] + s['K'] + s['C'], n)
    x, x_masks = (over(x[0], 2), over(x[1], 3)), tuple(over(m, 1) for m in x_masks)
    other_tk, other_tt = ut3_masking.ut3_apply_masks(x, shape, x_masks)
    # x may be padded to another mode width than the frame: its real entries are the first N[i] slots of each mode,
    # as the frame's are, so its mode axis is brought to the frame's width (zeros added, or zero padding dropped)
    N_frame, N_x = down_sc.shape[-1], other_tk.shape[-1]
    if N_x != N_frame:
        other_tk = linalg.pad_or_truncate(other_tk, [(0, 0)] * (other_tk.ndim - 1) + [(0, N_frame - N_x)])
    _down_mask, _up_mask, frame_left_mask, frame_right_mask = frame_masks
    left_leg, right_leg = x_masks[1][0], x_masks[1][-1]
    for boundary, side, frame_leg, width in ((left_boundary, 'left', 'left[0]', left_sc.shape[-1]), (right_boundary, 'right', 'right[d]', right_sc.shape[-1])):
        if not isinstance(boundary, str) and boundary.shape[-2:] != (width, other_tt.shape[-1]):
            raise ValueError('%s: %s_boundary has shape %s; it is the matrix from %s of the frame, %d slots wide, to the %s leg of the T3, %d slots '
                             'wide' % (who, side, tuple(boundary.shape), frame_leg, width, side, other_tt.shape[-1]))
    for boundary, leg, frame_leg, side, of_frame in ((left_boundary, left_leg, frame_left_mask[0], 'left', 'left[0]'),
                                                     (right_boundary, right_leg, frame_right_mask[-1], 'right', 'right[d]')):
        if isinstance(boundary, str):
            ut3_masking.ut3_require_same_slots(
                leg, frame_leg, 'the %s leg of the T3' % side, '%s of the frame' % of_frame, who,
                hint='' if is_traced(leg) or not leg[..., frame_leg.shape[-1]:].any() else
                'The T3 has real slots past the frame\'s width. That is so for the T3 of a tangent, ut3.tangent_to_ut3, and for ut3.pushforward, '
                'whose legs have two blocks. Say how it is attached, with the boundary arguments: '
                'ut3.tangent_to_ut3_boundaries(v, \'open\', \'open\') or ut3.pushforward_boundaries(x, v, \'open\', \'open\').')
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, right_sc, other_tk, other_tt)))

    # Re-express x's TT cores in the frame's down-Tucker basis (vectorized over d).
    BD1 = xnp.einsum('d...iz,d...xz->d...ix', other_tk, down_sc)               # B_x D^T, (d,)+stack+(n_x, nD)
    other_tt2 = xnp.einsum('d...aib,d...ix->d...axb', other_tt, BD1)           # (d,)+stack+(rA, nD, rB)

    # Accumulate the left/right TT environments, each from its boundary matrix: x's leg against the frame's, slot k with slot k
    stack = other_tt2.shape[1:-3]                                              # K + C: the scan's carry keeps it
    def start(boundary, mask_x, mask):   # the boundary matrix at one end, (K+C)+(rA, r_frame); open: the identity on the real slots, the same in both
        if not isinstance(boundary, str):
            M = xnp.swapaxes(xnp.asarray(boundary, dtype=other_tt2.dtype), -1, -2)
            return xnp.broadcast_to(M, stack + M.shape[-2:])
        M = np.eye(mask_x.shape[-1], mask.shape[-1], dtype=bool) & mask[..., None, :]
        return xnp.asarray(mask_numpy(M).broadcast_to(M, stack + M.shape[-2:]), dtype=other_tt2.dtype)
    first, last = start(left_boundary, left_leg, frame_left_mask[0]), start(right_boundary, right_leg, frame_right_mask[-1])
    if len(other_tt2) == 1:                                                    # no bond between modes: the ends alone
        zl, zr = first[None], last[None]
    else:
        zl = xnp.stack(tt_operations.tt_zipper_left_to_right(other_tt2[:-1], left_sc[:-1], start=first), axis=0)
        zr = xnp.stack(tt_operations.tt_zipper_right_to_left(other_tt2[1:], right_sc[1:], start=last), axis=0)

    # Contract the environments into the values (vectorized over d; a stacked frame broadcasts over x's further stack K, since C is innermost).
    env = xnp.einsum('d...ax,d...aib,d...by->d...xiy', zl, other_tt, zr)       # (d,)+stack+(rL, n_x, rR)
    BD = xnp.einsum('d...io,d...jo->d...ij', other_tk, down_sc)                # B_x D^T, (d,)+stack+(n_x, nD)
    H  = xnp.einsum('d...xiy,d...ij->d...xjy', env, BD)                        # tt coordinate, (d,)+stack+(rL, nD, rR)
    M  = xnp.einsum('d...xiy,d...xjy->d...ij', env, up_sc)                     # (d,)+stack+(n_x, nU)
    V  = xnp.einsum('d...ij,d...io->d...jo', M, other_tk)                      # tucker coordinate, (d,)+stack+(nU, N)

    return V, H


def utv_project_ut3_onto_tangent_space(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        x: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        x_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)

        left_boundary:   Union[Literal['open'], Annotated[NDArray, Spec(shape='(rL, rZ) | K+C+(rL, rZ)')]] = 'open',
        right_boundary:  Union[Literal['open'], Annotated[NDArray, Spec(shape='(rR, rZ) | K+C+(rR, rZ)')]] = 'open',
        who:             Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='gauged V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='gauged H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Orthogonal projection of a uniform Tucker tensor train onto the tangent space at an orthogonal frame
    (the uniform mirror of :py:func:`tv_operations.tv_project_t3_onto_tangent_space`). Returns gauged
    coordinates representing the projection of ``x`` *directly* onto the tangent space (the linear subspace;
    it does NOT subtract the base point). The frame must be orthogonal (minimal rank not required).
    ``shared_data`` (SF-T3): tie the projection onto the SHARED tangent space, exactly as the ragged twin
    does -- without it a backend user of a shared frame gets an untied projection.

    It is the vector that represents the covector ``v -> <v, x>``: the gauge projection of the values of :py:func:`utv_ut3_to_cotangent`, which says how the boundary
    arguments attach the legs of ``x``, and which widths ``x`` can have. The projection is orthogonal for the tensors with their legs as axes (:doc:`/boundary_legs`)."""
    match_types(utv_project_ut3_onto_tangent_space, locals(), who=who)
    who = who or 'utv_project_ut3_onto_tangent_space'
    values = utv_ut3_to_cotangent(frame, x, shape, frame_masks, x_masks, left_boundary, right_boundary, who=who)
    return _orthogonal_gauge_projection(frame, values, shape, frame_masks, shared_data)


_TRANSPORT_STACKS = 'Stacks that fit: the old frame\'s ends with the new frame\'s, C (a limitation).'


def utv_transport(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K_G+E+C+(nU_G, N_G)',        real='(mnU_G[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K_G+E+C+(rL_G, nD_G, rR_G)', real='(mrL_G[i], mnD_G[i], mrR_G[i+1])')],
        ],
        old_frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+E+C+(nD_G, N_G)',        real='(mnD_G[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+E+C+(rL_G, nU_G, rR_G)', real='(mrL_G[i], mnU_G[i], mrR_G[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+E+C+(rL_G, nD_G, rL_G)', real='(mrL_G[i], mnD_G[i], mrL_G[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+E+C+(rR_G, nD_G, rR_G)', real='(mrR_G[i], mnD_G[i], mrR_G[i+1])')],
        ],  # the coordinates'
        new_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+E+C+(nD_G,)',   value='mnD_G')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+E+C+(nU_G,)',   value='mnU_G')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+E+C+(rL_G,)', value='mrL_G')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+E+C+(rR_G,)', value='mrR_G')],
        ],
        new_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the new frame's companion (ufv_shared_frame_data)

        who: Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='gauged V', space='X', shape='(d,)+K_G+E+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='gauged H', space='X', shape='(d,)+K_G+E+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged, tied if shared_data')
]:
    """Projective transport: the tensor of the tangent vector at the old frame, projected onto the tangent space at the new one
    (:py:func:`utv_project_ut3_onto_tangent_space` of :py:func:`utv_to_ut3`).

    The two frames stand in one environment, so the same slots must be real in their ``left[0]``, and in their ``right[d]`` (``ValueError`` otherwise);
    the widths may differ.

    The stack of the old frame must end with the stack ``C`` of the new one (``ValueError`` otherwise), a limitation: vectors from a stack ``E`` of old
    frames can go to one new frame, and vectors at one old frame cannot each go to a new frame of their own."""
    match_types(utv_transport, locals(), who=who, first=('new_frame', 'old_frame'), notes={'old_frame': _TRANSPORT_STACKS})
    who = 'utv_transport' if who is None else who
    ut3_masking.ut3_require_same_slots(old_masks[2][0], new_masks[2][0], "left[0] of the tangent's frame", 'left[0] of the frame', who)
    ut3_masking.ut3_require_same_slots(old_masks[3][-1], new_masks[3][-1], "right[d] of the tangent's frame", 'right[d] of the frame', who)
    old_frame, coordinates = utv_apply_masks(old_frame, coordinates, shape, old_masks)
    left, right = (linalg.pad_or_truncate(E, [(0, 0)] * (E.ndim - 2) + [(0, r - E.shape[-2]), (0, 0)])        # two widths of one leg
                   for E, r in zip(utv_to_ut3_boundaries(old_frame, coordinates, 'open', 'open'), (new_frame[2].shape[-1], new_frame[3].shape[-1])))
    Kv = coordinates[0].shape[1:-2][:coordinates[0].ndim - old_frame[0].ndim]
    return utv_project_ut3_onto_tangent_space(new_frame, utv_to_ut3(old_frame, coordinates), shape, new_masks, utv_to_ut3_masks(old_masks, Kv),
                                              shared_data=shared_data, left_boundary=left, right_boundary=right, who=who)


# The uniform frame's lift factors, supercore-valued, one slot for each mode (ufv_operations.ufv_lift_factors).
_TUCKER_PINVS = 'shape=(d,)+C+(nD, nU), real=(mnD[i], mnU[i])'
_BOND_PINVS = 'shape=(d,)+C+(rR, rG), real=(mrR[i+1], mrG[i+1])'


def _tied_lift_groups(
        lift_factors:  fv_operations.LiftFactors,  # from ufv_lift_factors or ufv_tied_lift_factors
        nU:            int,                        # the frame's padded up rank
        caller:        str,
) -> Tuple[Tuple[int, ...], ...]:                  # the nontrivial sharing groups the lift ties; () unshared
    """The sharing groups of tied lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`),
    which carry one filter per nontrivial group and the frame's UNIFORM companion: its stacked rows must be the group
    modes' padded ``nU`` blocks (``ValueError`` otherwise)."""
    groups = tv_operations._tied_lift_groups(lift_factors)
    for group, splits in zip(groups, lift_factors.shared_data.row_splits if groups else ()):
        if tuple(splits) != tuple(jj * nU for jj in range(len(group) + 1)):
            raise ValueError('%s: the tied lift factors\' companion is not this uniform frame\'s (its stacked row '
                             'splits %r are not the padded nU=%d blocks of group %r; build it with '
                             'sharing.ufv_shared_frame_data)' % (caller, tuple(splits), nU, group))
    return groups


def _tie_group_slices(
        sc:            Annotated[NDArray, Spec(shape='(d,)+S')],  # a supercore, S = K+C+core: the lift (or transpose) of every slot
        groups:        Sequence[Sequence[int]],                   # the nontrivial sharing groups the lift ties
        group_blocks:  Sequence[Sequence[NDArray]],               # for each group and each of its modes the tied block, of shape S
) -> Annotated[NDArray, Spec(shape='(d,)+S')]:                    # sc with each group mode's slice replaced by its tied block
    """Write each sharing group's tied blocks into the group modes' slices of a supercore: one supercore slice per
    group mode, rebuilt by a stack (no in-place write, so numpy and jax alike)."""
    if not groups:
        return sc
    xnp, _, _ = get_backend(True, tree_contains_jax((sc, group_blocks)))
    slices = [sc[ii] for ii in range(sc.shape[0])]
    for group, blocks in zip(groups, group_blocks):
        for ii, block in zip(group, blocks):
            slices[ii] = block
    return xnp.stack(slices, axis=0)


def _group_sum(
        sc:     Annotated[NDArray, Spec(shape='(d,)+S')],  # a supercore, S = K+C+core
        group:  Sequence[int],                             # the modes of one sharing group
) -> Annotated[NDArray, Spec(shape='S')]:                  # the sum of the group's slices (T^T), in the ragged order
    total = sc[group[0]]
    for ii in group[1:]:
        total = total + sc[ii]
    return total


def utv_corewise_lift(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        lift_factors: fv_operations.LiftFactors,  # the frame's (ufv_operations.ufv_lift_factors), supercore-valued
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='Bdot', space='X', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
    Annotated[NDArray, Spec(name='Gdot', space='X', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
]:  # rG[i] = rL[i] for i < d, rG[d] = rR[d]; padded to max(rL, rR)
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift`: frame coordinates ->
    raw core variations of the point's cores (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`),
    ``theta_hat``, the lift of ``v``,

    ``Bdot_i = (S_i^T)^{+eps} V_i``,   ``Gdot_i = H_i x_3 T_i^{+eps}`` (``i <= d-2``),   ``Gdot_{d-1} = H_{d-1}``,

    as two ``d``-prefixed grouped contractions over the whole supercores (the last TT slot is the factors'
    boundary pass-through slice, so it needs no special case). The coordinates are masked on entry with the frame's
    gauge-shifted masks over ``K``. The output is in the layout of the point's cores
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`): TT supercore padded to ``max(rL, rR)``,
    the last core's right leg in the right basis; it is read through the point's masks, which the frame gives.
    Per stack element, the real block is the ragged lift of
    the real blocks (``to_uniform -> lift -> to_ragged == lift``).

    **Shared points.** With tied lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`)
    each nontrivial sharing group's Tucker slots lift to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``
    against the companion's stacked ``M_g`` (the ragged tied solve, on the masked supercore slices), written into
    every group mode's slice -- the same values at each, as the ragged lift's one array per group.

    Batching: factors ``C``; coordinates and output ``K + C`` (the factors broadcast over ``K``).

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.tv_operations as tvo
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_masking as ufm
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> import t3toolbox.backend.algebra.utv_operations as utvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame), ())
    >>> uframe, shape, masks = ufc.t3frame_to_ut3frame(frame, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> uv = ufc.t3coordinates_to_ut3coordinates(v, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> theta_hat = utvo.utv_corewise_lift(uv, ufo.ufv_lift_factors(uframe, ucenters, shape, masks, 0.0), shape, masks)
    >>> ragged = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
    >>> len(theta_hat), theta_hat[0].shape, theta_hat[1].shape       # (d,)+(nD, N), (d,)+(rL, nD, rL)
    (2, (3, 4, 8), (3, 3, 4, 3))
    >>> all(np.allclose(theta_hat[1][i][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ragged[1]))
    True
    """
    s = match_types(utv_corewise_lift, locals(),
                    **{'lift_factors.tucker_pinvs': (lift_factors.tucker_pinvs, _TUCKER_PINVS),
                       'lift_factors.bond_pinvs': (lift_factors.bond_pinvs, _BOND_PINVS)})
    groups = _tied_lift_groups(lift_factors, frame_masks[1].shape[-1], 'utv_corewise_lift')
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape,       # mask on entry (the frame's)
                                                       _coordinate_masks_at(frame_masks, coordinates))
    Bdot = contractions.contract('dCux,dKCxn->dKCun', lift_factors.tucker_pinvs, tkv)
    Bdot = _tie_group_slices(Bdot, groups, [                                      # the tied lift: Bdot_g at each
        (sharing_module._tied_filtered_solve(lift_factors.shared_data, gi, tkv, lift_factors.tied_filters[gi]),)
        * len(group) for gi, group in enumerate(groups)])
    Gdot = contractions.contract('dKCaib,dCbc->dKCaic', ttv, lift_factors.bond_pinvs)
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    xnp, _, _ = get_backend(True, tree_contains_jax((Gdot,)))
    Gdot = xnp.pad(Gdot, [(0, 0)] * (Gdot.ndim - 3) + [(0, r - Gdot.shape[-3]), (0, 0), (0, 0)])
    masks = _point_masks_at(frame_masks, tkv.shape[1:-2])
    return ut3_masking.ut3_apply_masks((Bdot, Gdot), shape, masks)


def _point_masks_at(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        stack:  Annotated[Tuple[int, ...], Spec(value='K+C')],  # the stack of the core directions
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+K+C+(nD,)',   value='mnD')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+K+C+(rG,)', value='mrG')],
]:  # of the point's cores (ufv_point_cores_masks): rG[i] = rL[i] for i < d, rG[d] = rR[d]
    point_masks = ufv_masking.ufv_point_cores_masks(frame_masks)
    return ufv_masking._masks_over_stack(point_masks, frame_masks[0].shape[1:-1], stack)


def utv_corewise_lift_transpose(
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
        ],  # rG[i] = rL[i] for i < d, rG[d] = rR[d]; padded to max(rL, rR)
        lift_factors: fv_operations.LiftFactors,  # the frame's (ufv_operations.ufv_lift_factors), supercore-valued
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='ungauged V', space='X*', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='ungauged H', space='X*', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_corewise_lift_transpose`: raw core
    coordinates back to frame coordinates, ``V_i = ((S_i^T)^{+eps})^T Bdot_i``, ``H_i = Gdot_i x_3 (T_i^{+eps})^T``
    (the last TT slot through the boundary pass-through), the exact adjoint of :py:func:`utv_corewise_lift` in the
    masked coordinate inner products, per ``K + C`` element, at every damping. The input is masked on entry
    with the point's masks, which the frame gives (those of :py:func:`utv_corewise_lift`'s output); the output is
    re-masked with the frame's gauge-shifted coordinate masks over ``K + C``. Ungauged, as the ragged twin. With tied lift
    factors each group's raw Tucker coordinates are summed over the group modes' slices (``T^T``) and mapped back by
    the tied solve's adjoint into the group modes' slices; the result is untied, as the ragged twin's."""
    s = match_types(utv_corewise_lift_transpose, locals(),
                    **{'lift_factors.tucker_pinvs': (lift_factors.tucker_pinvs, _TUCKER_PINVS),
                       'lift_factors.bond_pinvs': (lift_factors.bond_pinvs, _BOND_PINVS)})
    groups = _tied_lift_groups(lift_factors, frame_masks[1].shape[-1], 'utv_corewise_lift_transpose')
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    rL, rR = frame_masks[2].shape[-1], frame_masks[3].shape[-1]
    if (max(rL, rR), min(rL, rR)) != (r, lift_factors.bond_svals.shape[-1]):       # no array here has the width rL alone
        raise ValueError('utv_corewise_lift_transpose: frame_masks.frame_left_mask is rL = %d slots wide and frame_right_mask rR = %d; lift_factors '
                         'are those of a frame whose larger width is %d and whose smaller one is %d'
                         % (rL, rR, r, lift_factors.bond_svals.shape[-1]))
    Bd, Gd = ut3_masking.ut3_apply_masks(core_directions, shape, _point_masks_at(              # mask on entry
        frame_masks, core_directions[0].shape[1:-2]))
    V = contractions.contract('dCux,dKCun->dKCxn', lift_factors.tucker_pinvs, Bd)
    V = _tie_group_slices(V, groups, [                                             # T^T, then the solve's adjoint
        sharing_module._tied_filtered_solve_transpose(lift_factors.shared_data, gi, _group_sum(Bd, group),
                                                      lift_factors.tied_filters[gi])
        for gi, group in enumerate(groups)])
    xnp, _, _ = get_backend(True, tree_contains_jax((Gd,)))
    Gd = Gd[..., :frame_masks[2].shape[-1], :, :]                                   # the left leg: rL's width
    Gd = xnp.pad(Gd, [(0, 0)] * (Gd.ndim - 1) + [(0, r - Gd.shape[-1])])           # the right leg: r (it may be rL)
    H = contractions.contract('dKCaic,dCbc->dKCaib', Gd, lift_factors.bond_pinvs)
    return tuple(ufv_masking.ufv_apply_coordinates_masks((V, H), shape, _coordinate_masks_at(frame_masks, (V, H))))


def utv_squash_tails(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
    ],
]:  # a closed leg is zero but in slot 0
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_squash_tails`: the frame squashed
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_squash_tails`), and ``H[0]``, ``H[d-1]`` closed on the
    tensor's legs. A closing vector is as wide as the leg and has the frame's stack ``C`` (or none). The coordinates may be centers too.

    Every slot of a closed leg is summed: mask a frame and coordinates that have masks first. The masks of the result are those of the
    squashed frame, :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_squash_tails_masks`."""
    s = match_types(utv_squash_tails, locals())
    ut3_masking._require_leg_widths('utv_squash_tails', s['C'], left=(left_boundary, frame[2].shape[-1]), right=(right_boundary, frame[3].shape[-1]))
    V, H = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((V, H, left_boundary, right_boundary)))
    over_K = lambda b: b if isinstance(b, str) else xnp.broadcast_to(b, s['K'] + s['C'] + b.shape[-1:])
    return (ufv_operations.ufv_squash_tails(frame, left_boundary, right_boundary),
            (V, tt_operations.tt_squash_tails(H, over_K(left_boundary), over_K(right_boundary))))


def utv_segment(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
        who:    Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(e,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(e,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(e,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(e,)+C+(rR, nD, rR)')],
        ],
        Spec(properties='orthonormal frame if frame')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(e,)+K+C+(nU, N)')],
        Annotated[NDArray, Spec(name='H', shape='(e,)+K+C+(rL, nD, rR)')],
    ],
]:  # e = stop - start; the coordinates gauged at the frame if the arguments are
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_segment`: the frame's piece
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_segment`) and the coordinates (or centers) sliced over
    the same sites. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_segment_masks`."""
    s = match_types(utv_segment, locals(), who=who)
    piece = ufv_operations.ufv_segment(frame, start, stop, who or 'utv_segment')          # checks the sites
    return piece, tuple(c[slice(start, stop)] for c in coordinates)


def utv_widened(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
        ],
        nD:  Optional[int] = None,  # the down width of the result,  at least the present one (None: the present one)
        nU:  Optional[int] = None,  # the up width of the result,    at least the present one (None: the present one)
        rL:  Optional[int] = None,  # the left width of the result,  at least the present one (None: the present one)
        rR:  Optional[int] = None,  # the right width of the result, at least the present one (None: the present one)
        N:   Optional[int] = None,  # the mode width of the result,  at least the present one (None: the present one)
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(mU, M)')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(sL, mD, sR)')],
    ],
]:  # mD = nD, mU = nU, sL = rL, sR = rR, M = N, the widths that are asked for
    """The same vectors at larger widths: the frame widened (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_widened`), and zero slots appended
    to the coordinates (or centers) on the same edges and modes. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_widened_masks`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.utv_operations as utv_operations
    >>> frame = np.ones((3, 2, 7)), np.ones((3, 4, 3, 5)), np.ones((3, 4, 2, 4)), np.ones((3, 5, 2, 5))      # nD=2, nU=3, rL=4, rR=5, N=7
    >>> _, (V, H) = utv_operations.utv_widened(frame, (np.ones((3, 3, 7)), np.ones((3, 4, 2, 5))), rL=6, N=8)
    >>> print(V.shape, H.shape)
    (3, 3, 8) (3, 6, 2, 5)
    """
    match_types(utv_widened, locals())
    D, U, L, R = frame = ufv_operations.ufv_widened(frame, nD, nU, rL, rR, N)
    V, H = coordinates
    return frame, (ufv_operations._pad_trailing(V, (U.shape[-2], D.shape[-1])),
                   ufv_operations._pad_trailing(H, (L.shape[-1], D.shape[-2], R.shape[-1])))


def utv_concatenate(
        pieces: Sequence[Tuple[
            Tuple[NDArray, NDArray, NDArray, NDArray],
            Tuple[NDArray, NDArray],
        ]],  # pairs (frame, (V, H)), in order, each a frame and coordinates at it, all with one stack and one nD, nU, rL, rR, N
        who: Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
    ],
]:  # the pieces joined
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_concatenate`: the frames joined
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_concatenate`), and the coordinates concatenated. The coordinates must have one stack
    ``K + C``. The pieces are stored at one set of widths, or the join is refused, ``ValueError``; :py:func:`utv_widened` widens them first. The masks:
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_concatenate_masks`."""
    who = who or 'utv_concatenate'
    if len(pieces) < 1:
        raise ValueError('%s needs at least one piece; got none' % who)
    frame = ufv_operations.ufv_concatenate([f for f, _ in pieces], who)
    stacks = {tuple(c[0].shape[1:-2]) for _, c in pieces}
    if len(stacks) > 1:
        raise ValueError('%s: the pieces have different stacks K + C %s' % (who, sorted(stacks)))
    for k, (f, c) in enumerate(pieces):
        match_types(who, **{'frames[%d]' % k: (f, UNIFORM_FRAME_STORES), 'coordinates[%d]' % k: (c, UNIFORM_COORDINATES)})
    xnp, _, _ = get_backend(True, tree_contains_jax([c for _, c in pieces]))
    return frame, tuple(xnp.concatenate(family, axis=0) for family in zip(*(c for _, c in pieces)))


