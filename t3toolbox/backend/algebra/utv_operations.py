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
from t3toolbox.backend.algebra.algebra_types import UNIFORM_COORDINATES, UNIFORM_FRAME
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'utv_to_ut3',
    'utv_to_ut3_on_point_legs',
    'utv_to_ut3_boundaries',
    'utv_retract',
    'utv_corewise_inner',
    'utv_orthogonal_gauge_projection',
    'utv_oblique_gauge_projection',
    'utv_gauge_residual',
    'utv_project_ut3_onto_tangent_space',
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
]


def _pair_leaves(
        frame_tree:        Tuple[Any, ...],  # C-shaped tree of frame .data,   n_frame levels deep
        coordinates_tree:  Tuple[Any, ...],  # C-shaped tree of (V, H) pairs,  n_frame levels deep
        n_frame:           int,              # frame-stack depth |C|
) -> Tuple[Any, ...]:  # C-shaped tree of (frame_data, (V, H)) pairs; mirror tv_operations._pair_frame_leaves
    """Pair a frame-data tree and a coordinates tree (same ``C``-shaped outer structure, ``n_frame``
    levels deep) leaf-by-leaf into one tree of ``(frame_data, (V, H))`` pairs. NOT a
    :py:func:`stacking.tree_zip`: the leaves are themselves sequences (a frame's carries the int-tuple
    ``shape``), so a generic zip would recurse into them -- we stop at the known frame depth ``n_frame``."""
    if n_frame == 0:
        return (frame_tree, coordinates_tree) # a frame .data and a (V, H) -> one pair
    return tuple(_pair_leaves(b, v, n_frame - 1) for b, v in zip(frame_tree, coordinates_tree))


def _unpair_leaves(
        paired_tree:  Tuple[Any, ...],  # C-shaped tree of (frame_data, (V, H)) pairs
        n_frame:      int,              # frame-stack depth |C|
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...]]:  # the tree of frames and the tree of coordinates; inverse of _pair_leaves
    """Split a ``C``-shaped tree of ``(frame_data, (V, H))`` pairs back into
    ``(frame_tree, coordinates_tree)``."""
    if n_frame == 0:
        return paired_tree  # already a single (frame_data, (V, H)) pair
    split = [_unpair_leaves(p, n_frame - 1) for p in paired_tree]
    return tuple(s[0] for s in split), tuple(s[1] for s in split)


def _depth_to_pair(paired_tree: Tuple[Any, ...]) -> int:  # |C|: nesting levels above a (frame_data, (V, H)) leaf
    """Count the nesting depth of a ``C``-shaped tree of ``(frame_data, (V, H))`` pairs without
    recursing into the data tuples (whose int-tuple ``shape`` would fool :py:func:`stacking.tree_depth`).
    A leaf pair is reached when ``node[0][0]`` -- the first frame supercore of ``frame_data`` -- is an
    ndarray; until then ``node[0]`` is a subtree."""
    depth, node = 0, paired_tree
    while not is_ndarray(node[0][0]):
        node, depth = node[0], depth + 1
    return depth


def utv_unstack_tangent_stack(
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
    n_tangent = stacking.tree_depth(coordinates_tree) - 1   # minus the (V, H) leaf level
    return tuple(stacking.stack(coordinates_tree, tuple(range(1, 1 + n_tangent))))


def utv_unstack_frame_stack(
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
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[Any, ...]:  # nested tuples, a level per frame axis; each leaf a pair (frame_data, (V, H)) at one frame
    """Peel the frame stack ``C`` off both the frame and the coordinates, returning a ``C``-shaped tree whose
    leaves are ``(frame_data, (V, H))`` pairs -- one single-base-point tangent per leaf.

    Each frame-``.data`` leaf has stack ``()`` (a single frame); each ``(V, H)`` leaf has stack
    ``K``. The frame stack is the *inner* part of the ``K + C`` coordinate stack, so it is peeled from the
    interior axes ``1+|K| .. 1+|K|+|C|`` of the coordinate supercores; the frame's whole stack is ``C``. The
    leaves are paired for you (a plain :py:func:`stacking.tree_zip` would recurse into the data tuples).
    Inverse of :py:func:`utv_stack_frame_stack`."""
    s = match_types(utv_unstack_frame_stack, locals())
    n_tangent, n_frame = len(s['K']), len(s['C'])
    frame_tree = ufv_operations.ufv_unstack(frame_data)  # frame stack is all C
    coordinates_tree = stacking.unstack(tuple(coordinates), axes=tuple(range(1 + n_tangent, 1 + n_tangent + n_frame)))
    return _pair_leaves(frame_tree, coordinates_tree, n_frame)


def utv_stack_frame_stack(
        paired_tree: Tuple[Any, ...],  # nested tuples, a level per frame axis; each leaf a pair (frame_data, (V, H)) at one frame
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
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
]:  # the whole stack of frames and the coordinates at it, the frames' axes after the tangents'
    """Stack a ``C``-shaped tree of ``(frame_data, (V, H))`` pairs over the frame stack ``C``.

    The frame stack is placed *innermost* (the coordinate stack becomes ``K + C``), matching the frame-inner
    convention. Frames of DIFFERENT ranks stack into one batch (varying-``C`` -- the per-element masks just
    ride along); the shared requirement is only matching padded dims and tangent stack ``K``. Takes exactly
    the layout :py:func:`utv_unstack_frame_stack` produces (its inverse)."""
    n_frame = _depth_to_pair(paired_tree)
    frame_tree, coordinates_tree = _unpair_leaves(paired_tree, n_frame)
    frame_data = ufv_operations.ufv_stack(frame_tree)                    # C at axes 1.. (frame stack = C)
    n_tangent = ufv_operations._first_data_leaf(coordinates_tree)[0].ndim - 3 # |K| of a (V, H) leaf
    axes = tuple(range(1 + n_tangent, 1 + n_tangent + n_frame))              # C after K
    coordinates = tuple(stacking.stack(coordinates_tree, axes))
    match_types('utv_stack_frame_stack', frames=(frame_data, UNIFORM_FRAME), coordinates=(coordinates, UNIFORM_COORDINATES))
    return frame_data, coordinates


def utv_sum_tangent_stack(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # S = K + C
        n_tangent:  int,                   # the number of axes of K
        axis:       Union[None, int, Sequence[int]] = None,  # one or several of the axes of K (None: all)
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+T+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+T+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # T: S without the summed axes of K
    """Sum the coordinates over the tangent stack ``K`` (a batch of tangents at one frame -> their sum;
    corewise == the tangent sum, by linearity). The frame stack ``C`` is preserved, and with it the frame: a
    ``K`` stack shares one frame, so the sum is read through the same masks. ``axis`` indexes within ``K``."""
    match_types(utv_sum_tangent_stack, locals())
    tkv, ttv = coordinates
    xnp, _, _ = get_backend(True, tree_contains_jax((tkv, ttv)))

    if not 0 <= n_tangent <= tkv.ndim - 3:
        raise ValueError('utv_sum_tangent_stack: n_tangent = %d, for coordinates with %d stack axes' % (n_tangent, tkv.ndim - 3))
    if axis is None:
        k_axes = tuple(range(1, 1 + n_tangent))
    else:
        # numpy semantics within K: a negative axis counts from the last TANGENT axis (the raw `1 + axis`
        # sent axis=-1 to array axis 0, the mode index)
        axes = axis if isinstance(axis, (tuple, list)) else (axis,)
        for k in axes:
            if not -n_tangent <= k < n_tangent:
                raise ValueError('sum_tangents: axis %d out of range for %d tangent-stack axes' % (k, n_tangent))
        k_axes = tuple(1 + k % n_tangent for k in axes)
    new_tkv = xnp.sum(tkv, axis=k_axes)
    new_ttv = xnp.sum(ttv, axis=k_axes)
    return new_tkv, new_ttv


def utv_to_ut3(
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='tied if shared_data')
]:  # mn[i] = mnD[i]⊕mnU[i], but mnD[i]⊕mnD[i] at a tied mode; r = rL+rR and mr[i] = mrL[i]⊕mrR[i] for 0 < i < d, but
    #   mr[0] = mrL[0]⊕False and mr[d] = False⊕mrR[d]
    """The tensor of a uniform tangent vector, a uniform Tucker tensor train of doubled ranks.

    With ``a``, ``b`` the closing vectors of the frame's legs, and the Tucker cores ``[D ; V]`` left out, the vector is::

        a H R R b + a L H R b + a L L H b  =  [a, 0] [L, H] [L, H] [L, H] [0]
                                                     [0, R] [0, R] [0, R] [b]

    so every site, the two end sites included, has the one TT core ``[[L, H], [0, R]]`` at the slots of ``D`` and ``[[0, U], [0, 0]]`` at
    those of ``V``. The first block of a bond stands for "the varied core is not yet passed" and the second for "passed": both are in
    use at an interior bond, the left leg is in the first block, and the right leg in the second. The masks say so.

    The legs are thus as wide as the bonds, and closed by ``(a, 0)`` and ``(0, b)``: :py:func:`utv_to_ut3_boundaries` gives these from
    ``a``, ``b``. Whatever meets a leg slot by slot, a projection for one, needs the frame's own slots:
    :py:func:`utv_to_ut3_on_point_legs`. A piece cut from the chain is a chain of the same form.

    The cores hold ``V / s``, ``H / s``, and the last TT core is multiplied by ``s``, the size of the coordinates' real entries, so that
    the blocks of a core have comparable sizes (as in the ragged :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_to_t3`).

    Stack-aware: the coordinate supercores carry ``K + C``; the frame supercores (stack ``C``) are broadcast
    up to ``K + C`` (mirror ragged ``bcast``), and so are the frame's masks (host numpy; the coordinates' masks are
    the frame's gauge-shifted ones over ``K``), which are concatenated on the host.
    For the point plus the tangent, add ``Hc[d-1]`` to the last TT slice of the coordinates first, slice by slice:
    ``ttv[-1] + Hc[-1]`` broadcasts over the tangent stack ``K``, where adding whole supercores would not.

    With ``shared_data`` (the frame's uniform SF-T3 companion), the embedding is built TIED, mirroring
    the ragged branch: per nontrivial group the common gauged ambient direction ``Ddot``
    (:py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_ambient_directions` -- garbage-immune through the
    companion's masked ``U_M``) takes the coordinate slot at EVERY group mode, and the companion's
    center core ``H_i`` replaces ``U_i`` (an exact rewrite of each Tucker term), the size of the group's ``H_i``
    moved to ``Ddot``. ``Ddot`` has the DOWN width, so the coordinate block is rebuilt at height ``nD``: singleton slices zero-pad from ``nU``
    (block masks pad with False); group block masks are the frame's DOWN mask."""
    s = match_types(utv_to_ut3, locals())
    down_sc, up_sc, left_sc, right_sc, shape, frame_masks = frame_data
    tkv, ttv = coordinates
    var_down_mask, var_up_mask, var_left_mask, var_right_mask = ufv_masking.ufv_coordinate_masks_over_stack(
        frame_masks, down_sc.shape[1:-2], tkv.shape[1:-2])

    use_jax = tree_contains_jax((down_sc, up_sc, left_sc, right_sc, tkv, ttv))
    xnp, _, _ = get_backend(True, use_jax)

    if shared_data is not None and sharing_module.nontrivial_groups(shared_data.groups):
        sharing_module._validate_group_tucker_rank_masks(frame_masks[0], shared_data.groups)     # slot by slot
        ddots = sharing_module.fv_tied_ambient_directions((tkv, ttv), shared_data)
        width = max(down_sc.shape[-2], up_sc.shape[-2])     # the second blocks' Tucker width: V's nU, or a tied one's nD
        rows = lambda a: xnp.concatenate([a, xnp.zeros(a.shape[:-2] + (width - a.shape[-2], a.shape[-1]), dtype=a.dtype)], axis=-2)
        slots = lambda m: np.concatenate([m, np.zeros(m.shape[:-1] + (width - m.shape[-1],), bool)], axis=-1)
        d0 = down_sc.shape[0]
        ss_v = tkv.shape[1:-2]                              # K + C
        n_K0 = len(ss_v) - (down_sc.ndim - 3)
        down_mask_frame = frame_data[5][0]                  # (d,)+C+(nD,), HOST
        down_mask_v = np.broadcast_to(                      # (d,)+K+C+(nD,): the frame mask over K
            down_mask_frame.reshape(down_mask_frame.shape[:1] + (1,) * n_K0 + down_mask_frame.shape[1:]),
            down_mask_frame.shape[:1] + tuple(ss_v) + down_mask_frame.shape[-1:])
        mode_slot = {ii: (gi, jj)
                     for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups))
                     for jj, ii in enumerate(group)}
        sizes = [tv_operations._power_of_2_scale(HH, s['C']) for HH in shared_data.centers]   # of each group's H_i
        tkv_slices, up_slices, block_masks = [], [], []
        for ii in range(d0):
            if ii in mode_slot:
                gi, jj = mode_slot[ii]
                c = sizes[gi]                                                  # moved from H_i to Ddot
                tkv_slices.append(rows(ddots[gi] * c[..., None, None]))        # ONE array per group, (K+C)+(nD, N)
                up_slices.append(rows(shared_data.centers[gi][jj] / c[..., None, None, None]))   # H_i replaces U_i, C+(rL, nD, rR)
                block_masks.append(slots(down_mask_v[ii]))
            else:
                tkv_slices.append(rows(tkv[ii]))
                up_slices.append(rows(up_sc[ii]))
                block_masks.append(slots(var_up_mask[ii]))
        tkv = xnp.stack(tkv_slices, axis=0)                 # (d,)+K+C+(width, N)
        up_sc = xnp.stack(up_slices, axis=0)                # (d,)+C+(rL, width, rR)
        var_up_mask = np.stack(block_masks, axis=0)         # (d,)+K+C+(width,), HOST

    d  = down_sc.shape[0]
    nD = down_sc.shape[-2]; N = down_sc.shape[-1]; nU = up_sc.shape[-2]
    rL = left_sc.shape[-1]; rR = right_sc.shape[-1]
    frame_stack = down_sc.shape[1:-2]                 # C
    ss = tkv.shape[1:-2]                              # K + C (the coordinate/output stack)
    n_K = len(ss) - len(frame_stack)

    # The tensor is linear in the coordinates: their size (of the real entries) goes to the last TT core, and every core is
    # balanced inside.
    var_masks = (var_down_mask, var_up_mask, var_left_mask, var_right_mask)
    real = _select_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, var_masks), (tkv, ttv))
    size = tv_operations._power_of_2_scale([xnp.moveaxis(a, 0, len(ss)) for a in real], ss)       # K+C: over the modes too
    tkv, ttv = tkv / size[..., None, None], ttv / size[..., None, None, None]

    def bcast(sc):  # frame supercore (d,)+C+(core) -> (d,)+K+C+(core): insert |K| size-1 axes after d
        return xnp.broadcast_to(sc.reshape(sc.shape[:1] + (1,) * n_K + sc.shape[1:]),
                                sc.shape[:1] + tuple(ss[:n_K]) + sc.shape[1:])

    D = bcast(down_sc); U = bcast(up_sc); L = bcast(left_sc); R = bcast(right_sc)
    Z = lambda a, b, c: xnp.zeros((d,) + ss + (a, b, c), dtype=up_sc.dtype)
    block = lambda a, b, c, e: xnp.concatenate([xnp.concatenate([a, b], axis=-1),
                                                xnp.concatenate([c, e], axis=-1)], axis=-3)

    # One block form at every site. (The ragged tv_to_t3 orders its bond blocks the other way, [[R, 0], [H, L]]; it is to be brought to
    # this order later.)
    tucker_supercore = xnp.concatenate([D, tkv], axis=-2)                      # (d,)+ss+(nD+nU, N)
    at_D = block(L, ttv, Z(rR, nD, rL), R)                                     # (d,)+ss+(rL+rR, nD, rL+rR)
    at_V = block(Z(rL, nU, rL), U, Z(rR, nU, rL), Z(rR, nU, rR))               # (d,)+ss+(rL+rR, nU, rL+rR)
    tt_supercore = xnp.concatenate([at_D, at_V], axis=-2)                      # (d,)+ss+(rL+rR, nD+nU, rL+rR)
    tt_supercore = xnp.concatenate([tt_supercore[:-1], tt_supercore[-1:] * size[..., None, None, None]], axis=0)

    # The masks, on the host: [down | up] and [left | right].
    over_K = lambda m: np.broadcast_to(m.reshape(m.shape[:1] + (1,) * n_K + m.shape[1:]), m.shape[:1] + tuple(ss) + m.shape[-1:])
    tucker_mask = np.concatenate([var_down_mask, var_up_mask], axis=-1)        # (d,)+ss+(nD+nU,)
    bond_mask = np.concatenate([over_K(frame_masks[2]), over_K(frame_masks[3])], axis=-1)      # (d+1,)+ss+(rL+rR,)

    # a new tensor, zero where a block is padding; the end cores keep their whole block form, and the end masks choose the leg's block
    tucker_supercore, tt_supercore = _select_real_slots(
        ut3_masking.ut3_apply_masks, (tucker_supercore, tt_supercore), (shape, (tucker_mask, bond_mask)))
    tt_mask = bond_mask.copy()
    tt_mask[0, ..., rL:] = False
    tt_mask[-1, ..., :rL] = False
    return tucker_supercore, tt_supercore, shape, (tucker_mask, tt_mask)


def utv_to_ut3_on_point_legs(
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame if shared_data, tied if shared_data')
        ],
        coordinates: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
                Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='tied if shared_data')
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='tied if shared_data')
]:  # as utv_to_ut3, but mr[0] = mrL[0]⊕False and mr[d] = mrR[d]⊕False: the point's legs, then slots that are not real
    """The T3 of a uniform tangent vector (:py:func:`utv_to_ut3`) on the boundary legs of its frame: slot ``k`` of a leg is slot ``k`` of the
    frame's leg, ``left[0]`` or ``right[d]``.

    For whatever meets the legs slot by slot: a projection onto another tangent space, a comparison with the point with open legs. The
    legs are as wide as the bonds, ``rL + rR``; the slots past the frame's width are not real. A closing vector of the
    frame's leg closes it with anything appended.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.utv_operations as utv_operations
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (3, 4, 3), (2, 3, 3, 1)))
    >>> frame = t3m.MANIFOLD.base_point(x).frame
    >>> v = t3m.MANIFOLD.randn(frame)
    >>> chain = utv_operations.utv_to_ut3(frame.data, v.coordinates)
    >>> print(chain[3][1][[0, -1]].astype(int).tolist())        # the end masks: the first block, the second block
    [[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0]]
    >>> on_legs = utv_operations.utv_to_ut3_on_point_legs(frame.data, v.coordinates)
    >>> print(on_legs[3][1][[0, -1]].astype(int).tolist())
    [[1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]]
    >>> V, H = utv_operations.utv_project_ut3_onto_tangent_space(frame.data, on_legs)     # v is in the tangent space
    >>> bool(np.allclose(V, v.coordinates[0]) and np.allclose(H, v.coordinates[1]))
    True
    """
    match_types(utv_to_ut3_on_point_legs, locals())
    return ut3_operations._on_point_legs(utv_to_ut3(frame_data, coordinates, shared_data=shared_data), frame_data[2].shape[-1])


def utv_to_ut3_boundaries(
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
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],

        left_boundary:   Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='left_boundary',  shape='K+C+(q,)')],  # (a, 0)
    Annotated[NDArray, Spec(name='right_boundary', shape='K+C+(q,)')],  # (0, b)
]:  # q = rL+rR
    """The closing vectors of :py:func:`utv_to_ut3`'s chain, ``(a, 0)`` and ``(0, b)``, from closing vectors ``a``, ``b`` of the
    frame's legs ``left[0]``, ``right[d]``: closed with them, the chain is the vector's tensor closed with ``a``, ``b``.

    ``'ones'`` is ones on the leg's real slots, as everywhere (:doc:`/boundary_legs`). Of the coordinates only the stack ``K`` is read: the
    vectors have the chain's stack, ``K + C``. They are zero at slots that are not real.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.manifold as t3m
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
    >>> import t3toolbox.backend.algebra.utv_operations as utv_operations
    >>> np.random.seed(0)
    >>> x = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn((4, 5, 6), (3, 4, 3), (2, 3, 3, 1)))
    >>> frame = t3m.MANIFOLD.base_point(x).frame
    >>> v = t3m.MANIFOLD.randn(frame)
    >>> left, right = utv_operations.utv_to_ut3_boundaries(frame.data, v.coordinates, np.array([2.0, 3.0, 0.0]))
    >>> print(left.tolist(), right.tolist())
    [2.0, 3.0, 0.0, 0.0, 0.0, 0.0] [0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
    >>> closed = ut3_conversions.ut3_to_dense(utv_operations.utv_to_ut3(frame.data, v.coordinates), left, right)
    >>> bool(np.allclose(closed, v.to_dense(np.array([2.0, 3.0, 0.0]))))
    True
    """
    s = match_types(utv_to_ut3_boundaries, locals())
    masks = frame_data[5]
    return ut3_operations._two_block_boundaries(left_boundary, right_boundary, masks[2][0], masks[3][-1], s['K'], coordinates[1])


def utv_retract(
        frame_data: Annotated[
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
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+C+(nD, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+C+(q, nD, q)', real='(mq[i], mm[i], mq[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(nD,)',  value='mm')],
                Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(q,)', value='mq')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='orthogonal(tt[d-1]), tied if shared_data, prefix masks')
]:  # q = max(rL, rR); no more real slots than the point: mm[i] than mnD[i], mq[i] than mrL[i] for 0 < i < d, all prefixes;
    #   mq[0] = mrL[0] and mq[d] = mrR[d], the point's legs
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_retract`: ``x + v`` truncated back
    to the point's ranks.

    ``x + v`` is the tangent whose coordinates are ``v``'s with ``Hc[d-1]`` added to the last TT slice (the point's
    coordinates, :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_coordinates`), as a doubled-rank UT3
    (:py:func:`utv_to_ut3`). It is truncated by the mask-truncated uniform T3-SVD to the point's ranks, read off the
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
    doubled = utv_to_ut3(frame_data, _add_point_coordinates(centers, coordinates),
                         shared_data=shared_data)    # .data, stack K + C
    ss, n_K = s['K'] + s['C'], len(s['K'])            # K + C, the stack of the shifted UT3

    down_mask, _up_mask, frame_left_mask, frame_right_mask = frame_data[5]
    down_ranks = down_mask.sum(axis=-1)               # (d,)   + C, HOST int
    tt_ranks = np.concatenate([frame_left_mask[:-1].sum(axis=-1),        # bonds 0 .. d-1: the left basis
                               frame_right_mask[-1:].sum(axis=-1)])      # bond d: the right basis (Hc[d-1]'s leg)

    def bcast_over_K(ranks):  # (L,)+C -> (L,)+K+C: the K tangents share the base point's truncation targets
        return np.broadcast_to(ranks.reshape(ranks.shape[:1] + (1,) * n_K + ranks.shape[1:]),
                               ranks.shape[:1] + ss)

    sharing_labels = (None if shared_data is None
                      else sharing_module.groups_to_labels(shared_data.groups))
    new_data, _ss_tucker, _ss_tt = ut3_svd.ut3svd(
        doubled, max_tucker_ranks=bcast_over_K(down_ranks), max_tt_ranks=bcast_over_K(tt_ranks),
        sharing=sharing_labels)
    # From the doubled widths back to the frame's: the left leg is the first block, the right leg the second, the other edges are prefixes.
    D, _U, L, R = frame_data[:4]
    return ut3_operations.ut3_narrowed(ut3_operations._on_point_legs(new_data, L.shape[-1]), n=D.shape[-2], r=max(L.shape[-1], R.shape[-1]))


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
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+S+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+S+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+S+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+S+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        n_stack: int,  # how many leading stack axes are kept; 0: a scalar
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of S
    """The raw coordinate (corewise) inner product of two uniform tangents' coordinates -- mask-applied and
    stack-keeping; **not** the Hilbert-Schmidt metric.

    The raw-tuple backend twin of
    :py:meth:`UT3Tangent.coordinate_dot <t3toolbox.uniform_tangent_vectors.UT3Tangent.coordinate_dot>`
    (which delegates here). Masks both coordinate supercores once (by ``masks``, the masks of their legs -- at a
    frame its gauge-shifted masks over ``K``, :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks_over_stack`;
    so the garbage padding is zeroed, never summed into the dot), then sums the elementwise product over the leading mode
    index ``d`` and the trailing core axes, **keeping the first** ``n_stack`` **stack axes** (one dot per
    stacked tangent). Pass ``n_stack = len(stack_shape)`` to keep the whole ``K + C`` stack, or
    ``n_stack = 0`` to collapse to a single scalar -- the unstacked optimizer's coordinate ``⟨·,·⟩``, the
    check-free twin the geometries' ``inner`` binds (it equals Hilbert-Schmidt only on an orthonormal,
    gauged frame). The reduction runs over the real slots only.
    """
    match_types(utv_corewise_inner, locals())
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
            Annotated[NDArray, Spec(name='down',  tags='HOST bool', shape='(d,)+S+(nD,)', value='mnD')],
            Annotated[NDArray, Spec(name='up',    tags='HOST bool', shape='(d,)+S+(nU,)', value='mnU')],
            Annotated[NDArray, Spec(name='left',  tags='HOST bool', shape='(d,)+S+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='right', tags='HOST bool', shape='(d,)+S+(rR,)', value='mrR[i+1]')],
        ],  # of the legs of the coordinates
        n_stack: int,  # how many leading stack axes are kept
) -> Annotated[NDArray, Spec(shape='stack')]:  # the leading n_stack axes of S
    """The norm of :py:func:`utv_corewise_inner`, right also where its square is not representable: the real entries' norm."""
    xnp, _, _ = get_backend(True, tree_contains_jax(coordinates))
    real = _supercore_real_slots(lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, masks), coordinates)
    return corewise.corewise_stack_norm(tuple(xnp.moveaxis(sc, 0, n_stack) for sc in coordinates), n_stack,    # the sites after S
                                        mask=tuple(np.moveaxis(m, 0, n_stack) for m in real))


def utv_orthogonal_gauge_projection(
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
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
    return _orthogonal_gauge_projection(frame_data, coordinates, shared_data)


def _coordinate_masks_at(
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
    return ufv_masking.ufv_coordinate_masks_over_stack(frame_data[5], frame_data[0].shape[1:-2],
                                                       coordinates[0].shape[1:-2])


def _orthogonal_gauge_projection(
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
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
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)
    shape, masks = frame_data[4], _coordinate_masks_at(frame_data, coordinates)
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
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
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
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, frame_data[4],
                                                       _coordinate_masks_at(frame_data, coordinates))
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


def utv_gauge_residual(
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
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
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
    divided by the coordinate norm of the whole (masked) tangent per stack element, so the result is in
    ``[0, 1]`` and scale-free; a caller thresholds it against a relative tolerance.

    ``scale`` is the **operand scale** of the ragged twin (a tangent formed by cancellation, ``a - b``, is
    measured against ``max(||a||, ||b||)`` rather than its own tiny norm): the grams are divided by
    ``max(||v||, scale)``, a floor that never makes the check stricter; ``None`` (the default) is the
    self-relative residual, unchanged. Per stack element, broadcast against ``K+C`` by the trailing-axis rule
    (a scalar, ``C`` or ``K+C``; any other shape raises); the norms are the MASKED coordinate norms
    (:py:func:`utv_corewise_inner`), padding don't-care. See :py:func:`tv_operations.tv_gauge_residual`."""
    s = match_types(utv_gauge_residual, locals(), who=who)
    down_sc, _up, left_sc, _right = ufv_masking.ufv_apply_frame_masks(frame_data)
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, frame_data[4],
                                                       _coordinate_masks_at(frame_data, coordinates))
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, tkv, ttv, scale)))

    g_tk = xnp.einsum('d...ia,d...ja->d...ij', down_sc, tkv)                   # D V^T,         (d,)+stack+(nD, nU)
    dev_tk = xnp.max(xnp.abs(g_tk), axis=(-2, -1))                             # (d,)+stack
    g_tt = xnp.einsum('d...abi,d...abj->d...ij', left_sc, ttv)                 # (L^L)^T H^L,   (d,)+stack+(rL, rR)
    dev_tt = xnp.max(xnp.abs(g_tt), axis=(-2, -1))                             # (d,)+stack
    # the tangent's coordinate norm per stack element (all cores): the scale the grams are relative to
    own_norm = _utv_corewise_norm(coordinates, frame_data[4], _coordinate_masks_at(frame_data, coordinates),
                                  len(s['K'] + s['C']))
    denominator = xnp.maximum(own_norm, np.finfo(own_norm.dtype).tiny)
    if scale is not None:
        tv_operations._check_gauge_scale_shape(scale, own_norm.shape, 'utv_gauge_residual')
        denominator = xnp.maximum(denominator, scale)                                           # the operands' floor

    devs = xnp.concatenate([dev_tk, dev_tt[:-1]], axis=0)                      # d Tucker + (d-1) interior TT
    return xnp.max(devs, axis=0) / denominator                                 # max over checks, keep the stack; relative


def utv_project_ut3_onto_tangent_space(
        frame_data: Annotated[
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
            ],
            Spec(properties='orthonormal frame, tied if shared_data')
        ],
        x_data: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+K+~C+(nZ, NZ)',     real='(mnZ[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+K+~C+(rZ, nZ, rZ)', real='(mrZ[i], mnZ[i], mrZ[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',            value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+~C+(nZ,)',   value='mnZ')],
                    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+~C+(rZ,)', value='mrZ')],
                ],
                Spec(name='masks')
            ],
        ],
        shared_data: Optional['sharing_module.SharedFrameData'] = None,  # the frame's companion (ufv_shared_frame_data)

        who:             Optional[str] = None,                   # the caller named in an error; None: this function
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
    does -- without it a raw-``.data`` user of a shared frame gets an untied projection.

    Mask-once up front, then: re-express ``x``'s TT cores in the frame's down-Tucker basis (a per-core map
    vectorized over ``d``); accumulate the left/right TT environments with the polymorphic
    :py:func:`tv_operations.tt_zipper_*` (uniform ``xscan``, mask-free since the operands are masked);
    contract each environment into the ungauged Tucker/TT coordinates (a ``d``-axis map); then gauge.

    The boundary legs of ``x`` are contracted with the frame's, slot ``k`` with slot ``k``, so the same slots must be real in its
    left leg and in ``left[0]``, and in its right leg and in ``right[d]`` (``ValueError`` otherwise). The T3 of a tangent has the frame's legs
    in :py:func:`utv_to_ut3_on_point_legs`; those of :py:func:`utv_to_ut3` are two blocks wide, the right one in the second block.

    ``x`` has the frame's mode sizes ``N[i]``; its padded widths, the mode axis included, may be other than the
    frame's: the narrower one reads as widened."""
    s = match_types(utv_project_ut3_onto_tangent_space, locals(), who=who)
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame_data)
    # an axis of size 1 in x's stack: one tensor for that axis of the frames
    over = lambda a, n: tv_operations._over_stack(a, a.shape[:1] + s['K'] + s['C'], n)
    x_data = (over(x_data[0], 2), over(x_data[1], 3), x_data[2], tuple(over(m, 1) for m in x_data[3]))
    other_tk, other_tt = ut3_masking.ut3_apply_masks(x_data)
    # x may be padded to another mode width than the frame: its real entries are the first N[i] slots of each mode,
    # as the frame's are, so its mode axis is brought to the frame's width (zeros added, or zero padding dropped)
    N_frame, N_x = down_sc.shape[-1], other_tk.shape[-1]
    if N_x != N_frame:
        other_tk = linalg.pad_or_truncate(other_tk, [(0, 0)] * (other_tk.ndim - 1) + [(0, N_frame - N_x)])
    _down_mask, _up_mask, frame_left_mask, frame_right_mask = frame_data[5]
    left_leg, right_leg = x_data[3][1][0], x_data[3][1][-1]
    who = 'utv_project_ut3_onto_tangent_space' if who is None else who
    ut3_masking.ut3_require_same_slots(left_leg, frame_left_mask[0], 'the left leg of the T3', 'left[0] of the frame', who)
    ut3_masking.ut3_require_same_slots(
        right_leg, frame_right_mask[-1], 'the right leg of the T3', 'right[d] of the frame', who,
        hint='' if right_leg[..., :frame_right_mask.shape[-1]].any() else
        'None of the real slots of the T3 is within the frame\'s width. That is so for the T3 of a tangent, to_ut3(), and for pushforward(), '
        'whose right leg is in the second of two blocks; to_ut3_on_point_legs() and pushforward_on_point_legs() are on the point\'s legs.')
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, right_sc, other_tk, other_tt)))

    # Re-express x's TT cores in the frame's down-Tucker basis (vectorized over d).
    BD1 = xnp.einsum('d...iz,d...xz->d...ix', other_tk, down_sc)               # B_x D^T, (d,)+stack+(n_x, nD)
    other_tt2 = xnp.einsum('d...aib,d...ix->d...axb', other_tt, BD1)           # (d,)+stack+(rA, nD, rB)

    # Accumulate the left/right TT environments, each from its boundary matrix: x's leg against the frame's, slot k with slot k
    stack = other_tt2.shape[1:-3]                                              # K + C: the scan's carry keeps it
    def start(mask_x, mask):   # the boundary matrix at one end, (K+C)+(rA, r_frame): the identity on the real slots, the same in both
        M = np.eye(mask_x.shape[-1], mask.shape[-1], dtype=bool) & mask[..., None, :]
        return xnp.asarray(np.broadcast_to(M, stack + M.shape[-2:]), dtype=other_tt2.dtype)
    first, last = start(left_leg, frame_left_mask[0]), start(right_leg, frame_right_mask[-1])
    if len(other_tt2) == 1:                                                    # no bond between modes: the ends alone
        zl, zr = first[None], last[None]
    else:
        zl = xnp.stack(tt_operations.tt_zipper_left_to_right(other_tt2[:-1], left_sc[:-1], start=first), axis=0)
        zr = xnp.stack(tt_operations.tt_zipper_right_to_left(other_tt2[1:], right_sc[1:], start=last), axis=0)

    # Contract the environments into the ungauged coordinates (vectorized over d).
    env = xnp.einsum('d...ax,d...aib,d...by->d...xiy', zl, other_tt, zr)       # (d,)+stack+(rL, n_x, rR)
    BD = xnp.einsum('d...io,d...jo->d...ij', other_tk, down_sc)                # B_x D^T, (d,)+stack+(n_x, nD)
    H  = xnp.einsum('d...xiy,d...ij->d...xjy', env, BD)                        # tt coordinate, (d,)+stack+(rL, nD, rR)
    M  = xnp.einsum('d...xiy,d...xjy->d...ij', env, up_sc)                     # (d,)+stack+(n_x, nU)
    V  = xnp.einsum('d...ij,d...io->d...jo', M, other_tk)                      # tucker coordinate, (d,)+stack+(nU, N)

    # Gauge the ungauged coordinates, read through the frame's gauge-shifted masks over the projected tensor's
    # stack K + C (C = the frame's; the einsums above broadcast a C-stacked frame over x's extra leading K for free
    # because C is innermost)
    return _orthogonal_gauge_projection(frame_data, (V, H), shared_data)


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
        frame_data: Annotated[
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
            ],
            Spec(limitations='orthonormal frame')
        ],
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        lift_factors: fv_operations.LiftFactors,  # the frame's (ufv_operations.ufv_lift_factors), supercore-valued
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
    the last core's right leg in the right basis; it is read through the point's masks, which the frame gives, and
    is re-masked with them, so its padding is exactly zero. Per stack element, the real block is the ragged lift of
    the real blocks (``to_uniform -> lift -> to_ragged == lift``).

    **Shared points.** With tied lift factors (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_tied_lift_factors`)
    each nontrivial sharing group's Tucker slots lift to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``
    against the companion's stacked ``M_g`` (the ragged tied solve, on the masked supercore slices), written into
    every group mode's slice -- the same values at each, as the ragged lift's one array per group -- then re-masked
    with the rest.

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
    >>> uframe = ufc.t3frame_to_ut3frame(frame, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> uv = ufc.t3coordinates_to_ut3coordinates(v, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> theta_hat = utvo.utv_corewise_lift(uframe, uv, ufo.ufv_lift_factors(uframe, ucenters, 0.0))
    >>> ragged = tvo.tv_corewise_lift(frame, v, fvo.fv_lift_factors(frame, centers, 0.0))
    >>> len(theta_hat), theta_hat[0].shape, theta_hat[1].shape       # (d,)+(nD, N), (d,)+(rL, nD, rL)
    (2, (3, 4, 8), (3, 3, 4, 3))
    >>> all(np.allclose(theta_hat[1][i][:G.shape[0], :G.shape[1], :G.shape[2]], G) for i, G in enumerate(ragged[1]))
    True
    """
    s = match_types(utv_corewise_lift, locals(),
                    **{'lift_factors.tucker_pinvs': (lift_factors.tucker_pinvs, _TUCKER_PINVS),
                       'lift_factors.bond_pinvs': (lift_factors.bond_pinvs, _BOND_PINVS)})
    groups = _tied_lift_groups(lift_factors, s.pads['frame_data']['nU'], 'utv_corewise_lift')
    shape = tuple(frame_data[4])
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape,       # mask on entry (the frame's)
                                                       _coordinate_masks_at(frame_data, coordinates))
    Bdot = contractions.contract('dCux,dKCxn->dKCun', lift_factors.tucker_pinvs, tkv)
    Bdot = _tie_group_slices(Bdot, groups, [                                      # the tied lift: Bdot_g at each
        (sharing_module._tied_filtered_solve(lift_factors.shared_data, gi, tkv, lift_factors.tied_filters[gi]),)
        * len(group) for gi, group in enumerate(groups)])
    Gdot = contractions.contract('dKCaib,dCbc->dKCaic', ttv, lift_factors.bond_pinvs)
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    xnp, _, _ = get_backend(True, tree_contains_jax((Gdot,)))
    Gdot = xnp.pad(Gdot, [(0, 0)] * (Gdot.ndim - 3) + [(0, r - Gdot.shape[-3]), (0, 0), (0, 0)])
    masks = _point_masks_at(frame_data, r, tkv.shape[1:-2])
    return tuple(ut3_masking.ut3_apply_masks((Bdot, Gdot, shape, masks)))


def _point_masks_at(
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
        r:      int,                                            # the padded TT width of the point, max(rL, rR)
        stack:  Annotated[Tuple[int, ...], Spec(value='K+C')],  # the stack of the core directions
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_edge_mask', tags='HOST bool', shape='(d,)+K+C+(nD,)',   value='mnD')],
    Annotated[NDArray, Spec(name='tt_edge_mask',     tags='HOST bool', shape='(d+1,)+K+C+(rG,)', value='mrG')],
]:  # of the point's cores (ufv_point_cores): rG[i] = rL[i] for i < d, rG[d] = rR[d]
    down_mask, _up, left_mask, right_mask = frame_data[5]
    point_masks = (down_mask, ufv_operations._point_tt_mask(left_mask, right_mask, r))
    return ufv_masking._masks_over_stack(point_masks, frame_data[0].shape[1:-2], stack)


def utv_corewise_lift_transpose(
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
        core_directions: Tuple[
            Annotated[NDArray, Spec(name='dB', space='X*', shape='(d,)+K+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='dG', space='X*', shape='(d,)+K+C+(rG, nD, rG)', real='(mrG[i], mnD[i], mrG[i+1])')],
        ],  # rG[i] = rL[i] for i < d, rG[d] = rR[d]; padded to max(rL, rR)
        lift_factors: fv_operations.LiftFactors,  # the frame's (ufv_operations.ufv_lift_factors), supercore-valued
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
    groups = _tied_lift_groups(lift_factors, s.pads['frame_data']['nU'], 'utv_corewise_lift_transpose')
    shape = tuple(frame_data[4])
    r = lift_factors.bond_pinvs.shape[-1]                                         # the point's width, max(rL, rR)
    Bd, Gd = ut3_masking.ut3_apply_masks(tuple(core_directions) + (shape, _point_masks_at(   # mask on entry
        frame_data, r, core_directions[0].shape[1:-2])))
    V = contractions.contract('dCux,dKCun->dKCxn', lift_factors.tucker_pinvs, Bd)
    V = _tie_group_slices(V, groups, [                                             # T^T, then the solve's adjoint
        sharing_module._tied_filtered_solve_transpose(lift_factors.shared_data, gi, _group_sum(Bd, group),
                                                      lift_factors.tied_filters[gi])
        for gi, group in enumerate(groups)])
    xnp, _, _ = get_backend(True, tree_contains_jax((Gd,)))
    Gd = Gd[..., :frame_data[2].shape[-1], :, :]                                   # the left leg: rL's width
    Gd = xnp.pad(Gd, [(0, 0)] * (Gd.ndim - 1) + [(0, r - Gd.shape[-1])])           # the right leg: r (it may be rL)
    H = contractions.contract('dKCaic,dCbc->dKCaib', Gd, lift_factors.bond_pinvs)
    return tuple(ufv_masking.ufv_apply_coordinates_masks((V, H), shape, _coordinate_masks_at(frame_data, (V, H))))


def utv_squash_tails(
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
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, nU, sR)', real='(msL[i], mnU[i], msR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, nD, sL)', real='(msL[i], mnD[i], msL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, nD, sR)', real='(msR[i], mnD[i], msR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',   value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',   value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(sL,)', value='msL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(sR,)', value='msR')],
                ],
                Spec(name='masks')
            ],
        ],
        Spec(properties='prefix masks if frame_data')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(sL, nD, sR)', real='(msL[i], mnD[i], msR[i+1])')],
    ],
]:  # sL, sR are rL, rR, but sL[0] = 1 at a closed left end, sR[d] = 1 at a closed right end
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_squash_tails`: the frame squashed
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_squash_tails`), and ``H[0]``, ``H[d-1]`` closed on the
    tensor's legs. A closing vector is as wide as the leg and has the frame's stack ``C`` (or none); the coordinates
    are bare supercores read through the frame's masks (centers too), masked first."""
    match_types(utv_squash_tails, locals())
    D, U, L, R, shape, masks = frame_data
    V, H = coordinates
    squashed = ufv_operations.ufv_squash_tails(frame_data, left_boundary, right_boundary)
    V, H = ufv_masking.ufv_apply_coordinates_masks((V, H), shape, _coordinate_masks_at(frame_data, (V, H)))
    xnp, _, _ = get_backend(True, tree_contains_jax((V, H, left_boundary, right_boundary)))
    stack = H.shape[1:-3]                                                         # K + C

    def over_K(boundary, mask, side):   # the vector on the real slots, broadcast from C to K + C
        b = ut3_masking.ut3_boundary_vector(boundary, mask, side, H)
        return b if isinstance(b, str) else xnp.broadcast_to(b, stack + b.shape[-1:])

    H = tt_operations.tt_squash_tails(H, over_K(left_boundary, masks[2][0], 'left'),
                                      over_K(right_boundary, masks[3][-1], 'right'))
    return squashed, (V, H)


def utv_segment(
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
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(e,)+C+(nD, N)',      real='(mmD[i], M[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(e,)+C+(rL, nU, rR)', real='(msL[i], mmU[i], msR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(e,)+C+(rL, nD, rL)', real='(msL[i], mmD[i], msL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(e,)+C+(rR, nD, rR)', real='(msR[i], mmD[i], msR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape', len='e')],  # (M[0], ..., M[e-1])
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(e,)+C+(nD,)',   value='mmD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(e,)+C+(nU,)',   value='mmU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(e+1,)+C+(rL,)', value='msL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(e+1,)+C+(rR,)', value='msR')],
                ],
                Spec(name='masks')
            ],
        ],
        Spec(properties='orthonormal frame if frame_data, prefix masks if frame_data')
    ],  # the frame's piece (ufv_operations.ufv_segment)
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(e,)+K+C+(nU, N)',      real='(mmU[i], M[i])')],
        Annotated[NDArray, Spec(name='H', shape='(e,)+K+C+(rL, nD, rR)', real='(msL[i], mmD[i], msR[i+1])')],
    ],  # the coordinates' piece: theirs at the same sites; gauged at the frame's piece if they are
]:  # e = stop - start; M[i] = N[start+i], mmD[i] = mnD[start+i], and so mmU, msL, msR; the padded widths stay
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_segment`: the frame's piece
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_segment`) and the coordinates (or centers) sliced over
    the same sites."""
    s = match_types(utv_segment, locals())
    piece = ufv_operations.ufv_segment(frame_data, start, stop)          # checks the sites
    sites = range(s['d'])[slice(start, stop)]
    return piece, tuple(c[sites.start:sites.stop] for c in coordinates)


def utv_concatenate(
        pieces: Sequence[Tuple[
            Tuple[NDArray, NDArray, NDArray, NDArray, Tuple[int, ...], Tuple[NDArray, NDArray, NDArray, NDArray]],
            Tuple[NDArray, NDArray],
        ]],  # (frame .data, (V, H)) pairs, in order, each a frame and coordinates at it, all with one stack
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
    ],  # the frame of the pieces (ufv_operations.ufv_concatenate)
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],  # the coordinates of the pieces: theirs joined, at the frame's padded widths
]:
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.tv_operations.tv_concatenate`: the frames joined
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_concatenate`, which pads to common widths), and the
    coordinates zero-padded to the same widths and concatenated. The coordinates must have one stack ``K + C``."""
    if len(pieces) < 1:
        raise ValueError('utv_concatenate needs at least one piece; got none')
    frame = ufv_operations.ufv_concatenate([f for f, _ in pieces])
    stacks = {tuple(c[0].shape[1:-2]) for _, c in pieces}
    if len(stacks) > 1:
        raise ValueError('utv_concatenate: the pieces have different stacks K + C %s' % sorted(stacks))
    for k, (f, c) in enumerate(pieces):
        match_types('utv_concatenate', **{'frames[%d]' % k: (f, UNIFORM_FRAME), 'coordinates[%d]' % k: (c, UNIFORM_COORDINATES)})
    D, U, L, R = frame[:4]
    N, nD, nU, rL, rR = D.shape[-1], D.shape[-2], U.shape[-2], L.shape[-1], R.shape[-1]
    xnp, _, _ = get_backend(True, tree_contains_jax([c for _, c in pieces]))
    V = xnp.concatenate([ufv_operations._pad_trailing(c[0], (nU, N)) for _, c in pieces], axis=0)
    H = xnp.concatenate([ufv_operations._pad_trailing(c[1], (rL, nD, rR)) for _, c in pieces], axis=0)
    return frame, (V, H)
