# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Operations on uniform frames, ``(D, U, L, R)`` as supercores, and on coordinates at them: reversing, cutting and joining,
stacking, closing the boundary legs, saving. The masks of each result, where they are not the arguments' own, are given by the function
of the same name in :py:mod:`~t3toolbox.backend.algebra.ufv_masking`, ``ufv_segment_masks`` for :py:func:`ufv_segment`. The stack lives at the
axes after the mode index ``d``, axis 0.

It also holds the uniform twins of the frame-level constructions of
:py:mod:`~t3toolbox.backend.algebra.fv_operations` that the optimizers need: the canonical zero-point frame
(``ufv_zero_point_frame``) and the exact Hessian's lift factors (``ufv_lift_factors``; at a shared point
``ufv_tied_lift_factors``).
"""
import dataclasses as dc
import os
import numpy as np
from typing import Annotated, Any, BinaryIO, Callable, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.fv_operations as fv_operations
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.corewise as corewise
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.algebra_types import UNIFORM_FRAME_STORES
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ufv_unstack',
    'ufv_stack',
    'ufv_coordinates_sum_stack',
    'ufv_frame_reverse',
    'ufv_coordinates_reverse',
    'ufv_squash_tails',
    'ufv_segment',
    'ufv_concatenate',
    'ufv_widened',
    'ufv_save',
    'ufv_load',
    'ufv_frame_save',
    'ufv_frame_load',
    'ufv_base_point_save',
    'ufv_base_point_load',
    'ufv_coordinates_save',
    'ufv_coordinates_load',
    'ufv_frame_orthogonality_residual',
    'ufv_orthonormalized',
    'ufv_compact_frame',
    'ufv_centers_consistency_residual',
    'ufv_point_cores',
    'ufv_point_coordinates',
    'ufv_zero_point_frame',
    'ufv_lift_factors',
    'ufv_tied_lift_factors',
    'ufv_coordinate_shapes',
    'ufv_supercores_allclose',
    'ufv_coordinates_unit',
    'ufv_coordinates_randn',
]

def ufv_coordinate_shapes(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
) -> Tuple[
    Annotated[Tuple[int, ...], Spec(name='tucker coordinate supercore shape', value='(d,)+C+(nU, M)')],
    Annotated[Tuple[int, ...], Spec(name='tt coordinate supercore shape',     value='(d,)+C+(rL, nD, rR)')],
]:  # at the padded widths; M is that of N
    """The shapes of the coordinate supercores ``(V, H)`` at a frame, with its stack ``C``. The property
    :py:attr:`~t3toolbox.uniform.tangent_vectors.UT3FrameSupercores.coordinate_shapes` gives them without the stack.

    The ONE place the uniform frame-to-coordinate axis convention lives, so it cannot drift. The padded
    dims are read off the frame::

        nD = down.shape[-2]    nU = up.shape[-2]    rL = left.shape[-1]    rR = right.shape[-1]    N = down.shape[-1]

    The left bonds have one width, ``rL``, and the right bonds another, ``rR``. A TT coordinate has a left bond on its left and a
    right bond on its right.
    """
    match_types(ufv_coordinate_shapes, locals())
    down_sc, up_sc, left_sc, right_sc = frame
    d_and_stack = tuple(down_sc.shape[:-2])                                     # (d,) + C
    nD, N = down_sc.shape[-2], down_sc.shape[-1]
    nU, rL, rR = up_sc.shape[-2], left_sc.shape[-1], right_sc.shape[-1]
    return d_and_stack + (nU, N), d_and_stack + (rL, nD, rR)


def ufv_unstack(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
):  # -> nested tuple (shaped like C) of unstacked frames (D, U, L, R)
    """Unstack the supercores of a uniform frame into an array-like tree of unstacked ones, over the axes after the mode index. The
    masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_unstack_masks`."""
    s = match_types(ufv_unstack, locals())
    return stacking.unstack(tuple(frame), axes=tuple(range(1, 1 + len(s['C']))))


def ufv_stack(
        frames,  # nested tuples or lists of frames (D, U, L, R), with or without a stack, of one N, nD, nU, rL, rR
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
]:
    """Stack an array-like tree of uniform frames into one, on the axes after the mode index. Inverse of :py:func:`ufv_unstack`.

    A stack has one ``shape``, so the elements are to have the same mode sizes, which the caller checks. The masks:
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_stack_masks`."""
    stacking.require_no_empty_branch(frames, 'ufv_stack')
    frame = stacking.stack(frames, tuple(range(1, stacking.tree_depth(frames))))
    match_types('ufv_stack', frame=(frame, UNIFORM_FRAME_STORES))
    return frame


def ufv_supercores_allclose(
        a:        Tuple[NDArray, ...],  # masked supercores, the sites first and then a stack S
        b:        Tuple[NDArray, ...],  # of the same shapes
        n_stack:  int,                  # the number of axes of S
        rtol:     float,
        atol:     float = 0.0,
) -> Annotated[NDArray, Spec(tags='bool', shape='S')]:
    """True, per stack element, where ``||a - b|| <= atol + rtol * max(||a||, ||b||)``, the norms over all the supercores together. Every slot is compared: mask
    supercores that have masks first."""
    xnp, _, _ = get_backend(True, tree_contains_jax((a, b)))
    norm = lambda X: corewise.corewise_stack_norm(tuple(xnp.moveaxis(A, 0, n_stack) for A in X), n_stack)      # the sites after S
    return norm(corewise.corewise_sub(tuple(a), tuple(b))) <= atol + rtol * xnp.maximum(norm(a), norm(b))


def ufv_coordinates_randn(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # read for its layout
        K: Annotated[Sequence[int], Spec(value='K')] = (),  # the stack of vectors at the frame
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)')],
]:
    """Coordinates of independent standard normal entries, in every slot: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_coordinates_randn`. From numpy's global state; numpy or jax as the frame."""
    s = match_types(ufv_coordinates_randn, locals())
    (nD, N), (rL, nU, rR), full = frame[0].shape[-2:], frame[1].shape[-3:], (s['d'],) + s['K'] + s['C']
    use_jax = tree_contains_jax(frame)
    return randn(*(full + (nU, N)), use_jax=use_jax), randn(*(full + (rL, nD, rR)), use_jax=use_jax)


def ufv_coordinates_unit(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # read for its layout
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        index: Tuple[bool, int, Sequence[int]],  # use_tt_coordinate, the site i, the index within the padded slot

        who: Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:
    """Coordinates zero except one entry, 1, on every stack element: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_coordinates_unit`. The site and the entry are counted from 0, in the padded
    arrays, and one that is not real raises ``ValueError``, a negative one too."""
    s = match_types(ufv_coordinates_unit, locals(), who=who)
    who = 'ufv_coordinates_unit' if who is None else who
    frame_masks = host_masks(frame_masks, who, 'the masks')
    (use_tt, i, within), (_, U, L, R) = index, frame
    if len(within) != (3 if use_tt else 2):
        raise ValueError('%s: the index within a %s slot has %d entries, one for each axis; got %r'
                         % ((who,) + (('TT', 3, within) if use_tt else ('Tucker', 2, within))))
    nD, N = frame[0].shape[-2:]
    V, H = (np.zeros((s['d'],) + s['C'] + slot, dtype=U.dtype) for slot in ((U.shape[-2], N), (L.shape[-1], nD, R.shape[-1])))
    A = H if use_tt else V
    sizes = (s['d'],) + A.shape[-len(within):]
    if not all(0 <= k < size for k, size in zip((i, *within), sizes)):
        raise ValueError('%s: the index %r is out of range; the site and the entry are counted from 0, and the sizes are %s'
                         % (who, index, sizes))
    A[(i, Ellipsis) + tuple(within)] = 1.0                           # i = site (leading axis); ... = stack
    masked = ufv_masking.ufv_apply_coordinates_masks((V, H), shape, ufv_masking.ufv_coordinate_masks(frame_masks))
    if not all(np.array_equal(a, b) for a, b in zip(masked, (V, H))):
        raise ValueError('%s: the index %r is in the padding at some stack element; an entry is a real slot of its frame' % (who, index))
    return (to_jax(V), to_jax(H)) if tree_contains_jax(frame) else (V, H)


def ufv_coordinates_sum_stack(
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
        axis: Optional[int] = None,  # stack axis to sum (None = whole stack); 0-based within the stack
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+T+(nU, N)',      real='(mmU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+T+(rL, nD, rR)', real='(msL[i], mmD[i], msR[i+1])')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+T+(nD,)', value='mmD')],
        Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+T+(nU,)', value='mmU')],
        Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+T+(rL,)', value='msL')],
        Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+T+(rR,)', value='msR[i+1]')],
    ],
]:  # T is S without the summed axes; mmD is mnD, OR over them, and so mmU, msL, msR
    """Sum uniform coordinates over stack axes (a batch of tangents -> their sum; corewise == tangent sum by
    linearity). The supercores sum via ``xnp``; the masks **OR** over the same axes (host ``np``) -- the
    union of real slots, a no-op for a same-mask stack (``docs/uniform_masks_vs_ranks.md``). The stack
    lives at axes ``1 ..`` (after the leading mode index ``d``), shared by supercores and masks."""
    s = match_types(ufv_coordinates_sum_stack, locals())
    tkv, ttv = coordinates
    n_stack = len(s['S'])
    use_jax = tree_contains_jax((tkv, ttv))
    xnp, _, _ = get_backend(True, use_jax)

    if axis is None:
        stack_axes = tuple(range(1, 1 + n_stack))
    else:
        # numpy semantics within the stack: a negative axis counts from the last STACK axis (the raw
        # `1 + axis` sent axis=-1 to array axis 0, the mode index -- a silent sum over modes when K == d)
        if not -n_stack <= axis < n_stack:
            raise ValueError('sum_stack: axis %d out of range for %d stack axes' % (axis, n_stack))
        stack_axes = (1 + axis % n_stack,)
    # Mask on entry: a slot that is padding in one stack element may be real in another (the masks OR), so
    # an element's padding would otherwise be summed into a real slot of the result.
    tkv, ttv = ufv_masking.ufv_apply_coordinates_masks(coordinates, shape, masks)
    new_tkv = xnp.sum(tkv, axis=stack_axes)
    new_ttv = xnp.sum(ttv, axis=stack_axes)
    new_masks = tuple(np.any(m, axis=stack_axes) for m in masks)   # host np: OR the real slots over the stack
    return (new_tkv, new_ttv), new_masks


def ufv_frame_reverse(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rR, nU, rL)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rR, nD, rR)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rL, nD, rL)')],
    ],
    Spec(properties='orthonormal frame if frame')
]:
    """The frame of the mode-reversed tensors: the sites in the other order, the two bonds of each TT core exchanged, and the left and
    the right store with them, since a left-orthogonal chain read backwards is a right-orthogonal one. Inverse of itself. The mode sizes are then
    ``shape[::-1]``. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_frame_reverse_masks`."""
    match_types(ufv_frame_reverse, locals())
    D, U, L, R = frame
    reverse = tt_operations.tt_reverse
    return D[::-1], reverse(U), reverse(R), reverse(L)


def ufv_coordinates_reverse(
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+S+(mU, M)',      real='(mmU[i], M[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+S+(sL, mD, sR)', real='(msL[i], mmD[i], msR[i+1])')],
]:  # M[i] = N[d-1-i], mD = nD, mU = nU, sL = rR, sR = rL
    """Reverse the mode order of uniform coordinates: the tucker-coordinate supercore reverses; the
    tt-coordinate supercore reverses with a bond swap (:py:func:`tt_operations.tt_reverse`). They are read at the
    reversed frame (:py:func:`ufv_frame_reverse`), whose masks reverse with them. Inverse of itself."""
    match_types(ufv_coordinates_reverse, locals())
    tkv, ttv = coordinates
    return tkv[::-1], tt_operations.tt_reverse(ttv)


def ufv_squash_tails(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
]:  # a closed leg is zero but in slot 0
    """The uniform twin of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_squash_tails`: the closing vectors
    contracted into ``L[0]``, ``U[0]`` (left leg) and ``R[d-1]``, ``U[d-1]`` (right leg). What was a leg is then slot 0 of it.

    A closing vector is as wide as the leg, its entry ``k`` closing slot ``k``, as for a uniform T3
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`); ``'open'`` leaves a leg as it is. The masks:
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_squash_tails_masks`.

    **Every slot of a closed leg is summed**, ``'ones'`` being ones on all of them. For a frame with masks, mask it first
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_apply_frame_masks`): what the padding of the leg held is part of the result otherwise.
    """
    s = match_types(ufv_squash_tails, locals())
    D, U, L, R = frame
    ut3_masking._require_leg_widths('ufv_squash_tails', s['C'], left=(left_boundary, L.shape[-1]), right=(right_boundary, R.shape[-1]))
    squash = tt_operations.tt_squash_tails
    return D, squash(U, left_boundary, right_boundary), squash(L, left_boundary, 'open'), squash(R, 'open', right_boundary)


def ufv_segment(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
        who:    Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(e,)+C+(nD, N)')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(e,)+C+(rL, nU, rR)')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(e,)+C+(rL, nD, rL)')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(e,)+C+(rR, nD, rR)')],
    ],
    Spec(properties='orthonormal frame if frame')
]:  # e = stop - start
    """The piece of a uniform frame at the sites ``start, ..., stop - 1``: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_segment`. The supercores are sliced over the sites, the widths stay. Its mode
    sizes are ``shape[start:stop]``. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_segment_masks`."""
    s = match_types(ufv_segment, locals(), who=who)
    sites = ut3_masking._segment_sites(s['d'], start, stop, who or 'ufv_segment')
    return tuple(A[sites.start:sites.stop] for A in frame)


def _pad_trailing(
        A:       NDArray,        # (...,)+(a1, ..., ak), a supercore (numpy or jax) or a HOST mask
        widths:  Sequence[int],  # len=k, each >= a
) -> NDArray:                    # (...,)+widths: A in the leading slots, zeros (False) elsewhere
    """Junk slots appended (zeros); nothing moves."""
    nl = A.ndim - len(widths)
    return linalg.pad_or_truncate(A, [(0, 0)] * nl + [(0, w - a) for w, a in zip(widths, A.shape[nl:])])


def ufv_widened(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        nD:  Optional[int] = None,  # the down width of the result,  at least the present one (None: the present one)
        nU:  Optional[int] = None,  # the up width of the result,    at least the present one (None: the present one)
        rL:  Optional[int] = None,  # the left width of the result,  at least the present one (None: the present one)
        rR:  Optional[int] = None,  # the right width of the result, at least the present one (None: the present one)
        N:   Optional[int] = None,  # the mode width of the result,  at least the present one (None: the present one)
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(mD, M)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(sL, mU, sR)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(sL, mD, sL)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(sR, mD, sR)')],
]:  # mD = nD, mU = nU, sL = rL, sR = rR, M = N, the widths that are asked for
    """The same frame with zero slots appended to every edge, up to the widths ``nD, nU, rL, rR``, and to every mode, up to ``N``; the mode sizes do not
    change. The frame's boundary legs are as wide as its left and its right bonds and widen with them; the entries that a closing vector has at the new slots
    do not matter. The masks: :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_widened_masks`. A new slot is not real, so the frame is orthonormal on
    its real slots if it was, and not as arrays.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ufv_operations as ufv_operations
    >>> frame = np.ones((3, 2, 7)), np.ones((3, 4, 3, 5)), np.ones((3, 4, 2, 4)), np.ones((3, 5, 2, 5))      # nD=2, nU=3, rL=4, rR=5, N=7
    >>> print([A.shape for A in ufv_operations.ufv_widened(frame, rL=6, N=8)])
    [(3, 2, 8), (3, 6, 3, 5), (3, 6, 2, 6), (3, 5, 2, 5)]
    """
    match_types(ufv_widened, locals())
    D, U, L, R = frame
    nD, nU, rL, rR, N = ut3_masking._wider('ufv_widened', nD=(nD, D.shape[-2]), nU=(nU, U.shape[-2]), rL=(rL, L.shape[-1]), rR=(rR, R.shape[-1]),
                                           N=(N, D.shape[-1]))
    return _pad_trailing(D, (nD, N)), _pad_trailing(U, (rL, nU, rR)), _pad_trailing(L, (rL, nD, rL)), _pad_trailing(R, (rR, nD, rR))


def ufv_concatenate(
        frames: Sequence[Tuple[NDArray, NDArray, NDArray, NDArray]],  # the pieces (D, U, L, R), in order, with one stack C and one
                                                                      #   nD, nU, rL, rR, N
        who:    Optional[str] = None,                                 # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
]:  # the joined frame
    """Join uniform frame pieces end to end: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_concatenate` (inverse of :py:func:`ufv_segment`).

    The pieces have one stack and are stored at one set of widths ``nD, nU, rL, rR, N``, or the join is refused, ``ValueError``; :py:func:`ufv_widened`
    widens them first. That their real slots fit at the seams is checked where the masks are joined,
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_concatenate_masks`.
    """
    who = who or 'ufv_concatenate'
    if len(frames) < 1:
        raise ValueError('%s needs at least one piece; got none' % who)
    stacks = {match_types(who, **{'frames[%d]' % k: (f, UNIFORM_FRAME_STORES)})['C'] for k, f in enumerate(frames)}
    if len(stacks) > 1:
        raise ValueError('%s: the pieces have different stacks C %s' % (who, sorted(stacks)))
    ut3_masking._require_one_width(who, 'ufv_widened, with coordinates utv_widened, or .widened(nD=, nU=, rL=, rR=, N=)',
                                   nD=[D.shape[-2] for D, _, _, _ in frames], nU=[U.shape[-2] for _, U, _, _ in frames],
                                   rL=[L.shape[-1] for _, _, L, _ in frames], rR=[R.shape[-1] for _, _, _, R in frames],
                                   N=[D.shape[-1] for D, _, _, _ in frames])
    xnp, _, _ = get_backend(True, tree_contains_jax(frames))
    return tuple(xnp.concatenate(family, axis=0) for family in zip(*frames))


def ufv_save(
        file:         Union[str, 'os.PathLike', BinaryIO],  # path or open file object to write the .npz to
        supercores:   Tuple[NDArray, ...],                  # a frame's (D, U, L, R), or these and the coordinates at it
        shape:        Annotated[Sequence[int], Spec(len='d')],
        frame_masks:  Tuple[NDArray, ...],                  # bool
        kind:         Optional[str] = None,                 # a class name, recorded
) -> None:
    """Save supercores, their mode sizes and their masks to a ``.npz`` file, with ``kind`` (a class name) recorded when given. For any
    number of supercores and of masks: a frame alone, or with coordinates. Read it with :py:func:`ufv_load`."""
    save_core_families(file, (tuple(supercores), tuple(frame_masks), (np.asarray(shape, dtype=int),)), kind=kind)


def ufv_load(
        file:     Union[str, 'os.PathLike', BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                         # the supercores' type; masks always come back numpy bool
        kind:     Optional[str] = None,                 # the class name the file must record; None: whatever it records, or nothing
) -> Tuple[Tuple[NDArray, ...], Tuple[int, ...], Tuple[NDArray, ...]]:  # supercores, shape, frame_masks
    """The supercores, the mode sizes and the masks that :py:func:`ufv_save` saved. The supercores follow ``use_jax``; the
    masks always come back **numpy (host) bool** (a jax mask is a tracer under jit). With ``kind``, a file that records
    another kind, or none, raises ``ValueError``."""
    supercores, masks, (shape,) = load_core_families(file, kind=kind)
    supercores = tuple(to_jax(A) for A in supercores) if use_jax else tuple(supercores)
    return supercores, tuple(int(N) for N in shape), tuple(np.asarray(m, dtype=bool) for m in masks)


def ufv_frame_save(
        file: Union[str, 'os.PathLike', BinaryIO],  # path or open file object to write the .npz to
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> None:
    """Save a frame, with the mode sizes and the masks, to a ``.npz`` file. :py:func:`ufv_frame_load` reads it."""
    match_types(ufv_frame_save, locals())
    ufv_save(file, tuple(frame), shape, frame_masks, kind='UT3Frame')


def ufv_frame_load(
        file:     Union[str, 'os.PathLike', BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                         # the supercores' type; the masks come back on the host
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ],
    Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ],
]:  # frame, shape, frame_masks
    """What :py:func:`ufv_frame_save` saved. A file of another kind of object raises ``ValueError``."""
    supercores, shape, frame_masks = ufv_load(file, use_jax=use_jax, kind='UT3Frame')
    return supercores, shape, frame_masks


def ufv_base_point_save(
        file: Union[str, 'os.PathLike', BinaryIO],  # path or open file object to write the .npz to
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> None:
    """Save a base point, its frame and its centers, with the mode sizes and the masks, to a ``.npz`` file. :py:func:`ufv_base_point_load` reads it."""
    match_types(ufv_base_point_save, locals())
    ufv_save(file, tuple(frame) + tuple(centers), shape, frame_masks, kind='UT3BasePoint')


def ufv_base_point_load(
        file:     Union[str, 'os.PathLike', BinaryIO],  # path or open file object to read the .npz from
        use_jax:  bool = False,                         # the supercores' type; the masks come back on the host
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ],
]:  # frame, centers, shape, frame_masks
    """What :py:func:`ufv_base_point_save` saved. A file of another kind of object raises ``ValueError``."""
    supercores, shape, frame_masks = ufv_load(file, use_jax=use_jax, kind='UT3BasePoint')
    return supercores[:4], supercores[4:], shape, frame_masks


def ufv_coordinates_save(
        file: Union[str, 'os.PathLike', BinaryIO],  # path or open file object to write the .npz to
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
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
        covector: bool = False,  # what the coordinates are, recorded in the file
) -> None:
    """Save a tangent vector or covector, its frame and its coordinates, with the mode sizes and the masks, to a ``.npz`` file. :py:func:`ufv_coordinates_load` reads it."""
    match_types(ufv_coordinates_save, locals())
    ufv_save(file, tuple(frame) + tuple(coordinates), shape, frame_masks, kind='UT3Cotangent' if covector else 'UT3Tangent')


def ufv_coordinates_load(
        file:      Union[str, 'os.PathLike', BinaryIO],  # path or open file object to read the .npz from
        use_jax:   bool = False,                         # the supercores' type; the masks come back on the host
        covector:  bool = False,                         # which of the two the file must hold
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ],
]:  # frame, coordinates, shape, frame_masks
    """What :py:func:`ufv_coordinates_save` saved. A file of another kind of object raises ``ValueError``."""
    supercores, shape, frame_masks = ufv_load(file, use_jax=use_jax, kind='UT3Cotangent' if covector else 'UT3Tangent')
    return supercores[:4], supercores[4:], shape, frame_masks


def ufv_frame_orthogonality_residual(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Annotated[NDArray, Spec(shape='C')]:  # max orthogonality deviation, per stack element
    """Max deviation of the four masked frame supercores from orthonormality, **per stack element** (shape
    ``stack_shape``). Each masked supercore slice IS a hypothetical ragged core (mask the padding to zero);
    require its Gram == ``diag(outgoing_mask)`` -- the masked-Gram pattern, over the four senses (down ``D``,
    up ``U``, left ``L``, right ``R``), with the correct outgoing mask per sense (left core ``i`` ->
    ``frame_left_mask[i+1]``). The uniform analog of
    :py:func:`fv_operations.fv_frame_orthogonality_residual`, every core of every store; the per-element oracle is
    the ragged one via ``to_t3frame``."""
    match_types(ufv_frame_orthogonality_residual, locals())
    dm, um, lm, rm = frame_masks
    mdown, mup, mleft, mright = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)   # zero the padding (mask-once)
    xnp, _, _ = get_backend(True, tree_contains_jax(frame))
    nD, nU, rL, rR = mdown.shape[-2], mup.shape[-2], mleft.shape[-1], mright.shape[-1]

    def dev(G, mask, n):  # max over the leading core axis + the two gram axes -> keep stack; an empty core is 0
        return xnp.max(xnp.abs(G - xnp.eye(n) * mask[..., None, :]), axis=(0, -2, -1), initial=0.0)

    devs = [
        dev(xnp.einsum('...io,...jo->...ij', mdown, mdown), dm, nD),      # down: rows orthonormal over mode
        dev(xnp.einsum('...iaj,...ibj->...ab', mup, mup), um, nU),        # up: mode orthonormal over bonds
        dev(xnp.einsum('...iaj,...iak->...jk', mleft, mleft), lm[1:], rL),      # left: outgoing bonds 1..d
        dev(xnp.einsum('...iaj,...kaj->...ik', mright, mright), rm[:-1], rR),   # right: incoming bonds 0..d-1
    ]
    return xnp.max(xnp.stack(devs), axis=0)   # max over the four senses, keep stack_shape


def _orthonormal_columns(
        M:     Annotated[NDArray, Spec(shape='S+(m, n)')],             # real at rows x cols, and zero elsewhere
        rows:  Annotated[NDArray, Spec(tags='int', shape='S+(m,)')],   # 2 where a row is not real, else 0: the QR takes the rows in this order
        cols:  Annotated[NDArray, Spec(tags='bool', shape='S+(n,)')],
        kept:  Annotated[NDArray, Spec(tags='bool', shape='S+(n,)')],  # the first real slots of cols, as many as there are of rows, or all
) -> Tuple[
    Annotated[NDArray, Spec(name='Q', shape='S+(m, n)')],
    Annotated[NDArray, Spec(name='F', shape='S+(n, n)')],
]:  # M = Q F; Q is real at rows x kept and F at kept x cols, and zero elsewhere
    """:py:func:`fv_operations._orthonormal_columns` of the real block of a padded matrix, each column of ``Q`` at the slot of its column of ``M``.

    With some rows and the real columns moved to the front, the first columns of the QR have nothing in the other rows, also where a column of ``M`` depends on those
    before it: that holds of the real rows, and of the rows 0 and the columns that are zero in the others."""
    xnp, _, _ = get_backend(True, tree_contains_jax((M, rows, cols, kept)))
    if min(M.shape[-2:]) == 0:
        return xnp.zeros(M.shape, dtype=M.dtype), xnp.zeros(M.shape[:-2] + M.shape[-1:] * 2, dtype=M.dtype)
    mnp = mask_numpy(rows, cols)
    rows_first, cols_first = mnp.argsort(rows * M.shape[-2] + np.arange(M.shape[-2]), axis=-1), real_slots_first_order(cols)
    take = xnp.take_along_axis
    Q, R = xnp.linalg.qr(take(take(M, rows_first[..., :, None], axis=-2), cols_first[..., None, :], axis=-1))
    Q = Q * xnp.where(xnp.diagonal(R, axis1=-2, axis2=-1) >= 0, 1.0, -1.0).astype(M.dtype)[..., None, :]
    back = mnp.argsort(rows_first, axis=-1)
    column = mnp.clip(mnp.cumsum(cols, axis=-1) - 1, 0, Q.shape[-1] - 1)                          # the column of the QR for each slot
    Q = take(take(Q, back[..., :, None], axis=-2), column[..., None, :], axis=-1) * kept[..., None, :]
    return Q, xnp.triu(contractions.contract('Smq,Smn->Sqn', Q, M))       # its zeros exact, so that those of the next core are


def _orthonormal_core(
        G: Annotated[NDArray, Spec(shape='S+(a, j, b)')],  # a left core, or all of them; its padding is zero
        factors: Tuple[
            Annotated[NDArray, Spec(name='left',   shape='S+(a, a)')],
            Annotated[NDArray, Spec(name='middle', shape='S+(j, j)')],
        ],  # on its first two legs
        legs: Tuple[
            Annotated[NDArray, Spec(name='left_slots',   tags='int', shape='S+(a,)')],
            Annotated[NDArray, Spec(name='middle_slots', tags='int', shape='S+(j,)')],
        ],  # of these legs after the factors: 0 at a real slot, 2 at another
        cols:  Annotated[NDArray, Spec(tags='bool', shape='S+(b,)')],
        kept:  Annotated[NDArray, Spec(tags='bool', shape='S+(b,)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='Q', shape='S+(a, j, b)')],
    Annotated[NDArray, Spec(name='F', shape='S+(b, b)')],
]:
    """:py:func:`fv_operations._orthonormal_core` on supercores."""
    M = contractions.contract('Sxa,Syj,Sajb->Sxyb', *factors, G)
    matrix = M.shape[:-3] + (M.shape[-3] * M.shape[-2], M.shape[-1])
    rows = mask_numpy(legs).maximum(legs[0][..., :, None], legs[1][..., None, :]).reshape(matrix[:-1])
    Q, F = _orthonormal_columns(M.reshape(matrix), rows, cols, kept)
    return Q.reshape(M.shape), F


def _orthonormal_chain_step(
        B: Annotated[NDArray, Spec(shape='C+(r, r)')],  # the factor from the core before
        x: Tuple[
            Annotated[NDArray, Spec(name='G',    shape='C+(r, n, r)')],
            Annotated[NDArray, Spec(name='A',    shape='C+(n, n)')],
            Annotated[NDArray, Spec(name='left', tags='int',  shape='C+(r,)')],
            Annotated[NDArray, Spec(name='mid',  tags='int',  shape='C+(n,)')],
            Annotated[NDArray, Spec(name='cols', tags='bool', shape='C+(r,)')],
            Annotated[NDArray, Spec(name='kept', tags='bool', shape='C+(r,)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(shape='C+(r, r)')],
    Tuple[Annotated[NDArray, Spec(shape='C+(r, n, r)')], Annotated[NDArray, Spec(shape='C+(r, r)')]],
]:  # the factor for the next core; the core, and that factor again
    """One core of the left sweep of :py:func:`ufv_orthonormalized` (scan body)."""
    G, A, left, mid, cols, kept = x
    Q, B = _orthonormal_core(G, (B, A), (left, mid), cols, kept)
    return B, (Q, B)


def ufv_orthonormalized(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # any cores
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        coordinates: Optional[Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ]] = None,  # of tangents at the frame, or the centers of a base point
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mqL[i], mmU[i], mqR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mqL[i], mmD[i], mqL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mqR[i], mmD[i], mqR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mqL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mqR')],
    ],
    Optional[Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mmU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mqL[i], mmD[i], mqR[i+1])')],
    ]],  # the coordinates of the same tensors at the new frame; None for None
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(rL, rL)')],  # real: (mrL[0], mqL[0])
        Annotated[NDArray, Spec(name='X_R', shape='C+(rR, rR)')],  # real: (mrR[0], mqR[0])
    ],  # the left messages:  a tangent's left environment (a, a') is (a X_L, a' X_R) for the new frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(rL, rL)')],  # real: (mqL[d], mrL[d])
        Annotated[NDArray, Spec(name='Y_R', shape='C+(rR, rR)')],  # real: (mqR[d], mrR[d])
    ],  # the right messages: its right environment (b', b) is (Y_L b', Y_R b)
]:  # the ranks (mD, mU, qL, qR) = compute_orthonormal_frame_ranks(N, nD, nU, rL, rR); each mask has the first real slots of the one given
    """An orthonormal frame whose space of tangents (:doc:`/tangent_space_dimension`) contains that of the frame given, its masks, coordinates carried
    along, and the messages that connect it to the environment: :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_orthonormalized`, which explains it, on supercores.

    A vector stays at its slot. Where a store has more vectors than fit, its last real slots become padding; otherwise the masks are those given.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    >>> np.random.seed(0)
    >>> frame = tuple(np.random.randn(*shape) for shape in ((2, 3, 5), (2, 3, 2, 3), (2, 3, 3, 3), (2, 3, 3, 3)))
    >>> masks = ufv_masking.ufv_make_frame_masks((2, 3), (1, 2), (1, 3, 1), (1, 2, 1), 3, 2, 3, 3)
    >>> new_frame, new_masks, _, _, _ = ufvo.ufv_orthonormalized(frame, (4, 5), masks)
    >>> print(ufvo.ufv_frame_orthogonality_residual(new_frame, (4, 5), new_masks) < 1e-12)
    True
    >>> print(new_masks[2].sum(axis=-1))                    # 3 left vectors do not fit in 1 * 2 dimensions
    [1 2 1]
    """
    match_types(ufv_orthonormalized, locals())
    xnp, _, xscan = get_backend(True, tree_contains_jax((frame, frame_masks, coordinates)))
    mnp = mask_numpy(frame_masks)
    new_ranks = ranks.compute_orthonormal_frame_ranks(shape, *(m.sum(axis=-1) for m in frame_masks))
    new_masks = tuple(m & (mnp.cumsum(m, axis=-1) <= k[..., None]) for m, k in zip(frame_masks, new_ranks))
    (mD, mU, mL, mR), (kD, kU, kL, kR) = frame_masks, new_masks
    D, U, L, R = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    d, C, N = D.shape[0], D.shape[1:-2], D.shape[-1]
    turned = lambda G: G.swapaxes(-3, -1)                                 # a right core read from its right end is a left core
    on_leg = lambda mask: xnp.eye(mask.shape[-1], dtype=D.dtype) * mask[..., None, :]

    sD, sL, sR = (2 * ~k for k in (kD, kL, kR))
    in_mode = np.broadcast_to(prefix_mask(shape, N).reshape((d,) + (1,) * len(C) + (N,)), (d,) + C + (N,))
    D, A = _orthonormal_columns(D.swapaxes(-2, -1), 2 * ~in_mode, mD, kD)
    B, E = on_leg(mL[0]), on_leg(mR[-1])                                  # the factors of the bonds: from the left, from the right
    _, (L, Bs) = xscan(_orthonormal_chain_step, B, (L, A, sL[:-1], sD, mL[1:], kL[1:]))
    _, (R, Es) = xscan(_orthonormal_chain_step, E, tuple(a[::-1] for a in (turned(R), A, sR[1:], sD, mR[:-1], kR[:-1])))
    B, E = xnp.concatenate([B[None], Bs]), xnp.concatenate([Es[::-1], E[None]])                    # at every bond
    messages = (B[0], E[0].swapaxes(-2, -1)), (B[d], E[d])                # at the ends no core takes the factors
    B, E = B[:-1], E[1:]                                                  # left and right of every core
    U, F = _orthonormal_core(U.swapaxes(-2, -1), (B, E), (sL[:-1], sR[1:]), mU, kU)
    new_frame = D.swapaxes(-2, -1), U.swapaxes(-2, -1), L, turned(R[::-1])
    if coordinates is None:
        return new_frame, new_masks, None, *messages
    V, H = coordinates
    return new_frame, new_masks, (contractions.contract('dCxc,dKCco->dKCxo', F, V),
                                  contractions.contract('dCxa,dCyj,dCzb,dKCajb->dKCxyz', B, A, E, H)), *messages

def _pad_mask(
        mask:   Annotated[NDArray, Spec(tags='bool', shape='S+(w,)')],
        width:  int,                                                         # >= w
) -> Annotated[NDArray, Spec(tags='bool', shape='S+(width,)')]:  # False appended
    """A mask with junk slots appended."""
    return np.concatenate([mask, np.zeros(mask.shape[:-1] + (width - mask.shape[-1],), dtype=bool)], axis=-1)


def _level_masks(
        counts: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST int', shape='(d,)+C')],
            Annotated[NDArray, Spec(name='up',    tags='HOST int', shape='(d,)+C')],
            Annotated[NDArray, Spec(name='left',  tags='HOST int', shape='(d+1,)+C')],
            Annotated[NDArray, Spec(name='right', tags='HOST int', shape='(d+1,)+C')],
        ],
        left_leg:      Annotated[NDArray, Spec(tags='bool', shape='C+(rL,)')],  # the mask of left[0]
        right_leg:     Annotated[NDArray, Spec(tags='bool', shape='C+(rR,)')],  # the mask of right[d]
        level_widths:  Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(WD,)')],
    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(WU,)')],
    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(WL,)')],
    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(WR,)')],
]:
    """The masks of a compacted frame: prefixes of the counts, but the tensor's two legs ``left[0]`` and ``right[d]`` keep their
    own masks, padded or cut to the level's width. Raises ``ValueError`` where the cut would drop a real slot."""
    down, up, left, right = ufv_masking.ufv_make_frame_masks(*counts, *level_widths)
    for name, leg, store, at in (('left', left_leg, left, 0), ('right', right_leg, right, -1)):
        W = store.shape[-1]
        if np.any(leg[..., W:]):
            raise ValueError("a real slot of the %s boundary leg exceeds its level width %d: slot %d. A leg's slots stay "
                             "where they are" % (name, W, int(np.max(np.nonzero(leg)[-1]))))
        store[at] = _pad_mask(leg, max(leg.shape[-1], W))[..., :W]
    return down, up, left, right


def ufv_compact_frame(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # any layout and mask pattern
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        level_widths: Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],  # each >= its store's real counts
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(new_nD, N)',              real='(mnew_nD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(new_rL, new_nU, new_rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(new_rL, new_nD, new_rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(new_rR, new_nD, new_rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])')],
        ],
        Spec(properties='orthonormal frame if frame')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(new_nD,)',   value='mnew_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(new_nU,)',   value='mnew_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(new_rL,)', value='mnew_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(new_rR,)', value='mnew_rR')],
        ],
        Spec(properties='prefix masks, squashed if frame_masks')
    ],
]:  # at the padded widths (WD, WU, WL, WR), junk zeroed; every mask the prefix of its count, but mnew_rL[0] = mrL[0] and
    #   mnew_rR[d] = mrR[d]
    """The frame at ``level_widths`` with every store's real slots first, in their order: static gathers, prefix masks. The
    tensor's two boundary legs, ``left[0]`` and ``right[d]``, are only padded or cut: their slots stay where they are, and a real
    one past the level's width raises ``ValueError``. The end cores' outer legs, ``right[0]`` and ``left[d]``, are bases like the others."""
    match_types(ufv_compact_frame, locals())
    D, U, L, R = frame
    xnp, _, _ = get_backend(True, tree_contains_jax((D, U, L, R)))
    masks = tuple(np.asarray(m, dtype=bool) for m in frame_masks)
    WD, WU, WL, WR = (int(w) for w in level_widths)
    counts = tuple(m.sum(axis=-1) for m in masks)
    for name, count, W in zip(('down', 'up', 'left', 'right'), counts, (WD, WU, WL, WR)):
        if np.any(count > W):
            raise ValueError('a real %s count (%d) exceeds its level width %d' % (name, int(count.max()), W))
    wide = (max(D.shape[-2], WD), max(U.shape[-2], WU), max(L.shape[-1], WL), max(R.shape[-1], WR))
    D = _pad_trailing(D, (wide[0], D.shape[-1]))                              # junk appended where narrower
    U = _pad_trailing(U, (wide[2], wide[1], wide[3]))
    L, R = _pad_trailing(L, (wide[2], wide[0], wide[2])), _pad_trailing(R, (wide[3], wide[0], wide[3]))
    iD, iU, iL, iR = (np.argsort(~_pad_mask(m, w), axis=-1, kind='stable')[..., :W]          # real slots first
                      for m, w, W in zip(masks, wide, (WD, WU, WL, WR)))
    iL[0], iR[-1] = np.arange(WL), np.arange(WR)                                             # the tensor's legs stay
    take = lambda A, index, axis: xnp.take_along_axis(A, xnp.asarray(index), axis=axis)
    a3, b3, c3 = (lambda i: i[..., :, None, None]), (lambda i: i[..., None, :, None]), (lambda i: i[..., None, None, :])
    D = take(D, iD[..., :, None], -2)
    U = take(take(take(U, a3(iL[:-1]), -3), b3(iU), -2), c3(iR[1:]), -1)
    L = take(take(take(L, a3(iL[:-1]), -3), b3(iD), -2), c3(iL[1:]), -1)
    R = take(take(take(R, a3(iR[:-1]), -3), b3(iD), -2), c3(iR[1:]), -1)
    masks = _level_masks(counts, masks[2][0], masks[3][-1], (WD, WU, WL, WR))
    return ufv_masking.ufv_apply_frame_masks((D, U, L, R), shape, masks), masks


def _zero_the_padding(
        apply_masks:  Callable[[Tuple], Tuple[NDArray, ...]],  # ufv_masking.ufv_apply_frame_masks, or one taking the supercores alone
        supercores:   Sequence[NDArray],                       # the supercores of a frame or of coordinates
        statics:      Tuple = (),                              # (shape, masks): what apply_masks takes after the supercores
) -> Tuple[NDArray, ...]:                                      # the supercores, masked
    """The supercores, masked: the real slots are selected (``where``) with the indicator that ``apply_masks``
    gives on ones."""
    xnp, _, _ = get_backend(True, tree_contains_jax(tuple(supercores)))
    real = apply_masks(tuple(xnp.ones_like(sc) for sc in supercores), *statics)
    return tuple(xnp.where(keep != 0, sc, xnp.zeros_like(sc)) for sc, keep in zip(supercores, real))


def _masked_frame_as_ragged(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[Tuple[NDArray, ...], Spec(name='down',  len='d', elm_shape='C+(nD, M)')],
    Annotated[Tuple[NDArray, ...], Spec(name='up',    len='d', elm_shape='C+(rL, nU, rR)')],
    Annotated[Tuple[NDArray, ...], Spec(name='left',  len='d', elm_shape='C+(rL, nD, rL)')],
    Annotated[Tuple[NDArray, ...], Spec(name='right', len='d', elm_shape='C+(rR, nD, rR)')],
]:  # at the padded widths; M is that of N
    """The masked frame supercores as four tuples of ``d`` zero-padded cores: a ragged frame of the padded
    widths that stands for the same tensors, stack element by stack element (a zero slot of a bond or of a
    Tucker edge contributes nothing to a contraction; a zero column of a Tucker core is a zero slice of the
    tensor). It is NOT the ragged frame of ``ufv_conversions.ut3frame_to_t3frame`` (which slices to the real
    ranks and cannot keep a stack whose ranks vary): it serves functions of the tensors a frame stands for
    that accept any cores, such as the consistency residuals."""
    s = match_types(_masked_frame_as_ragged, locals())
    d = s['d']
    masked = _zero_the_padding(ufv_masking.ufv_apply_frame_masks, frame, (shape, frame_masks))
    return tuple(tuple(masked_sc[ii] for ii in range(d)) for masked_sc in masked)


def ufv_centers_consistency_residual(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        centers: Tuple[
            Optional[Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')]],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='error', shape='C')],
    Annotated[NDArray, Spec(name='norm',  shape='C')],
]:
    """How far the centers ``(Vc, Hc)`` are from being coordinate vectors of one point at the frame, and the norm of the point.

    **Per stack element**; the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_centers_consistency_residual` (which states what consistency
    of the centers means), equal to it on each stack element's real part. A checker: it returns the numbers
    and never raises on their value. No dense tensor is formed. ``Hc`` is required; ``Vc`` may be ``None``, and is
    then not checked.

    The centers are two bare supercores of the shapes of the coordinate supercores
    (:py:func:`ufv_coordinate_shapes`), as
    :py:func:`~t3toolbox.backend.algebra.ufv_conversions.ut3_orthogonal_representations` returns them beside the frame.
    They are masked with the frame's coordinate masks
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`), and the frame with its own, so garbage in
    the padding of either does not reach the result.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> np.random.seed(0)
    >>> x, masks = ut3.randn((14, 15, 16), (4, 5, 6), (1, 3, 2, 1))
    >>> frame, frame_masks, (Vc_sc, Hc_sc) = ufvc.ut3_orthogonal_representations(x.supercores, x.shape, masks.data)
    >>> error, norm = ufvo.ufv_centers_consistency_residual(frame, (Vc_sc, Hc_sc), x.shape, frame_masks)
    >>> bool(error < 1e-12 * norm)
    True
    >>> error, norm = ufvo.ufv_centers_consistency_residual(frame, (1.5 * Vc_sc, Hc_sc), x.shape, frame_masks)
    >>> bool(np.isclose(error / norm, 0.5))
    True
    """
    Vc_sc, Hc_sc = centers
    if Hc_sc is None:
        raise ValueError('centers = (Vc, None): the TT centers Hc are required (the point is read through Hc[d-1])')
    match_types(ufv_centers_consistency_residual, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax((frame, centers)))
    Vc_shape, Hc_shape = ufv_coordinate_shapes(frame)
    d, shape, frame_masks = Vc_shape[0], shape, frame_masks
    masked_Vc_sc, masked_Hc_sc = _zero_the_padding(
        lambda c: ufv_masking.ufv_apply_coordinates_masks(c, shape, ufv_masking.ufv_coordinate_masks(frame_masks)),
        (xnp.zeros(Vc_shape) if Vc_sc is None else Vc_sc, Hc_sc))   # no Vc: a placeholder, masked and dropped
    Vc = None if Vc_sc is None else tuple(masked_Vc_sc[ii] for ii in range(d))
    Hc = tuple(masked_Hc_sc[ii] for ii in range(d))
    return fv_operations.fv_centers_consistency_residual(_masked_frame_as_ragged(frame, shape, frame_masks), (Vc, Hc))


def ufv_point_cores(
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(nD, N)')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rG, nD, rG)')],
]:  # tt: L[0], ..., L[d-2], Hc[d-1]; rG = max(rL, rR)
    '''The point's cores in left-canonical form: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_cores`, the TT cores ``L[0], ..., L[d-2], Hc[d-1]``
    over the Tucker cores ``D``.

    The TT supercore has one width ``rG = max(rL, rR)``: the last core's right leg is in the right basis and the others in the
    left, and the slots past a basis's own width are zero. For a frame with masks, the masks of these cores are
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_point_cores_masks`.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_masking as ufvm
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, frame_masks, centers = ufvc.ut3_orthogonal_representations(x.supercores, x.shape, x_masks.data)
    >>> cores, masks = ufvo.ufv_point_cores(frame, centers), ufvm.ufv_point_cores_masks(frame_masks)
    >>> y, y_masks = ut3.UT3Supercores(*cores, x.shape), ut3.UT3Masks(*masks)
    >>> bool(np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, x_masks)))
    True
    '''
    match_types(ufv_point_cores, locals())
    down_sc, _up_sc, left_sc, _right_sc = frame
    _Vc_sc, Hc_sc = centers
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, left_sc, Hc_sc)))
    r = max(left_sc.shape[-1], Hc_sc.shape[-1])

    def pad_bonds(G):   # (k,)+C+(a, n, b) -> (k,)+C+(r, n, r), zeros in the new slots
        return xnp.pad(G, [(0, 0)] * (G.ndim - 3) + [(0, r - G.shape[-3]), (0, 0), (0, r - G.shape[-1])])

    return down_sc, xnp.concatenate([pad_bonds(left_sc[:-1]), pad_bonds(Hc_sc[-1:])], axis=0)


def ufv_point_coordinates(
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_coordinates', space='X', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_coordinates',     space='X', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='gauged')
]:  # zero, except Hc[d-1] in the last TT slice
    '''The point as coordinates at its own frame, bare supercores: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_point_coordinates`, zero except the last TT slice, which is
    ``Hc[d-1]``.'''
    match_types(ufv_point_coordinates, locals())
    Vc_sc, Hc_sc = centers
    xnp, _, _ = get_backend(True, tree_contains_jax(centers))
    return xnp.zeros_like(Vc_sc), xnp.concatenate([xnp.zeros_like(Hc_sc[:-1]), Hc_sc[-1:]], axis=0)


def ufv_zero_point_frame(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        N:     int,  # the padded mode size
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],  # with the ranks of an orthonormal frame; one down mask in a group
        groups:  Tuple[Tuple[int, ...], ...] = (),              # sharing partition (canonical_groups); () = unshared
        seed:    int = fv_operations.ZERO_FRAME_SEED,           # the Haar stream seed: a fixed convention
        dtype:   np.dtype = np.float64,                         # of the supercores
        use_jax: bool = False,                                  # constructor: chooses the supercores' type; they are on jax too if the masks are
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
    ],
    Spec(properties='orthonormal frame')
]:
    """The canonical orthonormal frame at the zero tensor, from the masks: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_zero_point_frame`. At the zero tensor every orthonormal frame of the ranks is valid; this is
    the one that fitting takes there, for the reference of the optimizers and for a start at zero.

    - **Tucker factors**: Haar-distributed orthonormal rows, from a stream keyed by the mode (by the first mode of its group, so modes that share
      a factor get one). A factor is drawn once, on the host, as wide as the store. It is nested: its first rows are the factor of every lower rank, and
      the masks say how many are used.
    - **TT cores**: identity prefixes, a one where the number of the real slot of one leg is that of the pair of real slots of the other two.

    The real slots of an edge may be anywhere, and the masks may have a stack: each element has the frame of its ranks. The real blocks are those of
    the ragged function, up to rounding. Ranks that no orthonormal frame has, or down ranks that differ within a group, raise ``ValueError``; with
    masks that are traced their values are not known and are not checked.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> masks = ufv_masking.ufv_make_frame_masks([2, 3, 2], [2, 3, 2], [1, 2, 2, 1], [1, 2, 2, 1], 3, 3, 2, 2)
    >>> D, U, L, R = ufo.ufv_zero_point_frame((5, 6, 7), 7, masks)
    >>> print(D.shape, U.shape, L.shape, R.shape)
    (3, 3, 7) (3, 2, 3, 2) (3, 2, 3, 2) (3, 2, 3, 2)
    >>> print(bool(np.allclose(D[0, :2, :5] @ D[0, :2, :5].T, np.eye(2))))        # mode 0: two orthonormal rows on its 5 entries
    True
    """
    match_types(ufv_zero_point_frame, locals())
    mnp = mask_numpy(frame_masks)
    down, up, left, right = frame_masks
    if not is_traced(frame_masks):
        nD, nU, rL, rR = (np.asarray(m).sum(axis=-1) for m in frame_masks)
        sizes = np.asarray(shape).reshape((-1,) + (1,) * (nD.ndim - 1))
        for group in groups:
            if len({(tuple(nD[i].ravel().tolist()), shape[i]) for i in group}) != 1:
                raise ValueError('ufv_zero_point_frame: sharing group %r has unequal Tucker-factor shapes; a shared factor needs one (rank, size) '
                                 'per group' % (tuple(group),))
        if not np.all((nD <= sizes) & (nU <= rL[:-1] * rR[1:]) & (rL[1:] <= rL[:-1] * nD) & (rR[:-1] <= nD * rR[1:])):
            raise ValueError('ufv_zero_point_frame: the ranks of frame_masks admit no orthonormal frame (down %s, up %s, left %s, right %s)'
                             % (nD.tolist(), nU.tolist(), rL.tolist(), rR.tolist()))
    first = {i: min(group) for group in groups for i in group}
    haar = np.zeros((len(shape), down.shape[-1], N))
    for i, N_i in enumerate(shape):
        n = min(down.shape[-1], N_i)
        haar[i, :n, :N_i] = fv_operations._haar_rows(n, N_i, first.get(i, i), seed)

    number = lambda mask: mnp.maximum(mnp.cumsum(mask, axis=-1) - 1, 0)                    # of each real slot among the real ones, from 0
    count = lambda mask: mask.sum(axis=-1)[..., None, None, None]
    a_, b_, c_ = (lambda x: x[..., :, None, None]), (lambda x: x[..., None, :, None]), (lambda x: x[..., None, None, :])
    n, u, l, r = number(down), number(up), number(left), number(right)
    D = mnp.asarray(haar)[np.arange(len(shape)).reshape((-1,) + (1,) * (down.ndim - 1)), n]
    U = a_(l[:-1]) * count(right[1:]) + c_(r[1:]) == b_(u)
    L = a_(l[:-1]) * count(down) + b_(n) == c_(l[1:])
    R = b_(n) * count(right[1:]) + c_(r[1:]) == a_(r[:-1])
    xnp, _, _ = get_backend(True, use_jax or tree_contains_jax(frame_masks))
    return ufv_masking.ufv_apply_frame_masks(tuple(xnp.asarray(core, dtype=dtype) for core in (D, U, L, R)), shape, frame_masks)


def _real_rcond(
        rows:   Annotated[NDArray, Spec(tags='bool', shape='(slots,)+C+(m,)')],  # row masks of a factor family
        cols:   Annotated[NDArray, Spec(tags='bool', shape='(slots,)+C+(n,)')],  # column masks
        dtype:  np.dtype,                                                             # the factors' dtype
) -> Annotated[NDArray, Spec(tags='float', shape='(slots,)+C+(1,)')]:  # dtype eps * max(m_real, n_real)
    """``numpy.linalg.pinv``'s default relative clip, ``dtype eps * max(m, n)``, evaluated at each block's REAL
    dimensions -- the ragged lift's clip, slot by slot and stack element by stack element, so the uniform
    lift keeps exactly the singular values the ragged one keeps (the padded dimensions would loosen it)."""
    real = mask_numpy(rows, cols).maximum(rows.sum(axis=-1), cols.sum(axis=-1))
    return (float(np.finfo(dtype).eps) * real)[..., None]


def _real_values(
        rows:   Annotated[NDArray, Spec(tags='bool', shape='(slots,)+C+(m,)')],  # row masks of a factor family
        cols:   Annotated[NDArray, Spec(tags='bool', shape='(slots,)+C+(n,)')],  # column masks
        k:      int,                                                                  # the padded spectrum length, min(m, n)
) -> Annotated[NDArray, Spec(tags='bool', shape='(slots,)+C+(k,)')]:  # True on the leading min(m_real, n_real)
    """Which entries of a padded block's descending spectrum are its real block's: the first ``min(m, n)`` at the
    real dimensions (the masked block's padded singular values are exactly 0 and sort last)."""
    q = mask_numpy(rows, cols).minimum(rows.sum(axis=-1), cols.sum(axis=-1))
    return prefix_mask(q, k)


def ufv_lift_factors(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(limitations='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        curvature_damping:  Annotated[Union[float, NDArray], Spec(shape='() | C')],  # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        rcond:              Optional[float] = None,                                  # relative clip; None -> the ragged default per REAL block
        who:                Optional[str] = None,                                    # the caller named in an error; None: this function
) -> fv_operations.LiftFactors:  # supercore-valued, stack C (the field shapes below)
    '''The uniform twin of :py:func:`~t3toolbox.backend.algebra.fv_operations.fv_lift_factors`: the damped
    pseudo-inverses that lift a uniform frame's coordinates to raw core variations of its point.

    The frame and the centers are masked once (padded slots must not pair up), then the same local contractions
    run on the supercores, ``d``-prefixed: the Tucker factors ``S_i^T = <U_i, Hc_i>`` and the bond factors
    ``T_i = <L_i, Hc_i>`` (:py:func:`~t3toolbox.backend.algebra.fv_operations.fv_center_factors`), and ONE batched
    damped pseudo-inverse per family (:py:func:`~t3toolbox.backend.base.linalg.damped_pseudo_inverse`). The
    returned :py:class:`~t3toolbox.backend.algebra.fv_operations.LiftFactors` holds supercores where the ragged one
    holds tuples:

    - ``tucker_pinvs`` ``(d,)+C+(nD, nU)`` and ``tucker_svals`` ``(d,)+C+(min(nU, nD),)``;
    - ``bond_pinvs`` ``(d,)+C+(rR, r)``, ``r = max(rL, rR)``: the ``d - 1`` bond factors ``T_i^{+eps}`` (into the
      left basis, its padded width widened to ``r``) and, in the last slot, the boundary pass-through: the identity on
      the right basis's real slots at bond ``d``, so the undamped last TT slot ``Gdot_{d-1} = H_{d-1}`` is one more
      slice of the same contraction, its right leg in the right basis as the point's last core is
      (:py:func:`ufv_point_cores`' layout);
    - ``bond_svals`` ``(d-1,)+C+(min(rL, rR),)`` and ``eps`` ``C``, as the ragged twin.

    **Padding.** A masked factor is the real block bordered by exact zeros, so its singular values beyond those of the
    block are 0 up to rounding, and the clip maps them to a filter of exactly 0: they add nothing
    to the pinvs. The pinvs are read through the frame's masks. ``rcond=None`` clips each block at its REAL dimensions (the ragged default,
    ``dtype eps * max(m, n)``, per slot and stack element), so a varying-rank stack keeps exactly the singular
    values the ragged lift keeps. A consumer reading the smallest singular value must restrict to the real slots
    (the geometry's ``sigma_min`` does, from the same masks).

    Requires an orthogonal frame (check-free, like all backend functions). Dispatch is inferred; the masks
    stay host numpy.

    Examples
    --------
    On a frame packed from a ragged one -- with padding forced on every family -- the real blocks are the
    ragged factors:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))
    >>> frame, centers = fvc.t3_orthogonal_representations(x.data)
    >>> uframe, shape, masks = ufc.t3frame_to_ut3frame(frame, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=8, nD=4, nU=4, rL=3, rR=3)
    >>> lf, ulf = fvo.fv_lift_factors(frame, centers, 1e-3), ufo.ufv_lift_factors(uframe, ucenters, shape, masks, 1e-3)
    >>> ulf.tucker_pinvs.shape, ulf.bond_pinvs.shape
    ((3, 4, 4), (3, 3, 3))
    >>> all(np.allclose(ulf.tucker_pinvs[i][:P.shape[0], :P.shape[1]], P) for i, P in enumerate(lf.tucker_pinvs))
    True
    >>> all(np.allclose(ulf.bond_pinvs[i][:P.shape[0], :P.shape[1]], P) for i, P in enumerate(lf.bond_pinvs))
    True
    >>> ulf.bond_pinvs[2][:1, :1].tolist()                  # the boundary slot: the identity on the one real slot of the right leg
    [[1.0]]
    >>> bool(np.isclose(ulf.eps, lf.eps))
    True
    '''
    s = match_types(ufv_lift_factors, locals(), who=who)
    fv_operations._require_damping(curvature_damping, who or 'ufv_lift_factors')
    down_mask, up_mask, left_mask, right_mask = frame_masks
    down_sc, up_sc, left_sc, right_sc = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)   # guards: host masks
    _Vc_sc, Hc_sc = ufv_masking.ufv_apply_coordinates_masks(centers, shape,
                                                            ufv_masking.ufv_coordinate_masks(frame_masks))
    xnp, _, _ = get_backend(True, tree_contains_jax((down_sc, up_sc, left_sc, Hc_sc, curvature_damping)))
    d, C = s['d'], s['C']
    rL, rR = left_sc.shape[-1], right_sc.shape[-1]

    # the center factors (fv_center_factors, on the supercores): S_i^T = <U_i, Hc_i>, T_i = <L_i, Hc_i>
    tucker_factors_T = contractions.contract('dCaxb,dCaub->dCxu', up_sc, Hc_sc)     # (d,)+C+(nU, nD)

    S0T = tucker_factors_T[0]
    norm_X = xnp.sqrt(xnp.sum(S0T * S0T, axis=(-2, -1)))                  # ||X||_HS = ||S_0^T||_F, shape=C
    eps = curvature_damping * norm_X

    dtype = tucker_factors_T.dtype
    tk_rcond = _real_rcond(up_mask, down_mask, dtype) if rcond is None else rcond
    tucker_pinvs, tucker_svals = linalg.damped_pseudo_inverse(tucker_factors_T, eps, tk_rcond)
    tucker_pinvs = tucker_pinvs * (down_mask[..., :, None] & up_mask[..., None, :])   # (d,)+C+(nD, nU)
    tucker_svals = tucker_svals * _real_values(up_mask, down_mask, tucker_svals.shape[-1])

    r = max(rL, rR)                                                       # the width of the point's TT cores
    boundary = mask_numpy(right_mask).asarray(right_mask[-1:], dtype=bool)[..., :, None] & np.eye(rR, r, dtype=bool)
    boundary = boundary.astype(float)                                     # (1,)+C+(rR, r): Gdot_{d-1} = H_{d-1}
    if d == 1:
        bond_pinvs = xnp.asarray(boundary, dtype=dtype)
        bond_svals = xnp.zeros((0,) + C + (min(rL, rR),), dtype=dtype)
    else:
        bonds = contractions.contract('dCaib,dCaic->dCbc', left_sc[:-1], Hc_sc[:-1])   # (d-1,)+C+(rL, rR): T_i, bond i+1
        rows, cols = left_mask[1:-1], right_mask[1:-1]
        bd_rcond = _real_rcond(rows, cols, dtype) if rcond is None else rcond
        bond_pinvs, bond_svals = linalg.damped_pseudo_inverse(bonds, eps, bd_rcond)
        bond_pinvs = bond_pinvs * (cols[..., :, None] & rows[..., None, :])           # (d-1,)+C+(rR, rL)
        bond_svals = bond_svals * _real_values(rows, cols, bond_svals.shape[-1])
        bond_pinvs = xnp.pad(bond_pinvs, [(0, 0)] * (bond_pinvs.ndim - 1) + [(0, r - rL)])      # (d-1,)+C+(rR, r)
        bond_pinvs = xnp.concatenate([bond_pinvs, xnp.asarray(boundary, dtype=bond_pinvs.dtype)], axis=0)
    return fv_operations.LiftFactors(tucker_pinvs=tucker_pinvs, bond_pinvs=bond_pinvs, tucker_svals=tucker_svals,
                                     bond_svals=bond_svals, eps=eps)


def _real_group_levels(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        group:  Tuple[int, ...],  # one nontrivial sharing group
        k:      int,              # the padded group spectrum length q
) -> Tuple[
    Annotated[NDArray, Spec(tags='bool', shape='C+(k,)')],   # the REAL levels of s_g
    Annotated[NDArray, Spec(tags='float', shape='C+(1,)')],  # max(sum_i nU_i, nD), real
]:
    """Which levels of a uniform group spectrum ``s_g`` are the group's real ones, and the real dimensions its clip
    is taken at. The uniform companion's stacked ``M_g = [S_i1^T; ...]`` is the real block (``sum_i nU_i`` rows,
    the group's ``nD`` columns, per stack element) bordered by exact zeros, so its real levels are the first
    ``min(sum_i nU_i, nD)`` of its descending spectrum; the rest are padded levels at roundoff. Returns that mask
    and ``max(sum_i nU_i, nD)`` (the ragged tied solve's clip is ``dtype eps`` times it), read off the host masks."""
    down, up = frame_masks[0], frame_masks[1]
    rows = sum(up[ii].sum(axis=-1) for ii in group)                      # C: sum_i nU_i (real)
    cols = down[group[0]].sum(axis=-1)                                  # C: the group's real nD
    xnp = mask_numpy(up, down)
    return prefix_mask(xnp.minimum(rows, cols), k), xnp.maximum(rows, cols)[..., None].astype(float)


def ufv_tied_lift_factors(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(limitations='orthonormal frame')
        ],
        centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        curvature_damping:  Annotated[Union[float, NDArray], Spec(shape='() | C')],  # RELATIVE: eps = curvature_damping * ||X||_HS, >= 0
        shared_data:        sharing_module.SharedFrameData,                          # the frame's UNIFORM companion (ufv_shared_frame_data)
        rcond:              Optional[float] = None,           # relative clip; None -> the ragged default per REAL block
) -> fv_operations.LiftFactors:  # supercore-valued; shared_data + one tied filter per group
    '''The uniform twin of :py:func:`~t3toolbox.backend.algebra.sharing.fv_tied_lift_factors`: the lift factors of a uniform
    SHARED point -- :py:func:`ufv_lift_factors` plus, per nontrivial sharing group, the damped filter of the group's
    tied solve -- so that :py:func:`~t3toolbox.backend.algebra.utv_operations.utv_corewise_lift` lifts each group's Tucker
    slots to ONE factor direction, ``Bdot_g = M_g^{+eps} [V_i1; ...]``, solved against the companion's stacked-``S``
    SVD (:py:func:`~t3toolbox.backend.algebra.sharing.ufv_shared_frame_data`). The frame's boundary legs may have
    any size.

    **The padded levels.** The uniform companion is built on the frame's padded supercores, so its group spectrum
    ``s_g`` carries, beyond the group's real levels, padded levels that the SVD does not guarantee to be exact
    zeros (roundoff, or garbage in a hand-built companion). The filter ``f(s_g) = s_g / (s_g^2 + eps^2)``
    (:py:func:`~t3toolbox.backend.base.linalg.filtered_reciprocal`) is therefore zeroed on every padded level by the
    host masks (the group's real level count is ``min(sum_i nU_i, nD)`` per stack element), not only by its
    relative clip; and the clip itself
    (``rcond=None``) is the ragged one, ``dtype eps * max(sum_i nU_i, nD)``, at the REAL dimensions. So per stack
    element the filter is the ragged filter on the real levels, no padded level enters the solve, and the tied lift is the
    ragged one. A real level that is zero -- a zero-padded warm start's new level -- is clipped to 0 like the ragged
    one, and stays a real level (the smallest lift singular value reports it).

    The per-mode fields are :py:func:`ufv_lift_factors`'s, bit for bit (a group mode's entries go unused). Requires
    an orthogonal frame and its own uniform companion (check-free; the lift checks the companion's layout).
    Dispatch is inferred; the masks stay host numpy.

    Examples
    --------
    On a frame packed from a ragged shared one, the filter is the ragged filter on the real levels and exactly 0 on
    the padded ones, and the lift ties the group's slices:

    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.backend.algebra.fv_conversions as fvc
    >>> import t3toolbox.backend.algebra.fv_operations as fvo
    >>> import t3toolbox.backend.algebra.sharing as sharing
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufo
    >>> import t3toolbox.backend.algebra.utv_operations as utvo
    >>> np.random.seed(0)
    >>> x = t3.TuckerTensorTrain.randn((6, 6, 4), (4, 4, 2), (1, 2, 2, 1))
    >>> x = (sharing.tucker_tie_factors(x.tucker_cores, (0, 0, 1)), x.tt_cores)    # a tied point
    >>> frame, centers = fvc.t3_orthogonal_representations(x)
    >>> groups = sharing.validate_sharing((0, 0, 1), (6, 6, 4))
    >>> lf = sharing.fv_tied_lift_factors(frame, centers, 1e-3, sharing.fv_shared_frame_data(frame, centers, groups))
    >>> uframe, shape, masks = ufc.t3frame_to_ut3frame(frame, N=7, nD=5, nU=5, rL=3, rR=3)       # padding on every edge
    >>> ucenters = ufc.t3coordinates_to_ut3coordinates(centers, N=7, nD=5, nU=5, rL=3, rR=3)
    >>> usfd = sharing.ufv_shared_frame_data(uframe, ucenters, shape, masks, groups)
    >>> ulf = ufo.ufv_tied_lift_factors(uframe, ucenters, shape, masks, 1e-3, usfd)
    >>> f, uf = lf.tied_filters[0], ulf.tied_filters[0]
    >>> f.shape, uf.shape, bool(np.allclose(uf[:4], f)), uf[4:].tolist()
    ((4,), (5,), True, [0.0])
    >>> v = fvo.fv_coordinates_randn(fvo.fv_coordinate_shapes(frame))
    >>> uv = ufc.t3coordinates_to_ut3coordinates(v, N=7, nD=5, nU=5, rL=3, rR=3)
    >>> theta_hat = utvo.utv_corewise_lift(uv, ulf, shape, masks)
    >>> bool(np.array_equal(theta_hat[0][0], theta_hat[0][1]))                   # one factor direction per group
    True
    '''
    match_types(ufv_tied_lift_factors, locals())
    lift_factors = ufv_lift_factors(frame, centers, shape, frame_masks, curvature_damping, rcond, who='ufv_tied_lift_factors')
    tied_filters = []
    for gi, group in enumerate(sharing_module.nontrivial_groups(shared_data.groups)):
        real, dims = _real_group_levels(frame_masks, group, shared_data.svd_s[gi].shape[-1])
        eff_rcond = float(np.finfo(shared_data.svd_s[gi].dtype).eps) * dims if rcond is None else rcond
        tied_filters.append(sharing_module._tied_filter(shared_data, gi, lift_factors.eps, eff_rcond) * real)
    return dc.replace(lift_factors, shared_data=shared_data, tied_filters=tuple(tied_filters))
