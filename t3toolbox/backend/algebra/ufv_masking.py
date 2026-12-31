# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Mask construction/application for uniform (frame, coordinates) data.

Masks on the host stay on the host and are constants of a compiled program; masks on jax, traced or not, are data (:py:func:`~t3toolbox.backend.base.common.mask_numpy`).
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.stacking as stacking
import t3toolbox.backend.algebra.tt_operations as tt_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
from t3toolbox.backend.algebra.algebra_types import UNIFORM_FRAME_MASKS
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_nonnegative, require_pads_cover
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ufv_make_frame_masks',
    'ufv_coordinate_masks',
    'ufv_coordinate_masks_over_stack',
    'ufv_corewise_coordinate_masks',
    'ufv_point_cores_masks',
    'ufv_apply_frame_masks',
    'ufv_apply_coordinates_masks',
    'ufv_frame_widths',
    'ufv_frame_reverse_masks',
    'ufv_squash_tails_masks',
    'ufv_segment_masks',
    'ufv_concatenate_masks',
    'ufv_widened_masks',
    'ufv_unstack_masks',
    'ufv_stack_masks',
]


def ufv_coordinate_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(nD,)', value='mnD')],
    Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(nU,)', value='mnU')],
    Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(rR,)', value='mrR[i+1]')],
]:  # down, up, left[:-1], right[1:]
    """The coordinate masks of a frame: its rank masks with the **gauge shift** applied.

    A coordinate occupies one TT slot, not a boundary edge, so it takes the frame's left masks without
    the last and the right masks without the first. The down/up masks pass through. This one line is
    the whole convention: call it rather than slicing by hand."""
    match_types(ufv_coordinate_masks, locals())
    down_mask, up_mask, frame_left_mask, frame_right_mask = frame_masks
    return (down_mask, up_mask, frame_left_mask[:-1], frame_right_mask[1:])


def ufv_corewise_coordinate_masks(
        point_masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],  # a point's masks
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(n,)', value='mn')],
    Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(n,)', value='mn')],
    Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(r,)', value='mr')],
    Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(r,)', value='mr[i+1]')],
]:  # tucker, tucker, tt[:-1], tt[1:]
    """The masks of the corewise frame ``(B, G, G, G)`` of a point, as the masks of its coordinates' legs
    (:py:func:`ufv_coordinate_masks` of the frame's masks ``(tucker, tucker, tt, tt)``): those of a corewise
    direction ``(dB, dG)``, the point's Tucker mask on ``dB``'s rank leg and its TT masks on ``dG``'s bonds."""
    match_types(ufv_corewise_coordinate_masks, locals())
    tucker_mask, tt_mask = point_masks
    return ufv_coordinate_masks((tucker_mask, tucker_mask, tt_mask, tt_mask))


def ufv_point_cores_masks(
        masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],  # a frame's
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(rG,)', value='mrG')],
    ],
    Spec(properties='prefix masks if masks')
]:  # mrG[i] = mrL[i] for i < d, mrG[d] = mrR[d]; rG = max(rL, rR)
    """The masks of the point's cores ``D``, ``(L[0], ..., L[d-2], Hc[d-1])``
    (:py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_point_cores`): the frame's left masks at bonds ``0 .. d-1`` and its right
    mask at bond ``d``. A direction in those cores, or a covector, has them too."""
    match_types(ufv_point_cores_masks, locals())
    down_mask, _, left_mask, right_mask = masks
    r = max(left_mask.shape[-1], right_mask.shape[-1])
    xnp = mask_numpy(masks)
    pad = lambda m: xnp.pad(xnp.asarray(m, dtype=bool), [(0, 0)] * (np.ndim(m) - 1) + [(0, r - np.shape(m)[-1])])
    return down_mask, xnp.concatenate([pad(left_mask[:-1]), pad(right_mask[-1:])], axis=0)


def ufv_frame_widths(
        N:  int,   # the point's padded mode size
        n:  int,   # its padded Tucker width
        r:  int,   # its padded TT width
) -> Tuple[
    int,   # WD = n
    int,   # WU = n
    int,   # WL = r
    int,   # WR = r
]:
    """The padded widths ``(nD, nU, rL, rR)`` of the frame ``ut3_orthogonal_representations`` gives a point padded to
    ``(N, n, r)``: those of the point, whatever ``N`` is.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    >>> ufv_masking.ufv_frame_widths(8, 5, 3)
    (5, 5, 3, 3)
    >>> ufv_masking.ufv_frame_widths(4, 6, 2)      # a mode narrower than the Tucker width does not narrow the frame
    (6, 6, 2, 2)
    """
    return n, n, r, r


def ufv_make_frame_masks(
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nD[0],...,nD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],  # one rank per mode, or per mode and stack element
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(nU[0],...,nU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rL[0],...,rL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(rR[0],...,rR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        nD:  int,  # the padded widths of the four masks
        nU:  int,
        rL:  int,
        rR:  int,
) -> Tuple[
    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
]:  # the padded widths are nD, nU, rL, rR
    """Build the prefix RANK edge masks for a uniform frame. The physical ``shape`` is a separate
    int tuple (not a mask), so this returns only the four rank masks. They are where the ranks are, on the host or on jax.
    A negative rank, or one above its width, raises ``ValueError``; traced ranks are not checked."""
    match_types(ufv_make_frame_masks, locals())
    require_nonnegative('ufv_make_frame_masks', [('down_ranks', down_ranks), ('up_ranks', up_ranks), ('left_ranks', left_ranks), ('right_ranks', right_ranks)])
    require_pads_cover([('nD', nD, down_ranks), ('nU', nU, up_ranks), ('rL', rL, left_ranks), ('rR', rR, right_ranks)], who='ufv_make_frame_masks')
    down_mask  = prefix_mask(down_ranks, nD)
    up_mask    = prefix_mask(up_ranks, nU)
    left_mask  = prefix_mask(left_ranks, rL)
    right_mask = prefix_mask(right_ranks, rR)
    return down_mask, up_mask, left_mask, right_mask


def ufv_apply_frame_masks(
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
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
]:  # masked
    """Zero the padded ("garbage") regions of the frame supercores via the edge masks. The physical
    ``shape_mask`` is made on the host from the static ``shape`` ints."""
    match_types(ufv_apply_frame_masks, locals())
    down_tucker_supercore, up_tt_supercore, left_tt_supercore, right_tt_supercore = frame
    down_mask, up_mask, frame_left_mask, frame_right_mask = frame_masks

    d = down_tucker_supercore.shape[0]
    ss = down_tucker_supercore.shape[1:-2]
    nD = down_tucker_supercore.shape[-2]
    N = down_tucker_supercore.shape[-1]
    rL = up_tt_supercore.shape[-3]
    nU = up_tt_supercore.shape[-2]
    rR = up_tt_supercore.shape[-1]

    shape_mask = prefix_mask(shape, N)  # (d, N) bool, reconstructed from the static shape ints

    SM_k = shape_mask.reshape(           (d,) + (1,)*len(ss) + (1,)  + (N,))
    DM_k = down_mask.reshape(            (d,) + ss           + (nD,) + (1,))
    DM_t = down_mask.reshape(            (d,) + ss           + (1,)  + (nD,) + (1,))
    UM_t = up_mask.reshape(              (d,) + ss           + (1,)  + (nU,) + (1,))
    LM_l = frame_left_mask[:-1].reshape( (d,) + ss           + (rL,) + (1,)  + (1,))
    LM_r = frame_left_mask[1:].reshape(  (d,) + ss           + (1,)  + (1,)  + (rL,))
    RM_l = frame_right_mask[:-1].reshape((d,) + ss           + (rR,) + (1,)  + (1,))
    RM_r = frame_right_mask[1:].reshape( (d,) + ss           + (1,)  + (1,)  + (rR,))

    masked_down_tucker_supercore = down_tucker_supercore * (SM_k * DM_k)
    masked_up_tt_supercore       = up_tt_supercore       * (LM_l * UM_t * RM_r)
    masked_left_tt_supercore     = left_tt_supercore     * (LM_l * DM_t * LM_r)
    masked_right_tt_supercore    = right_tt_supercore    * (RM_l * DM_t * RM_r)

    return (
        masked_down_tucker_supercore, masked_up_tt_supercore,
        masked_left_tt_supercore, masked_right_tt_supercore
    )


def ufv_apply_coordinates_masks(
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
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # masked
    """Zero the padded ("garbage") regions of the coordinate supercores via the masks of their legs: ``V``'s by
    ``up`` and the mode sizes, ``H``'s by ``left``, ``down`` and ``right`` (at a frame, its gauge-shifted masks,
    :py:func:`ufv_coordinate_masks`). ``shape_mask`` is reconstructed on the host from the static ``shape`` ints
    (``np``, never ``jnp``)."""
    match_types(ufv_apply_coordinates_masks, locals())
    tucker_coordinates_supercore, tt_coordinates_supercore = coordinates
    down_mask, up_mask, coordinates_left_mask, coordinates_right_mask = masks

    d = tucker_coordinates_supercore.shape[0]
    ss = tucker_coordinates_supercore.shape[1:-2]
    nU = tucker_coordinates_supercore.shape[-2]
    N = tucker_coordinates_supercore.shape[-1]
    rL = tt_coordinates_supercore.shape[-3]
    nD = tt_coordinates_supercore.shape[-2]
    rR = tt_coordinates_supercore.shape[-1]

    shape_mask = prefix_mask(shape, N)  # (d, N) bool, reconstructed from the static shape ints

    # tucker_coordinates (d,)+ss+(nU, N): mask nU by coordinates_up, N by shape.
    SM   = shape_mask.reshape(             (d,) + (1,)*len(ss) + (1,)  + (N,))
    UM_k = up_mask.reshape(                (d,) + ss           + (nU,) + (1,))
    # tt_coordinates (d,)+ss+(rL, nD, rR): mask rL/nD/rR by left/down/right.
    LM_l = coordinates_left_mask.reshape(  (d,) + ss           + (rL,) + (1,)  + (1,))
    DM_t = down_mask.reshape(              (d,) + ss           + (1,)  + (nD,) + (1,))
    RM_r = coordinates_right_mask.reshape( (d,) + ss           + (1,)  + (1,)  + (rR,))

    masked_tucker_coordinates_supercore = tucker_coordinates_supercore * (SM * UM_k)
    masked_tt_coordinates_supercore     = tt_coordinates_supercore     * (LM_l * DM_t * RM_r)

    return masked_tucker_coordinates_supercore, masked_tt_coordinates_supercore





def ufv_coordinate_masks_over_stack(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        frame_stack:  Annotated[Sequence[int], Spec(value='C')],
        out_stack:    Annotated[Sequence[int], Spec(value='K+C')],  # the stack of the coordinates the masks are for
) -> Tuple[
    Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+K+C+(nD,)', value='mnD')],
    Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+K+C+(nU,)', value='mnU')],
    Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+K+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+K+C+(rR,)', value='mrR[i+1]')],
]:  # read-only broadcast views
    """The frame's gauge-shifted coordinate masks (:py:func:`ufv_coordinate_masks`) broadcast (constant) over
    an extra leading tangent stack ``K`` -- the masks a ``K``-stack of tangents at one ``C``-stacked frame
    carries. Every op that produces coordinates with a stack wider than the frame's needs this: the
    sampling transposes (``K_new`` = the kept probe/tangent stack), the ambient projection of a
    ``K``-stacked gradient, hence ``transport`` of a ``K``-stacked tangent. Masks on the host give
    numpy arrays, masks on jax give jax arrays."""
    match_types(ufv_coordinate_masks_over_stack, locals())
    return _masks_over_stack(ufv_coordinate_masks(frame_masks), frame_stack, out_stack)


def _masks_over_stack(
        masks:        Annotated[Sequence[NDArray], Spec(tags='bool', len='m', elm_shape='(L[i],)+C+(w[i],)')],
        frame_stack:  Annotated[Sequence[int], Spec(value='C')],
        out_stack:    Annotated[Sequence[int], Spec(value='K+C')],  # the stack of the arrays the masks are for
) -> Annotated[
    Tuple[NDArray, ...], Spec(tags='bool', len='m', elm_shape='(L[i],)+K+C+(w[i],)')
]:  # read-only broadcast views
    """Broadcast a mask family (constant) over an extra leading tangent stack ``K`` -- the shared half of
    :py:func:`ufv_coordinate_masks_over_stack`, for masks that are already gauge-shifted (a geometry's held
    coordinate masks) or that need no shift (a point's ``(down, left)`` pair). ``K = ()`` returns views of the
    same values. Numpy arrays give numpy arrays, and jax arrays give jax arrays."""
    K = tuple(out_stack[:len(out_stack) - len(frame_stack)])
    if tuple(out_stack[len(K):]) != tuple(frame_stack):
        raise ValueError('coordinate stack %s does not end with the frame stack %s' % (tuple(out_stack), tuple(frame_stack)))

    def b(m):  # (len,)+C+(size,) -> (len,)+K+C+(size,)
        return mask_numpy(m).broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]), m.shape[:1] + K + m.shape[1:])

    return tuple(b(m) for m in masks)


def ufv_frame_reverse_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rR,)', value='msL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rL,)', value='msR')],
    ],
    Spec(properties='squashed if frame_masks, prefix masks if frame_masks')
]:  # mmD[i] = mnD[d-1-i], mmU[i] = mnU[d-1-i], msL[i] = mrR[d-i], msR[i] = mrL[d-i]
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_frame_reverse`: the sites and the bonds in the other order, left and
    right exchanged."""
    match_types(ufv_frame_reverse_masks, locals())
    down, up, left, right = frame_masks
    return down[::-1], up[::-1], right[::-1], left[::-1]


def ufv_squash_tails_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        left_boundary:   Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rL,) | C+(rL,)')]] = 'ones',
        right_boundary:  Union[Literal['open', 'ones'], Annotated[NDArray, Spec(shape='(rR,) | C+(rR,)')]] = 'ones',
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='msL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='msR')],
    ],
    Spec(properties='prefix masks if frame_masks')
]:  # msL[0] has the one real slot 0 at a closed left end, and is mrL[0] at an open one; msR[d] likewise
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_squash_tails` with the same boundary arguments: at a closed end slot 0
    alone is real. Of a closing vector only the shape is read."""
    s = match_types(ufv_squash_tails_masks, locals())
    down, up, left, right = frame_masks
    ut3_masking._require_leg_widths('ufv_squash_tails_masks', s['C'], left=(left_boundary, left.shape[-1]), right=(right_boundary, right.shape[-1]))
    if not tt_operations.tt_boundary_is_open(left_boundary):
        left = with_entry(left, 0, prefix_mask(1, left.shape[-1]))
    if not tt_operations.tt_boundary_is_open(right_boundary):
        right = with_entry(right, -1, prefix_mask(1, right.shape[-1]))
    return down, up, left, right


def ufv_segment_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        start:  Optional[int] = None,  # Python slice start (None -> 0; negatives wrap)
        stop:   Optional[int] = None,  # Python slice stop  (None -> d; negatives wrap)
        who:    Optional[str] = None,  # the caller named in an error; None: this function
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(e,)+C+(nD,)',   value='mmD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(e,)+C+(nU,)',   value='mmU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(e+1,)+C+(rL,)', value='msL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(e+1,)+C+(rR,)', value='msR')],
    ],
    Spec(properties='prefix masks if frame_masks')
]:  # e = stop - start; mmD[i] = mnD[start+i], and so mmU, msL, msR
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_segment`: the down and up masks at the sites ``start, ..., stop - 1``, the
    left and right masks at the bonds ``start, ..., stop``."""
    s = match_types(ufv_segment_masks, locals(), who=who)
    down, up, left, right = frame_masks
    sites = ut3_masking._segment_sites(s['d'], start, stop, who or 'ufv_segment_masks')
    i, j = sites.start, sites.stop
    return down[i:j], up[i:j], left[i:j + 1], right[i:j + 1]


def ufv_widened_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        nD:  Optional[int] = None,  # the down width of the result,  at least the present one (None: the present one)
        nU:  Optional[int] = None,  # the up width of the result,    at least the present one (None: the present one)
        rL:  Optional[int] = None,  # the left width of the result,  at least the present one (None: the present one)
        rR:  Optional[int] = None,  # the right width of the result, at least the present one (None: the present one)
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(mD,)',   value='mmD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(mU,)',   value='mmU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(sL,)', value='msL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(sR,)', value='msR')],
    ],
    Spec(properties='squashed if frame_masks, prefix masks if frame_masks')
]:  # mD = nD, mU = nU, sL = rL, sR = rR, the widths that are asked for; the same real slots
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_widened`: the new slots of every edge are not real. The modes have no mask,
    so there is no width ``N`` here.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.backend.algebra.ufv_masking as ufv_masking
    >>> masks = ufv_masking.ufv_make_frame_masks([2, 1], [1, 2], [1, 2, 1], [1, 2, 1], 2, 2, 2, 2)
    >>> down, up, left, right = ufv_masking.ufv_widened_masks(masks, rL=4)
    >>> print(left.astype(int).tolist(), right.shape)
    [[1, 0, 0, 0], [1, 1, 0, 0], [1, 0, 0, 0]] (3, 2)
    """
    match_types(ufv_widened_masks, locals())
    down, up, left, right = frame_masks
    widths = ut3_masking._wider('ufv_widened_masks', nD=(nD, down.shape[-1]), nU=(nU, up.shape[-1]), rL=(rL, left.shape[-1]), rR=(rR, right.shape[-1]))
    xnp = mask_numpy(frame_masks)
    return tuple(xnp.pad(m, ((0, 0),) * (m.ndim - 1) + ((0, width - m.shape[-1]),)) for m, width in zip(frame_masks, widths))


def ufv_concatenate_masks(
        pieces: Sequence[Tuple[NDArray, NDArray, NDArray, NDArray]],  # the frame masks of the pieces, in order, with one stack C and one
                                                                      #   nD, nU, rL, rR; seam masks equal slot by slot
        who:     Optional[str] = None,                                # the caller named in an error; None: this function
) -> Tuple[
    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
]:  # the masks of the joined frame
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_concatenate`.

    The join contracts slot with slot, so at each seam the last left and right masks of one piece must equal the first ones of the
    next, slot by slot; otherwise ``ValueError``. The pieces are stored at one set of widths, or the join is refused;
    :py:func:`ufv_widened_masks` widens them first."""
    who = who or 'ufv_concatenate_masks'
    if len(pieces) < 1:
        raise ValueError('%s needs at least one piece; got none' % who)
    stacks = {match_types(who, **{'pieces[%d]' % k: (m, UNIFORM_FRAME_MASKS)})['C'] for k, m in enumerate(pieces)}
    if len(stacks) > 1:
        raise ValueError('%s: the pieces have different stacks C %s' % (who, sorted(stacks)))
    down, up, left, right = zip(*pieces)
    nD, nU, rL, rR = ([m.shape[-1] for m in family] for family in (down, up, left, right))
    ut3_masking._require_one_width(who, 'ufv_widened_masks, or masks.widened(nD=, nU=, rL=, rR=)', nD=nD, nU=nU, rL=rL, rR=rR)
    xnp = mask_numpy(pieces)
    return (xnp.concatenate(down, axis=0), xnp.concatenate(up, axis=0),
            ut3_masking._join_bond_masks(left, ('left mask', 'left mask'), who),
            ut3_masking._join_bond_masks(right, ('right mask', 'right mask'), who))


def ufv_unstack_masks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
):  # -> nested tuple (shaped like C) of unstacked frame masks
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_unstack`, a tree of the same nesting."""
    s = match_types(ufv_unstack_masks, locals())
    return stacking.unstack(tuple(frame_masks), axes=tuple(range(1, 1 + len(s['C']))))


def ufv_stack_masks(
        masks_tree,  # nested tuples or lists of frame masks, with or without a stack, of one nD, nU, rL, rR
) -> Tuple[
    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
]:
    """The masks of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_stack`; inverse of :py:func:`ufv_unstack_masks`. The elements may have
    different masks, so different ranks."""
    stacking.require_no_empty_branch(masks_tree, 'ufv_stack_masks')
    frame_masks = stacking.stack(masks_tree, tuple(range(1, stacking.tree_depth(masks_tree))))
    match_types('ufv_stack_masks', frame_masks=(frame_masks, UNIFORM_FRAME_MASKS))
    return frame_masks
