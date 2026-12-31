# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames of a uniform T3 at larger ranks, whose new directions can be aligned with a hint such as the gradient of a misfit.

A T3 padded with zeros to larger ranks is the same tensor, and any orthonormal completion of its frame is a frame there. Which one matters for the first step of a
fit at the larger ranks. :py:func:`augmented_base_point` completes the frame at random (Haar), and :py:func:`aligned_augmented_frame` then turns the new directions towards the
hint. The guide is :doc:`/aligned_augmented_frame`. For a fit, :py:func:`t3toolbox.fitting.augmented_start` does all of it. The public names are in :py:mod:`t3toolbox.uniform`."""
import functools as ft
from typing import Annotated, Any, Callable, Collection, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.base.common as common
import t3toolbox.safety as safety
from t3toolbox.backend.algebra.augmented_frames import ALIGN_ALTERNATE, ALIGN_MAX_PASSES, ALIGN_OVERSAMPLED_PASSES, ALIGN_OVERSAMPLING, ALIGN_TOL
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform.tangent_vectors import (UT3BasePointSupercores, UT3FrameMasks, UT3FrameSupercores, UT3TangentSupercores, _given, _orthonormalized,
                                               frame_orthonormalized)
from t3toolbox.uniform.tucker_tensor_train import UT3Masks, UT3Supercores, _given as _given_of_t3
from t3toolbox.uniform.masks import _manifold_ranks

__all__ = ['augmented_base_point', 'base_point_at_augmented_frame', 'tangent_align_augmented', 'aligned_augmented_frame']


def _t3_ranks(
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        who:    str,                                                 # the caller, for the message
        split:  Tuple[Optional[int], Optional[int]] = (None, None),  # count only this many first Tucker and TT slots; None: all
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker', tags='HOST int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt',     tags='HOST int', shape='(d+1,)+C')],
]:
    """The least ranks of a T3 whose frame can hold a frame of these masks, or the old block of one: at each edge the larger of its two ranks. At the frame of a T3
    they are those of the T3."""
    Na, Rb = split
    down, up, left, right = (np.asarray(m)[..., :w].sum(axis=-1) for m, w in zip(common.host_masks(tuple(frame_masks), who), (Na, Na, Rb, Rb)))
    return np.maximum(down, up), np.concatenate([left[:1], np.maximum(left[1:-1], right[1:-1]), right[-1:]])


def augmented_base_point(
        x: Annotated[
            UT3Supercores,
            Spec(point='X', properties='tied if sharing'),
            Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])'),
            Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])'),
            Spec(name='shape',            value='(N[0],...,N[d-1])')
        ],  # rank 0: the zero tensor. Limitation: with a stack, in every element or in none
        masks:         Union[Annotated[UT3Masks, Spec(limitations='squashed')], None],  # x's; required; None: every slot is real
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],         # target: per mode, or (d,)+C
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],       # target: per bond, or (d+1,)+C. Limitation: 1 at both ends

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
        seed:     int = ZERO_FRAME_SEED,                                # the keyed seed streams of the completions

        tucker_block:  Optional[int] = None,  # the width of the new block of every down and up slot; None: min(x.n, N)
        tt_block:      Optional[int] = None,  # that of every left and right slot;                    None: x.r
) -> Tuple[
    Annotated[
        UT3BasePointSupercores,
        Spec(point='X', properties='orthonormal frame, tied if sharing'),
        Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
        Spec(name='centers.Vc',                  shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])'),
        Spec(name='centers.Hc',                  shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')
    ],
    Tuple[int, int],  # split (Na, Rb), for tangent_align_augmented
]:
    """``x`` at larger ranks, with its own frame completed at random, the masks of that frame, and how its slots are split.

    Every rank slot is ``[old block | new block]``: the frame of ``x``, then the completion, each with its own real slots. The centers are those of ``x`` in the old
    blocks and zero elsewhere, so the tensor is the same. The completion is Haar-distributed, from a fixed ``seed``. The elements of a stack get their new directions
    from one shared random stream, so these are not independent draws. ``split`` is the width ``(Na, Rb)`` of the old block at Tucker
    and at TT slots.

    The new blocks are as wide as the old ones, whatever the ranks, unless ``tucker_block`` or ``tt_block`` says otherwise. A store that gains more slots than its
    block is wide raises ``ValueError``; give a larger block, or widen ``x`` and its masks first. Ranks that no manifold has are lowered to the nearest, with a warning, but
    not below those of ``x``, which need not be minimal. The masks must not be traced.

    Limitations: the boundary legs have size 1, those of ``x`` and the target's; and a stack does not mix zero tensors stored with a rank 0 and others.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
    >>> p, masks, split = ut3.augmented_base_point(x, x_masks, (3, 4, 3), (1, 3, 3, 1))
    >>> print(split, masks.down_mask.sum(axis=-1), ut3.frame_is_orthogonal(p.frame, masks))
    (2, 2) [3 4 3] True
    >>> y, y_masks = ut3.base_point_to_ut3(p, masks)
    >>> print(np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(augmented_base_point, locals())
    safety.check_numerical_properties(augmented_base_point, locals(), sharing=sharing)
    old = common.host_masks(_given_of_t3(x, masks).data, 'augmented_base_point')
    C, legs = x.stack_shape, (old[1][0], old[1][-1])
    zero = np.any(old[0].sum(axis=-1) == 0, axis=0) | np.any(old[1][1:-1].sum(axis=-1) == 0, axis=0)
    if np.any(zero) and not np.all(zero):
        raise ValueError('augmented_base_point: the stack mixes zero tensors (a rank 0) and others; augment the elements separately')
    if np.any(zero):
        (frame, frame_masks), centers, center_masks = uniform_augmented_frames.ufv_empty_frame(x.shape, x.N, C, x.contains_jax, legs), None, None
    else:
        if not np.all(np.sum(legs, axis=-1)):
            raise ValueError('augmented_base_point: a boundary leg of x has rank 0, and its other ranks are not 0. A limitation: the boundary legs have size 1')
        frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(x.supercores, x.shape, old)
        center_masks = ufv_masking.ufv_coordinate_masks(frame_masks)
    tucker_ranks, tt_ranks = _manifold_ranks(x.shape, tucker_ranks, tt_ranks, C, sharing, 'augmented_base_point',
                                             _t3_ranks(frame_masks, 'augmented_base_point'))
    nD, _, rL, _ = ufv_masking.ufv_frame_widths(x.N, x.n, x.r)                       # those of x's frame; the zero tensor's is empty
    frame, frame_masks, split = uniform_augmented_frames.ufv_augmented_frame(
        frame, x.shape, frame_masks, tucker_ranks, tt_ranks, sharing=sharing, seed=seed,
        tucker_block=nD if tucker_block is None else tucker_block, tt_block=rL if tt_block is None else tt_block,
        who='augmented_base_point')
    centers = uniform_augmented_frames.ufv_augmented_centers(centers, frame, x.shape, center_masks, frame_masks)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, x.shape), centers), UT3FrameMasks(*frame_masks), split


def base_point_at_augmented_frame(
        p: Annotated[
            UT3BasePointSupercores,
            Spec(point='X'),
            Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(old_nD, old_N)',          real='(mold_nD[i], N[i])'),
            Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])'),
            Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])'),
            Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])'),
            Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
            Spec(name='centers.Vc',                  shape='(d,)+C+(old_nU, old_N)',          real='(mold_nU[i], N[i])'),
            Spec(name='centers.Hc',                  shape='(d,)+C+(old_rL, old_nD, old_rR)', real='(mold_rL[i], mold_nD[i], mold_rR[i+1])')
        ],
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],  # holds the frame of p in the first real slots of every store
        p_masks: Union[
            Annotated[
                UT3FrameMasks,
                Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)',   value='mold_nD'),
                Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)',   value='mold_nU'),
                Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)', value='mold_rL'),
                Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)', value='mold_rR')
            ],
            None,
        ],  # those of p's frame; required; None: every slot is real
        masks: Union[UT3FrameMasks, None],  # those of frame; required; None: every slot is real
) -> Annotated[UT3BasePointSupercores, Spec(point='X', frame='F', properties='orthonormal frame if frame')]:  # its masks are masks
    """The point ``p`` at an augmented frame of its own, such as :py:func:`aligned_augmented_frame` gives from an orthonormal frame of ``p``: the same tensor, its centers
    padded with zeros. Its masks are those of ``frame``.

    That ``frame`` holds the frame of ``p`` is not checked. A store with fewer real slots than that of ``p``, or a boundary leg with other real slots, raises
    ``ValueError``."""
    match_types(base_point_at_augmented_frame, locals())
    centers = uniform_augmented_frames.ufv_augmented_centers(p.centers, frame.supercores, frame.shape,
                                                             ufv_masking.ufv_coordinate_masks(_given(p.frame, p_masks).data), _given(frame, masks).data)
    return UT3BasePointSupercores(frame, centers)


def tangent_align_augmented(
        v:      Annotated[UT3TangentSupercores, Spec(properties='tied if sharing', limitations='K=()')],  # tied: of its frame only, one down core for a group
        masks:  Union[Annotated[UT3FrameMasks, Spec(limitations='squashed')], None],                      # the frame's; required; None: every slot is real
        split:  Tuple[int, int],  # the pair Na, Rb that augmented_base_point returns

        tucker_ranks:  Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d')]] = None,    # output: per mode, or (d,)+C;   None: the present ones
        tt_ranks:      Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]] = None,  # output: per bond, or (d+1,)+C; None: the present ones

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
        update:   Collection[str] = ('D', 'U', 'L', 'R'),               # as T3Tangent.align_augmented
) -> Tuple[
    Annotated[
        UT3FrameSupercores,
        Spec(properties='orthonormal frame, tied if sharing'),
        Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnew_nD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],
    Annotated[
        UT3FrameMasks,
        Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnew_nD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnew_nU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mnew_rL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mnew_rR')
    ],
    Annotated[NDArray, Spec(name='movement', shape='C')],
]:
    """One alignment step: the frame of ``v`` with its new blocks turned towards the directions that ``v`` has there, its masks, and how far they moved.

    The frame is one of :py:func:`augmented_base_point`, whose ``split`` says where the old blocks end, or another in which the old vectors of each core have no part in the
    new slots beside them (not checked).

    It need not be orthonormal, nor its vectors independent: the step first takes ``v`` to an orthonormal frame, as :py:func:`tangent_orthonormalized` does, and the new frame
    is orthonormal. The space of the old
    blocks, which are a frame of their own, is contained in the space of the new frame, and an orthonormal old block stays as it is, up to rounding.

    Neither the frame nor its old blocks need have the ranks of the frame of a T3. Limitation: the boundary legs have size 1. Under it the two end cores, ``left[d-1]`` and
    ``right[0]``, come out as those of the old blocks, as unit vectors, and what they had in the new slots is not kept: they enter no tangent, so ``v`` has no better direction for them.

    Lower output ranks change the masks only. What a step does is explained at
    :py:meth:`T3Tangent.align_augmented <t3toolbox.tangent_vectors.T3Tangent.align_augmented>`. The masks must not be traced.

    ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors are tied (:doc:`/sharing`). The down cores of ``v.frame`` must then be equal within
    each group, which is checked in safe mode.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
    >>> hint, hint_masks = ut3.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1))
    >>> p, masks, split = ut3.augmented_base_point(x, x_masks, (3, 4, 3), (1, 3, 3, 1))
    >>> v = ut3.MANIFOLD.project_ambient(p.frame, hint, masks, hint_masks)
    >>> frame, new_masks, movement = ut3.tangent_align_augmented(v, masks, split)
    >>> w = ut3.MANIFOLD.project_ambient(frame, hint, new_masks, hint_masks)
    >>> print(movement > 0, ut3.MANIFOLD.norm(w, new_masks) > ut3.MANIFOLD.norm(v, masks))       # it captures more of the hint
    True True
    """
    match_types(tangent_align_augmented, locals())
    if sharing is not None:                                     # of a tangent the property is about more: its coordinates too
        safety._require_tied(v.frame, sharing, 'tangent_align_augmented', 'the frame of v', _given(v.frame, masks).data)
    v, masks = _orthonormalized(v, masks, split)
    frame = v.frame
    if tucker_ranks is not None and tt_ranks is not None:
        tucker_ranks, tt_ranks = _manifold_ranks(v.shape, tucker_ranks, tt_ranks, frame.stack_shape, sharing, 'tangent_align_augmented',
                                                 _t3_ranks(masks.data, 'tangent_align_augmented', split))
    stores, new_masks, movement = uniform_augmented_frames.utv_align_augmented_frame(
        frame.supercores, v.coordinates, v.shape, masks.data, split, tucker_ranks, tt_ranks, sharing=sharing, update=update)
    return UT3FrameSupercores(*stores, v.shape), UT3FrameMasks(*new_masks), movement


@ft.lru_cache(maxsize=None)     # one function per projection: the compiled loop's key holds it
def _projection_on_data(
        project: Callable,  # project(frame, masks, hint) -> a UT3TangentSupercores at frame
) -> Callable:  # (frame, hint, shape, frame_masks) -> the tangent's coordinates
    """A projection on frontend objects as the backend loop calls it, on raw data."""
    return lambda frame, hint, shape, frame_masks: project(UT3FrameSupercores(*frame, shape), UT3FrameMasks(*frame_masks), hint).coordinates


def aligned_augmented_frame(
        old_frame: Annotated[
            UT3FrameSupercores,
            Spec(properties='tied if sharing'),
            Spec(name='down_tucker_supercore', shape='(d,)+(old_nD, N)',              real='(mold_nD[i], N[i])'),
            Spec(name='up_tt_supercore',       shape='(d,)+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])'),
            Spec(name='left_tt_supercore',     shape='(d,)+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])'),
            Spec(name='right_tt_supercore',    shape='(d,)+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])'),
            Spec(name='shape',                 value='(N[0],...,N[d-1])')
        ],  # of the old point, orthonormal or not. It may have any ranks. Limitations: no stack, and boundary legs of size 1
        old_masks: Union[
            Annotated[
                UT3FrameMasks,
                Spec(name='down_mask',        tags='bool', shape='(d,)+(old_nD,)',   value='mold_nD'),
                Spec(name='up_mask',          tags='bool', shape='(d,)+(old_nU,)',   value='mold_nU'),
                Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(old_rL,)', value='mold_rL'),
                Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(old_rR,)', value='mold_rR')
            ],
            None,
        ],  # its masks; required; None: every slot is real
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1
        hint:          Any,                                                        # opaque: handed to `project` unread
        project:       Callable,                                                   # project(frame, masks, hint) -> a UT3TangentSupercores at frame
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
        UT3FrameSupercores,
        Spec(properties='orthonormal frame, tied if sharing'),
        Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])'),
        Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])'),
        Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])'),
        Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])'),
        Spec(name='shape',                 value='(N[0],...,N[d-1])')
    ],  # the aligned frame at level_widths
    Annotated[
        UT3FrameMasks,
        Spec(properties='prefix masks'),
        Spec(name='down_mask',        tags='bool', shape='(d,)+(nD,)',   value='mnD'),
        Spec(name='up_mask',          tags='bool', shape='(d,)+(nU,)',   value='mnU'),
        Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(rL,)', value='mrL'),
        Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(rR,)', value='mrR')
    ],
    Annotated[NDArray, Spec(name='movements', shape='(passes,)')],  # the movement of each pass
]:
    """An orthonormal frame at larger ranks whose space contains that of the old frame and whose new directions are aligned with a hint, its masks, and how far each
    pass moved it.

    The space of a frame is that of the tensors of its tangents (:doc:`/tangent_space_dimension`): every tangent at the old frame is a tangent at the new one. In the
    first real slots of the new frame is :py:func:`frame_orthonormalized` of the old one, which is the old frame itself, up to rounding, if that is orthonormal.

    It starts from the random completion of :py:func:`augmented_base_point` and takes steps like :py:func:`tangent_align_augmented`, each with the projection of the hint onto the
    tangent space at its own frame, until a pass moves less than ``tol`` or ``max_passes`` are done. ``max_passes=0`` gives the random completion. The method, the
    options and what can be said of the result are explained at :py:func:`t3toolbox.tangent_vectors.fv_aligned_augmented_frame`, the ragged function, and in the guide,
    :doc:`/aligned_augmented_frame`.

    ``old_frame`` may have any ranks, with the left and the right ones different, or the up and the down ones. The result has the ranks of the frame of a T3 of the target
    ranks ``n, r``, and each of them must be at least the old one there, after those above :py:func:`frame_orthonormal_ranks` are lowered; ``ValueError`` otherwise. So ``n[i]`` is at
    least the old down and up ranks, ``r[k]`` at least the old left and right ones, and the product of ``n[0], ..., n[k-1]`` at least ``r[k]``'s old right one. Limitation: the
    boundary legs have size 1.

    ``level_widths`` are the padded widths of the result, those of the frame of a T3 padded to ``n`` and ``r``: ``ufv_frame_widths(x.N, n, r)``
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths`). The target ranks must fit them. In the result the real slots are the first ones, but on the
    boundary legs, which keep theirs. The old point at the new frame is :py:func:`base_point_at_augmented_frame`, given the point at an orthonormal frame, as
    ``MANIFOLD.base_point`` and :py:func:`base_point_orthonormalized` make it.

    ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors are tied (:doc:`/sharing`). The down cores of ``old_frame`` must then be equal
    within each group, which is checked in safe mode.

    With ``use_jit=True`` the loop is one compiled program, for every set of ranks at the same widths. ``project`` must then be traceable, its masks traced, and the
    same function object from call to call, since a new one compiles again.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
    >>> hint = ut3.randn((5, 6, 5), (5, 6, 5), (1, 5, 5, 1))                                 # a T3 and its masks
    >>> def project(frame, masks, hint):
    ...     return ut3.MANIFOLD.project_ambient(frame, hint[0], masks, hint[1])
    >>> old, old_masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> captured = {}
    >>> for passes in (0, 10):
    ...     frame, masks, _ = ut3.aligned_augmented_frame(old.frame, old_masks, (3, 4, 3), (1, 3, 3, 1), hint, project,
    ...                                                   ufv_frame_widths(x.N, 4, 3), max_passes=passes)
    ...     captured[passes] = ut3.MANIFOLD.norm(project(frame, masks, hint), masks)
    >>> print(captured[10] > captured[0])
    True
    >>> p = ut3.base_point_at_augmented_frame(old, frame, old_masks, masks)
    >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(aligned_augmented_frame, locals())
    safety.check_numerical_properties(aligned_augmented_frame, locals())
    shape, old = old_frame.shape, _given(old_frame, old_masks).data
    if use_jit:                                                 # on the host: its small steps would each be compiled
        old_frame, old = old_frame.to_numpy(), common.host_masks(old, 'aligned_augmented_frame', 'old_masks')
    old_frame, old_masks = frame_orthonormalized(old_frame, UT3FrameMasks(*old))
    old = old_masks.data
    tucker_ranks, tt_ranks = _manifold_ranks(shape, tucker_ranks, tt_ranks, (), sharing, 'aligned_augmented_frame',
                                             _t3_ranks(old, 'aligned_augmented_frame'))
    if use_jit and common.jax_available:
        old = common.tree_to_jax(old)
    stores, masks, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(
        old_frame.supercores, shape, old, tucker_ranks, tt_ranks, hint, _projection_on_data(project), level_widths, sharing=sharing,
        oversampling=oversampling, oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol,
        alternate=alternate, seed=seed, use_jit=use_jit)
    return UT3FrameSupercores(*stores, shape), UT3FrameMasks(*masks), movements
