# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames of a uniform T3 at larger ranks, whose new directions can be aligned with a hint such as the gradient of a misfit.

A T3 padded with zeros to larger ranks is the same tensor, and any orthonormal completion of its frame is a frame there. Which one matters for the first step of a
fit at the larger ranks. :py:func:`augmented_base_point` completes the frame at random (Haar), and :py:func:`aligned_augmented_frame` then turns the new directions towards the
hint. The guide is :doc:`/aligned_augmented_frame`. For a fit, :py:func:`t3toolbox.fitting.augmented_start` does all of it. The public names are in :py:mod:`t3toolbox.uniform`."""
import functools as ft
from typing import Annotated, Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
import t3toolbox.backend.base.common as common
import t3toolbox.safety as safety
from t3toolbox.backend.algebra.uniform_augmented_frames import ALIGN_MAX_PASSES, ALIGN_OVERSAMPLED_PASSES, ALIGN_OVERSAMPLING, ALIGN_TOL
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.base.common import NDArray
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.uniform.tangent_vectors import UT3BasePointSupercores, UT3CotangentSupercores, UT3FrameMasks, UT3FrameSupercores, _given
from t3toolbox.uniform.tucker_tensor_train import UT3Masks, UT3Supercores, _given as _given_of_t3
from t3toolbox.uniform.masks import _manifold_ranks

__all__ = ['augmented_base_point', 'base_point_at_augmented_frame', 'aligned_augmented_frame']


def _ranks_of(
        frame_masks: Tuple[NDArray, NDArray, NDArray, NDArray],
        who: str,  # the caller, for the message
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:  # down, up, left, right
    """The ranks that the masks of a frame say, on the host."""
    return tuple(np.asarray(m).sum(axis=-1) for m in common.host_masks(tuple(frame_masks), who))


def _t3_ranks(
        down:   Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')],
        up:     Annotated[NDArray, Spec(tags='HOST int', shape='(d,)+C')],
        left:   Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')],
        right:  Annotated[NDArray, Spec(tags='HOST int', shape='(d+1,)+C')],
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker', tags='HOST int', shape='(d,)+C')],
    Annotated[NDArray, Spec(name='tt',     tags='HOST int', shape='(d+1,)+C')],
]:
    """The least ranks of a T3 whose frame can hold a frame of these ranks: at each edge the larger of its two. At the frame of a T3 they are those of the T3."""
    return np.maximum(down, up), np.concatenate([left[:1], np.maximum(left[1:-1], right[1:-1]), right[-1:]])


def _frame_ranks(
        shape:         Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],
        C:             Tuple[int, ...],
        who:           str,
) -> Tuple[NDArray, NDArray, NDArray, NDArray]:  # down, up, left, right
    """The ranks of the frame of a T3 of these ranks, for each element of the stack."""
    n, r = (np.asarray(k) for k in (tucker_ranks, tt_ranks))
    n, r = (np.broadcast_to(k.reshape(k.shape + (1,) * (1 + len(C) - k.ndim)), k.shape[:1] + C) for k in (n, r))
    if np.any(r[[0, -1]] != 1):
        raise ValueError('%s: the first and the last of the target TT ranks are not 1. The boundary legs have size 1, a limitation' % who)
    return ranks.compute_orthogonal_representation_ranks(shape, n, r)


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
        level_widths:  Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],  # the padded widths nD, nU, rL, rR of the result

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared
        seed:     int = ZERO_FRAME_SEED,                                # the keyed seed streams of the completions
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
]:
    """``x`` at larger ranks, with its own frame completed at random, and the masks of that frame.

    The vectors of the frame of ``x`` stay in their slots, and the new ones follow the last real slot of each edge. The centers are those of ``x``, padded with zeros, so
    the tensor is the same. The new vectors are Haar-distributed, from a fixed ``seed``.

    ``level_widths`` are the padded widths of the result, those of the frame of a T3 padded to ``n`` and ``r``: ``ufv_frame_widths(x.N, n, r)``
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths`). If an edge has no room for its new slots after the last real one, ``ValueError`` says what width it needs.
    Ranks that no manifold has are lowered to the nearest, with a warning, but not below those of ``x``, which need not be minimal. The masks must not be traced.

    Limitations: the boundary legs have size 1, those of ``x`` and the target's; and a stack does not mix zero tensors stored with a rank 0 and others.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((5, 6, 5), (2, 2, 2), (1, 2, 2, 1))
    >>> p, masks = ut3.augmented_base_point(x, x_masks, (3, 4, 3), (1, 3, 3, 1), ufv_frame_widths(x.N, 4, 3))
    >>> print(masks.down_mask.sum(axis=-1), ut3.frame_is_orthogonal(p.frame, masks))
    [3 4 3] True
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
        frame, frame_masks = uniform_augmented_frames.ufv_empty_frame(x.shape, x.N, C, *legs, use_jax=x.contains_jax)
        xnp, _, _ = common.get_backend(True, x.contains_jax)
        centers = tuple(xnp.zeros(widths, dtype=x.tt_supercore.dtype) for widths in ufv_operations.ufv_coordinate_shapes(frame))
    else:
        if not np.all(np.sum(legs, axis=-1)):
            raise ValueError('augmented_base_point: a boundary leg of x has rank 0, and its other ranks are not 0. A limitation: the boundary legs have size 1')
        frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(x.supercores, x.shape, old)
    tucker_ranks, tt_ranks = _manifold_ranks(x.shape, tucker_ranks, tt_ranks, C, sharing, 'augmented_base_point',
                                             _t3_ranks(*_ranks_of(frame_masks, 'augmented_base_point')))
    new_masks = uniform_augmented_frames.ufv_augment_masks(x.shape, frame_masks, *_frame_ranks(x.shape, tucker_ranks, tt_ranks, C, 'augmented_base_point'), *level_widths)
    frame, _, _ = uniform_augmented_frames.ufv_augment_frame(frame, x.shape, frame_masks, new_masks, sharing, seed)           # no messages: the legs have size 1
    centers = uniform_augmented_frames.ufv_augmented_centers(centers, x.shape, frame_masks, *level_widths)
    return UT3BasePointSupercores(UT3FrameSupercores(*frame, x.shape), centers), UT3FrameMasks(*new_masks)


def base_point_at_augmented_frame(
        p: Annotated[
            UT3BasePointSupercores,
            Spec(point='X'),
            Spec(name='frame.down_tucker_supercore', shape='(d,)+C+(old_nD, N)',          real='(mold_nD[i], N[i])'),
            Spec(name='frame.up_tt_supercore',       shape='(d,)+C+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])'),
            Spec(name='frame.left_tt_supercore',     shape='(d,)+C+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])'),
            Spec(name='frame.right_tt_supercore',    shape='(d,)+C+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])'),
            Spec(name='frame.shape',                 value='(N[0],...,N[d-1])'),
            Spec(name='centers.Vc',                  shape='(d,)+C+(old_nU, N)',          real='(mold_nU[i], N[i])'),
            Spec(name='centers.Hc',                  shape='(d,)+C+(old_rL, old_nD, old_rR)', real='(mold_rL[i], mold_nD[i], mold_rR[i+1])')
        ],
        frame: Annotated[UT3FrameSupercores, Spec(frame='F')],  # holds the frame of p in the slots where it is in p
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

    The masks must contain those of ``p``, and ``ValueError`` is raised if they do not. That ``frame`` holds the vectors of ``p`` there is not checked."""
    match_types(base_point_at_augmented_frame, locals())
    old, new = _given(p.frame, p_masks).data, _given(frame, masks).data
    uniform_augmented_frames._require_growing_masks('base_point_at_augmented_frame', p.shape, None, orthonormal=False, p_masks=old, masks=new)
    return UT3BasePointSupercores(frame, uniform_augmented_frames.ufv_augmented_centers(p.centers, p.shape, old, *(m.shape[-1] for m in new)))


@ft.lru_cache(maxsize=None)     # one function for each, which the compiled iteration is kept for
def _values_on_data(
        hint_values: Callable,  # hint_values(frame, masks, hint) -> a UT3CotangentSupercores at frame
) -> Callable:  # (frame, hint, shape, frame_masks) -> the covector's coordinates, and nothing beyond the ends
    """``hint_values`` on frontend objects as the backend calls it, on raw data."""
    def on_data(frame, hint, shape, frame_masks):
        g = hint_values(UT3FrameSupercores(*frame, shape), UT3FrameMasks(*frame_masks), hint)
        if not isinstance(g, UT3CotangentSupercores):
            raise TypeError('aligned_augmented_frame: hint_values returned a %s. The hint is a covector: return a UT3CotangentSupercores, such as the transpose of a sampling map '
                            'gives, and not the vector that represents it' % type(g).__name__)
        return g.coordinates, (None, None)
    return on_data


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
        hint:          Any,                                                        # opaque: handed to `hint_values` unread
        hint_values:   Callable,                                                   # hint_values(frame, masks, hint) -> a UT3CotangentSupercores at frame: the hint there
        level_widths:  Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],

        sharing: Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a hashable group label per mode; None = unshared

        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                       # the whole loop as one jax.jit; hint_values must be traceable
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

    The hint is a covector, such as the gradient of a misfit, and ``hint_values(frame, masks, hint)`` is that covector at a frame: what the transpose of a sampling map
    returns there, like :py:func:`tangent_apply_transpose`. It is called once in each pass, at the frame of that pass, and has to stand for one linear function of tensors at all
    of them. If the hint is a tensor ``z``, the covector is ``v -> <v, z>``: :py:func:`ambient_to_cotangent` at that frame. A tangent vector is not a covector, and its coordinates do not become
    one by being put into a :py:class:`UT3CotangentSupercores`.

    The new vectors start at random, as in :py:func:`augmented_base_point`, and ``max_passes=0`` leaves them so. Any other ``max_passes`` has to be above ``oversampled_passes``. The
    method, the options and what can be said of the result are explained in the guide, :doc:`/aligned_augmented_frame`.

    ``old_frame`` may have any ranks, with the left and the right ones different, or the up and the down ones. The result has the ranks of the frame of a T3 of the target
    ranks ``n, r``, and each of them must be at least the old one there, after those above :py:func:`frame_orthonormal_ranks` are lowered; ``ValueError`` otherwise. So ``n[i]`` is at
    least the old down and up ranks, ``r[k]`` at least the old left and right ones, and the product of ``n[0], ..., n[k-1]`` at least ``r[k]``'s old right one. Limitation: the
    boundary legs have size 1.

    ``level_widths`` are the padded widths of the result, those of the frame of a T3 padded to ``n`` and ``r``: ``ufv_frame_widths(x.N, n, r)``
    (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_frame_widths`). The old vectors stay in their slots, and the new ones follow the last real slot of each edge, where there
    has to be room for them. The old point at the new frame is :py:func:`base_point_at_augmented_frame`, given the point at an orthonormal frame, as
    ``MANIFOLD.base_point`` and :py:func:`base_point_orthonormalized` make it.

    ``sharing`` gives a label for each mode, the same one for modes whose Tucker factors are tied (:doc:`/sharing`). The down cores of ``old_frame`` must then be equal
    within each group, which is checked in safe mode. A fit with tied factors moves in the tied directions alone, and the gradient that matters there is not that of ``hint_values``
    above: :py:func:`t3toolbox.fitting.augmented_start` restricts it to them.

    With ``use_jit=True`` the loop is one compiled program, for every set of ranks at the same widths. ``hint_values`` must then be traceable, its masks traced, and the
    same function object from call to call, since a new one compiles again.

    Examples
    --------
    The hint is a sum of 20 samples, ``h(x) = sum_s c[s] x(w0[s], w1[s], w2[s])``. The size of a covector on the space of a frame is the norm of the vector that represents it:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
    >>> np.random.seed(0)
    >>> x, x_masks = ut3.randn((8, 8, 8), (2, 2, 2), (1, 2, 2, 1))
    >>> ww, c = np.random.randn(3, 20, 8), 0.7 ** np.arange(20)
    >>> def hint_values(frame, masks, hint):
    ...     ww, c = hint
    ...     return ut3.tangent_apply_transpose(frame, ut3.PackedVectors(ww, frame.shape), c, masks)
    >>> old, old_masks = ut3.MANIFOLD.base_point(x, x_masks)
    >>> size = {}
    >>> for passes in (0, 9):
    ...     frame, masks, _ = ut3.aligned_augmented_frame(old.frame, old_masks, (4, 4, 4), (1, 4, 4, 1), (ww, c), hint_values,
    ...                                                   ufv_frame_widths(x.N, 4, 4), max_passes=passes)
    ...     size[passes] = ut3.MANIFOLD.norm(ut3.MANIFOLD.riesz(hint_values(frame, masks, (ww, c)), masks), masks)
    >>> print(size[9] > 1.5 * size[0])
    True
    >>> p = ut3.base_point_at_augmented_frame(old, frame, old_masks, masks)
    >>> print(np.allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(x, x_masks)))
    True
    """
    match_types(aligned_augmented_frame, locals())
    safety.check_numerical_properties(aligned_augmented_frame, locals())
    shape, old = old_frame.shape, _given(old_frame, old_masks).data
    old_ranks = ranks.compute_orthonormal_frame_ranks(shape, *_ranks_of(old, 'aligned_augmented_frame'))
    tucker_ranks, tt_ranks = _manifold_ranks(shape, tucker_ranks, tt_ranks, (), sharing, 'aligned_augmented_frame', _t3_ranks(*old_ranks))
    stores, masks, _, _, movements = uniform_augmented_frames.ufv_aligned_augmented_frame(                            # no messages: the legs have size 1
        old_frame.supercores, shape, old, *_frame_ranks(shape, tucker_ranks, tt_ranks, (), 'aligned_augmented_frame'), *level_widths, hint, _values_on_data(hint_values),
        sharing=sharing, oversampling=oversampling, oversampled_passes=oversampled_passes, max_passes=max_passes, tol=tol, seed=seed, use_jit=use_jit)
    movements = movements[:int(np.sum(~np.isnan(np.asarray(movements))))]                                             # nan: a pass that was not needed
    return UT3FrameSupercores(*stores, shape), UT3FrameMasks(*masks), movements
