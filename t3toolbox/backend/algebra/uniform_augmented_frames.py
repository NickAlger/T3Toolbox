# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Frames of larger ranks that contain a given one, on uniform frame data: supercores, and masks that say which slots are real.

- :py:func:`ufv_empty_frame`: the frame with no vectors, at the zero tensor.
- :py:func:`ufv_augment_masks`: masks of larger ranks, which say where the new vectors go.
- :py:func:`ufv_augment_frame`: a frame with random new vectors beside the old ones.
- :py:func:`ufv_augmented_centers`: the centers of the old point at such a frame.
- :py:func:`ufv_oversample_masks`, :py:func:`ufv_align_frame`: the new vectors turned towards a hint, such as the gradient of a misfit.
- :py:func:`ufv_aligned_augmented_frame`: all of it in one call.

The guide is :doc:`/aligned_augmented_frame`.

The old vectors stay in their slots, and new ones go into slots that were free, so the new masks contain the old ones::

    old mask    1 1 . 1 . . .
    new mask    1 1 . 1 * * .

The alignment is a fixed-point iteration whose step is ``_align_step``. It has two passes over the chain: the far sides (``_far_sides``) and the new vectors
(``_align_core``, ``_align_leaves``). Every pass of the iteration has the same shapes, and the cut to the target ranks only changes masks, so the whole is one ``while`` loop.
"""
from typing import Annotated, Any, Callable, Optional, Sequence, Tuple, Union

import numpy as np

import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.ufv_operations import _pad_trailing
from t3toolbox.backend.base.contractions import contract
from t3toolbox.backend.base.common import (NDArray, StaticSkeleton, get_backend, host_masks, is_traced, jax_or_warn, jitted, partition_static, prefix_mask, rebuild_static,
                                           require_nonnegative, require_pads_cover, tree_contains_jax, tree_to_jax, tree_to_numpy, xwhile)
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'ALIGN_OVERSAMPLING',
    'ALIGN_OVERSAMPLED_PASSES',
    'ALIGN_MAX_PASSES',
    'ALIGN_TOL',
    'ufv_empty_frame',
    'ufv_augment_masks',
    'ufv_augment_frame',
    'ufv_augmented_centers',
    'ufv_oversample_masks',
    'ufv_align_frame',
    'ufv_aligned_augmented_frame',
]

ALIGN_OVERSAMPLING = 5              # the defaults of the alignment, named once
ALIGN_OVERSAMPLED_PASSES = 8
ALIGN_MAX_PASSES = 9
ALIGN_TOL = 0.05

_TOO_LOW = 'The new frame contains the old one. The frame of a point with more rank than its tensor needs can be made smaller first, by ut3svd of the point.'


def _require_growing_masks(
        who:      str,                                                 # the caller, for the message
        shape:    Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],
        orthonormal: bool = True,                                      # whether the ranks have to be those of an orthonormal frame
        **masks:  Tuple[NDArray, NDArray, NDArray, NDArray],           # by name, from the smallest: down, up, left, right of each
) -> None:
    """Raise ``ValueError`` unless each of these masks contains the one before, all but the first have ranks that an orthonormal frame can have, and tied modes have the same
    down masks. Traced masks are not checked."""
    if is_traced(tuple(masks.values())):
        return
    masks = {name: tuple(np.asarray(m) for m in four) for name, four in masks.items()}
    names = list(masks)
    for smaller, larger in zip(names, names[1:]):
        for store, a, b in zip(('down', 'up', 'left', 'right'), masks[smaller], masks[larger]):
            if b.shape[-1] < a.shape[-1] or np.any(a & ~b[..., :a.shape[-1]]):
                raise ValueError('%s: the %s masks of %s do not contain those of %s' % (who, store, larger, smaller))
        counts = tuple(m.sum(axis=-1) for m in masks[larger])
        for store, count, possible in zip(('down', 'up', 'left', 'right'), counts, ranks.compute_orthonormal_frame_ranks(shape, *counts)):
            if orthonormal and np.any(count > possible):
                raise ValueError('%s: no orthonormal frame has the %s ranks of %s, %s: at most %s' % (who, store, larger, count.tolist(), possible.tolist()))
    if sharing is not None:
        for group in sharing_module.validate_sharing(sharing, shape, who):
            for name, (down, *_) in masks.items():
                if np.any(down[list(group)] != down[group[0]]):
                    raise ValueError('%s: modes %s share a factor, and the down masks of %s differ there' % (who, group, name))


def ufv_empty_frame(
        shape:        Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        N:            int,                                                                         # the padded mode size
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
        left_leg:     Optional[Annotated[NDArray, Spec(tags='bool', shape='C+(rL,)')]] = None,     # the real slots of the leg left[0];  None: one slot, real
        right_leg:    Optional[Annotated[NDArray, Spec(tags='bool', shape='C+(rR,)')]] = None,     # the real slots of the leg right[d]; None: one slot, real
        use_jax:      bool = False,
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(0, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, 0, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, 0, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, 0, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(0,)',    value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(0,)',    value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ],  # real on the legs left[0] and right[d] only
]:
    """The frame with no vectors, at the zero tensor, and its masks. To get a frame of some ranks at the zero tensor, augment it (:py:func:`ufv_augment_frame`)."""
    s = match_types(ufv_empty_frame, locals())
    require_pads_cover([('N', N, shape)], who='ufv_empty_frame')
    xnp, _, _ = get_backend(True, use_jax)
    d, C = s['d'], s['C']
    left_leg, right_leg = (np.ones(C + (1,), dtype=bool) if leg is None else np.asarray(leg) for leg in (left_leg, right_leg))
    rL, rR = left_leg.shape[-1], right_leg.shape[-1]

    frame = tuple(xnp.zeros((d,) + C + widths) for widths in ((0, N), (rL, 0, rR), (rL, 0, rL), (rR, 0, rR)))
    no_slots = np.zeros((d,) + C + (0,), dtype=bool)
    left_mask  = np.concatenate([left_leg[None], np.zeros((d,) + C + (rL,), dtype=bool)])
    right_mask = np.concatenate([np.zeros((d,) + C + (rR,), dtype=bool), right_leg[None]])
    return frame, (no_slots, no_slots, left_mask, right_mask)


def ufv_augment_masks(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)')],
        ],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(mD[0],...,mD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],  # of the result, old vectors included: a rank per edge, or per edge and stack element. Lowered where no orthonormal frame has them
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(mU[0],...,mU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(qL[0],...,qL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(qR[0],...,qR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        nD:  int,  # the padded widths of the result, at least those of old_masks
        nU:  int,
        rL:  int,
        rR:  int,
) -> Tuple[
    Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)')],
    Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)')],
    Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)')],
    Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)')],
]:  # old_masks, and on every edge the new slots right after the last real one
    """Masks of larger ranks that contain the old ones: where the new vectors of an augmented frame go.

    The old slots stay where they are, and on every edge the new ones follow the last real one::

        old mask    1 1 . 1 . .              1 real slot,  . unused
        new mask    1 1 . 1 * * .            * new slot; here rank 5, at width 7

    So old slots come before new ones, a mask without gaps stays without gaps, and gaps are not filled. If there is no room after the last real slot, ``ValueError`` says
    what width is needed. A rank below the old one raises it too.

    The ranks are those of a frame, four sequences. For a T3 with ranks ``n, r`` they are
    :py:func:`~t3toolbox.backend.algebra.ranks.compute_orthogonal_representation_ranks`. Tied modes need the same down ranks.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_augment_masks
    >>> show = lambda mask: [''.join('1' if real else '.' for real in row) for row in mask]
    >>> old_masks = tuple(np.array(mask, dtype=bool) for mask in ([[1, 0, 1, 0], [1, 1, 0, 0]], [[1, 0], [1, 0]], [[1, 0], [1, 0], [1, 0]], [[1, 0], [1, 0], [1, 0]]))
    >>> new_masks = ufv_augment_masks((5, 6), old_masks, (3, 3), (2, 2), (1, 2, 1), (1, 2, 1), nD=5, nU=3, rL=3, rR=3)
    >>> print(show(old_masks[0]), show(new_masks[0]))                             # the down masks of the two modes
    ['1.1.', '11..'] ['1.11.', '111..']
    """
    match_types(ufv_augment_masks, locals())
    old_masks = host_masks(tuple(old_masks), 'ufv_augment_masks', 'old_masks')
    full = lambda k, n_old: np.broadcast_to(np.reshape(k, np.shape(k) + (1,) * (n_old.ndim - np.ndim(k))), n_old.shape)          # a rank for each stack element
    old_ranks = tuple(m.sum(axis=-1) for m in old_masks)
    new_ranks = ranks.compute_orthonormal_frame_ranks(shape, *(full(k, n_old) for k, n_old in zip((down_ranks, up_ranks, left_ranks, right_ranks), old_ranks)))

    masks = []
    for name, old, n_old, n, width in zip(('down', 'up', 'left', 'right'), old_masks, old_ranks, new_ranks, (nD, nU, rL, rR)):    # the four stores
        slots = np.arange(width)[(None,) * n.ndim]
        start = np.max((np.arange(old.shape[-1]) + 1) * old, axis=-1, initial=0)[..., None]                                      # after the last real slot
        end = start + (n - n_old)[..., None]
        if np.any(n < n_old):
            raise ValueError('ufv_augment_masks: the %s ranks %s are below those of old_masks, %s. %s' % (name, n.tolist(), n_old.tolist(), _TOO_LOW))
        if width < old.shape[-1] or np.any(end > width):
            raise ValueError('ufv_augment_masks: the %s masks need a width of %d, and are given %d. New slots go after the last real one: give a larger width, or move the old '
                             'slots together first' % (name, max(old.shape[-1], end.max()), width))
        masks.append(_pad_trailing(old, (width,)) | ((slots >= start) & (slots < end)))
    return tuple(masks)


def _first_of_its_group(
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],  # a group label per mode
        d:        int,
) -> Annotated[NDArray, Spec(tags='HOST int', shape='(d,)')]:
    """For each mode, the first mode that it shares its Tucker factor with: itself, if none."""
    return np.arange(d) if sharing is None else np.array([list(sharing).index(label) for label in sharing])


def _haar_fill(
        A:         Annotated[NDArray, Spec(shape='(d,)+C+(m, k)')],               # orthonormal columns at the old slots, zero elsewhere
        rows:      Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(m,)')],    # the real rows
        old_mask:  Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(k,)')],
        new_mask:  Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(k,)')],    # contains old_mask
        gaussian:  Annotated[NDArray, Spec(shape='(d,)+C+(m, k)')],
) -> Annotated[NDArray, Spec(shape='(d,)+C+(m, k)')]:  # orthonormal columns at the new slots, zero elsewhere
    """``A`` with random orthonormal columns in its free slots, uniformly distributed (Haar) if ``gaussian`` is."""
    xnp, _, _ = get_backend(True, tree_contains_jax(A))
    return A + linalg.pad_safe_pinned_completion(A, old_mask, xnp.asarray(gaussian, dtype=A.dtype), new_mask & ~old_mask, rows)


def ufv_augment_frame(
        old_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(old_nD, N)',              real='(mold_nD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if sharing')
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)',   value='mold_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)',   value='mold_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)', value='mold_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)', value='mold_rR')],
        ],
        new_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],  # the masks of the result: real where old_masks are, and at the slots of the new vectors. At least as wide as old_masks, with ranks that an
            #   orthonormal frame can have
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode; tied modes have the same down masks
        seed:     int = ZERO_FRAME_SEED,
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame, tied if sharing')
    ],  # its masks are new_masks
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(old_rL, rL)')],  # real: (mold_rL[0], mrL[0])
        Annotated[NDArray, Spec(name='X_R', shape='C+(old_rR, rR)')],  # real: (mold_rR[0], mrR[0])
    ],  # the left messages:  a tangent's old left environment (a, a') is (a X_L, a' X_R) for the new frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(rL, old_rL)')],  # real: (mrL[d], mold_rL[d])
        Annotated[NDArray, Spec(name='Y_R', shape='C+(rR, old_rR)')],  # real: (mrR[d], mold_rR[d])
    ],  # the right messages: its old right environment (b', b) is (Y_L b', Y_R b)
]:
    """An orthonormal frame of larger ranks that contains the old one, and the messages that connect it to the old environment.

    Each core keeps its old vectors, padded with zeros, in the slots where they were, and gains random ones in the slots that ``new_masks`` adds
    (:py:func:`ufv_augment_masks`). With its vectors as the columns, a core is the matrix::

                           1  1  .  1   *  *   .           the slots of the vectors: 1 old, * new, . unused
                         +------------+------+---+
        old rows         |  old core  |      |   |
                         +------------+  P   |   |
        new rows         |     0      |      | 0 |
                         +------------+------+   |
        unused rows      |     0      |  0   |   |
                         +------------+------+---+

    The vectors of ``D[i]`` are its rows, and those of ``U[i]``, ``L[i]``, ``R[i]`` the slices along the middle, right and left leg.
    ``P`` has orthonormal columns, orthogonal to the old ones, and is otherwise uniformly random (Haar). It depends on ``seed`` and on the widths.

    So every tangent at the old frame is a tangent at the new one, its coordinates padded with zeros (:py:func:`ufv_augmented_centers`). If boundary legs grow, its
    environment has to fit the new legs. That is what the messages are for: closed with ``(a, a')`` on the left and ``(b', b)`` on the right, its chain
    (:doc:`/boundary_legs`, "The T3 of a tangent") satisfies::

        (a, a') old_chain (b', b)  =  (a X_L, a' X_R) new_chain (Y_L b', Y_R b)

    Each message is the identity on the old slots and zero elsewhere, so it only pads.

    What raises ``ValueError``: ``new_masks`` that lack an old slot, or have ranks that no orthonormal frame has; tied modes whose down masks differ. The masks may be
    on jax, but not traced. To start from the zero tensor, augment :py:func:`ufv_empty_frame`.

    Examples
    --------
    A tangent at the old frame, in its old environment, is the same tensor at the new frame:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra.ufv_operations import ufv_frame_orthogonality_residual
    >>> from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
    >>> from t3toolbox.backend.algebra.utv_operations import utv_to_ut3
    >>> from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_augmented_centers, ufv_augment_frame, ufv_augment_masks
    >>> np.random.seed(0)
    >>> shape = (5, 6, 7)
    >>> old_frame, old_masks = ut3.random_orthogonal_frame(shape, (2, 2, 2), (2, 3, 3, 1))
    >>> v = ut3.MANIFOLD.randn(old_frame, old_masks).coordinates
    >>> old_frame, old_masks = old_frame.supercores, old_masks.data
    >>> new_masks = ufv_augment_masks(shape, old_masks, (3, 4, 3), (3, 4, 3), (3, 4, 4, 2), (3, 4, 4, 2), nD=4, nU=4, rL=5, rR=5)
    >>> frame, (X_L, X_R), (Y_L, Y_R) = ufv_augment_frame(old_frame, shape, old_masks, new_masks)
    >>> print(ufv_frame_orthogonality_residual(frame, shape, new_masks) < 1e-12)
    True
    >>> w = ufv_augmented_centers(v, shape, old_masks, nD=4, nU=4, rL=5, rR=5)           # the coordinates, padded with zeros
    >>> (a, a1), (b1, b) = np.random.randn(2, 3), np.random.randn(2, 3)            # the old environment, at the old width 3
    >>> (a, a1), (b1, b) = (a * old_masks[2][0], a1 * old_masks[3][0]), (b1 * old_masks[2][-1], b * old_masks[3][-1])
    >>> old = ut3_to_dense(utv_to_ut3(old_frame, v), shape, np.concatenate([a, a1]), np.concatenate([b1, b]))
    >>> new = ut3_to_dense(utv_to_ut3(frame, w), shape, np.concatenate([a @ X_L, a1 @ X_R]), np.concatenate([Y_L @ b1, Y_R @ b]))
    >>> print(np.allclose(old, new))
    True
    """
    s = match_types(ufv_augment_frame, locals())
    old_masks, new_masks = (host_masks(tuple(m), 'ufv_augment_frame', name) for name, m in (('old_masks', old_masks), ('new_masks', new_masks)))
    _require_growing_masks('ufv_augment_frame', shape, sharing, old_masks=old_masks, new_masks=new_masks)
    d, C, N = s['d'], s['C'], old_frame[0].shape[-1]
    xnp, _, _ = get_backend(True, tree_contains_jax(old_frame))
    old_mD, old_mU, old_mL, old_mR = old_masks = tuple(_pad_trailing(old, new.shape[-1:]) for old, new in zip(old_masks, new_masks))
    mD, mU, mL, mR = new_masks
    nD, nU, rL, rR = (m.shape[-1] for m in new_masks)

    # The old vectors, at the new widths. They stay in their slots.
    widths = (nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR)
    D, U, L, R = ufv_masking.ufv_apply_frame_masks(tuple(map(_pad_trailing, old_frame, widths)), shape, old_masks)

    # As matrices whose columns are the vectors. The two legs that are not the vectors' are the rows.
    D = D.swapaxes(-2, -1)
    U = U.swapaxes(-2, -1).reshape((d,) + C + (rL * rR, nU))
    L = L.reshape((d,) + C + (rL * nD, rL))
    R = xnp.moveaxis(R, -3, -1).reshape((d,) + C + (nD * rR, rR))
    both = lambda a, b: (a[..., :, None] & b[..., None, :]).reshape((d,) + C + (-1,))
    rows_D = np.broadcast_to(prefix_mask(np.asarray(shape), N).reshape((d,) + (1,) * len(C) + (N,)), (d,) + C + (N,))

    # Tied factors draw the same random vectors: those of the first mode of their group.
    first = _first_of_its_group(sharing, d)
    gaussian = lambda store, A: np.random.RandomState((seed, store)).standard_normal(A.shape)

    D = _haar_fill(D, rows_D,               old_mD,      mD,      gaussian(0, D)[first])
    U = _haar_fill(U, both(mL[:-1], mR[1:]), old_mU,      mU,      gaussian(1, U))
    L = _haar_fill(L, both(mL[:-1], mD),     old_mL[1:],  mL[1:],  gaussian(2, L))
    R = _haar_fill(R, both(mD, mR[1:]),      old_mR[:-1], mR[:-1], gaussian(3, R))

    frame = (D.swapaxes(-2, -1),
             U.reshape((d,) + C + (rL, rR, nU)).swapaxes(-2, -1),
             L.reshape((d,) + C + (rL, nD, rL)),
             xnp.moveaxis(R.reshape((d,) + C + (nD, rR, rR)), -1, -3))

    # Each message is the identity on the old slots.
    identity = lambda mask: xnp.asarray(np.eye(mask.shape[-1]) * mask[..., None, :], dtype=D.dtype)
    old_rL, old_rR = old_frame[2].shape[-1], old_frame[3].shape[-1]
    left_messages  = identity(old_mL[0])[..., :old_rL, :], identity(old_mR[0])[..., :old_rR, :]
    right_messages = identity(old_mL[d])[..., :old_rL],    identity(old_mR[d])[..., :old_rR]
    return frame, left_messages, right_messages


def ufv_augmented_centers(
        old_centers: Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(old_nU, N)',              real='(mold_nU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(old_rL, old_nD, old_rR)', real='(mold_rL[i], mold_nD[i], mold_rR[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)',   value='mold_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)',   value='mold_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)', value='mold_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)', value='mold_rR')],
        ],  # of the old frame
        nD:  int,  # the padded widths of the augmented frame, at least the old ones
        nU:  int,
        rL:  int,
        rR:  int,
) -> Tuple[
    Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)')],
    Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)')],
]:  # the old centers where they were, zero elsewhere
    """The centers of the old point at a frame that contains the old one: the old centers where they were, zero elsewhere.

    Each of ``Vc[i]`` and ``Hc[i]`` is a block of a larger array::

                     old    new and unused
                  +--------+-------+
        old       |  Hc    |   0   |
                  +--------+-------+
        new       |   0    |   0   |
                  +--------+-------+

    The point of the new frame with these centers is the same tensor, for :py:func:`ufv_augment_frame` and for :py:func:`ufv_align_frame`, which both leave the old vectors in
    their slots. Any coordinates at the old frame can be given in place of the centers: :py:func:`ufv_augment_frame` has an example. The centers of :py:func:`ufv_empty_frame`
    are arrays of width 0, and become zeros."""
    match_types(ufv_augmented_centers, locals())
    V, H = ufv_masking.ufv_apply_coordinates_masks(old_centers, shape, ufv_masking.ufv_coordinate_masks(old_masks))       # the new slots may hold junk now
    return _pad_trailing(V, (nU, V.shape[-1])), _pad_trailing(H, (rL, nD, rR))


def ufv_oversample_masks(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)')],
        ],  # the vectors that are kept
        target_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)')],
        ],  # old_masks and more: the vectors that are wanted. At least as wide as old_masks
        oversampling:  int = ALIGN_OVERSAMPLING,  # the number of slots added to every width; the most vectors that are added at an edge
        sharing:       Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(more_nD,)')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(more_nU,)')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(more_rL,)')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(more_rR,)')],
    ],  # old_masks, at the larger widths
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(more_nD,)')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(more_nU,)')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(more_rL,)')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(more_rR,)')],
    ],  # target_masks, at the larger widths
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(more_nD,)')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(more_nU,)')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(more_rL,)')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(more_rR,)')],
    ],  # the oversampled masks: target_masks, and more vectors in the slots that were added. None are added on the legs left[0] and right[d]
]:  # more_nD = nD + oversampling, and so on, whatever the ranks are
    """The masks for :py:func:`ufv_align_frame`: room for some more vectors than are wanted, which help its iteration and are cut in the end.

    Every width grows by ``oversampling``, whatever the ranks are, and the extra vectors go into the slots that this adds::

                                    width of target_masks  |  oversampling
        old_masks                   1 1 . 1 . . .          |  . . .
        target_masks                1 1 . 1 * * .          |  . . .          * wanted
        oversampled_masks           1 1 . 1 * * .          |  + + .          + extra

    So after the cut the extra slots are dropped by taking the first slots, as many as ``target_masks`` was wide.

    There are as many extra vectors at an edge as can help, and at most ``oversampling``: with more vectors than the far side of an edge has dimensions, some would be
    arbitrary. This counts the chain as ending at its boundary legs. Where an environment has more to say (:py:func:`ufv_align_frame`, "The environment"), other masks can be
    used in place of these.

    What raises ``ValueError``: ``target_masks`` that lack an old slot, or have ranks that no orthonormal frame has; tied modes whose down masks differ.

    Examples
    --------
    >>> import numpy as np
    >>> from t3toolbox.backend.algebra.ufv_masking import ufv_make_frame_masks
    >>> from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_oversample_masks
    >>> show = lambda mask: [''.join('1' if real else '.' for real in row) for row in mask]
    >>> old_masks    = ufv_make_frame_masks((1, 1, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1), 1, 1, 1, 1)
    >>> target_masks = ufv_make_frame_masks((2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1), 3, 3, 3, 3)
    >>> old, target, oversampled = ufv_oversample_masks((3, 10, 9), old_masks, target_masks, oversampling=2)
    >>> print(show(old[0]), show(target[0]), show(oversampled[0]))               # the first mode has size 3, so one more vector and not two
    ['1....', '1....', '1....'] ['11...', '11...', '11...'] ['11.1.', '11.11', '11.11']
    """
    match_types(ufv_oversample_masks, locals())
    old_masks, target_masks = (host_masks(tuple(m), 'ufv_oversample_masks', name) for name, m in (('old_masks', old_masks), ('target_masks', target_masks)))
    require_nonnegative('ufv_oversample_masks', [('oversampling', oversampling)])
    _require_growing_masks('ufv_oversample_masks', shape, sharing, old_masks=old_masks, target_masks=target_masks)
    old    = tuple(_pad_trailing(m, (wanted.shape[-1] + oversampling,)) for m, wanted in zip(old_masks, target_masks))
    target = tuple(_pad_trailing(m, (m.shape[-1] + oversampling,)) for m in target_masks)
    wanted = nD, nU, rL, rR = tuple(m.sum(axis=-1) for m in target)

    # Extra vectors help only where the far side has as many dimensions: at the ranks of a T3 whose ranks are larger by the oversampling, made minimal.
    n = np.maximum(nD, nU)
    r = np.concatenate([rL[:1], np.maximum(rL[1:-1], rR[1:-1]), rR[-1:]])
    larger = ranks.compute_orthogonal_representation_ranks(shape, *ranks.oversampled_ranks(shape, n, r, oversampling, sharing))
    larger = ranks.compute_orthonormal_frame_ranks(shape, *(np.clip(k, k0, k0 + oversampling) for k, k0 in zip(larger, wanted)))

    more = tuple(np.concatenate([m, prefix_mask(k - k0, oversampling)], axis=-1) for m, k, k0 in zip(target_masks, larger, wanted))
    return old, target, more


def _root(
        M: Annotated[NDArray, Spec(shape='stack+(k, m)')],
) -> Annotated[NDArray, Spec(name='s', shape='stack+(k, k)')]:
    """A small matrix with the inner products of the rows of a large one: ``s s^T = M M^T``."""
    xnp, _, _ = get_backend(True, tree_contains_jax(M))
    k, m = M.shape[-2:]
    M = _pad_trailing(M, (max(k, m),))
    return xnp.linalg.qr(M.swapaxes(-2, -1))[1].swapaxes(-2, -1)


def _beyond_step(
        s_L: Annotated[NDArray, Spec(shape='C+(c, c)')],                   # at the bond right of the core
        inputs: Tuple[
            Annotated[NDArray, Spec(name='H_rest', shape='C+(k, n, b)')],  # the values of h at the core, without their part along R
            Annotated[NDArray, Spec(name='U',      shape='C+(k, u, b)')],
            Annotated[NDArray, Spec(name='L',      shape='C+(k, n, c)')],
            Annotated[NDArray, Spec(name='s_U',    shape='C+(u, u)')],     # at the leaf
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='s',   shape='C+(k, k)')],  # at the bond left of the core: the next carry
    Tuple[
        Annotated[NDArray, Spec(name='s_L', shape='C+(c, c)')],
    ],  # the carry, collected: the bond right of the core is the edge out of it
]:
    """The size of ``h`` beyond the frame, carried over one core (scan body, from right to left).

    Fix a left vector ``k``. What ``h(k, .)`` has beyond the right vectors is in one of three places, which are orthogonal to each other::

        k       b           k       b           k       c
        -- H_rest --        --- U ---           --- L --- s_L -- z
            |                   |                   |
            | n                s_U                  | n
                                | z

        at this core        beyond D, at the leaf   beyond the right vectors of the next bond
    """
    H_rest, U, L, s_U = inputs
    xnp, _, _ = get_backend(True, tree_contains_jax((s_L, inputs)))
    parts = (H_rest,
             contract('Ckub,Cuz->Ckzb', U, s_U),
             contract('Cknc,Ccz->Cknz', L, s_L))
    rows = [part.reshape(part.shape[:-2] + (-1,)) for part in parts]
    return _root(xnp.concatenate(rows, axis=-1)), (s_L,)


def _far_sides(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)')],
            ],
            Spec(properties='orthonormal frame')
        ],  # zero off the real slots
        values: Tuple[
            Annotated[NDArray, Spec(name='V', shape='(d,)+C+(nU, N)')],
            Annotated[NDArray, Spec(name='H', shape='(d,)+C+(rL, nD, rR)')],
        ],  # of the covector h on the frame: V[u, o] = h(U_u, e_o) and H[a, n, b] = h(L_a, D_n, R_b). Zero off the real slots
        ends: Tuple[
            Optional[Annotated[NDArray, Spec(name='beyond_a', shape='C+(rR, e_a)')]],
            Optional[Annotated[NDArray, Spec(name='beyond_b', shape='C+(rL, e_b)')]],
        ],  # the values h(., R_k) on an orthonormal basis of what the environment has beyond its vectors a, and h(L_k, .) beyond b. None: h has nothing there
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='x_D', shape='(d,)+C+(nD, nU)')],
        Annotated[NDArray, Spec(name='x_U', shape='(d,)+C+(nU, nD)')],
        Annotated[NDArray, Spec(name='x_L', shape='(d,)+C+(rL, rR)')],
        Annotated[NDArray, Spec(name='x_R', shape='(d,)+C+(rR, rL)')],
    ],
    Tuple[
        Annotated[NDArray, Spec(name='s_D', shape='(d,)+C+(nD, nD)')],
        Annotated[NDArray, Spec(name='s_U', shape='(d,)+C+(nU, nU)')],
        Annotated[NDArray, Spec(name='s_L', shape='(d,)+C+(rL, rL)')],
        Annotated[NDArray, Spec(name='s_R', shape='(d,)+C+(rR, rR)')],
    ],
]:  # one of each for every core of the frame
    """The first pass: what ``h`` says on the far side of every edge.

    Cut the tree at the edge out of a core. Its vectors ``k`` are on this side, and the vectors ``y`` of the frame on the far side. ``x[k, y] = h(k, y)``, and ``s``
    is the size of the rest: ``s s^T`` is the inner products of the ``h(k, .)`` beyond the span of the ``y``, in the tangent space.

    ``x`` needs no sweep. With a vector of the core put into the values there::

        x_L:  a       y        x_R:  y       b        x_D:  a       b        x_U:  a       b
              --- H ---              --- H ---              --- H ---              --- H ---
              |   | n                    | n |              |   | k |              |   | n |
              --- L ---              --- R ---              --- U ---              --- U ---
                      k              k                          | y                    | k

    ``s`` is carried along the chain, by :py:func:`_beyond_step`. To the right it is the same step with the left and right legs exchanged, and towards the leaf with the left
    and middle legs exchanged."""
    D, U, L, R = frame
    V, H = values
    xnp, _, xscan = get_backend(True, tree_contains_jax((frame, values, ends)))

    x_L = contract('dCany,dCank->dCky', H, L)
    x_R = contract('dCynb,dCknb->dCky', H, R)
    x_D = contract('dCakb,dCayb->dCky', H, U)
    x_U = contract('dCanb,dCakb->dCkn', H, U)

    # The values without their part along the far vectors: at the leaf along D, and at the core along R, L and U.
    V_rest   = V - contract('dCkn,dCno->dCko', x_U, D)
    H_rest_R = H - contract('dCky,dCynb->dCknb', contract('dCknb,dCynb->dCky', H, R), R)
    H_rest_L = H - contract('dCky,dCany->dCank', contract('dCank,dCany->dCky', H, L), L)
    H_rest_U = H - contract('dCky,dCayb->dCakb', x_D, U)

    s_U = _root(V_rest)
    s_left_end, s_right_end = (_root(xnp.zeros(H.shape[1:-3] + (k, 0), dtype=H.dtype) if beyond is None else beyond) for beyond, k in zip(ends, (R.shape[-1], L.shape[-1])))

    _, (s_L,) = xscan(_beyond_step, s_right_end, tuple(A[::-1] for A in (H_rest_R, U, L, s_U)))
    s_L = s_L[::-1]

    reverse = lambda core: core.swapaxes(-3, -1)
    _, (s_R,) = xscan(_beyond_step, s_left_end, (reverse(H_rest_L), reverse(U), reverse(R), s_U))

    turn = lambda core: core.swapaxes(-3, -2)
    s_D, _ = _beyond_step(s_L, (turn(H_rest_U), turn(R), turn(L), s_R))                        # all modes at once
    return (x_D, x_U, x_L, x_R), (s_D, s_U, s_L, s_R)


def _fill_leading(
        A:         Annotated[NDArray, Spec(shape='stack+(m, k)')],               # orthonormal columns at the old slots, zero elsewhere
        t:         Annotated[NDArray, Spec(shape='stack+(m, y)')],
        rows:      Annotated[NDArray, Spec(tags='bool', shape='stack+(m,)')],    # the real rows
        old_mask:  Annotated[NDArray, Spec(tags='bool', shape='stack+(k,)')],
        new_mask:  Annotated[NDArray, Spec(tags='bool', shape='stack+(k,)')],    # contains old_mask
) -> Annotated[NDArray, Spec(shape='stack+(m, k)')]:  # orthonormal columns at the new slots, zero elsewhere
    """``A`` with the leading left singular vectors of ``(1 - A A^T) t`` in its free slots, the first in the first. Where ``t`` has too few directions, arbitrary ones."""
    xnp, _, _ = get_backend(True, tree_contains_jax((A, t, rows, old_mask, new_mask)))
    without_A = lambda M: M - contract('Cmj,Cjy->Cmy', A, contract('Cmj,Cmy->Cjy', A, M))
    rest = without_A(t)

    # One SVD gives all: the singular values of A are 1, those of the scaled rest at most 1/4, and then come the arbitrary directions, on the real rows.
    size = xnp.sqrt(xnp.sum(rest ** 2, axis=(-2, -1), keepdims=True))
    rest = without_A(rest / xnp.where(size > 0, 4 * size, 1))                                              # again: a small rest is not orthogonal to A by rounding
    columns = xnp.concatenate([old_mask, xnp.ones(rest.shape[:-2] + rest.shape[-1:], dtype=bool)], axis=-1)
    Q, _, _ = linalg.pad_safe_svd(xnp.concatenate([A, rest], axis=-1), rows, columns)

    free = new_mask & ~old_mask
    which = xnp.sum(old_mask, axis=-1, keepdims=True) + xnp.cumsum(free, axis=-1) - 1                      # of Q's columns, for each free slot
    return A + xnp.take_along_axis(Q, which[..., None, :], axis=-1) * free[..., None, :]


def _or_else(
        beyond:   NDArray,  # stack+core: P s
        present:  NDArray,  # of the same shape: P
        along:    NDArray,  # stack+core, but for the last axis: W at the new y
        axes:     int,      # the number of axes of a core
) -> NDArray:  # [along | beyond], or where that is zero [along | present]
    """The matrix ``t`` of :py:func:`_align_core`."""
    xnp, _, _ = get_backend(True, tree_contains_jax((beyond, present, along)))
    core = tuple(range(-axes, 0))
    says_nothing = ~(xnp.any(beyond != 0, axis=core, keepdims=True) | xnp.any(along != 0, axis=core, keepdims=True))
    return xnp.concatenate([along, xnp.where(says_nothing, present, beyond)], axis=-1)


def _align_core(
        carry: Tuple[
            Annotated[NDArray, Spec(name='f_L', shape='C+(p, a)')],
            Annotated[NDArray, Spec(name='z_L', shape='C+(p, c)')],
        ],
        inputs: Tuple[
            Annotated[NDArray, Spec(name='L',     shape='C+(a, n, k)')],               # the present core, whose new vectors are replaced
            Annotated[NDArray, Spec(name='H',     shape='C+(a, n, y)')],               # the values of h, and the other cores of the site
            Annotated[NDArray, Spec(name='U',     shape='C+(a, u, y)')],
            Annotated[NDArray, Spec(name='R',     shape='C+(c, n, y)')],
            Annotated[NDArray, Spec(name='f_D',   shape='C+(q, n)')],
            Annotated[NDArray, Spec(name='z_D',   shape='C+(q, u)')],
            Annotated[NDArray, Spec(name='x',     shape='C+(k, y)')],                  # the far side of this edge
            Annotated[NDArray, Spec(name='s',     shape='C+(k, z)')],                  # the identity: the new vectors stay as near as they can to the present ones
            Annotated[NDArray, Spec(name='far',   tags='bool', shape='C+(y,)')],       # the far vectors that are new; none, where s is the identity
            Annotated[NDArray, Spec(name='p_mask', tags='bool', shape='C+(p,)')],      # the real slots of the new core
            Annotated[NDArray, Spec(name='q_mask', tags='bool', shape='C+(q,)')],
            Annotated[NDArray, Spec(name='k_mask', tags='bool', shape='C+(k,)')],
            Annotated[NDArray, Spec(name='k_old',  tags='bool', shape='C+(k,)')],      # those of the old vectors
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='f_L_next', shape='C+(k, k)')],
        Annotated[NDArray, Spec(name='z_L_next', shape='C+(k, y)')],
    ],  # the next carry
    Tuple[
        Annotated[NDArray, Spec(name='f_L',      shape='C+(p, a)')],  # the carry, collected: that bond comes into this core
        Annotated[NDArray, Spec(name='z_L',      shape='C+(p, c)')],
        Annotated[NDArray, Spec(name='L_new',    shape='C+(p, q, k)')],
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ],
]:
    """One core of the second pass: its new vectors, given those on the two legs that come in (scan body, from left to right).

    Cut the chain to the right of the core. ``p, q`` are the new left and down vectors, already found, and ``a, n, k`` the present left, down and left vectors. ``f`` is
    the present vectors in the new basis, and ``z`` the values of ``h`` on the new vectors, without what the present ones already give. The present vectors of this
    core in the basis ``p, q``, and the values of ``h`` there with the far vectors ``y``::

        P  =  p       a       k        W  =  p       a       y       p       a       y       p       c       y
              -- f_L --- L ----              -- f_L --- H ----       -- f_L --- U ----       -- z_L --- R ----
                         | n                            | n                     | u                     | n
                        f_D                            f_D                     z_D                     f_D
                         | q                            | q                     | q                     | q

                                             at this core            beyond D, at the leaf   beyond the present left
                                                                                             vectors, further left

    The far side is the far vectors ``y``, and with ``s`` what is beyond them. What ``h`` says of vectors that are new on both sides is the matrix, of rows ``(p, q)``, ::

        t  =  [ W at the new y | P s ]

    and ``L_new`` is the old vectors, then the leading directions of what ``t`` has beyond them. Where ``t`` is zero, ``h`` says nothing of these vectors, and they stay:
    ``t = P``. That is so at the two ends of a whole chain."""
    f_L, z_L = carry
    L, H, U, R, f_D, z_D, x, s, far, p_mask, q_mask, k_mask, k_old = inputs
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, inputs)))

    P = contract('Cank,Cpa,Cqn->Cpqk', L, f_L, f_D)
    W = (contract('Cany,Cpa,Cqn->Cpqy', H, f_L, f_D)
         + contract('Cauy,Cpa,Cqu->Cpqy', U, f_L, z_D)
         + contract('Ccny,Cpc,Cqn->Cpqy', R, z_L, f_D))
    t = _or_else(contract('Cpqk,Ckz->Cpqz', P, s), P, W * far[..., None, None, :], 3)

    matrix = lambda core: core.reshape(core.shape[:-3] + (-1, core.shape[-1]))                             # (p, q) together
    rows = (p_mask[..., :, None] & q_mask[..., None, :]).reshape(p_mask.shape[:-1] + (-1,))
    L_new = _fill_leading(matrix(L * k_old[..., None, None, :]), matrix(t), rows, k_old, k_mask).reshape(P.shape)

    f = contract('Cpql,Cpqk->Clk', L_new, P)
    z = contract('Cpql,Cpqy->Cly', L_new, W) - contract('Clk,Cky->Cly', f, x)

    lost = P - contract('Cpql,Clk->Cpqk', L_new, f)                                                       # what the new basis does not have of P
    return (f, z), (f_L, z_L, L_new, xnp.sqrt(xnp.sum(lost ** 2, axis=(-3, -2, -1))))


def _align_leaves(
        inputs: Tuple[
            Annotated[NDArray, Spec(name='D',      shape='(d,)+C+(n, N)')],               # the present factors, whose new vectors are replaced
            Annotated[NDArray, Spec(name='V',      shape='(d,)+C+(y, N)')],               # the values of h
            Annotated[NDArray, Spec(name='x_U',    shape='(d,)+C+(y, n)')],               # their part along D
            Annotated[NDArray, Spec(name='s',      shape='(d,)+C+(n, z)')],               # as in _align_core
            Annotated[NDArray, Spec(name='far',    tags='bool', shape='(d,)+C+(y,)')],
            Annotated[NDArray, Spec(name='N_mask', tags='bool', shape='(d,)+C+(N,)')],
            Annotated[NDArray, Spec(name='n_mask', tags='bool', shape='(d,)+C+(n,)')],
            Annotated[NDArray, Spec(name='n_old',  tags='bool', shape='(d,)+C+(n,)')],
        ],
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]],                           # a group label per mode
) -> Tuple[
    Annotated[NDArray, Spec(name='f_D',      shape='(d,)+C+(n, n)')],
    Annotated[NDArray, Spec(name='z_D',      shape='(d,)+C+(n, y)')],
    Annotated[NDArray, Spec(name='D_new',    shape='(d,)+C+(n, N)')],
    Annotated[NDArray, Spec(name='movement', shape='(d,)+C')],
]:
    """:py:func:`_align_core` for the Tucker factors, all modes at once. Nothing comes into a leaf: ``P = D^T`` and ``W = V^T``. Tied modes have one factor, which
    takes the leading directions of their matrices ``t`` side by side."""
    D, V, x_U, s, far, N_mask, n_mask, n_old = inputs
    xnp, _, _ = get_backend(True, tree_contains_jax(inputs))
    d = D.shape[0]
    P, W = D.swapaxes(-2, -1), V.swapaxes(-2, -1)
    t = _or_else(contract('dCok,dCkz->dCoz', P, s), P, W * far[..., None, :], 2)

    first = _first_of_its_group(sharing, d)
    tied = first[:, None] == first
    members = np.argsort(~tied, axis=1, kind='stable')[:, :tied.sum(axis=1).max()]                        # of the group of each mode; in a small group, others too
    t = t[members] * np.take_along_axis(tied, members, axis=1).reshape(members.shape + (1,) * (t.ndim - 1))      # which are set to zero
    t = xnp.moveaxis(t, 1, -2).reshape(P.shape[:-1] + (-1,))

    D_new = _fill_leading(P * n_old[..., None, :], t, N_mask, n_old, n_mask)[members[:, 0]].swapaxes(-2, -1)

    f = contract('dCqo,dCno->dCqn', D_new, D)
    z = contract('dCqo,dCyo->dCqy', D_new, V - contract('dCyn,dCno->dCyo', x_U, D))
    lost = D - contract('dCqn,dCqo->dCno', f, D_new)
    return f, z, D_new, xnp.sqrt(xnp.sum(lost ** 2, axis=(-2, -1)))


def _align_step(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if sharing')
        ],  # with old vectors at the slots of old_masks, as ufv_augment_frame gives it
        values: Tuple[
            Annotated[NDArray, Spec(name='V', space='X*', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X*', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # of the covector h on the frame: V[u, o] = h(U_u, e_o) and H[a, n, b] = h(L_a, D_n, R_b)
        ends: Tuple[
            Optional[Annotated[NDArray, Spec(name='beyond_a', shape='C+(rR, e_a)')]],
            Optional[Annotated[NDArray, Spec(name='beyond_b', shape='C+(rL, e_b)')]],
        ],  # the values h(., R_k) on an orthonormal basis of what the environment has beyond its vectors a, and h(L_k, .) beyond b. None: h has nothing there
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)')],
        ],  # the vectors that are kept
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        new_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnew_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnew_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mnew_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mnew_rR')],
        ],  # of the result: between old_masks and frame_masks, equal to frame_masks on the legs left[0] and right[d], with ranks that an orthonormal frame can have
        update:   Tuple[bool, bool, bool, bool] = (True, True, True, True),  # which of D, U, L, R are aligned; the new vectors of the others stay as near as they can
        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,       # a group label per mode
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnew_nD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])')],
        ],
        Spec(properties='orthonormal frame, tied if sharing')
    ],  # its masks are new_masks; the old vectors are where they were
    Annotated[NDArray, Spec(name='movement', shape='C')],  # how far the new vectors turned: 0 at a fixed point
]:
    """One alignment step: the new vectors of a frame turned towards those on which a covector ``h`` is large, the old ones kept.

    Cut the tree at an edge. The new vectors on this side become the leading directions of ``h`` among those that are new on both sides: orthogonal to the old vectors
    here and there, in the product of the new vectors that come into the edge, and in the tangent space of the frame on the far side.

    The first pass finds the far side of every edge, ``x`` and ``s`` (:py:func:`_far_sides`), and the second the new vectors (:py:func:`_align_core`). The masks and ``update`` are
    data: under ``jax.jit`` one program serves them all."""
    s = match_types(_align_step, locals())
    d, C, N = s['d'], s['C'], frame[0].shape[-1]
    xnp, _, xscan = get_backend(True, tree_contains_jax((frame, values)))
    frame  = D, U, L, R = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
    values = V, H = ufv_masking.ufv_apply_coordinates_masks(values, shape, ufv_masking.ufv_coordinate_masks(frame_masks))
    old_D, old_U, old_L, old_R = old_masks
    new_D, new_U, new_L, new_R = new_masks
    N_mask = xnp.broadcast_to(prefix_mask(np.asarray(shape), N).reshape((d,) + (1,) * len(C) + (N,)), (d,) + C + (N,))

    # ---- First pass: the far sides. For an edge that is not aligned, t is to be P: no far vectors, and s the identity.
    (x_D, x_U, x_L, x_R), far_s = _far_sides(frame, values, ends)
    s_D, s_U, s_L, s_R = (xnp.where(aligned, s, xnp.eye(s.shape[-1], dtype=s.dtype)) for aligned, s in zip(update, far_s))
    added_D, added_U, added_L, added_R = (now & ~old for now, old in zip(frame_masks, old_masks))
    far_D, far_U, far_L, far_R = (added & aligned for added, aligned in zip((added_U, added_D, added_R[1:], added_L[:-1]), update))

    # ---- Second pass: the new vectors. At the two ends the environment stands still: its vectors stay, f = 1, and h has nothing beyond them, z = 0.
    f_D, z_D, D_new, moved_D = _align_leaves((D, V, x_U, s_D, far_D, N_mask, new_D, old_D), sharing)

    rL, rR = L.shape[-1], R.shape[-1]
    identity = lambda mask: xnp.eye(mask.shape[-1], dtype=D.dtype) * mask[..., None, :]
    zeros = lambda m, n: xnp.zeros(C + (m, n), dtype=D.dtype)

    _, (f_L, z_L, L_new, moved_L) = xscan(_align_core, (identity(new_L[0]), zeros(rL, rR)), (
        L, H, U, R, f_D, z_D, x_L, s_L, far_L, new_L[:-1], new_D, new_L[1:], old_L[1:]))

    reverse = lambda core: core.swapaxes(-3, -1)
    _, found = xscan(_align_core, (identity(new_R[d]), zeros(rR, rL)), tuple(A[::-1] for A in (
        reverse(R), reverse(H), reverse(U), reverse(L), f_D, z_D, x_R, s_R, far_R, new_R[1:], new_D, new_R[:-1], old_R[:-1])))
    f_R, z_R, R_new, moved_R = (A[::-1] for A in found)

    turn = lambda core: core.swapaxes(-2, -1)
    _, (_, _, U_new, moved_U) = _align_core((f_L, z_L), (                                                 # all modes at once
        turn(U), turn(H), turn(L), turn(R), f_R, z_R, x_U, s_U, far_U, new_L[:-1], new_R[1:], new_U, old_U))

    movement = xnp.max(xnp.stack([moved_D, moved_U, moved_L, moved_R]), axis=(0, 1))
    return (D_new, turn(U_new), L_new, reverse(R_new)), movement


def _align_loop(
        frame:        Tuple[NDArray, NDArray, NDArray, NDArray],  # as ufv_align_frame's
        masks:        Tuple[Tuple[NDArray, ...], Tuple[NDArray, ...], Tuple[NDArray, ...]],  # old_masks, target_masks, oversampled_masks
        hint_arrays:  Tuple[NDArray, ...],                        # the hint, in two parts (partition_static)
        tol:          float,
        hint_rest:    StaticSkeleton,
        statics:      Tuple,                                      # hint_values, shape, sharing, oversampled_passes, max_passes
        use_jit:      bool,                                       # inside jax.jit
) -> Tuple[
    Tuple[NDArray, NDArray, NDArray, NDArray],
    Annotated[NDArray, Spec(name='movements', shape='(max_passes,)+C')],
]:
    """The passes of :py:func:`ufv_align_frame`: some at the oversampled masks, one that cuts to the target masks, and some at these.

    The cut aligns every core. The other passes align D, L and U, R by turns: all at once they can fall into a cycle of period two."""
    old, target, oversampled = masks
    hint_values, shape, sharing, oversampled_passes, max_passes = statics
    hint = rebuild_static(hint_arrays, hint_rest)
    xnp, _, _ = get_backend(True, tree_contains_jax((frame, masks, hint_arrays)))
    either = lambda condition, a, b: tuple(xnp.where(condition, x, y) for x, y in zip(a, b))

    def one_pass(state):
        frame, j, cut, _, movements = state                                     # j: the number of this pass; cut: that of the pass that cuts
        now = either(j <= cut, oversampled, target)
        new = either(j <  cut, oversampled, target)
        passes = xnp.where(j < cut, j, j - cut - 1)                             # how many this stage has had
        even = passes % 2 == 0
        update = tuple((j == cut) | turn for turn in (even, ~even, even, ~even))          # D, U, L, R

        frame, movement = _align_step(frame, *hint_values(frame, hint, shape, now), shape, old, now, new, update, sharing)
        movements = xnp.where((xnp.arange(max_passes) == j).reshape((-1,) + (1,) * movement.ndim), movement, movements)

        settled = (passes >= 1) & xnp.all(movement < tol) & xnp.all(movements[j - 1] < tol)
        stop = (j > cut) & settled
        cut = xnp.where((j < cut) & settled, j + 1, cut)
        return frame, j + 1, cut, stop, movements

    more = lambda state: (state[1] < max_passes) & ~state[3]
    start = frame, xnp.asarray(0), xnp.asarray(oversampled_passes), xnp.asarray(False), xnp.full((max_passes,) + frame[0].shape[1:-2], np.nan, dtype=frame[0].dtype)
    frame, _, _, _, movements = xwhile(more, one_pass, start, use_jit)          # the closures are made anew in each trace, and one jit holds them
    return frame, movements


def ufv_align_frame(
        oversampled_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mmore_nD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mmore_rL[i], mmore_nU[i], mmore_rR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mmore_rL[i], mmore_nD[i], mmore_rL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mmore_rR[i], mmore_nD[i], mmore_rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if sharing')
        ],  # with the vectors to keep at the slots of old_masks, as ufv_augment_frame gives it. Its masks are oversampled_masks
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)')],
        ],  # the vectors that are kept
        target_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],  # the vectors of the result: old_masks and more, with ranks that an orthonormal frame can have
        hint:         Any,       # passed on to hint_values
        hint_values:  Callable,  # hint_values(frame, hint, shape, frame_masks) -> (V, H), (beyond_a, beyond_b): the values of one fixed covector h (below)

        oversampled_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mmore_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mmore_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mmore_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mmore_rR')],
        ],  # of oversampled_frame: target_masks and some more, which help the iteration and are cut in the end. Equal to target_masks on the legs left[0] and right[d]

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode

        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,  # at most, before the cut
        max_passes:          int   = ALIGN_MAX_PASSES,          # at most, in all: those before the cut, the cut, and those after it
        tol:                 float = ALIGN_TOL,                 # settled: two passes in a row both move less, in every element of the stack
        use_jit:             bool  = False,                     # compile the loop, as one program; the result is then on jax
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame, tied if sharing')
    ],  # its masks are target_masks; the kept vectors are where they were
    Annotated[NDArray, Spec(name='movements', shape='(max_passes,)+C')],  # of each pass; nan for the passes that were not needed
]:
    """An orthonormal frame whose tangent space holds much of a hint: the new vectors of a frame turned towards it, the old ones kept.

    The hint is a covector ``h``: a linear function of tensors. When a fit goes on at larger ranks it is the gradient of the misfit, and the new vectors are then
    directions in which the fit can improve. Of the frames that contain the old vectors, one is looked for on whose tangent space ``h`` is large.

    This is the last of four steps. The ranks are in the masks, so the frame is given with room for the new vectors, filled at random::

        target_masks                     = ufv_augment_masks(shape, old_masks, ranks, widths)
        old, target, oversampled         = ufv_oversample_masks(shape, old_masks, target_masks)
        oversampled_frame, left, right   = ufv_augment_frame(old_frame, shape, old_masks, oversampled)
        frame, movements                 = ufv_align_frame(oversampled_frame, shape, old, target, hint, hint_values, oversampled)

    **The hint** enters through ``hint_values`` alone, which returns the values of ``h`` on the vectors of the frame it is given. ``hint`` itself is passed on unread, so it can
    be anything that ``hint_values`` understands, but it has to stand for the same ``h`` at every frame. The values are ``h`` with the frame put into it::

        V[i][k, o] = h(U_k, e_o)                      H[i][a, n, b] = h(L_a, D_n, R_b)

        +---------- h ----------+                     +---------- h ----------+
        |           | o         |                     |           |           |
      left                    right                 left         D[i]       right
      vectors               vectors                 vectors       |        vectors
        |                       |                     |           |           |
        +--------- U[i] --------+                     | a         | n         | b
                    | k

    They are what the transposes of the sampling maps return, such as :py:func:`~t3toolbox.backend.sampling.utv_sampling.utv_apply_transpose`. The gauged coordinates of a
    projection are not these values: they lack what ``V`` has along ``D[i]``, and ``H`` along ``L[i]``. With them the iteration is another one than described here. That
    is not noticed, and the frame is a valid one.

    **The method** is a fixed-point iteration. In a pass, the new vectors of each core become the leading directions of ``h`` beside the old vectors. There are three stages:

    1. ``oversampled_passes`` passes at ``oversampled_masks``, where more of ``h`` is seen;
    2. one pass that cuts to ``target_masks``;
    3. passes at ``target_masks``, until there are ``max_passes`` in all. By default there are none.

    The first and the last stage end early if two passes in a row move less than ``tol``. The iteration is slow to settle, so it is often the number of passes that ends
    them. Each pass costs one call of ``hint_values``.

    What to know of the result:

    - The kept vectors are where they were, so coordinates at the old frame only need padding (:py:func:`ufv_augmented_centers`), and the messages of :py:func:`ufv_augment_frame` stay right.
    - The widths are those of ``oversampled_frame``. With masks of :py:func:`ufv_oversample_masks`, the first slots are the ones to keep.
    - The frame holds much of ``h``, but not the most that one of its ranks can, and it depends on the frame given.

    **The environment.** The boundary legs of a frame may be joined to something that stays as it is, such as the rest of a longer chain. Then ``h`` has a leg there too, in
    the space of the environment, and the environment has vectors in it: ``a`` on the left, ``b`` on the right. They are the outermost left and right vectors in the
    diagrams above. What ``h`` has beyond them tells which new vectors are useful on the legs ``rR[0]`` and ``rL[d]``::

        beyond_a[k, e] = h(e, R_k)                    beyond_b[k, e] = h(L_k, e)

        +------- h --------+                          +-------- h -------+
        |                  |                          |                  |
        | e              right                       left                | e
                         vectors                     vectors
                           | k                        | k

    Here ``e`` runs over an orthonormal basis of what the space has orthogonal to ``a``, or to ``b``. Return ``None`` if there is nothing, as for a whole chain, whose legs
    have size 1. Then new vectors on these two legs would be arbitrary, so there should be none.

    **On jax** pass ``use_jit=True``: the whole loop is one program, and the masks, ``tol`` and the arrays of ``hint`` are its data. So it serves all ranks at the same widths.
    ``hint_values`` is part of the program. It has to be traceable, and the same function object from call to call: a new one is compiled anew.

    What raises ``ValueError``: masks of which one does not contain the one before, or with ranks that no orthonormal frame has; tied modes whose down masks differ; a
    ``max_passes`` that leaves no pass for the cut. That ``oversampled_frame`` is orthonormal is not checked; :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_orthonormalized`
    makes it so.

    Examples
    --------
    Here ``h`` is a sum of samples, ``h(x) = sum_s c[s] x(w0[s], w1[s], w2[s])``, as the gradient of a least squares misfit is. The aligned frame holds more of it than the
    frame completed at random:

    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> from t3toolbox.backend.algebra.ranks import compute_orthogonal_representation_ranks
    >>> from t3toolbox.backend.algebra.utv_operations import utv_orthogonal_gauge_projection
    >>> from t3toolbox.backend.sampling.utv_sampling import utv_apply_transpose
    >>> from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_align_frame, ufv_augment_frame, ufv_augment_masks, ufv_oversample_masks
    >>> np.random.seed(0)
    >>> shape = (9, 9, 9)
    >>> ww, c = np.random.randn(3, 20, 9), 0.7 ** np.arange(20)                    # 20 samples
    >>> def hint_values(frame, hint, shape, masks):
    ...     ww, c = hint
    ...     return utv_apply_transpose(frame, ww, c), (None, None)
    >>> old_frame, old_masks = ut3.random_orthogonal_frame(shape, (2, 2, 2), (1, 2, 2, 1))
    >>> old_frame, old_masks = old_frame.supercores, old_masks.data
    >>> ranks = compute_orthogonal_representation_ranks(shape, (4, 4, 4), (1, 4, 4, 1))
    >>> target_masks = ufv_augment_masks(shape, old_masks, *ranks, nD=4, nU=4, rL=4, rR=4)
    >>> old, target, oversampled = ufv_oversample_masks(shape, old_masks, target_masks)
    >>> start, _, _ = ufv_augment_frame(old_frame, shape, old_masks, oversampled)
    >>> aligned, movements = ufv_align_frame(start, shape, old, target, (ww, c), hint_values, oversampled)

    The size of ``h`` on the tangent space is the norm of its gauged values:

    >>> def size(frame, masks):
    ...     values, _ = hint_values(frame, (ww, c), shape, masks)
    ...     return np.sqrt(sum(np.sum(x ** 2) for x in utv_orthogonal_gauge_projection(frame, values, shape, masks)))
    >>> at_random, _, _ = ufv_augment_frame(old_frame, shape, old_masks, target_masks)
    >>> print(size(aligned, target) > 1.5 * size(at_random, target_masks))         # here 0.91 and 0.44 of the norm of h
    True
    """
    match_types(ufv_align_frame, locals())
    _require_growing_masks('ufv_align_frame', shape, sharing, old_masks=old_masks, target_masks=target_masks, oversampled_masks=oversampled_masks)
    for leg, store, end in (('left[0]', 2, 0), ('right[d]', 3, -1)):
        ut3_masking.ut3_require_same_slots(target_masks[store][end], oversampled_masks[store][end], '%s of target_masks' % leg, '%s of oversampled_masks' % leg, 'ufv_align_frame')
    require_nonnegative('ufv_align_frame', [('oversampled_passes', oversampled_passes)])
    if max_passes < oversampled_passes + 1:
        raise ValueError('ufv_align_frame: max_passes = %d leaves no pass for the cut after oversampled_passes = %d' % (max_passes, oversampled_passes))
    sharing = None if sharing is None else tuple(sharing)
    masks = tuple(old_masks), tuple(target_masks), tuple(oversampled_masks)
    statics = hint_values, tuple(shape), sharing, oversampled_passes, max_passes
    hint_arrays, hint_rest = partition_static(hint)
    if use_jit and jax_or_warn('use_jit=True'):
        import jax
        frame, masks, hint_arrays = jax.tree_util.tree_map(jax.numpy.asarray, (tuple(oversampled_frame), masks, hint_arrays))       # the hint may hold objects, such as a batch
        return jitted(_align_loop, (4, 5, 6))(frame, masks, hint_arrays, tol, hint_rest, statics, True)
    return _align_loop(tuple(oversampled_frame), masks, hint_arrays, tol, hint_rest, statics, False)


def ufv_aligned_augmented_frame(
        old_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(old_nD, N)',              real='(mold_nD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])')],
            ],
            Spec(properties='tied if sharing')
        ],  # orthonormal or not
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)',   value='mold_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)',   value='mold_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)', value='mold_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)', value='mold_rR')],
        ],
        down_ranks: Union[
            Annotated[Sequence[int], Spec(value='(mD[0],...,mD[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],  # of the result, old vectors included: a rank per edge, or per edge and stack element. Lowered where no orthonormal frame has them
        up_ranks: Union[
            Annotated[Sequence[int], Spec(value='(mU[0],...,mU[d-1])')],
            Annotated[NDArray, Spec(tags='int', shape='(d,)+C')]
        ],
        left_ranks: Union[
            Annotated[Sequence[int], Spec(value='(qL[0],...,qL[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        right_ranks: Union[
            Annotated[Sequence[int], Spec(value='(qR[0],...,qR[d])')],
            Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]
        ],
        nD:  int,  # the padded widths of the result, at least those of old_masks
        nU:  int,
        rL:  int,
        rR:  int,

        hint:         Any,       # passed on to hint_values
        hint_values:  Callable,  # as of ufv_align_frame

        sharing:             Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode
        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,  # 0: no alignment
        tol:                 float = ALIGN_TOL,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,             # compile the iteration; the result is then on jax
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame, tied if sharing')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
        Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
        Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
        Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
    ],  # on jax if old_masks are, or with use_jit
    Tuple[
        Annotated[NDArray, Spec(name='X_L', shape='C+(old_rL, rL)')],  # real: (mold_rL[0], mrL[0])
        Annotated[NDArray, Spec(name='X_R', shape='C+(old_rR, rR)')],  # real: (mold_rR[0], mrR[0])
    ],  # the left messages:  a tangent's old left environment (a, a') is (a X_L, a' X_R) for the new frame
    Tuple[
        Annotated[NDArray, Spec(name='Y_L', shape='C+(rL, old_rL)')],  # real: (mrL[d], mold_rL[d])
        Annotated[NDArray, Spec(name='Y_R', shape='C+(rR, old_rR)')],  # real: (mrR[d], mold_rR[d])
    ],  # the right messages: its old right environment (b', b) is (Y_L b', Y_R b)
    Annotated[NDArray, Spec(name='movements', shape='(passes,)+C')],  # as of ufv_align_frame; passes = max_passes, or 0 if nothing was to align
]:
    """An orthonormal frame of larger ranks that contains the old one, its new vectors turned towards a hint, its masks, and the messages that connect it to the old environment.

    The functions of this module in one call::

        ufv_orthonormalized, ufv_augment_masks, ufv_oversample_masks, ufv_augment_frame, ufv_align_frame

    and then the first slots of the result, at the widths given. What they do is explained there: the hint and ``hint_values``, the iteration and the environment in
    :py:func:`ufv_align_frame`, the messages in :py:func:`ufv_augment_frame`. Here the legs ``rL[d]`` and ``rR[0]`` are oversampled as if the chain ended there.

    The old vectors stay in their slots: those of ``old_frame`` if it is orthonormal, else those of :py:func:`~t3toolbox.backend.algebra.ufv_operations.ufv_orthonormalized`.
    With ``max_passes=0`` the new vectors are random, and if the ranks add nothing the old frame comes back, orthonormal and at the new widths. The masks may not be traced."""
    match_types(ufv_aligned_augmented_frame, locals())
    use_jit = bool(use_jit) and jax_or_warn('use_jit=True')
    masks_on_jax = use_jit or tree_contains_jax(tuple(old_masks))
    old_masks = tuple(np.asarray(m) for m in host_masks(tuple(old_masks), 'ufv_aligned_augmented_frame', 'old_masks'))
    if use_jit:                                                                 # the start is made in numpy: its many small operations would each be compiled
        old_frame = tree_to_numpy(tuple(old_frame))

    old_frame, old_masks, _, (X_L, X_R), (Y_L, Y_R) = ufv_operations.ufv_orthonormalized(old_frame, shape, old_masks)
    target_masks = ufv_augment_masks(shape, old_masks, down_ranks, up_ranks, left_ranks, right_ranks, nD, nU, rL, rR)
    nothing_new = all(np.array_equal(old, new[..., :old.shape[-1]]) and not new[..., old.shape[-1]:].any() for old, new in zip(old_masks, target_masks))

    if max_passes == 0 or nothing_new:
        frame, (P_L, P_R), (Q_L, Q_R) = ufv_augment_frame(old_frame, shape, old_masks, target_masks, sharing, seed)
        movements = np.zeros((0,) + old_masks[0].shape[1:-1], dtype=frame[0].dtype)
        if use_jit:
            frame, movements = tree_to_jax((frame, movements))
    else:
        old, target, oversampled = ufv_oversample_masks(shape, old_masks, target_masks, oversampling, sharing)
        frame, (P_L, P_R), (Q_L, Q_R) = ufv_augment_frame(old_frame, shape, old_masks, oversampled, sharing, seed)
        (D, U, L, R), movements = ufv_align_frame(frame, shape, old, target, hint, hint_values, oversampled, sharing, oversampled_passes, max_passes, tol, use_jit)
        frame = D[..., :nD, :], U[..., :rL, :nU, :rR], L[..., :rL, :nD, :rL], R[..., :rR, :nD, :rR]
        P_L, P_R, Q_L, Q_R = P_L[..., :rL], P_R[..., :rR], Q_L[..., :rL, :], Q_R[..., :rR, :]

    times = lambda A, B: contract('Cij,Cjk->Cik', A, B)
    messages = (times(X_L, P_L), times(X_R, P_R)), (times(Q_L, Y_L), times(Q_R, Y_R))
    if use_jit:
        messages = tree_to_jax(messages)
    return frame, tree_to_jax(target_masks) if masks_on_jax else target_masks, *messages, movements
