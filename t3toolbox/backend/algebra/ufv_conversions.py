# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Uniform frame/coordinates conversions (raw supercore + mask data).

Data-level ``ut3_orthogonal_representations`` plus the cross-layer converters
(``t3frame_to_ut3frame``, ``ut3coordinates_to_t3coordinates``, ...) between the ragged and uniform
frame/coordinates representations.
"""
import numpy as np
from typing import Annotated, Literal, Optional, Sequence, Tuple, Union

import t3toolbox.backend.algebra.fv_conversions as fv_conversions
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_operations as ut3_operations
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.common import require_pads_cover
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    't3tangent_to_ut3tangent',
    'ut3tangent_to_t3tangent',
    'ut3_orthogonal_representations',
    'ut3_corewise_frame',
    'ut3frame_to_t3frame',
    't3frame_to_ut3frame',
    'ut3coordinates_to_t3coordinates',
    't3coordinates_to_ut3coordinates',
    't3frameweights_to_ut3frameweights',
    'ut3frameweights_to_t3frameweights',
]


def _pad_stack(
        cores:        Annotated[Sequence[NDArray], Spec(len='d', elm_shape='stack+tail[i]')],
        target_tail:  Annotated[Tuple[int, ...], Spec(value='target_tail')],  # as many axes as tail[i], none smaller
        use_jax:      bool,
) -> Annotated[NDArray, Spec(shape='(d,)+stack+target_tail')]:  # the supercore
    """Zero-pad each (ragged-tailed) core up to ``target_tail`` and stack onto a new leading ``d`` axis.

    The leading ``stack_shape`` (= ``C``) axes are kept; only the trailing core axes are padded. Padding is
    don't-care garbage that the rank masks mark unreal; zeros are the safe fill (``docs/uniform_*``)."""
    xnp, _, _ = get_backend(False, use_jax)
    n_stack = len(cores[0].shape) - len(target_tail)   # = len(C)
    padded = []
    for c in cores:
        pad = ((0, 0),) * n_stack + tuple((0, t - s) for t, s in zip(target_tail, c.shape[n_stack:]))
        padded.append(xnp.pad(c, pad))
    return xnp.stack(padded)


def _broadcast_ranks_over_stack(
        ranks_seq:    Annotated[Sequence[int], Spec(len='L')],      # one rank per edge, L = d or d+1, shared by the stack
        stack_shape:  Annotated[Tuple[int, ...], Spec(value='C')],
) -> Annotated[NDArray, Spec(tags='HOST int', shape='(L,)+C')]:
    """Broadcast a per-edge rank sequence (one ragged object -> ranks shared across its ``C`` stack) to the
    ``(edge,)+stack_shape`` array ``ufv_make_frame_masks`` expects. HOST numpy -- masks are static structure."""
    ones_stack = np.ones(stack_shape, dtype=int)
    return np.stack([r * ones_stack for r in ranks_seq])


def ut3_orthogonal_representations(
        data: Annotated[
            Tuple[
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
            Spec(properties='orthogonal(tt[d-1]) if already_left_orthogonal')
        ],
        already_left_orthogonal: bool = False,

        left_boundary:   Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[0],) | C+(r[0],)')]] = 'ones',
        right_boundary:  Union[None, Literal['ones'], Annotated[NDArray, Spec(shape='(r[d],) | C+(r[d],)')]] = 'ones',
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',    real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(r, nU, r)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(r, nD, r)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(r, nD, r)', real='(mrR[i], mnD[i], mrR[i+1])')],
            Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
            Annotated[
                Tuple[
                    Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nD,)',  value='mnD')],
                    Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nU,)',  value='mnU')],
                    Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(r,)', value='mrL')],
                    Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(r,)', value='mrR')],
                ],
                Spec(name='masks')
            ],
        ],
        Spec(properties='orthonormal frame, squashed if data, prefix masks if data')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',    real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(r, nD, r)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
]:  # returned at the padding nD = min(n, N), nU = min(nD, r r) (a frame may be padded wider); each mask has its real slots
    #   first, but at an open leg mrL[0] = mr[0], mrR[d] = mr[d]
    '''Orthogonal (frame, centers) representation of a uniform Tucker tensor train, on raw ``.data``.

    Backend twin of the frontend ``ut3_orthogonal_representations`` (which wraps this into the OO
    ``UT3BasePoint``). Takes a plain ``UniformTuckerTensorTrain.data`` and returns the **frame** ``.data``
    (supercores + ``shape`` + the rank masks) and the **centers**, two bare coordinate supercores.

    A closed boundary leg is contracted with its vector first
    (:py:func:`~t3toolbox.backend.algebra.ut3_operations.ut3_squash_tails`; the vector has the leg's real length);
    an open leg (``None``) is kept, with its mask, gaps included (:doc:`/boundary_legs`).

    WHY THIS IS A BACKEND FUNCTION (and not something to open-code): the output frame masks are **prefix**
    masks built from the orthogonal-representation *ranks* (``ufv_make_frame_masks`` = ``arange < rank``) --
    they assert the real orthonormal content sits in the **upper-left** ``[0, rank)`` slots of each
    supercore. That is correct ONLY because the orthogonalization is **SVD-based**: the SVD sorts content
    by singular value into the leading slots, with zeros / orthonormal completion trailing. A QR-based
    orthogonalization would scatter the real content across non-prefix positions and these masks would be
    WRONG -- see ``docs/contributor/uniform_svd_prefix_orthogonalization.md``. Building the masks any other way (e.g.
    from raw supercore magnitudes) is the easy mistake this function exists to prevent. The two boundary legs,
    which no sweep re-bases, keep the input's masks.

    The frame masks come from the orthogonal-representation ranks; the centers are read through the frame's
    coordinate masks, the down/up masks and the frame left/right masks shifted by one (a coordinate occupies one
    TT slot, not a boundary edge -- hence ``left[:-1]`` / ``right[1:]``;
    :py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`).
    '''
    s = match_types(ut3_orthogonal_representations, locals())
    if already_left_orthogonal and s['d'] > 1:   # before the leg is closed: the claim is about the input
        fv_conversions.require_left_orthogonality_kept(
            left_boundary, int(np.asarray(data[3][1][0]).sum(axis=-1).max(initial=0)))
    data = ut3_operations.ut3_squash_tails(data, left_boundary, right_boundary)
    if already_left_orthogonal:                      # no sweep re-bases the bonds first, and the next one reads prefixes
        data = ut3_masking._real_slots_first(data, ends=False)
    tk_sc, tt_sc, shape, (tkm, ttm) = data
    masked_tk, masked_tt = ut3_masking.ut3_apply_masks(data)   # zero the garbage before the SVD sweep

    # fv_conversions.t3_orthogonal_representations is polymorphic (accepts uniform supercores) and
    # SVD-based; uniform_masks makes every SVD in the sweep PAD-SAFE (at a numerically
    # rank-deficient point a black-box SVD may put sigma~0 completion columns in padded slots, which
    # the masks then erase -- a lost tangent direction).
    (c_down, c_up, lc, rc), (tkv, ttv) = fv_conversions.t3_orthogonal_representations(
        (masked_tk, masked_tt), already_left_orthogonal=already_left_orthogonal, left_boundary=None,
        right_boundary=None, uniform_masks=(shape, tkm, ttm))

    down_ranks, up_ranks, left_ranks, right_ranks = ranks.compute_orthogonal_representation_ranks(
        shape, tkm.sum(axis=-1), ttm.sum(axis=-1), left_boundary=None, right_boundary=None)

    nD, nU, rL, rR = c_down.shape[-2], c_up.shape[-2], lc.shape[-1], rc.shape[-1]
    dm, um, lm, rm = ufv_masking.ufv_make_frame_masks(down_ranks, up_ranks, left_ranks, right_ranks, nD, nU, rL, rR)
    lm, rm = np.array(lm), np.array(rm)
    lm[0], rm[-1] = ttm[0], ttm[-1]                            # the boundary legs: the input's masks

    frame_data = (c_down, c_up, lc, rc, shape, (dm, um, lm, rm))
    return frame_data, (tkv, ttv)


def ut3_corewise_frame(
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
) -> Annotated[
    Tuple[
        Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        Annotated[Tuple[int, ...], Spec(name='shape',                 value='(N[0],...,N[d-1])')],
        Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(n,)',   value='mn')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(r,)', value='mr')],
            ],
            Spec(name='masks')
        ],
    ],
    Spec(properties='squashed if data, minimal ranks if data, prefix masks if data')
]:  # (B, G, G, G, shape, (tucker, tucker, tt, tt) masks)
    '''The uniform **corewise** frame: the twin of :py:func:`t3_corewise_frame`, carrying the
    ``(B, G, G, G)`` supercores and the matching ``(tucker, tucker, tt, tt)`` frame mask set.

    The mask half is the part worth naming -- the corewise frame's four mask slots are the plain
    tensor's two, doubled, and getting that pairing wrong produces a frame that validates but gauges
    the wrong slots.'''
    match_types(ut3_corewise_frame, locals())
    tucker_sc, tt_sc, shape, (tucker_mask, tt_mask) = data
    return (tucker_sc, tt_sc, tt_sc, tt_sc, tuple(shape),
            (tucker_mask, tucker_mask, tt_mask, tt_mask))


def ut3frame_to_t3frame(
        x: Tuple[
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
) -> Union[
    Tuple[Tuple[NDArray, ...], ...],  # (down_cores, up_cores, left_cores, right_cores), if unstacked
    Tuple,                            # else a nested tree (shaped like stack_shape) of those
]:
    '''Convert a uniform UT3Frame ``.data`` to ragged ``T3Frame`` core-tuples (or a nested tree, if stacked).

    The physical mode dims are a contiguous prefix, so they slice ``[:Ni]`` (from the ``shape`` ints, no
    argwhere); only the *rank* masks scatter, so they are extracted with ``np.argwhere`` (HOST numpy --
    masks are host). The supercores may be jax; advanced-indexing them with the host int indices is fine.
    '''
    match_types(ut3frame_to_t3frame, locals())
    (down_supercore, up_supercore, left_supercore, right_supercore,
     shape, (down_mask, up_mask, frame_left_mask, frame_right_mask)) = x
    stack_shape = down_supercore.shape[1:-2]
    d = down_supercore.shape[0]

    if not stack_shape:  # unstacked -> one ragged (down, up, left, right) core set
        down_cores, up_cores, left_cores, right_cores = [], [], [], []
        for ind in range(d):
            down_inds = np.argwhere(down_mask[ind]).reshape(-1)
            up_inds   = np.argwhere(up_mask[ind]).reshape(-1)
            left_a    = np.argwhere(frame_left_mask[ind]).reshape(-1)
            left_b    = np.argwhere(frame_left_mask[ind + 1]).reshape(-1)
            right_a   = np.argwhere(frame_right_mask[ind]).reshape(-1)
            right_b   = np.argwhere(frame_right_mask[ind + 1]).reshape(-1)
            Ni = shape[ind]

            down_cores.append( down_supercore[ind][down_inds, :][:, :Ni])
            up_cores.append(   up_supercore[ind][left_a, :, :][:, up_inds, :][:, :, right_b])
            left_cores.append( left_supercore[ind][left_a, :, :][:, down_inds, :][:, :, left_b])
            right_cores.append(right_supercore[ind][right_a, :, :][:, down_inds, :][:, :, right_b])

        return tuple(down_cores), tuple(up_cores), tuple(left_cores), tuple(right_cores)

    all_T3Bs = []
    for ii in range(down_supercore.shape[1]):
        xi = (
            down_supercore[:, ii], up_supercore[:, ii], left_supercore[:, ii], right_supercore[:, ii],
            shape,
            (down_mask[:, ii], up_mask[:, ii], frame_left_mask[:, ii], frame_right_mask[:, ii]),
        )
        all_T3Bs.append(ut3frame_to_t3frame(xi))
    return tuple(all_T3Bs)


def t3frame_to_ut3frame(
        frame_data: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        N:   Optional[int] = None,  # padded mode dim   (default max(shape))
        nD:  Optional[int] = None,  # padded down rank  (default max(down_ranks))
        nU:  Optional[int] = None,  # padded up rank    (default max(up_ranks))
        rL:  Optional[int] = None,  # padded left rank  (default max(left_ranks + (right_ranks[d],)))
        rR:  Optional[int] = None,  # padded right rank (default max(right_ranks))
) -> Annotated[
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
    Spec(properties='orthonormal frame if frame_data, squashed if frame_data, minimal ranks if frame_data, prefix masks')
]:  # at the padded widths N, nD, nU, rL, rR
    '''Pack a ragged ``T3Frame`` core-tuple into uniform frame ``.data`` (supercores + shape + masks).

    Inverse of :py:func:`ut3frame_to_t3frame`. A *single* ragged frame has ranks shared across its ``C``
    stack, so the masks come out **uniform across the stack** (varying-rank uniform batches arise only by
    ``stack``-ing a heterogeneous tree). Pads each family to common dims (default: max over modes; pass
    ``N``/``nD``/``nU``/``rL``/``rR`` to force larger) and records the real extents as prefix masks
    (``ufv_make_frame_masks``; the real content lands in the upper-left, so the prefix masks are correct). The default
    left width also covers the right basis's size at bond ``d``, as a uniform frame must for the sampling engine to
    read its base point (:py:mod:`~t3toolbox.backend.sampling.sampling_variables`, "Masking on the uniform layout");
    :py:func:`t3coordinates_to_ut3coordinates` covers it too.
    '''
    s = match_types(t3frame_to_ut3frame, locals())
    down_cores, up_cores, left_cores, right_cores = frame_data
    use_jax = tree_contains_jax(frame_data)
    stack_shape = s['C']
    shape, down_ranks, up_ranks, left_ranks, right_ranks = s['N'], s['nD'], s['nU'], s['rL'], s['rR']

    N  = max(shape)       if N  is None else N
    nD = max(down_ranks)  if nD is None else nD
    nU = max(up_ranks)    if nU is None else nU
    rL = max(left_ranks + right_ranks[-1:]) if rL is None else rL      # covers the right basis at bond d
    rR = max(right_ranks) if rR is None else rR
    require_pads_cover([('N', N, max(shape)), ('nD', nD, max(down_ranks)), ('nU', nU, max(up_ranks)),
                        ('rL', rL, max(left_ranks)), ('rR', rR, max(right_ranks))])

    down_sc  = _pad_stack(down_cores,  (nD, N),     use_jax)
    up_sc    = _pad_stack(up_cores,    (rL, nU, rR), use_jax)
    left_sc  = _pad_stack(left_cores,  (rL, nD, rL), use_jax)
    right_sc = _pad_stack(right_cores, (rR, nD, rR), use_jax)

    masks = ufv_masking.ufv_make_frame_masks(
        _broadcast_ranks_over_stack(down_ranks,  stack_shape),
        _broadcast_ranks_over_stack(up_ranks,    stack_shape),
        _broadcast_ranks_over_stack(left_ranks,  stack_shape),
        _broadcast_ranks_over_stack(right_ranks, stack_shape),
        nD, nU, rL, rR,
    )
    return down_sc, up_sc, left_sc, right_sc, shape, masks


def ut3coordinates_to_t3coordinates(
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
) -> Union[
    Tuple[Tuple[NDArray, ...], Tuple[NDArray, ...]],  # (tucker_coordinates, tt_coordinates), if unstacked
    Tuple,                                            # else a nested tree (shape stack_shape) of those
]:
    '''Convert uniform coordinates ``(V, H)`` to ragged coordinates ``(V, H)`` (or a tree of them, if stacked).

    Coordinates twin of :py:func:`ut3frame_to_t3frame`. ``masks`` are those of the coordinates' legs: at a frame,
    its gauge-shifted masks (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`). The physical
    mode dim is a prefix (slices ``[:Ni]`` from ``shape``); the rank masks scatter, so they extract with
    ``np.argwhere`` (HOST numpy). The coordinate tt-core ``H_i`` has shape ``(rLi, nDi, rR(i+1))`` -- left/down/right
    masks index its three axes.
    '''
    match_types(ut3coordinates_to_t3coordinates, locals())
    tucker_coordinates, tt_coordinates = coordinates
    vdown, vup, vleft, vright = masks
    stack_shape = tucker_coordinates.shape[1:-2]
    d = tucker_coordinates.shape[0]

    if not stack_shape:  # unstacked -> one ragged (tucker_coordinates, tt_coordinates)
        tucker_cores, tt_cores = [], []
        for ind in range(d):
            down_inds  = np.argwhere(vdown[ind]).reshape(-1)
            up_inds    = np.argwhere(vup[ind]).reshape(-1)
            left_inds  = np.argwhere(vleft[ind]).reshape(-1)
            right_inds = np.argwhere(vright[ind]).reshape(-1)
            Ni = shape[ind]

            tucker_cores.append(tucker_coordinates[ind][up_inds, :][:, :Ni])
            tt_cores.append(   tt_coordinates[ind][left_inds, :, :][:, down_inds, :][:, :, right_inds])

        return tuple(tucker_cores), tuple(tt_cores)

    all_T3Vs = []
    for ii in range(tucker_coordinates.shape[1]):
        all_T3Vs.append(ut3coordinates_to_t3coordinates(
            (tucker_coordinates[:, ii], tt_coordinates[:, ii]), shape,
            (vdown[:, ii], vup[:, ii], vleft[:, ii], vright[:, ii])))
    return tuple(all_T3Vs)


def t3coordinates_to_ut3coordinates(
        coordinates_data: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='S+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='S+(rL[i], nD[i], rR[i+1])')],
        ],
        N:   Optional[int] = None,  # padded mode dim   (default max(shape))
        nD:  Optional[int] = None,  # padded down rank  (default max(down_ranks))
        nU:  Optional[int] = None,  # padded up rank    (default max(up_ranks))
        rL:  Optional[int] = None,  # padded left rank  (default max(left_ranks + (right_ranks[d],)))
        rR:  Optional[int] = None,  # padded right rank (default max(right_ranks))
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+S+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='H', shape='(d,)+S+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # at the padded widths N, nD, nU, rL, rR
    '''Pack ragged coordinates ``(V, H)`` into uniform coordinates ``(V, H)``, the real blocks in the leading
    slots and zeros elsewhere.

    Inverse of :py:func:`ut3coordinates_to_t3coordinates`. The default widths are those of
    :py:func:`t3frame_to_ut3frame` for the frame of these coordinates; at that frame's widths, the result is read
    through its gauge-shifted masks (:py:func:`~t3toolbox.backend.algebra.ufv_masking.ufv_coordinate_masks`).
    '''
    match_types(t3coordinates_to_ut3coordinates, locals())
    tucker_cores, tt_cores = coordinates_data
    use_jax = tree_contains_jax(coordinates_data)

    shape       = tuple(int(V.shape[-1]) for V in tucker_cores)   # (N0,...,N(d-1))
    down_ranks  = tuple(int(H.shape[-2]) for H in tt_cores)       # (d,) nDi
    up_ranks    = tuple(int(V.shape[-2]) for V in tucker_cores)   # (d,) nUi
    left_ranks  = tuple(int(H.shape[-3]) for H in tt_cores)       # (d,) rLi  (per-slot left bond)
    right_ranks = tuple(int(H.shape[-1]) for H in tt_cores)       # (d,) rR(i+1) (per-slot right bond)

    N  = max(shape)       if N  is None else N
    nD = max(down_ranks)  if nD is None else nD
    nU = max(up_ranks)    if nU is None else nU
    rL = max(left_ranks + right_ranks[-1:]) if rL is None else rL      # covers the right basis at bond d
    rR = max(right_ranks) if rR is None else rR
    require_pads_cover([('N', N, max(shape)), ('nD', nD, max(down_ranks)), ('nU', nU, max(up_ranks)),
                        ('rL', rL, max(left_ranks)), ('rR', rR, max(right_ranks))])

    tkv = _pad_stack(tucker_cores, (nU, N),     use_jax)
    ttv = _pad_stack(tt_cores,     (rL, nD, rR), use_jax)
    return tkv, ttv


def t3tangent_to_ut3tangent(
        frame: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down',  len='d', elm_shape='C+(nD[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='up',    len='d', elm_shape='C+(rL[i], nU[i], rR[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='left',  len='d', elm_shape='C+(rL[i], nD[i], rL[i+1])')],
            Annotated[Sequence[NDArray], Spec(name='right', len='d', elm_shape='C+(rR[i], nD[i], rR[i+1])')],
        ],
        coordinates: Tuple[
            Annotated[Sequence[NDArray], Spec(name='V', len='d', elm_shape='K+C+(nU[i], N[i])')],
            Annotated[Sequence[NDArray], Spec(name='H', len='d', elm_shape='K+C+(rL[i], nD[i], rR[i+1])')],
        ],
        N:   Optional[int] = None,  # padded mode dim   (default max(shape))
        nD:  Optional[int] = None,  # padded down rank  (default max(down_ranks))
        nU:  Optional[int] = None,  # padded up rank    (default max(up_ranks))
        rL:  Optional[int] = None,  # padded left rank  (default max(left_ranks + (right_ranks[d],)))
        rR:  Optional[int] = None,  # padded right rank (default max(right_ranks))
) -> Tuple[
    Annotated[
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
        Spec(properties='orthonormal frame if frame_data, squashed if frame_data, minimal ranks if frame_data, prefix masks')
    ],
    Tuple[
        Annotated[NDArray, Spec(name='V', shape='(d,)+K+C+(nU, N)',      real='(mnU[i], N[i])')],
        Annotated[NDArray, Spec(name='H', shape='(d,)+K+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
    ],
]:  # at the padded widths N, nD, nU, rL, rR
    '''Pack a ragged tangent (or cotangent), its frame and its coordinates, into a uniform one at one set of widths:
    :py:func:`t3frame_to_ut3frame` and :py:func:`t3coordinates_to_ut3coordinates` together.
    :py:func:`ut3tangent_to_t3tangent` is the way back.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox as t3t
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
    >>> np.random.seed(0)
    >>> frame = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 2, 1))).frame
    >>> v = t3t.MANIFOLD.randn(frame)
    >>> uframe, ucoordinates = ufv_conversions.t3tangent_to_ut3tangent(frame.data, v.coordinates, N=8)
    >>> print([c.shape for c in ucoordinates])
    [(3, 3, 8), (3, 2, 3, 2)]
    >>> _, (V, H) = ufv_conversions.ut3tangent_to_t3tangent(uframe, ucoordinates)
    >>> print(all(np.array_equal(a, b) for a, b in zip(V + H, v.coordinates[0] + v.coordinates[1])))
    True
    '''
    match_types(t3tangent_to_ut3tangent, locals())
    uniform_frame = t3frame_to_ut3frame(frame, N, nD, nU, rL, rR)
    down, up, left, right = uniform_frame[:4]
    widths = dict(N=down.shape[-1], nD=down.shape[-2], nU=up.shape[-2], rL=left.shape[-1], rR=right.shape[-1])
    return uniform_frame, t3coordinates_to_ut3coordinates(coordinates, **widths)


def ut3tangent_to_t3tangent(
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
) -> Union[
    Tuple[Tuple[Tuple[NDArray, ...], ...], Tuple[Tuple[NDArray, ...], Tuple[NDArray, ...]]],  # the frame and the coordinates, if unstacked
    Tuple,                                                                                    # else a nested tree (shaped like K+C) of those
]:
    '''The ragged frame and coordinates of a uniform tangent (or cotangent). Stacked, a nested tuple shaped like ``K + C``
    of such pairs, since the ranks may differ over ``C``; the vectors at one frame share its arrays.'''
    s = match_types(ut3tangent_to_t3tangent, locals())
    K, C = s['K'], s['C']
    masks = ufv_masking.ufv_coordinate_masks_over_stack(frame_data[5], C, K + C)
    frames, vectors = ut3frame_to_t3frame(frame_data), ut3coordinates_to_t3coordinates(coordinates, frame_data[4], masks)

    def pairs(frames, vectors, n_K, n_C):
        if n_K > 0:
            return tuple(pairs(frames, v, n_K - 1, n_C) for v in vectors)
        if n_C > 0:
            return tuple(pairs(f, v, 0, n_C - 1) for f, v in zip(frames, vectors))
        return frames, vectors

    return pairs(frames, vectors, len(K), len(C))


def t3frameweights_to_ut3frameweights(
        weights: Tuple[
            Annotated[Sequence[NDArray], Spec(name='down_weights',  len='d', elm_shape='C+(nD[i],)')],
            Annotated[Sequence[NDArray], Spec(name='up_weights',    len='d', elm_shape='C+(nU[i],)')],
            Annotated[Sequence[NDArray], Spec(name='left_weights',  len='d', elm_shape='C+(rL[i],)')],
            Annotated[Sequence[NDArray], Spec(name='right_weights', len='d', elm_shape='C+(rR[i+1],)')],
        ],
        nD:  Optional[int] = None,  # padded down rank  (default max); pass to match the tangent's pad
        nU:  Optional[int] = None,  # padded up rank    (default max)
        rL:  Optional[int] = None,  # padded left rank  (default max)
        rR:  Optional[int] = None,  # padded right rank (default max)
) -> Tuple[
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
]:  # at the padded widths nD, nU, rL, rR
    """Pack a ragged ``T3FrameWeights`` into uniform frame-weight supercores + masks (the ``.data`` layout).

    The frame-weight twin of :py:func:`t3frame_to_ut3frame`, and simpler: each family is one vector per
    edge, so only the last axis is padded, and there is no physical ``shape`` (weights live on internal
    edges only). The ``C`` stack is carried through untouched -- a frame weight is **frame-like**, so it
    never grows a ``K`` axis (``docs/contributor/weighted_internals.md``, "A weight batches with the frame").

    Pass ``nD``/``nU``/``rL``/``rR`` to match the padding of the tangent these weights will pair with
    (e.g. from ``frame.uniform_structure``); the defaults pad tightly to the weights' own max ranks.
    """
    s = match_types(t3frameweights_to_ut3frameweights, locals())
    use_jax = tree_contains_jax(weights)
    stack_shape = s['C']

    sizes = []
    for fam, override in zip(weights, (nD, nU, rL, rR)):
        sizes.append(max(w.shape[-1] for w in fam) if override is None else override)
    require_pads_cover([(name, size, max(w.shape[-1] for w in fam))
                        for name, size, fam in zip(('nD', 'nU', 'rL', 'rR'), sizes, weights)])

    supercores = tuple(_pad_stack(fam, (size,), use_jax) for fam, size in zip(weights, sizes))
    # prefix_mask, not the masking layer: weighting and masking each call the shared neutral primitive.
    masks = tuple(prefix_mask(_broadcast_ranks_over_stack([w.shape[-1] for w in fam], stack_shape), size)
                  for fam, size in zip(weights, sizes))
    return supercores + (masks,)


def ut3frameweights_to_t3frameweights(
        weights: Tuple[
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
) -> Union[
    Tuple[Tuple[NDArray, ...], ...],  # (down, up, left, right) ragged families, if unstacked
    Tuple,                            # else a nested tree (shaped like C) of those
]:
    """Convert uniform frame-weight supercores + masks back to ragged ``T3FrameWeights`` families.

    The frame-weight twin of :py:func:`ut3frame_to_t3frame`. As there, a **stacked** weight returns a
    *tree* of ragged weights (a varying-rank stack has no single ragged representation), and the real slots
    are selected *through the masks* rather than by slicing a prefix, since a mask may be gappy after
    ``+``/``x`` (``docs/uniform_masks_vs_ranks.md``).
    """
    match_types(ut3frameweights_to_t3frameweights, locals())
    supercores, masks = weights[:4], weights[4]

    stack_shape = supercores[0].shape[1:-1]   # C

    if not stack_shape:  # unstacked -> one ragged 4-tuple of families
        return tuple(tuple(w[m] for m, w in zip(list(mask), list(sc)))
                     for sc, mask in zip(supercores, masks))

    return tuple(
        ut3frameweights_to_t3frameweights(
            tuple(sc[:, ii] for sc in supercores) + (tuple(m[:, ii] for m in masks),))
        for ii in range(supercores[0].shape[1])
    )
