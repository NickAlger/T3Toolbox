# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""Orthogonalization for uniform supercores -- SVD-based, so the real slots of an edge that is orthogonalized are a deterministic prefix.
The boundary legs, and the edges that a function does not touch, keep their masks, gaps included.

Supercore-level sweeps, their core-level mirrors, and ``ut3_orthogonality_residual``. Why SVD
rather than QR is load-bearing: ``docs/contributor/uniform_svd_prefix_orthogonalization.md``; the
mask-aware **pad-safe** SVD the sweeps use is derived in ``docs/pad_safe_svd.tex``.
"""
import numpy as np
from typing import Annotated, Optional, Tuple

import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.tt_orthogonalization as orth
import t3toolbox.backend.base.linalg as linalg
from t3toolbox.backend.base.common import *
from t3toolbox.backend.base.type_patterns import Spec, match_types

__all__ = [
    'down_orthogonalize_tucker_supercores',
    'up_orthogonalize_tt_supercores',
    'ut3_down_orthogonalize_tucker_cores',
    'ut3_up_orthogonalize_tt_cores',
    'ut3_left_orthogonalize_tt_cores',
    'ut3_right_orthogonalize_tt_cores',
    'ut3_orthogonality_residual',
]


def ut3_orthogonality_residual(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        side: str,  # 'left' or 'right', in any case
) -> Annotated[NDArray, Spec(shape='C')]:  # the largest deviation of the masked cores, 0 when exact
    '''Uniform analog of :py:func:`t3_orthogonality_residual`: non-enforcing check of left/right-orthogonal
    form (Tucker supercores down-orthogonal AND TT supercores left/right-orthogonal), **per stack element**.

    Compares each masked supercore's Gram against ``diag(mask)`` (the masked rows/cols are zero, so the
    identity is restricted to the real block). The boundary TT core (last for left, first for right) is the
    center remainder and is not checked. Reduced over the **non-stack** axes (the leading mode index ``d``
    and the two gram axes), so the result has shape ``stack_shape``.
    '''
    match_types(ut3_orthogonality_residual, locals())
    side = side.lower()
    if side not in ('left', 'right'):
        raise ValueError("side must be 'left' or 'right'; got %r" % (side,))
    use_jax = tree_contains_jax(cores)
    xnp, _, _ = get_backend(True, use_jax)

    tucker_sc, tt_sc = ut3_masking.ut3_apply_masks(cores, shape, masks)  # guards: masks must be host (not traced)
    tucker_mask, tt_mask = masks                          # bool rank masks (constant operands below)
    n, r = tucker_sc.shape[-2], tt_sc.shape[-1]

    Mt = xnp.einsum('...io,...jo->...ij', tucker_sc, tucker_sc)          # (d,)+stack+(n,n)
    resid = xnp.max(xnp.abs(Mt - xnp.eye(n) * tucker_mask[..., None, :]), axis=(0, -2, -1), initial=0.0)  # -> stack_shape; a width may be 0
    if tt_sc.shape[0] == 1:
        # d = 1: no interior bond, the single TT core is the center remainder -- only the Tucker term applies
        # (a max over the empty interior would raise). Mirrors the ragged twin's loop over an empty tuple.
        return resid

    interior = tt_mask[1:-1]                                              # interior bonds 1..d-1
    if side == 'left':                                                    # modes 0..d-2, right bonds
        M = xnp.einsum('...aib,...aic->...bc', tt_sc[:-1], tt_sc[:-1])
    else:                                                                 # modes 1..d-1, left bonds
        M = xnp.einsum('...aib,...cib->...ac', tt_sc[1:], tt_sc[1:])
    resid_tt = xnp.max(xnp.abs(M - xnp.eye(r) * interior[..., None, :]), axis=(0, -2, -1), initial=0.0)   # -> stack_shape
    return xnp.maximum(resid, resid_tt)

# Each function re-masks on entry; the SVD remainder R = ss.Vt has ss=0 in padded slots, so no garbage
# propagates. Ranks shrink to the structural minimum the SVD produces, and the masks are recomputed to
# match (minimal-for-free). See docs/contributor/uniform_svd_prefix_orthogonalization.md.
#
# The rank recurrences and the masks made from them are computed where the masks are (mask_numpy): on the host for host masks, also
# beside supercores on jax, and there constants of a compiled program; on jax for masks on jax.


def _left_orthogonalized_tt_ranks(
        tt_ranks:      Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')],
        tucker_ranks:  Annotated[NDArray, Spec(tags='int', shape='(d,)+C')],
) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:  # the left-to-right recurrence
    d = tucker_ranks.shape[0]
    new = [tt_ranks[0]]
    for i in range(d - 1):
        new.append(mask_numpy(tt_ranks).minimum(new[i] * tucker_ranks[i], tt_ranks[i + 1]))
    new.append(tt_ranks[d])
    return mask_numpy(tt_ranks).stack(new)


def _right_orthogonalized_tt_ranks(
        tt_ranks:      Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')],
        tucker_ranks:  Annotated[NDArray, Spec(tags='int', shape='(d,)+C')],
) -> Annotated[NDArray, Spec(tags='int', shape='(d+1,)+C')]:  # the right-to-left recurrence
    d = tucker_ranks.shape[0]
    new = [None] * (d + 1)
    new[d] = tt_ranks[d]
    for i in range(d - 1, 0, -1):
        new[i] = mask_numpy(tt_ranks).minimum(tucker_ranks[i] * new[i + 1], tt_ranks[i])
    new[0] = tt_ranks[0]
    return mask_numpy(tt_ranks).stack(new)


def _tt_left_sweep_pad_masks(
        bond_masks:      Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        mid_masks:       Annotated[NDArray, Spec(tags='bool', shape='(d,)+C+(n,)',   value='mn')],  # the middle index's
        new_bond_ranks:  Annotated[NDArray, Spec(tags='int',  shape='(d+1,)+C')],                   # the sweep's recurrence
) -> Optional[
    Tuple[
        Annotated[NDArray, Spec(name='rows', tags='bool', shape='(e,)+C+(rn,)')],  # rn = r n
        Annotated[NDArray, Spec(name='cols', tags='bool', shape='(e,)+C+(r,)')],
        Annotated[NDArray, Spec(name='outs', tags='bool', shape='(e,)+C+(r,)')],
    ]
]:  # one row per step, e = d-1; None if d = 1
    """Per-step pad masks for the left-orientation TT sweep scan (:py:func:`tt_left_orthogonalize`
    with ``pad_masks=``), every argument in the orientation of the EXECUTED sweep. Step ``j`` SVDs the left unfolding ``(bond_j * mid_j, bond_{j+1})``:
    rows = kron(recurrence bond ``j``, mid ``j``), cols = the ORIGINAL bond ``j+1`` mask, out =
    recurrence bond ``j+1`` (zeroing the don't-care completion columns keeps the pushed chain
    bitwise-clean for the next step's pad-safe SVD). For the RIGHT sweep pass everything reversed
    along the mode axis (``[::-1]``) -- the executed scan runs on the reversed chain. HOST numpy.

    The sweep does not re-base its first bond (the boundary leg it starts from), so step 0 reads that
    bond's own mask, which may have gaps; the bonds it re-bases come out as prefixes."""
    d = mid_masks.shape[0]
    if d <= 1:
        return None
    r = bond_masks.shape[-1]
    rows, cols, outs = [], [], []
    for j in range(d - 1):
        lm = bond_masks[0] if j == 0 else prefix_mask(new_bond_ranks[j], r)
        kron2 = lm[..., :, None] & mid_masks[j][..., None, :]
        rows.append(kron2.reshape(kron2.shape[:-2] + (-1,)))
        cols.append(bond_masks[j + 1])
        outs.append(prefix_mask(new_bond_ranks[j + 1], r))
    xnp = mask_numpy(bond_masks, mid_masks)
    return xnp.stack(rows), xnp.stack(cols), xnp.stack(outs)


def _require_width(
        mask:   Optional[Annotated[NDArray, Spec(tags='bool', shape='stack+(k,)')]],
        width:  int,
        text:   str,  # 'f: the mask', and what its width is, for the error
) -> None:  # raises ValueError unless k = width
    if mask is not None and mask.shape[-1] != width:
        raise ValueError('%s = %d; it has shape %s' % (text, width, tuple(mask.shape)))


def _zero_slots_appended(
        A:      NDArray,
        axis:   int,  # counted from the end: -1, -2
        width:  int,  # at least the present one
) -> NDArray:  # A with zero slots appended along axis, up to width
    xnp, _, _ = get_backend(True, is_jax_ndarray(A))
    more = [(0, 0)] * A.ndim
    more[axis] = (0, width - A.shape[axis])
    return A if width == A.shape[axis] else xnp.pad(A, more)


def down_orthogonalize_tucker_supercores(
        tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',      real='(mn[i], N[i])')],
        tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, n, rR)', real='(mrL[i], mn[i], mrR[i+1])')],

        row_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(N,)')]] = None,              # the mode slots, real for o < N[i]
        col_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(n,)', value='mn')]] = None,  # the rank slots
        out_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(n,)', value='mm')]] = None,  # the new rank slots
) -> Tuple[
    Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',      real='(mm[i], N[i])')],
    Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(rL, n, rR)', real='(mrL[i], mm[i], mrR[i+1])')],
]:  # at the widths given; the first min(N, n) slots hold the orthonormal rows, and the others are zero
    """Bare batched Tucker SVD on supercores: rows orthonormal over the mode
    index, remainder pushed into the TT cores. The SVD core of :py:func:`ut3_down_orthogonalize_tucker_cores`;
    also reused by the T3-SVD sweep (which manages its own truncation masks). The rounding error in each row of a
    Tucker core is relative to that row, so rows of very different sizes lose no digits. The widths are those given: a mode of
    width ``N`` has at most ``N`` orthonormal rows, and with ``n > N`` the last ``n - N`` slots of the result are zero.

    The cores are read through the masks: what they hold in a slot that is not real does not reach the real slots of
    the result. Each mask left out (``None``) says that every slot is real. The bonds have no mask here, since each
    pair of bond slots is worked on by itself: a slot that is padding stays padding. With ``row_mask`` or ``col_mask`` the SVD is
    the **pad-safe** one (:py:func:`~t3toolbox.backend.base.linalg.pad_safe_svd`):
    at a numerically rank-deficient point the sigma~0 completion columns stay OFF the padding (a
    black-box SVD may place them in padded slots, which the masks then erase: a lost tangent
    direction). ``out_mask`` additionally zeroes the don't-care completion columns beyond the output rank."""
    match_types(down_orthogonalize_tucker_supercores, locals())
    use_jax = tree_contains_jax((tucker_supercore, tt_supercore))
    xnp, _, _ = get_backend(True, use_jax)
    M_o_i = tucker_supercore.swapaxes(-2, -1)
    n = M_o_i.shape[-1]
    _require_width(out_mask, n, 'down_orthogonalize_tucker_supercores: the width of out_mask is n')
    if not (row_mask is None and col_mask is None):
        row_mask, col_mask = (np.ones(size, dtype=bool) if m is None else m for m, size in zip((row_mask, col_mask), M_o_i.shape[-2:]))
        M_o_i = M_o_i * (row_mask[..., :, None] & col_mask[..., None, :])
    U_o_x, R_x_i = linalg._orthonormal_and_remainder(M_o_i, row_mask, col_mask)      # R exactly 0 where i is not real, so tt_supercore needs no masking
    U_o_x, R_x_i = _zero_slots_appended(U_o_x, -1, n), _zero_slots_appended(R_x_i, -2, n)     # min(N, n) vectors, at the width n
    if out_mask is not None:
        U_o_x = U_o_x * out_mask[..., None, :]
    new_tt = xnp.einsum('...aib,...xi->...axb', tt_supercore, R_x_i)
    new_tk = U_o_x.swapaxes(-1, -2)
    return new_tk, new_tt


def ut3_down_orthogonalize_tucker_cores(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mm[i], mr[i+1])')],
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks')
    ],
]:  # at the widths of cores; the new Tucker ranks are m[i] = min(N[i], n[i])
    """Orthogonalize the Tucker cores (rows orthonormal over the mode index), pushing the remainder up
    into the TT cores. Core-local -> one batched SVD over ``(d,)+stack``. Tucker rank -> min(shape, rank); the widths stay."""
    match_types(ut3_down_orthogonalize_tucker_cores, locals())
    use_jax = tree_contains_jax(cores)
    xnp, _, _ = get_backend(True, use_jax)

    mtk, mtt = ut3_masking.ut3_apply_masks(cores, shape, masks)
    tkm, ttm = masks                                # bool rank masks

    stack = mtk.shape[1:-2]
    n_, N_ = mtk.shape[-2], mtk.shape[-1]
    shape_arr = np.asarray(shape).reshape((mtk.shape[0],) + (1,) * len(stack))
    new_tucker_ranks = mask_numpy(masks).minimum(tkm.sum(axis=-1), shape_arr)

    new_tk, new_tt = down_orthogonalize_tucker_supercores(
        mtk, mtt,
        row_mask=prefix_mask(shape_arr, N_), col_mask=tkm,
        out_mask=prefix_mask(new_tucker_ranks, n_))

    new_tkm = prefix_mask(new_tucker_ranks, new_tk.shape[-2])
    return (new_tk, new_tt), (new_tkm, ttm)


def up_orthogonalize_tt_supercores(
        tucker_supercore:  Annotated[NDArray, Spec(shape='(d,)+C+(n, N)',      real='(mn[i], N[i])')],
        tt_supercore:      Annotated[NDArray, Spec(shape='(d,)+C+(rL, n, rR)', real='(mrL[i], mn[i], mrR[i+1])')],

        row_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(ab,)')]] = None,             # the pairs of bond slots, ab = rL rR
        col_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(n,)', value='mn')]] = None,  # the rank slots
        out_mask:  Optional[Annotated[NDArray, Spec(tags='bool', shape='(d,)+~C+(n,)', value='mm')]] = None,  # the new rank slots
) -> Tuple[
    Annotated[NDArray, Spec(name='V', shape='(d,)+C+(n, N)',      real='(mm[i], N[i])')],
    Annotated[NDArray, Spec(name='U', shape='(d,)+C+(rL, n, rR)', real='(mrL[i], mm[i], mrR[i+1])')],  # up-orthogonal
]:  # at the widths given; the first min(rL rR, n) slots hold the orthonormal vectors, and the others are zero
    """Bare batched TT-up SVD on supercores: the TT mode index becomes orthonormal
    over the bonds, the remainder pushed down into the Tucker core. The SVD core of
    :py:func:`ut3_up_orthogonalize_tt_cores`; also reused by the orthogonal-representation sweep
    (``fv_conversions.t3_orthogonal_representations`` via ``ufv_conversions``), which manages its own ranks/masks afterward.
    The masks are as in :py:func:`down_orthogonalize_tucker_supercores`: the cores are read through them, and each one left out (``None``) says that
    every slot is real. ``row_mask`` is over the pairs ``(a, b)`` of bond slots, flattened with ``b`` running fastest. The mode has no mask here: a mode
    slot that is padding stays padding. The widths are those given: with ``n > rL rR`` the last slots of the result are zero."""
    match_types(up_orthogonalize_tt_supercores, locals())
    use_jax = tree_contains_jax((tucker_supercore, tt_supercore))
    xnp, _, _ = get_backend(True, use_jax)
    d = tt_supercore.shape[0]
    stack = tt_supercore.shape[1:-3]
    rL, n, rR = tt_supercore.shape[-3:]
    H_ab_i = tt_supercore.swapaxes(-1, -2).reshape((d,) + stack + (rL * rR, n))
    _require_width(row_mask, rL * rR, 'up_orthogonalize_tt_supercores: the width of row_mask is rL rR')
    _require_width(out_mask, n, 'up_orthogonalize_tt_supercores: the width of out_mask is n')
    if row_mask is None and col_mask is None:
        U_ab_x, ss, WT_x_i = xnp.linalg.svd(H_ab_i, full_matrices=False)
    else:
        # pad-safe: sigma~0 completions stay off the padded (a,b)/rank slots
        row_mask, col_mask = (np.ones(size, dtype=bool) if m is None else m for m, size in zip((row_mask, col_mask), H_ab_i.shape[-2:]))
        H_ab_i = H_ab_i * (row_mask[..., :, None] & col_mask[..., None, :])
        U_ab_x, ss, WT_x_i = linalg.pad_safe_svd(H_ab_i, row_mask, col_mask)
    C_x_i = xnp.einsum('...x,...xi->...xi', ss, WT_x_i)                    # exactly 0 where i is not real, so tucker_supercore needs no masking
    U_ab_x, C_x_i = _zero_slots_appended(U_ab_x, -1, n), _zero_slots_appended(C_x_i, -2, n)       # min(rL rR, n) vectors, at the width n
    if out_mask is not None:
        U_ab_x = U_ab_x * out_mask[..., None, :]
    new_tt = U_ab_x.reshape((d,) + stack + (rL, rR, n)).swapaxes(-1, -2)   # (d,)+stack+(rL,n,rR)
    new_tk = xnp.einsum('...xi,...io->...xo', C_x_i, tucker_supercore)     # (d,)+stack+(n,N)
    return new_tk, new_tt


def ut3_up_orthogonalize_tt_cores(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mm[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mm[i], mr[i+1])')],
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mm')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks')
    ],
]:  # at the widths of cores; the new Tucker ranks are m[i] = min(n[i], r[i] r[i+1])
    """Up-orthogonalize the TT cores (mode index orthonormal over the bonds), pushing the remainder down
    into the Tucker cores. Core-local -> one batched SVD. Tucker rank -> min(rank, rL*rR); the widths stay."""
    match_types(ut3_up_orthogonalize_tt_cores, locals())
    mtk, mtt = ut3_masking.ut3_apply_masks(cores, shape, masks)
    tkm, ttm = masks                                # bool rank masks

    n_, r_ = mtk.shape[-2], mtt.shape[-1]
    tt_ranks = ttm.sum(axis=-1)  # int (d+1,)+stack
    new_tucker_ranks = mask_numpy(masks).minimum(tkm.sum(axis=-1), tt_ranks[:-1] * tt_ranks[1:])
    kron_ab = ttm[:-1][..., :, None] & ttm[1:][..., None, :]              # (d,)+stack+(rL,rR)

    new_tk, new_tt = up_orthogonalize_tt_supercores(
        mtk, mtt,
        row_mask=kron_ab.reshape(kron_ab.shape[:-2] + (-1,)), col_mask=tkm,
        out_mask=prefix_mask(new_tucker_ranks, n_))

    new_tkm = prefix_mask(new_tucker_ranks, new_tt.shape[-2])
    return (new_tk, new_tt), (new_tkm, ttm)


def _rebased_bond_masks(
        bond_masks:      Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(r,)', value='mr')],  # the input's
        new_bond_ranks:  Annotated[NDArray, Spec(tags='int',  shape='(d+1,)+C')],                   # the sweep's ranks
        r:               int,                                                                           # the padded width
) -> Annotated[NDArray, Spec(tags='bool', shape='(d+1,)+C+(q,)', value='mq')]:
    """The TT bond masks after a left or right sweep: the interior bonds are re-based by the sweep's SVDs, so
    their real slots are a prefix; the two boundary legs are not, so they keep their masks, gaps included."""
    new = prefix_mask(new_bond_ranks, r)
    return with_entry(with_entry(new, 0, bond_masks[0]), -1, bond_masks[-1])


def ut3_left_orthogonalize_tt_cores(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])')],
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')],
        ],
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks')
    ],
]:  # q[0] = r[0], q[i+1] = min(q[i] n[i], r[i+1]) for i < d-1, q[d] = r[d]
    """Left-orthogonalize the TT cores (shared polymorphic sweep). Bond ranks: L->R recurrence."""
    match_types(ut3_left_orthogonalize_tt_cores, locals())
    use_jax = tree_contains_jax(cores)
    xnp, _, _ = get_backend(True, use_jax)

    mtk, mtt = ut3_masking.ut3_apply_masks(cores, shape, masks)    # the Tucker supercore is returned masked
    tkm, ttm = masks                                # bool rank masks
    new_tt_ranks = _left_orthogonalized_tt_ranks(ttm.sum(axis=-1), tkm.sum(axis=-1))
    new_tt = orth.tt_left_orthogonalize(mtt, pad_masks=_tt_left_sweep_pad_masks(ttm, tkm, new_tt_ranks))
    new_ttm = _rebased_bond_masks(ttm, new_tt_ranks, new_tt.shape[-1])
    return (mtk, new_tt), (tkm, new_ttm)


def ut3_right_orthogonalize_tt_cores(
        cores: Tuple[
            Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
            Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(r, n, r)', real='(mr[i], mn[i], mr[i+1])')],
        ],
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        masks: Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(r,)', value='mr')],
        ],
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='tucker_supercore', shape='(d,)+C+(n, N)',    real='(mn[i], N[i])')],
        Annotated[NDArray, Spec(name='tt_supercore',     shape='(d,)+C+(q, n, q)', real='(mq[i], mn[i], mq[i+1])')],
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='tucker_edge_mask', tags='bool', shape='(d,)+C+(n,)',   value='mn')],
            Annotated[NDArray, Spec(name='tt_edge_mask',     tags='bool', shape='(d+1,)+C+(q,)', value='mq')],
        ],
        Spec(properties='squashed if masks, minimal ranks(N[i]) if masks, prefix masks if masks')
    ],
]:  # q[d] = r[d], q[i] = min(n[i] q[i+1], r[i]) for i > 0, q[0] = r[0]
    """Right-orthogonalize the TT cores (shared polymorphic sweep). Bond ranks: R->L recurrence."""
    match_types(ut3_right_orthogonalize_tt_cores, locals())
    use_jax = tree_contains_jax(cores)
    xnp, _, _ = get_backend(True, use_jax)

    mtk, mtt = ut3_masking.ut3_apply_masks(cores, shape, masks)    # the Tucker supercore is returned masked
    tkm, ttm = masks                                # bool rank masks
    new_tt_ranks = _right_orthogonalized_tt_ranks(ttm.sum(axis=-1), tkm.sum(axis=-1))
    new_tt = orth.tt_right_orthogonalize(                      # executed as a LEFT sweep on the
        mtt, pad_masks=_tt_left_sweep_pad_masks(               # reversed chain -> reversed masks
            ttm[::-1], tkm[::-1], new_tt_ranks[::-1]))
    new_ttm = _rebased_bond_masks(ttm, new_tt_ranks, new_tt.shape[-1])
    return (mtk, new_tt), (tkm, new_ttm)
