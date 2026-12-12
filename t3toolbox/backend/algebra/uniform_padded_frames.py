# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The padded frame at a zero-padded rank increase, on uniform frame data, in BLOCK LAYOUT.

Every rank slot of a padded frame is ``[old block | new block]``: the old frame's supercores as given (any mask pattern,
junk masked to zero once), then the completion, each padded to one width with its own mask. Tucker slots are
``[Na | Ka]`` and bond slots ``[Rb | Kb]``, so the only positional fact is the split ``(Na, Rb)``.

``ufv_empty_frame`` is the frame of the zero tensor (``Na = 0``, ``Rb = 1``). ``ufv_padded_frame`` is the hint-free start,
the uniform twin of ``padded_frames.fv_padded_frame``: the same seeds (every store's slot-indexed rows of its keyed Gaussian
stream, generated on the host at the size of the store's ragged matricization or unfolding and placed at the real rows in
their ragged row-major order), completed by ``linalg.pad_safe_pinned_completion``, one batched completion per store.
``utv_align_padded_frame`` is one alignment step, the uniform twin of ``padded_frames.tv_align_padded_frame``: the maps over modes are batched contractions, the
sweeps scans with module-level bodies, and every edge's completion one ``linalg.pad_safe_svd``. The host prepares the
masks, selections and group tables; the arithmetic is one jittable kernel, run eagerly here.
``ufv_compact_frame`` gathers a frame junk-last at a level's widths. ``ufv_aligned_padded_frame`` is the loop, the
twin of ``padded_frames.fv_aligned_padded_frame`` (the same schedule and pair stop rule), compacted at exit; it runs
eagerly, or under ``use_jit`` as ONE ``jax.jit`` of the whole loop.
"""
import functools as ft
import time
import typing as typ
import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.algebra.padded_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                             ALIGN_TOL, ALIGN_ALTERNATE, _seed_rows, _unfold, _fold, _root,
                                             _new_coordinates, _edge_content, _left_message_step,
                                             _right_message_step, _jitted, _STORE_LETTERS, _COLOURS, _update_stores)

__all__ = [
    'ufv_empty_frame',
    'ufv_padded_frame',
    'ufv_padded_centers',
    'utv_align_padded_frame',
    'ufv_compact_frame',
    'ufv_aligned_padded_frame',
]

UFrameData = typ.Tuple[NDArray, NDArray, NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]
#   down (d,)+C+(nD, N), up (d,)+C+(rL, nU, rR), left (d,)+C+(rL, nD, rL), right (d,)+C+(rR, nD, rR), shape (len=d),
#   masks HOST bool (down (d,)+C+(nD,), up (d,)+C+(nU,), left (d+1,)+C+(rL,), right (d+1,)+C+(rR,)); block layout: nU = nD, rL = rR
UVariationsData = typ.Tuple[NDArray, NDArray, typ.Tuple[int, ...], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]
#   V (d,)+C+(nU, N), H (d,)+C+(rL, nD, rR), shape, variation masks; only V, H are read (masked with the frame's own masks)


def _rank_array(
        rank_spec:    typ.Union[typ.Sequence[int], NDArray],  # len=length, or HOST int (length,)+C
        length:       int,                                    # d or d+1
        stack_shape:  typ.Tuple[int, ...],                    # C
        name:         str,                                    # for the message
) -> NDArray:                                                 # HOST int, (length,)+C
    """Ranks per stack element: a sequence broadcast over the stack, or a full array checked."""
    arr = np.asarray(rank_spec)
    if not np.issubdtype(arr.dtype, np.integer):
        raise TypeError('%s must be integers; got dtype %s' % (name, arr.dtype))
    if arr.shape == (length,):
        return np.broadcast_to(arr.reshape((length,) + (1,) * len(stack_shape)), (length,) + stack_shape)
    if arr.shape == (length,) + stack_shape:
        return arr
    raise ValueError('%s has shape %s; expected (%d,) or (%d,)+C = %s' % (name, arr.shape, length, length,
                                                                        (length,) + stack_shape))


def _pad_trailing(
        A:       NDArray,             # (...,)+(a1, ..., ak)
        widths:  typ.Sequence[int],   # len=k, each >= a
) -> NDArray:                         # (...,)+widths: A in the leading slots, zeros elsewhere
    """Junk slots appended (zeros); nothing moves."""
    nl = A.ndim - len(widths)
    return linalg.pad_or_truncate(A, [(0, 0)] * nl + [(0, w - a) for w, a in zip(widths, A.shape[nl:])])


def _pad_mask(
        mask:   NDArray,   # HOST bool, (...,)+(w,)
        width:  int,       # >= w
) -> NDArray:              # HOST bool, (...,)+(width,): False appended
    """A mask with junk slots appended."""
    return np.concatenate([mask, np.zeros(mask.shape[:-1] + (width - mask.shape[-1],), dtype=bool)], axis=-1)


def _store_seeds(
        store:   str,       # 'up' | 'left' | 'right'
        keys:    NDArray,   # HOST int, (M,): each core's mode
        rows_a:  NDArray,   # HOST bool, (M,)+C+(wa,): the matricization's or unfolding's first row slot, real slots
        rows_b:  NDArray,   # HOST bool, (M,)+C+(wb,): the second row slot (a-major rows)
        pins:    NDArray,   # HOST bool, (M,)+C+(w,): the old columns' mask (its sum: the old width)
        count:   NDArray,   # HOST int, (M,)+C: the new columns
        width:   int,       # the completion block's width, >= every count
        seed:    int,
) -> typ.Tuple[
    NDArray,   # seeds. HOST float, (M,)+C+(wa*wb, width): the ragged convention's seed rows at the real rows, junk zero
    NDArray,   # the real rows. HOST bool, (M,)+C+(wa*wb,)
]:
    """The hint-free convention's seeds of one store, per core and stack element, placed at the real rows of the store's
    matricization or unfolding (in flat slot order: the ragged row-major order, since the masks keep the real slots in order)."""
    lead = rows_a.shape[:-1]
    wa, wb = rows_a.shape[-1], rows_b.shape[-1]
    real = (rows_a[..., :, None] & rows_b[..., None, :]).reshape(lead + (wa * wb,))
    old = pins.sum(axis=-1)
    seeds = np.zeros(lead + (wa * wb, width))
    for index in np.ndindex(*lead):                                     # host bookkeeping, per core and element
        k = int(count[index])
        if k:
            r = np.flatnonzero(real[index])
            seeds[index][r, :k] = _seed_rows(store, int(keys[index[0]]), seed, int(old[index]), k, r.size).T
    return seeds, real


def _store_completion(
        P:            NDArray,   # (M,)+C+(rows, w): the old cores matricized or unfolded at the new widths (zero off their real rows)
        pinned_mask:  NDArray,   # HOST bool, (M,)+C+(w,): the old columns' mask
        seeds:        NDArray,   # HOST float, (M,)+C+(rows, width): from _store_seeds
        real:         NDArray,   # HOST bool, (M,)+C+(rows,): the real rows of the matricization or unfolding
        count:        NDArray,   # HOST int, (M,)+C: the new columns
) -> NDArray:                    # (M,)+C+(rows, width): the completion, real columns first, junk bitwise zero
    """One store's completion, batched over its cores: the seeds completed against the old columns (pad-safe)."""
    xnp, _, _ = get_backend(True, tree_contains_jax(P))
    width = seeds.shape[-1]
    if width == 0:
        return xnp.zeros(P.shape[:-1] + (0,), dtype=P.dtype)
    return linalg.pad_safe_pinned_completion(P, pinned_mask, xnp.asarray(seeds, dtype=P.dtype),
                                             prefix_mask(count, width), real)


def ufv_empty_frame(
        shape:        typ.Sequence[int],        # len=d, the real mode sizes
        N:            typ.Optional[int] = None, # the padded mode size; None = max(shape)
        stack_shape:  typ.Sequence[int] = (),   # C
        use_jax:      bool = False,             # array-free constructor: chooses the supercore type (masks are always host)
) -> typ.Tuple[                                 # the frame of the zero tensor (Na = 0, Rb = 1; default float):
    NDArray,               # down.  shape=(d,)+C+(0, N)
    NDArray,               # up.    shape=(d,)+C+(1, 0, 1)
    NDArray,               # left.  shape=(d,)+C+(1, 0, 1)
    NDArray,               # right. shape=(d,)+C+(1, 0, 1)
    typ.Tuple[int, ...],   # shape, len=d
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # masks, HOST bool: down/up (d,)+C+(0,); left/right (d+1,)+C+(1,), True at left bond 0 and right bond d only
]:
    """The frame of the zero tensor in block layout: its orthogonal representation's prefix masks at widths (0, 0, 1, 1).

    Examples
    --------
    >>> import t3toolbox.backend.algebra.uniform_padded_frames as uniform_padded_frames
    >>> down, up, left, right, shape, masks = uniform_padded_frames.ufv_empty_frame((5, 6, 7), stack_shape=(2,))
    >>> print(down.shape, up.shape, shape)
    (3, 2, 0, 7) (3, 2, 1, 0, 1) (5, 6, 7)
    >>> print(masks[2][:, 0].ravel().tolist())         # left masks, stack element 0: real at bond 0 only
    [True, False, False, False]
    """
    xnp, _, _ = get_backend(True, use_jax)
    d = len(shape)
    C = tuple(stack_shape)
    N = max(shape) if N is None else int(N)
    if N < max(shape):
        raise ValueError('N = %d is below the largest mode size %d' % (N, max(shape)))
    zeros = np.zeros((d,) + C, dtype=int)
    bonds = np.zeros((d + 1,) + C, dtype=int)
    bonds[0], bonds[d] = 1, 1
    stores = ranks.compute_orthogonal_representation_ranks(shape, zeros, bonds)
    masks = ufv_masking.ufv_make_frame_masks(*stores, 0, 0, 1, 1)
    cores = tuple(xnp.zeros((d,) + C + (1, 0, 1)) for _ in range(3))
    return (xnp.zeros((d,) + C + (0, N)),) + cores + (tuple(int(n) for n in shape), masks)


def ufv_padded_frame(
        old_frame_data:  UFrameData,                                  # the old frame at its own widths, any mask pattern, stack C
        tucker_ranks:    typ.Union[typ.Sequence[int], NDArray],       # len=d, or HOST int (d,)+C (per stack element)
        tt_ranks:        typ.Union[typ.Sequence[int], NDArray],       # len=d+1, or HOST int (d+1,)+C

        sharing:         typ.Optional[typ.Sequence] = None,           # len=d group labels; None = unshared
        seed:            int = ZERO_FRAME_SEED,                       # the keyed seed streams
) -> typ.Tuple[
    UFrameData,            # block layout: [old block | new block] per slot, old frame as given (junk zeroed), completions real-first
    typ.Tuple[int, int],   # split (Na, Rb): the static old-block widths
]:
    """The hint-free padded frame in block layout: the old frame in the old blocks, the completions by the hint-free convention."""
    D0, U0, L0, R0, shape, masks = old_frame_data
    require_concrete_masks(*masks)
    xnp, _, _ = get_backend(True, tree_contains_jax((D0, U0, L0, R0)))
    mD0, mU0, mL0, mR0 = (np.asarray(m, dtype=bool) for m in masks)
    d = len(shape)
    C = tuple(D0.shape[1:-2])
    N = int(D0.shape[-1])
    dtype = D0.dtype

    old = (mD0.sum(axis=-1), mU0.sum(axis=-1), mL0.sum(axis=-1), mR0.sum(axis=-1))   # per element, HOST int
    layout = ranks.compute_orthogonal_representation_ranks(shape, old[0], old[2])
    for name, have, want in zip(('down', 'up', 'left', 'right'), old, layout):
        if not np.array_equal(have, want):
            raise ValueError('old_frame_data: the %s masks count %s; an orthogonal representation with these down and '
                             'left counts has %s' % (name, have.tolist(), want.tolist()))
    tucker = _rank_array(tucker_ranks, d, C, 'tucker_ranks')
    tt = _rank_array(tt_ranks, d + 1, C, 'tt_ranks')
    if np.any(tt[0] != 1) or np.any(tt[-1] != 1):
        raise ValueError("the target boundary TT ranks are not 1; a frame's boundary bonds are 1")
    target = ranks.compute_orthogonal_representation_ranks(shape, tucker, tt)
    kD, kU, kL, kR = (np.asarray(t) - o for t, o in zip(target, old))   # the completion counts, HOST int
    for name, k in zip(('down', 'up', 'left', 'right'), (kD, kU, kL, kR)):
        if np.any(k < 0):
            raise ValueError('the target %s stores are below the old frame\'s: the target ranks must contain the old '
                             'structure' % name)

    Na, Rb = max(D0.shape[-2], U0.shape[-2]), max(L0.shape[-1], R0.shape[-1])
    Ka, Kb = int(max(kD.max(), kU.max())), int(max(kL.max(), kR.max()))
    nT, rT = Na + Ka, Rb + Kb
    D0, U0, L0, R0 = ufv_masking.ufv_apply_frame_masks(old_frame_data)              # masked once
    D0, U0 = _pad_trailing(D0, (Na, N)), _pad_trailing(U0, (Rb, Na, Rb))
    L0, R0 = _pad_trailing(L0, (Rb, Na, Rb)), _pad_trailing(R0, (Rb, Na, Rb))
    mD0, mU0, mL0, mR0 = _pad_mask(mD0, Na), _pad_mask(mU0, Na), _pad_mask(mL0, Rb), _pad_mask(mR0, Rb)
    mD = np.concatenate([mD0, prefix_mask(kD, Ka)], axis=-1)
    mU = np.concatenate([mU0, prefix_mask(kU, Ka)], axis=-1)
    mL = np.concatenate([mL0, prefix_mask(kL, Kb)], axis=-1)
    mR = np.concatenate([mR0, prefix_mask(kR, Kb)], axis=-1)

    # -- Tucker: one completion per sharing group, batched over the groups (a group's key is its first mode)
    groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
    for group in groups:
        if any(not np.array_equal(mD0[i], mD0[group[0]]) or not np.array_equal(kD[i], kD[group[0]]) for i in group):
            raise ValueError('sharing group %r: unequal old down masks or Tucker counts; a shared factor needs one '
                             'layout per group' % (group,))
    first = np.array([group[0] for group in groups])
    group_of = np.array([next(g for g, group in enumerate(groups) if i in group) for i in range(d)])
    seeds = np.zeros((len(groups),) + C + (N, Ka))
    old_D = mD0[first].sum(axis=-1)                                     # (G,)+C: the old Tucker widths
    for g, f in enumerate(first):                                       # host bookkeeping: each group's keyed stream,
        for index in np.ndindex(*C):                                    #   per stack element
            k = int(kD[(f,) + index])
            if k:
                seeds[(g,) + index][:shape[f], :k] = _seed_rows('down', int(f), seed, int(old_D[(g,) + index]), k,
                                                                shape[f]).T
    mN = prefix_mask(np.asarray(shape), N)                              # (d, N)
    new_D = linalg.pad_safe_pinned_completion(
        D0[first].swapaxes(-2, -1), mD0[first], xnp.asarray(seeds, dtype=dtype),
        prefix_mask(kD[first], Ka), mN[first].reshape((len(groups),) + (1,) * len(C) + (N,)))
    D = xnp.concatenate([D0[first[group_of]], new_D[group_of].swapaxes(-2, -1)], axis=-2)   # tied within groups

    # -- left cores 0 .. d-2: new columns in the (a, n) unfolding; the end core left[d-1] below
    P_L = _unfold(_pad_trailing(L0[:d - 1], (rT, nT, Rb)), -1)
    seeds_L, real_L = _store_seeds('left', np.arange(d - 1), mL[:d - 1], mD[:d - 1], mL0[1:d], kL[1:d], Kb, seed)
    new_L = _store_completion(P_L, mL0[1:d], seeds_L, real_L, kL[1:d])
    L = xnp.concatenate([xnp.concatenate([P_L, new_L], axis=-1).reshape((d - 1,) + C + (rT, nT, rT)),
                         _end_core(L0[d - 1], old[2][-1] == 0, (mL[-2], mD[-1], mL[-1]), (rT, nT, rT))[None]], axis=0)
    # -- right cores 1 .. d-1: new rows in the (n, b) unfolding; the end core right[0] below
    P_R = _unfold(_pad_trailing(R0[1:], (Rb, nT, rT)), -3)
    seeds_R, real_R = _store_seeds('right', np.arange(1, d), mD[1:], mR[2:], mR0[1:d], kR[1:d], Kb, seed)
    new_R = _store_completion(P_R, mR0[1:d], seeds_R, real_R, kR[1:d])
    R = xnp.concatenate([_end_core(R0[0], old[3][0] == 0, (mR[0], mD[0], mR[1]), (rT, nT, rT))[None],
                         xnp.moveaxis(xnp.concatenate([P_R, new_R], axis=-1).reshape((d - 1,) + C + (nT, rT, rT)),
                                      -1, -3)], axis=0)
    # -- up cores, all modes: new up slots in the (a, b) bond space
    P_U = _unfold(_pad_trailing(U0, (rT, Na, rT)), -2)
    seeds_U, real_U = _store_seeds('up', np.arange(d), mL[:-1], mR[1:], mU0, kU, Ka, seed)
    new_U = _store_completion(P_U, mU0, seeds_U, real_U, kU)
    U = xnp.moveaxis(xnp.concatenate([P_U, new_U], axis=-1).reshape((d,) + C + (rT, rT, nT)), -1, -2)
    return (D, U, L, R, tuple(int(n) for n in shape), (mD, mU, mL, mR)), (Na, Rb)


def ufv_padded_centers(
        old_variations:  typ.Optional[UVariationsData],   # the old point's centers as variations .data (Vc_sc, Hc_sc,
                                                          #   shape, variation masks), the second result of
                                                          #   ut3_orthogonal_representations; None: the zero tensor
        frame_data:      UFrameData,                      # a padded frame of the old one: block layout, or compacted
) -> typ.Tuple[
    NDArray,                                              # Vc_sc, (d,)+C+(nU, N) at the frame's widths
    NDArray,                                              # Hc_sc, (d,)+C+(rL, nD, rR) at the frame's widths
]:
    """The centers of the old point at a padded frame: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.padded_frames.fv_padded_centers`.

    On every rank axis the old centers' real slots, in their order, go to the frame's first real slots, and every
    other slot is zero. That is where a padded frame keeps the old frame, in both layouts: the block layout of
    :py:func:`ufv_padded_frame` and of each alignment pass (the old block, then the completion), and the compacted
    result of :py:func:`ufv_aligned_padded_frame` (real slots first). The masks of both arguments are host arrays.
    In the frame's array type and dtype.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.tucker_tensor_train as t3
    >>> import t3toolbox.uniform_tucker_tensor_train as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> import t3toolbox.backend.algebra.ut3_conversions as ut3c
    >>> import t3toolbox.backend.algebra.uniform_padded_frames as upf
    >>> np.random.seed(0)
    >>> x_old = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
    >>> old_frame, old_centers = ufvc.ut3_orthogonal_representations(ut3.UniformTuckerTensorTrain.from_t3(x_old).data)
    >>> frame, _split = upf.ufv_padded_frame(old_frame, (3, 4, 3), (1, 3, 3, 1))
    >>> centers = upf.ufv_padded_centers(old_centers, frame)
    >>> bool(np.allclose(ut3c.ut3_to_dense(ufvo.ufv_point_cores(frame, centers)), x_old.to_dense()))
    True
    """
    xnp, _, _ = get_backend(True, tree_contains_jax(frame_data[:4]))
    dtype = frame_data[0].dtype
    shapes = ufv_operations.ufv_variation_shapes(frame_data)
    if old_variations is None:
        return tuple(xnp.zeros(s, dtype=dtype) for s in shapes)
    require_concrete_masks(*old_variations[3])
    require_concrete_masks(*frame_data[5])
    first = lambda m: np.argsort(~np.asarray(m, dtype=bool), axis=-1, kind='stable')    # real slots first
    place = lambda m: np.argsort(first(m), axis=-1, kind='stable')                     # and back, at m's real slots
    take = lambda A, index, axis: xnp.take_along_axis(A, xnp.asarray(index), axis=axis)
    a3, b3, c3 = (lambda i: i[..., :, None, None]), (lambda i: i[..., None, :, None]), (lambda i: i[..., None, None, :])
    down, up, left, right = old_variations[3]
    V, H = ufv_masking.ufv_apply_variations_masks(old_variations)
    V = take(V, first(up)[..., :, None], -2)
    H = take(take(take(H, a3(first(left)), -3), b3(first(down)), -2), c3(first(right)), -1)
    V = linalg.pad_or_truncate(V, [(0, 0)] * (V.ndim - 2) + [(0, t - a) for t, a in zip(shapes[0][-2:], V.shape[-2:])])
    H = linalg.pad_or_truncate(H, [(0, 0)] * (H.ndim - 3) + [(0, t - a) for t, a in zip(shapes[1][-3:], H.shape[-3:])])
    down, up, left, right = ufv_masking.ufv_variation_masks(frame_data[5])
    V = take(V, place(up)[..., :, None], -2)
    H = take(take(take(H, a3(place(left)), -3), b3(place(down)), -2), c3(place(right)), -1)
    return xnp.asarray(V, dtype=dtype), xnp.asarray(H, dtype=dtype)


# --------------------------------------------------------------------------------------------------
# One alignment step in block layout (the uniform twin of padded_frames.tv_align_padded_frame). Every slot is
# [old block | new block] at the static split (Na, Rb); the P-parts are static slices. Map sites (all modes, or all sharing
# groups, at once) use the d-prefixed contraction twins; scan bodies the plain strings, and they derive the split from
# their operands' shapes (Kb = o.shape[-1], Rb = rT - Kb). Every edge's completion: pad_safe_svd of
# [Abar | Y_perp / (4 |Y_perp|_F)], its triplets after the pins (the old-block mask sum) picked by a host one-hot.
# --------------------------------------------------------------------------------------------------
def _new_coordinates_d(
        X:     NDArray,   # (d,)+C+(a, n, b): cores in their old slot coordinates
        o:     NDArray,   # (d,)+C+(k1, k): the coordinate maps of the edges indexing slot `axis`
        axis:  int,       # -3 | -1
) -> NDArray:             # (d,)+C+(a', n, b'): slot `axis` in the new coordinates
    """:py:func:`padded_frames._new_coordinates` over all modes at once (a bond slot)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((X, o)))
    r = X.shape[axis] - o.shape[-1]
    if axis == -3:
        head, tail = X[..., :r, :, :], contractions.contract('dCxa,dCanb->dCxnb', o, X[..., r:, :, :])
    else:
        head, tail = X[..., :r], contractions.contract('dCxb,dCanb->dCanx', o, X[..., r:])
    return xnp.concatenate([head, tail], axis=axis)


def _pad_safe_basis(
        Abar:   NDArray,   # (...,)+(m, a): the pinned old block, orthonormal on its real columns, junk zero
        pins:   NDArray,   # bool, (...,)+(a,): its real columns
        Yperp:  NDArray,   # (...,)+(m, w): the content, orthogonal to Abar, zero on junk rows
        rows:   NDArray,   # bool, (...,)+(m,): the edge's real rows
) -> NDArray:              # (...,)+(m, min(m, a + w)): the pins, the content by singular value, then real completions
    """The ordered left singular vectors of ``[Abar | Yperp / (4 |Yperp|_F)]`` (a zero content stays zero)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((Abar, Yperp)))
    lead = Yperp.shape[:-2]
    norm = xnp.sqrt(xnp.sum(Yperp * Yperp, axis=(-2, -1), keepdims=True))
    Yn = xnp.where(norm > 0, Yperp / xnp.where(norm > 0, 4.0 * norm, 1.0), 0.0)
    M = xnp.concatenate([xnp.broadcast_to(Abar, lead + Abar.shape[-2:]), Yn], axis=-1)
    col_mask = xnp.concatenate([xnp.broadcast_to(xnp.asarray(pins, dtype=bool), lead + pins.shape[-1:]),
                                xnp.ones(lead + Yn.shape[-1:], dtype=bool)], axis=-1)
    Us, _, _ = linalg.pad_safe_svd(M, xnp.asarray(rows, dtype=bool), col_mask)
    return Us


def _u_edge(
        Abar:   NDArray,   # C+(m, a): the pinned old block
        pins:   NDArray,   # bool, C+(a,): its real columns
        g_old:  NDArray,   # C+(m, k): the old completion in the new coordinates
        Y:      NDArray,   # C+(m, w): the content (g_old itself when the store is transported)
        rows:   NDArray,   # bool, C+(m,): the edge's real rows
        sel:    NDArray,   # bool, C+(a + k1, k1): the one-hot picking the triplets after the pins
) -> typ.Tuple[
    NDArray,   # P+. C+(m, k1): the new completion, junk rows and unselected columns exactly zero
    NDArray,   # o.  C+(k1, k): P+^T g_old
    NDArray,   # movement, shape=C: ||g_old - P+ o||_F
]:
    """One directed edge's new completion, coordinate map and movement (a scan body's edge)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((Abar, g_old, Y, sel)))
    if sel.shape[-1] == 0:                                               # no completion slot
        P = xnp.zeros(Y.shape[:-1] + (0,), dtype=Y.dtype)
    else:
        Us = _pad_safe_basis(Abar, pins, Y - contractions.contract(
            'Cia,Cab->Cib', Abar, contractions.contract('Cia,Cib->Cab', Abar, Y)), rows)
        m = min(Us.shape[-1], sel.shape[-2])
        P = contractions.contract('Cik,Ckb->Cib', Us[..., :m], xnp.asarray(sel)[..., :m, :].astype(Us.dtype))
    o = contractions.contract('Cia,Cib->Cab', P, g_old)
    out = g_old - contractions.contract('Cia,Cab->Cib', P, o)
    return P, o, xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))


def _u_edge_d(
        Abar:   NDArray,   # (d,)+C+(m, a)
        pins:   NDArray,   # bool, (d,)+C+(a,)
        g_old:  NDArray,   # (d,)+C+(m, k)
        Y:      NDArray,   # (d,)+C+(m, w)
        rows:   NDArray,   # bool, (d,)+C+(m,)
        sel:    NDArray,   # bool, (d,)+C+(a + k1, k1)
) -> typ.Tuple[
    NDArray,   # P+. (d,)+C+(m, k1)
    NDArray,   # o.  (d,)+C+(k1, k)
    NDArray,   # movement, (d,)+C
]:
    """:py:func:`_u_edge` for all modes (or all sharing groups) at once."""
    xnp, _, _ = get_backend(True, tree_contains_jax((Abar, g_old, Y)))
    if sel.shape[-1] == 0:
        P = xnp.zeros(Y.shape[:-1] + (0,), dtype=Y.dtype)
    else:
        Us = _pad_safe_basis(Abar, pins, Y - contractions.contract(
            'dCia,dCab->dCib', Abar, contractions.contract('dCia,dCib->dCab', Abar, Y)), rows)
        m = min(Us.shape[-1], sel.shape[-2])
        P = contractions.contract('dCik,dCkb->dCib', Us[..., :m], xnp.asarray(sel[..., :m, :], dtype=Us.dtype))
    o = contractions.contract('dCia,dCib->dCab', P, g_old)
    out = g_old - contractions.contract('dCia,dCab->dCib', P, o)
    return P, o, xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))


def _u_content_d(
        g_old:  NDArray,   # (d,)+C+(m, k): the old completion in the new coordinates
        g_new:  NDArray,   # (d,)+C+(m, kf): the near terms on the far completion
        PhiP:   NDArray,   # (d,)+C+(k, kf): the far messages, completion part
        Xi:     NDArray,   # (d,)+C+(k, z): the far messages' Gram roots
) -> NDArray:              # (d,)+C+(m, kf + z): Y
    """An edge's normal content ``Y = [g_old Phi_P + g_new | g_old Xi]`` for all modes at once."""
    xnp, _, _ = get_backend(True, tree_contains_jax((g_old, g_new, PhiP, Xi)))
    return xnp.concatenate([contractions.contract('dCik,dCkb->dCib', g_old, PhiP) + g_new,
                            contractions.contract('dCik,dCkb->dCib', g_old, Xi)], axis=-1)


def _u_up_messages(
        VP:  NDArray,   # (d,)+C+(Ka, N): the variations' completion rows
        D:   NDArray,   # (d,)+C+(nT, N)
) -> typ.Tuple[
    NDArray,   # PhiU. (d,)+C+(Ka, nT)
    NDArray,   # XiU.  (d,)+C+(Ka, min(N, Ka))
]:
    """The messages of the edges core -> leaf, all modes at once."""
    PhiU = contractions.contract('dCkn,dCun->dCku', VP, D)
    return PhiU, _root(VP.swapaxes(-2, -1) - contractions.contract('dCun,dCku->dCnk', D, PhiU))


def _u_down_messages(
        H_P:  NDArray,   # (d,)+C+(rT, Ka, rT): the tangent cores at the Tucker completion slots
        bL:   NDArray,   # (d,)+C+(rT, Ka, Kb)
        bR:   NDArray,   # (d,)+C+(Kb, Ka, rT)
        U:    NDArray,   # (d,)+C+(rT, nT, rT)
        PhiL: NDArray,   # (d,)+C+(Kb, rT): edge c_i -> c_(i+1); zero at d-1
        XiL:  NDArray,   # (d,)+C+(Kb, Kb)
        PhiR: NDArray,   # (d,)+C+(Kb, rT): edge c_i -> c_(i-1); zero at 0
        XiR:  NDArray,   # (d,)+C+(Kb, Kb)
) -> typ.Tuple[
    NDArray,   # PhiD. (d,)+C+(Ka, nT)
    NDArray,   # XiD.  (d,)+C+(Ka, z)
]:
    """The messages of the edges leaf -> core, all modes at once."""
    xnp, _, _ = get_backend(True, tree_contains_jax((H_P, bL, bR, U, PhiL, XiL, PhiR, XiR)))
    Vb = (H_P + contractions.contract('dCaxk,dCkb->dCaxb', bL, PhiL)
          + contractions.contract('dCkxb,dCka->dCaxb', bR, PhiR))
    rows = [_unfold(contractions.contract('dCaxk,dCkz->dCaxz', bL, XiL), -2),
            _unfold(contractions.contract('dCkxb,dCkz->dCzxb', bR, XiR), -2)]
    PhiD = contractions.contract('dCaxb,dCaub->dCxu', Vb, U)
    W = _unfold(Vb - contractions.contract('dCxu,dCaub->dCaxb', PhiD, U), -2)
    return PhiD, _root(xnp.concatenate([W] + rows, axis=-2))


def _u_left_edge(
        carry:  typ.Tuple[NDArray, NDArray],   # (o_L, Psi_L) of the edge c_(i-1) -> c_i: C+(Kb1, Kb) ;
                                               #   C+(rT1, Kb)
        x:      typ.Tuple[NDArray, ...],       # (H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel) at core i:
                                               #   C+(rT, nT, Kb) ; C+(rT, Ka, Kb) ; C+(Kb, nT, Kb) ; C+(rT, nT, Kb) ;
                                               #   C+(rT1, nT1, Rb) ; C+(Ka1, Ka) ; C+(nT1, Ka) ; C+(Kb, Kb) ; C+(Kb, Kb) ;
                                               #   bool C+(rT1 nT1,) ; bool C+(Rb,) ; bool C+(Rb + Kb1, Kb1)
        on:     bool,                          # False: the store is transported
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (o_L, Psi_L) of the edge c_i -> c_(i+1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (L+_i C+(rT1, nT1, rT1), o_L, Psi_L, movement C)
]:
    """One edge c_i -> c_(i+1) of the left sweep."""
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    o_L, Psi_L = carry
    H_P, U_P, R_P, L_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel = x
    M = (_new_coordinates(_new_coordinates(H_P, o_L, -3), o_D, -2)
         + _new_coordinates(contractions.contract('Cakx,Cnk->Canx', U_P, PsiD), o_L, -3)
         + _new_coordinates(contractions.contract('Cknx,Cak->Canx', R_P, Psi_L), o_D, -2))
    g_new = _unfold(M, -1)
    g_old = _unfold(_new_coordinates(_new_coordinates(L_P, o_L, -3), o_D, -2), -1)
    Abar = _unfold(A, -1)
    Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
    P, o, movement = _u_edge(Abar, pins, g_old, Y, rows, sel)
    F = xnp.concatenate([Abar, P], axis=-1)
    Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
    return (o, Psi), (_fold(F, A.shape[-3:-1] + F.shape[-1:], -1), o, Psi, movement)


def _u_left_edge_step(
        carry:  typ.Tuple[NDArray, NDArray],   # as _u_left_edge
        x:      typ.Tuple[NDArray, ...],       # as _u_left_edge
) -> typ.Tuple[typ.Tuple[NDArray, NDArray], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]:
    """One edge of the left sweep, the store updated (scan body)."""
    return _u_left_edge(carry, x, True)


def _u_left_edge_transport_step(
        carry:  typ.Tuple[NDArray, NDArray],   # as _u_left_edge
        x:      typ.Tuple[NDArray, ...],       # as _u_left_edge
) -> typ.Tuple[typ.Tuple[NDArray, NDArray], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]:
    """One edge of the left sweep, the store transported (scan body)."""
    return _u_left_edge(carry, x, False)


def _u_right_edge(
        carry:  typ.Tuple[NDArray, NDArray],   # (o_R, Psi_R) of the edge c_(i+1) -> c_i: C+(Kb1, Kb) ;
                                               #   C+(rT1, Kb)
        x:      typ.Tuple[NDArray, ...],       # (H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel) at core i:
                                               #   C+(Kb, nT, rT) ; C+(Kb, Ka, rT) ; C+(Kb, nT, Kb) ; C+(Kb, nT, rT) ;
                                               #   C+(Rb, nT1, rT1) ; C+(Ka1, Ka) ; C+(nT1, Ka) ; C+(Kb, Kb) ; C+(Kb, Kb) ;
                                               #   bool C+(nT1 rT1,) ; bool C+(Rb,) ; bool C+(Rb + Kb1, Kb1)
        on:     bool,                          # False: the store is transported
) -> typ.Tuple[
    typ.Tuple[NDArray, NDArray],               # (o_R, Psi_R) of the edge c_i -> c_(i-1)
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # (R+_i C+(rT1, nT1, rT1), o_R, Psi_R, movement C)
]:
    """One edge c_i -> c_(i-1) of the right sweep (run on reversed inputs)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((carry, x)))
    o_R, Psi_R = carry
    H_P, U_P, L_P, R_P, A, o_D, PsiD, PhiP, Xi, rows, pins, sel = x
    M = (_new_coordinates(_new_coordinates(H_P, o_D, -2), o_R, -1)
         + _new_coordinates(contractions.contract('Cxkb,Cnk->Cxnb', U_P, PsiD), o_R, -1)
         + _new_coordinates(contractions.contract('Cxnk,Cbk->Cxnb', L_P, Psi_R), o_D, -2))
    g_new = _unfold(M, -3)
    g_old = _unfold(_new_coordinates(_new_coordinates(R_P, o_D, -2), o_R, -1), -3)
    Abar = _unfold(A, -3)
    Y = _edge_content(g_old, (g_new,), (PhiP,), (Xi,)) if on else g_old
    P, o, movement = _u_edge(Abar, pins, g_old, Y, rows, sel)
    F = xnp.concatenate([Abar, P], axis=-1)
    Psi = contractions.contract('Cia,Cib->Cab', F, g_new)
    return (o, Psi), (_fold(F, F.shape[-1:] + A.shape[-2:], -3), o, Psi, movement)


def _u_right_edge_step(
        carry:  typ.Tuple[NDArray, NDArray],   # as _u_right_edge
        x:      typ.Tuple[NDArray, ...],       # as _u_right_edge
) -> typ.Tuple[typ.Tuple[NDArray, NDArray], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]:
    """One edge of the right sweep, the store updated (scan body)."""
    return _u_right_edge(carry, x, True)


def _u_right_edge_transport_step(
        carry:  typ.Tuple[NDArray, NDArray],   # as _u_right_edge
        x:      typ.Tuple[NDArray, ...],       # as _u_right_edge
) -> typ.Tuple[typ.Tuple[NDArray, NDArray], typ.Tuple[NDArray, NDArray, NDArray, NDArray]]:
    """One edge of the right sweep, the store transported (scan body)."""
    return _u_right_edge(carry, x, False)


def _sweep(
        xscan:   typ.Callable,                 # the backend's scan
        body:    typ.Callable,                 # a module-level scan body
        init:    typ.Tuple[NDArray, ...],      # the carry past the end
        xs:      typ.Tuple[NDArray, ...],      # the per-step inputs, (n,)+... each
        empty:   typ.Tuple[NDArray, ...],      # the outputs of a zero-length sweep (d = 1), (0,)+... each
        reverse: bool,                         # True: from the last step to the first
) -> typ.Tuple[NDArray, ...]:                  # the stacked outputs, in step order
    """A sweep along the mode axis (``xscan`` on reversed inputs for a reverse sweep, outputs reversed back)."""
    if xs[0].shape[0] == 0:
        return empty
    if reverse:
        return tuple(y[::-1] for y in xscan(body, init, tuple(x[::-1] for x in xs))[1])
    return tuple(xscan(body, init, xs)[1])


def _selection(
        pins:    NDArray,   # HOST int, (...,): the pin count (the old-block mask sum)
        k_mask:  NDArray,   # HOST bool, (...,)+(K1,): the output completion mask
        A:       int,       # the old-block width
) -> NDArray:               # HOST bool, (...,)+(A + K1, K1): column j picks triplet pins + j where k_mask[j]
    """The static one-hot selecting an edge's completion triplets (they follow the pins in pad_safe_svd's order)."""
    K1 = k_mask.shape[-1]
    return (np.arange(A + K1)[:, None] == np.asarray(pins)[..., None, None] + np.arange(K1)) & k_mask[..., None, :]


def _end_core(
        old:     NDArray,                          # C+(a, n, b): an end core of the old frame, masked
        empty:   NDArray,                          # HOST bool, C: the old frame has no slot on the outer leg (the zero tensor)
        masks:   typ.Tuple[NDArray, NDArray, NDArray],   # HOST bool, the padded core's three legs' masks, C+(wa,), C+(wn,), C+(wb,)
        widths:  typ.Tuple[int, int, int],         # the padded core's widths (wa, wn, wb)
) -> NDArray:                                      # C+widths
    """An end core of a padded frame: the old core, zero-padded; from the zero tensor, the unit core with its one at
    the first real slot of every leg. Its outer leg gains no slot from a nonzero old point."""
    xnp, _, _ = get_backend(True, tree_contains_jax(old))
    first = [(np.cumsum(m, axis=-1) == 1) & m for m in masks]          # one-hot at each leg's first real slot
    unit = first[0][..., :, None, None] & first[1][..., None, :, None] & first[2][..., None, None, :]
    return xnp.where(empty[..., None, None, None], xnp.asarray(unit, dtype=old.dtype), _pad_trailing(old, widths))


def _utv_align_kernel(
        dynamic:   typ.Tuple[NDArray, ...],   # partition_static's dynamic leaves: the supercores and the variations
        skeleton:  StaticSkeleton,            # the rest: shape, masks, row masks, pins, selections, group tables
        split:     typ.Tuple[int, int],       # (Na, Rb), static
        update:    typ.Tuple[str, ...],       # static: the stores updated (canonical letters); the rest transported
) -> typ.Tuple[
    NDArray,   # D+. (d,)+C+(nT1, N)
    NDArray,   # U+. (d,)+C+(rT1, nT1, rT1)
    NDArray,   # L+. (d,)+C+(rT1, nT1, rT1)
    NDArray,   # R+. (d,)+C+(rT1, nT1, rT1)
    NDArray,   # movement, shape=C
]:
    """The arithmetic of :py:func:`utv_align_padded_frame` (jittable: every static is in ``skeleton``, ``split``, ``update``)."""
    (D, U, L, R), (V, H), host = rebuild_static(dynamic, skeleton)
    shape, masks, (rowD, rowL, rowR, rowU), (pinD, pinL, pinR, pinU), (selD, selL, selR, selU), groups, ends = host
    members, valid, first, group_of = (np.asarray(t) for t in groups)
    xnp, _, xscan = get_backend(True, tree_contains_jax((D, U, L, R, V, H)))
    Na, Rb = split
    d = D.shape[0]
    C = tuple(D.shape[1:-2])
    nT, N = D.shape[-2:]
    rT = L.shape[-1]
    Ka, Kb = nT - Na, rT - Rb
    Ka1, Kb1 = selD.shape[-1], selL.shape[-1]
    nT1, rT1 = Na + Ka1, Rb + Kb1
    dtype = xnp.result_type(D, V)
    zeros = lambda *s: xnp.zeros(s, dtype=dtype)

    D, U, L, R = ufv_masking.ufv_apply_frame_masks((D, U, L, R, shape, masks))            # masked once
    V, H = ufv_masking.ufv_apply_variations_masks((V, H, shape, ufv_masking.ufv_variation_masks(masks)))

    # -- step 1: far-side messages at the old frames
    PhiU, XiU = _u_up_messages(V[..., Na:, :], D)
    zero_msg = (zeros(*C, Kb, rT), zeros(*C, Kb, Kb))
    empty_msg = (zeros(0, *C, Kb, rT), zeros(0, *C, Kb, Kb))
    PhiL, XiL = _sweep(xscan, _left_message_step, zero_msg, (
        H[1:, ..., Rb:, :, :], U[1:, ..., Rb:, Na:, :], L[1:, ..., Rb:, :, Rb:], R[1:], PhiU[1:], XiU[1:]),
        empty_msg, True)
    PhiL, XiL = (xnp.concatenate([m, z[None]], axis=0) for m, z in zip((PhiL, XiL), zero_msg))   # c_i -> c_(i+1)
    PhiR, XiR = _sweep(xscan, _right_message_step, zero_msg, (
        H[:-1, ..., Rb:], U[:-1, ..., Na:, Rb:], R[:-1, ..., Rb:, :, Rb:], L[:-1], PhiU[:-1], XiU[:-1]),
        empty_msg, False)
    PhiR, XiR = (xnp.concatenate([z[None], m], axis=0) for m, z in zip((PhiR, XiR), zero_msg))   # c_i -> c_(i-1)
    PhiD, XiD = _u_down_messages(H[..., Na:, :], L[..., Na:, Rb:], R[..., Rb:, Na:, :], U, PhiL, XiL, PhiR, XiR)

    # -- step 2, the down store's edges (l_i -> c_i): one completion per sharing group, members side by side
    Abar = D[..., :Na, :].swapaxes(-2, -1)                                       # (d,)+C+(N, Na)
    g_old, g_new = D[..., Na:, :].swapaxes(-2, -1), V[..., Na:, :].swapaxes(-2, -1)
    Y = _u_content_d(g_old, g_new, PhiD[..., Na:], XiD) if 'D' in update else g_old
    G, m = members.shape
    Yg = Y[members] * xnp.asarray(valid, dtype=dtype).reshape((G, m) + (1,) * (len(C) + 2))
    Yg = xnp.moveaxis(Yg, 1, -2).reshape((G,) + C + (N, m * Y.shape[-1]))      # missing members zero
    P, _, _ = _u_edge_d(Abar[first], pinD, g_old[first], Yg, rowD, selD)       # (G,)+C+(N, Ka1)
    P = P[group_of]
    Abar = Abar[first[group_of]]                                               # the group's old block, every member
    oD = contractions.contract('dCia,dCib->dCab', P, g_old)
    out = g_old - contractions.contract('dCia,dCab->dCib', P, oD)
    moves = [xnp.sqrt(xnp.sum(out * out, axis=(-2, -1)))]
    PsiD = contractions.contract('dCia,dCib->dCab', xnp.concatenate([Abar, P], axis=-1), g_new)   # (d,)+C+(nT1, Ka)
    D1 = xnp.concatenate([Abar.swapaxes(-2, -1), P.swapaxes(-2, -1)], axis=-2)                # tied within groups

    # -- the left sweep (i = 0 .. d-2) and the right sweep (i = d-1 .. 1)
    zero_edge = (zeros(*C, Kb1, Kb), zeros(*C, rT1, Kb))
    empty_edge = (zeros(0, *C, rT1, nT1, rT1), zeros(0, *C, Kb1, Kb), zeros(0, *C, rT1, Kb), zeros(0, *C))
    L1, oL, PsiL, mvL = _sweep(xscan, _u_left_edge_step if 'L' in update else _u_left_edge_transport_step, zero_edge, (
        H[:-1, ..., Rb:], U[:-1, ..., Na:, Rb:], R[:-1, ..., Rb:, :, Rb:], L[:-1, ..., Rb:],
        _pad_trailing(L[:-1, ..., :Rb, :Na, :Rb], (rT1, nT1, Rb)), oD[:-1], PsiD[:-1], PhiL[:-1, ..., Rb:], XiL[:-1],
        rowL, pinL, selL), empty_edge, False)
    R1, oR, PsiR, mvR = _sweep(xscan, _u_right_edge_step if 'R' in update else _u_right_edge_transport_step, zero_edge, (
        H[1:, ..., Rb:, :, :], U[1:, ..., Rb:, Na:, :], L[1:, ..., Rb:, :, Rb:], R[1:, ..., Rb:, :, :],
        _pad_trailing(R[1:, ..., :Rb, :Na, :Rb], (Rb, nT1, rT1)), oD[1:], PsiD[1:], PhiR[1:, ..., Rb:], XiR[1:],
        rowR, pinR, selR), empty_edge, True)
    moves += [mvL, mvR]

    # -- the up store's edges (c_i -> l_i), all modes at once, with the incoming coordinate maps (zero past the ends)
    oL, PsiL = (xnp.concatenate([z[None], a], axis=0) for a, z in zip((oL, PsiL), zero_edge))   # c_(i-1) -> c_i
    oR, PsiR = (xnp.concatenate([a, z[None]], axis=0) for a, z in zip((oR, PsiR), zero_edge))   # c_(i+1) -> c_i
    M = (_new_coordinates_d(_new_coordinates_d(H[..., Na:, :], oL, -3), oR, -1)
         + _new_coordinates_d(contractions.contract('dCaxk,dCbk->dCaxb', L[..., Na:, Rb:], PsiR), oL, -3)
         + _new_coordinates_d(contractions.contract('dCkxb,dCak->dCaxb', R[..., Rb:, Na:, :], PsiL), oR, -1))
    g_new = _unfold(M, -2)
    g_old = _unfold(_new_coordinates_d(_new_coordinates_d(U[..., Na:, :], oL, -3), oR, -1), -2)
    Abar = _unfold(_pad_trailing(U[..., :Rb, :Na, :Rb], (rT1, Na, rT1)), -2)
    Y = _u_content_d(g_old, g_new, PhiU[..., Na:], XiU) if 'U' in update else g_old
    P, _, mvU = _u_edge_d(Abar, pinU, g_old, Y, rowU, selU)
    U1 = _fold(xnp.concatenate([Abar, P], axis=-1), (rT1, nT1, rT1), -2)
    moves.append(mvU)

    # -- the end cores: the old block, or where it is empty (the zero tensor's frame) the unit core
    (empty_L, masks_L), (empty_R, masks_R) = ends
    L1 = xnp.concatenate([L1, _end_core(L[d - 1, ..., :Rb, :Na, :Rb], empty_L, masks_L, (rT1, nT1, rT1))[None]], axis=0)
    R1 = xnp.concatenate([_end_core(R[0, ..., :Rb, :Na, :Rb], empty_R, masks_R, (rT1, nT1, rT1))[None], R1], axis=0)
    movement = xnp.max(xnp.concatenate([mv.reshape((-1,) + C) for mv in moves], axis=0), axis=0)
    return D1, U1, L1, R1, movement


def utv_align_padded_frame(
        frame_data:       UFrameData,                                        # block layout, any mask pattern in either block
        variations_data:  UVariationsData,                                   # a tangent vector at `frame_data`
        split:            typ.Tuple[int, int],                               # (Na, Rb), static

        tucker_ranks:     typ.Optional[typ.Union[typ.Sequence[int], NDArray]] = None,   # len=d or HOST int (d,)+C; None = the frame's own
        tt_ranks:         typ.Optional[typ.Union[typ.Sequence[int], NDArray]] = None,   # len=d+1 or HOST int (d+1,)+C; None = the frame's own

        sharing:          typ.Optional[typ.Sequence] = None,                 # len=d group labels; None = unshared
        update:           typ.Collection[str] = ('D', 'U', 'L', 'R'),        # static; as tv_align_padded_frame
) -> typ.Tuple[
    UFrameData,   # new blocks at the output widths (the counts' maxima), real-first; old blocks as given
    NDArray,      # movement, shape=C
]:
    """One alignment step in block layout: the uniform twin of ``padded_frames.tv_align_padded_frame``."""
    update = _update_stores(update)
    D, U, L, R, shape, masks = frame_data
    V, H = variations_data[0], variations_data[1]
    require_concrete_masks(*masks)
    mD, mU, mL, mR = (np.asarray(m, dtype=bool) for m in masks)
    shape = tuple(int(n) for n in shape)
    d = len(shape)
    C = tuple(D.shape[1:-2])
    nT, N = int(D.shape[-2]), int(D.shape[-1])
    rT = int(L.shape[-1])
    Na, Rb = (int(w) for w in split)
    core = (d,) + C + (rT, nT, rT)
    for name, A, want in (('down', D, (d,) + C + (nT, N)), ('up', U, core), ('left', L, core), ('right', R, core),
                          ('tucker variations', V, (d,) + C + (nT, N)), ('tt variations', H, core),
                          ('down mask', mD, (d,) + C + (nT,)), ('up mask', mU, (d,) + C + (nT,)),
                          ('left mask', mL, (d + 1,) + C + (rT,)), ('right mask', mR, (d + 1,) + C + (rT,))):
        if tuple(A.shape) != want:
            raise ValueError('%s has shape %s; block layout (nD = nU = %d, rL = rR = %d) gives %s'
                             % (name, tuple(A.shape), nT, rT, want))
    if not (0 <= Na <= nT and 1 <= Rb <= rT):
        raise ValueError('split %r is outside the widths (nT, rT) = (%d, %d)' % ((Na, Rb), nT, rT))

    old = (mD[..., :Na].sum(-1), mU[..., :Na].sum(-1), mL[..., :Rb].sum(-1), mR[..., :Rb].sum(-1))   # HOST int
    own = (mD.sum(-1), mU.sum(-1), mL.sum(-1), mR.sum(-1))
    for which, counts in (('old-block', old), ('frame', own)):
        layout = ranks.compute_orthogonal_representation_ranks(shape, counts[0], counts[2])
        bounds = (counts[2][0], counts[3][-1])                                    # the tensor's boundary legs
        if any(not np.array_equal(c, w) for c, w in zip(counts, layout)) or any(np.any(b != 1) for b in bounds):
            raise ValueError('the %s masks do not count an orthogonal representation (stores %r, which its down and left '
                             'counts give as %r, boundary bonds 1)' % (which, [c.tolist() for c in counts],
                                                                      [w.tolist() for w in layout]))
    if (tucker_ranks is None) != (tt_ranks is None):
        raise ValueError('give both output rank sequences (tucker_ranks, tt_ranks) or neither')
    out = own
    if tucker_ranks is not None:
        tt = _rank_array(tt_ranks, d + 1, C, 'tt_ranks')
        if np.any(tt[0] != 1) or np.any(tt[-1] != 1):
            raise ValueError("the output boundary TT ranks are not 1; a frame's boundary bonds are 1")
        out = ranks.compute_orthogonal_representation_ranks(shape, _rank_array(tucker_ranks, d, C, 'tucker_ranks'), tt)
    out = tuple(np.broadcast_to(np.asarray(s), np.shape(o)) for s, o in zip(out, old))
    for store, letter, o, s1, s in zip(('down', 'up', 'left', 'right'), _STORE_LETTERS, old, out, own):
        if np.any(o > s1) or np.any(s1 > s):
            raise ValueError('%s stores: old %s, output %s, frame %s; the old block must fit the output and the output '
                             'the frame' % (store, o.tolist(), s1.tolist(), s.tolist()))
        if letter not in update and np.any(s1 < s):
            raise ValueError('%s stores are truncated (%s -> %s) but not updated: a pass may not both transport and '
                             'truncate' % (store, s.tolist(), s1.tolist()))
    groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape)
    for group in groups:
        f = group[0]
        if any(not (np.array_equal(old[0][i], old[0][f]) and np.array_equal(out[0][i], out[0][f])
                    and np.array_equal(own[0][i], own[0][f]) and np.array_equal(mD[i, ..., :Na], mD[f, ..., :Na]))
               for i in group):
            raise ValueError('sharing group %r: unequal Tucker stores or old down masks; a shared factor needs one layout '
                             'per group' % (group,))

    k1 = tuple(np.asarray(s1) - o for s1, o in zip(out, old))                  # the output completion counts
    Ka1, Kb1 = int(max(k1[0].max(), k1[1].max(), 0)), int(max(k1[2].max(), k1[3].max(), 0))
    nT1, rT1 = Na + Ka1, Rb + Kb1
    pD, pU, pL, pR = prefix_mask(k1[0], Ka1), prefix_mask(k1[1], Ka1), prefix_mask(k1[2], Kb1), prefix_mask(k1[3], Kb1)
    mD1, mU1 = np.concatenate([mD[..., :Na], pD], -1), np.concatenate([mU[..., :Na], pU], -1)
    mL1, mR1 = np.concatenate([mL[..., :Rb], pL], -1), np.concatenate([mR[..., :Rb], pR], -1)

    m = max(len(g) for g in groups)
    members = tuple(tuple(g) + (g[0],) * (m - len(g)) for g in groups)
    valid = np.array([[j < len(g) for j in range(m)] for g in groups], dtype=bool)
    first = tuple(g[0] for g in groups)
    group_of = tuple(next(k for k, g in enumerate(groups) if i in g) for i in range(d))
    lead = lambda a: a.reshape(a.shape[:1 + len(C)] + (-1,))
    rows = (np.broadcast_to(prefix_mask(np.asarray(shape), N)[list(first)].reshape((len(groups),) + (1,) * len(C) + (N,)),
                            (len(groups),) + C + (N,)),
            lead(mL1[:-1][..., :, None] & mD1[..., None, :])[:-1],
            lead(mD1[..., :, None] & mR1[1:][..., None, :])[1:],
            lead(mL1[:-1][..., :, None] & mR1[1:][..., None, :]))
    pins = (mD[list(first)][..., :Na], mL[1:-1][..., :Rb], mR[1:-1][..., :Rb], mU[..., :Na])
    sels = (_selection(pins[0].sum(-1), pD[list(first)], Na), _selection(pins[1].sum(-1), pL[1:-1], Rb),
            _selection(pins[2].sum(-1), pR[1:-1], Rb), _selection(pins[3].sum(-1), pU, Na))
    ends = ((old[2][-1] == 0, (mL1[-2], mD1[-1], mL1[-1])),   # left[d-1], right[0]: whether their old blocks are
            (old[3][0] == 0, (mR1[0], mD1[0], mR1[1])))        #   empty, and their legs' masks
    host = (shape, (mD, mU, mL, mR), rows, pins, sels, (members, valid, first, group_of), ends)
    dynamic, skeleton = partition_static(((D, U, L, R), (V, H), host))
    D1, U1, L1, R1, movement = _utv_align_kernel(dynamic, skeleton, (Na, Rb), update)
    return (D1, U1, L1, R1, shape, (mD1, mU1, mL1, mR1)), movement


# --------------------------------------------------------------------------------------------------
# Compaction and the loop. The loop core runs the schedule of padded_frames.fv_aligned_padded_frame (the same pair
# stop rule) with Python loops when eager, and with lax.fori_loop / while_loop / cond when the whole core is jitted.
# Its loop bodies are module-level; the static structure of a phase (project, the hint, the masks, the split, the
# output ranks, sharing, the colour) is bound explicitly. That binding is traced once per compiled program: the lax
# loops run only inside the one jax.jit of the core, whose cache is the core's identity and static arguments.
# --------------------------------------------------------------------------------------------------
def ufv_compact_frame(
        frame_data:    UFrameData,                     # any layout and mask pattern
        level_widths:  typ.Tuple[int, int, int, int],  # (WD, WU, WL, WR), each >= every real count of its store
) -> UFrameData:                                       # junk-last, junk zeroed; masks = ufv_make_frame_masks of the counts at level_widths
    """The frame with every store's real slots first (in their order) at ``level_widths``: static gathers, prefix masks."""
    D, U, L, R, shape, masks = frame_data
    require_concrete_masks(*masks)
    xnp, _, _ = get_backend(True, tree_contains_jax((D, U, L, R)))
    masks = tuple(np.asarray(m, dtype=bool) for m in masks)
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
    take = lambda A, index, axis: xnp.take_along_axis(A, xnp.asarray(index), axis=axis)
    a3, b3, c3 = (lambda i: i[..., :, None, None]), (lambda i: i[..., None, :, None]), (lambda i: i[..., None, None, :])
    D = take(D, iD[..., :, None], -2)
    U = take(take(take(U, a3(iL[:-1]), -3), b3(iU), -2), c3(iR[1:]), -1)
    L = take(take(take(L, a3(iL[:-1]), -3), b3(iD), -2), c3(iL[1:]), -1)
    R = take(take(take(R, a3(iR[:-1]), -3), b3(iD), -2), c3(iR[1:]), -1)
    masks = ufv_masking.ufv_make_frame_masks(*counts, WD, WU, WL, WR)
    return ufv_masking.ufv_apply_frame_masks((D, U, L, R, shape, masks)) + (tuple(shape), masks)


def _record(
        movements:  NDArray,   # (max_passes,)+C
        i:          typ.Any,   # the pass index (int, or traced)
        movement:   NDArray,   # C
) -> NDArray:                  # movements with slot i set
    """One pass's movement written into the fixed-length record (branch-free)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((movements, movement)))
    hit = (xnp.arange(movements.shape[0]) == i).reshape((-1,) + (1,) * (movements.ndim - 1))
    return xnp.where(hit, movement, movements)


def _aligning_pass(
        statics:  typ.Tuple,                  # (project, hint, shape, masks, split, (tucker, tt) output ranks or (None, None), sharing, update, clock)
        cores:    typ.Tuple[NDArray, ...],    # (D, U, L, R) in block layout at `masks`
) -> typ.Tuple[
    typ.Tuple[NDArray, ...],                  # the cores after the pass
    typ.Tuple[NDArray, NDArray, NDArray, NDArray],   # their masks (host)
    NDArray,                                  # the pass's movement, shape=C
]:
    """One pass: project at the block-layout frame, then one step. With a ``clock`` (a host list; eager only, the
    kernel refuses one under ``use_jit``) the pass ends synchronized and appends its seconds; the kernel synchronizes
    the start frame, so each interval is [synchronized start, synchronized end]. One write is not synchronized: the
    movement record's (``_record``, one ``where`` between passes), which on jax may land in the next pass's interval.
    Every pass of the loop runs here."""
    project, hint, shape, masks, split, out_ranks, sharing, update, clock = statics
    frame = tuple(cores) + (shape, masks)
    start = None if clock is None else time.perf_counter()
    F, movement = utv_align_padded_frame(frame, project(frame, hint), split, *out_ranks, sharing=sharing, update=update)
    if clock is not None:
        tree_block_until_ready((F[:4], movement))
        clock.append(time.perf_counter() - start)
    return tuple(F[:4]), F[5], movement


def _oversampled_body(
        statics:  typ.Tuple,   # as _aligning_pass, at the working structure, all four stores
        i:        typ.Any,     # the pass index
        state:    typ.Tuple,   # (cores, movements)
) -> typ.Tuple:
    """One oversampled pass (fori body)."""
    cores, movements = state
    cores, _, movement = _aligning_pass(statics, cores)
    return cores, _record(movements, i, movement)


def _pairs_cond(
        state:  typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
) -> NDArray:                # 0-d bool: run another (('D', 'L'), ('U', 'R')) pair
    """Not stopped, and a whole pair fits under the cap."""
    i, _, _, stop, _, cap = state
    return ~stop & (i + 2 <= cap)


def _pairs_body(
        statics:  typ.Tuple[typ.Tuple, typ.Tuple],   # the ('D', 'L') and ('U', 'R') statics, at the target structure
        state:    typ.Tuple,                         # (pass index, cores, movements, stop, tol, max_passes)
) -> typ.Tuple:
    """One (('D', 'L'), ('U', 'R')) pair; the stop: both movements below tol (the max over the stack; a NaN never
    stops)."""
    xnp, _, _ = get_backend(True, tree_contains_jax(state[1:3]))
    i, cores, movements, _, tol, cap = state
    cores, _, a = _aligning_pass(statics[0], cores)
    cores, _, b = _aligning_pass(statics[1], cores)
    movements = _record(_record(movements, i, a), i + 1, b)
    return i + 2, cores, movements, xnp.maximum(xnp.max(a), xnp.max(b)) < tol, tol, cap


def _final_pass(
        statics:  typ.Tuple,   # the ('D', 'L') pass's statics
        state:    typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
) -> typ.Tuple:
    """The odd remainder's final ('D', 'L') pass."""
    i, cores, movements, stop, tol, cap = state
    cores, _, movement = _aligning_pass(statics, cores)
    return i + 1, cores, _record(movements, i, movement), stop, tol, cap


def _no_pass(
        state:  typ.Tuple,
) -> typ.Tuple:
    """The state unchanged (the other branch of the final pass)."""
    return state


def _single_cond(
        state:  typ.Tuple,   # (pass index, cores, movements, stop, tol, max_passes)
) -> NDArray:                # 0-d bool
    """Not stopped, and under the cap."""
    i, _, _, stop, _, cap = state
    return ~stop & (i < cap)


def _single_body(
        statics:  typ.Tuple,   # the all-store pass's statics, at the target structure
        state:    typ.Tuple,
) -> typ.Tuple:
    """One simultaneous pass; the stop: its movement below tol."""
    xnp, _, _ = get_backend(True, tree_contains_jax(state[1:3]))
    i, cores, movements, _, tol, cap = state
    cores, _, movement = _aligning_pass(statics, cores)
    return i + 1, cores, _record(movements, i, movement), xnp.max(movement) < tol, tol, cap


def _fori(n, body, state, use_jit):
    """``n`` iterations of ``body(i, state)``: ``jax.lax.fori_loop`` inside the jit, else a Python loop."""
    if use_jit:
        import jax
        return jax.lax.fori_loop(0, n, body, state)
    for i in range(n):
        state = body(i, state)
    return state


def _cond(pred, true_fn, false_fn, state, use_jit):
    """``jax.lax.cond`` inside the jit, else a Python branch."""
    if use_jit:
        import jax
        return jax.lax.cond(pred, true_fn, false_fn, state)
    return true_fn(state) if bool(pred) else false_fn(state)


def _nested_tuple(
        a:  NDArray,   # HOST int array
) -> typ.Any:          # nested tuples of Python ints (hashable; np.asarray restores the array)
    """A host int array as a static (hashable) value."""
    return tuple(_nested_tuple(x) for x in a) if np.ndim(a) else int(a)


def _ufv_aligned_loop_kernel(
        dynamic:   typ.Tuple,   # partition_static's dynamic leaves of (old frame data, hint)
        tol:       typ.Any,     # the stop threshold (traced under jit)
        skeleton:  StaticSkeleton,   # the rest of (old frame data, hint)
        project:   typ.Callable,     # project(frame_data, hint) -> variations (module-level under jit)
        schedule:  typ.Tuple,   # (working ranks, target ranks, sharing, seed, n_over, max_passes, alternate, level_widths), hashable
        use_jit:   bool,        # True: inside jax.jit (lax loops); False: Python loops, eager

        clock:     typ.Optional[list] = None,   # eager only: one float appended per pass, its seconds; with use_jit, a ValueError
) -> typ.Tuple[
    NDArray, NDArray, NDArray, NDArray,   # the aligned frame's supercores, compacted to level_widths
    NDArray,                              # movements, (max_passes,)+C, NaN after the last pass
]:
    """The loop of :py:func:`ufv_aligned_padded_frame`: the start, the passes on the pair schedule, the compaction.

    Its loop bodies are bound with ``functools.partial``; those partials reach a lax primitive only under
    ``use_jit=True``, inside the one memoized jit whose cache is keyed on ``skeleton``, ``project``, ``schedule`` and
    ``use_jit``; eagerly the loops are Python loops. This binding is accepted in this instance only and sets no
    precedent for other loop bodies. The bound statics carry one more slot, ``clock`` (the last): a host list each
    pass appends its seconds to, for the geometry member's ``timing``. It is eager only. Under a trace an append would
    record tracing time, once per trace, and the synchronization would meet tracers, so ``clock`` with
    ``use_jit=True`` raises; the jitted call never passes it, so its program and cache key are the untimed ones."""
    if clock is not None and use_jit:
        raise ValueError('_ufv_aligned_loop_kernel: the per-pass clock is eager only (under use_jit=True it would time '
                         'the trace, not the passes); pass clock=None')
    old_frame_data, hint = rebuild_static(dynamic, skeleton)
    working, target, sharing, seed, n_over, max_passes, alternate, level_widths = schedule
    working, target = tuple(tuple(np.asarray(r) for r in ranks_) for ranks_ in (working, target))
    frame, split = ufv_padded_frame(old_frame_data, *working, sharing=sharing, seed=seed)
    xnp, _, _ = get_backend(True, tree_contains_jax(frame[:4]))
    shape, masks = frame[4], frame[5]
    C = tuple(frame[0].shape[1:-2])
    movements = xnp.full((max_passes,) + C, np.nan, dtype=frame[0].dtype)
    if clock is not None:
        tree_block_until_ready((frame[:4], movements))          # pass 1 starts synchronized

    statics = (project, hint, shape, masks, split, (None, None), sharing, _STORE_LETTERS, clock)
    cores, movements = _fori(n_over, ft.partial(_oversampled_body, statics), (tuple(frame[:4]), movements), use_jit)
    cores, masks, movement = _aligning_pass(statics[:5] + (target,) + statics[6:], cores)   # the truncating pass
    movements = _record(movements, n_over, movement)
    at = lambda update: (project, hint, shape, masks, split, (None, None), sharing, update, clock)
    if alternate:
        state = (xnp.asarray(n_over + 1), cores, movements, xnp.asarray(False), tol, max_passes)
        state = xwhile(_pairs_cond, ft.partial(_pairs_body, (at(_COLOURS[0]), at(_COLOURS[1]))), state, use_jit)
        state = _cond(_single_cond(state), ft.partial(_final_pass, at(_COLOURS[0])), _no_pass, state, use_jit)
    else:
        state = (xnp.asarray(n_over + 1), cores, movements, xnp.max(movement) < tol, tol, max_passes)
        state = xwhile(_single_cond, ft.partial(_single_body, at(_STORE_LETTERS)), state, use_jit)
    compact = ufv_compact_frame(tuple(state[1]) + (shape, masks), level_widths)
    return tuple(compact[:4]) + (state[2],)


def ufv_aligned_padded_frame(
        old_frame_data:      UFrameData,                              # the old frame, stack C (ufv_empty_frame for the zero tensor)
        tucker_ranks:        typ.Union[typ.Sequence[int], NDArray],   # len=d or HOST int (d,)+C, target
        tt_ranks:            typ.Union[typ.Sequence[int], NDArray],   # len=d+1 or HOST int (d+1,)+C, target
        hint:                typ.Any,                                 # opaque: handed to `project` unread
        project:             typ.Callable,                            # project(frame_data, hint) -> UVariationsData (or the bare (V, H) pair); traceable and module-level under use_jit
        level_widths:        typ.Tuple[int, int, int, int],           # (WD, WU, WL, WR): the compaction widths (the level's frame)

        sharing:             typ.Optional[typ.Sequence] = None,       # len=d group labels; None = unshared
        oversampling:        int   = ALIGN_OVERSAMPLING,              # as fv_aligned_padded_frame (constants from padded_frames)
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,                # static under use_jit (the movements' length)
        tol:                 float = ALIGN_TOL,                       # traced under use_jit
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                           # the WHOLE loop as one jax.jit; else a host loop, eager kernel
) -> typ.Tuple[
    UFrameData,   # the aligned frame compacted to level_widths, prefix masks
    NDArray,      # movements, shape=(max_passes,)+C, NaN after the last pass (both modes)
]:
    """The aligned padded frame in block layout, compacted to ``level_widths``: the uniform twin of ``fv_aligned_padded_frame``."""
    return _ufv_aligned_padded_frame(old_frame_data, tucker_ranks, tt_ranks, hint, project, level_widths,
                                     sharing=sharing, oversampling=oversampling, oversampled_passes=oversampled_passes,
                                     max_passes=max_passes, tol=tol, alternate=alternate, seed=seed, use_jit=use_jit,
                                     timing=False)[:2]


def _ufv_aligned_padded_frame(
        old_frame_data:      UFrameData,                              # the arguments of ufv_aligned_padded_frame, then timing
        tucker_ranks:        typ.Union[typ.Sequence[int], NDArray],
        tt_ranks:            typ.Union[typ.Sequence[int], NDArray],
        hint:                typ.Any,
        project:             typ.Callable,
        level_widths:        typ.Tuple[int, int, int, int],

        sharing:             typ.Optional[typ.Sequence] = None,
        oversampling:        int   = ALIGN_OVERSAMPLING,
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,
        tol:                 float = ALIGN_TOL,
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,
        timing:              bool  = False,                           # True: every pass clocked when eager
) -> typ.Tuple[
    UFrameData,                            # the aligned frame compacted to level_widths, prefix masks
    NDArray,                               # movements, shape=(max_passes,)+C, NaN after the last pass
    typ.Optional[typ.Tuple[float, ...]],   # timing=True: the seconds per pass (() when no pass runs; None under use_jit); else None
]:
    """:py:func:`ufv_aligned_padded_frame` with the seconds per pass (the geometry member's ``timing``). Eagerly, each
    pass is clocked from a synchronized start to a synchronized end (the start frame is synchronized before pass 1);
    under ``use_jit`` the whole loop is one program, so there is nothing per pass to read: ``None``, and the program is
    the untimed one. ``timing=False`` adds no synchronization and no clock reading."""
    for name, value in (('max_passes', max_passes), ('oversampled_passes', oversampled_passes),
                        ('oversampling', oversampling)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError('%s must be a non-negative int, got %r' % (name, value))
    jitted = bool(use_jit) and jax_or_warn('use_jit=True')      # no jax: a warning, then eager on numpy
    if jitted:                                                  # asking for jit opts into jax: the old frame's
        old_frame_data = tuple(tree_to_jax(a) for a in old_frame_data[:4]) + tuple(old_frame_data[4:])   # supercores
    D0, _, _, _, shape, masks = old_frame_data
    require_concrete_masks(*masks)
    shape = tuple(int(n) for n in shape)
    d, C = len(shape), tuple(D0.shape[1:-2])
    level_widths = tuple(int(w) for w in level_widths)
    old = tuple(np.asarray(m, dtype=bool).sum(axis=-1) for m in masks)
    tucker = _rank_array(tucker_ranks, d, C, 'tucker_ranks')
    tt = _rank_array(tt_ranks, d + 1, C, 'tt_ranks')
    if np.any(tt[0] != 1) or np.any(tt[-1] != 1):
        raise ValueError("the target boundary TT ranks are not 1; a frame's boundary bonds are 1")
    target_stores = tuple(np.broadcast_to(s, o.shape) for s, o in zip(
        ranks.compute_orthogonal_representation_ranks(shape, tucker, tt), old))
    for name, s, o, W in zip(('down', 'up', 'left', 'right'), target_stores, old, level_widths):
        if np.any(s < o):
            raise ValueError("the target %s stores are below the old frame's: the target ranks must contain the old "
                             "structure" % name)
        if np.any(s > W):
            raise ValueError('a target %s store (%d) exceeds its level width %d' % (name, int(s.max()), W))
    dtype = D0.dtype
    no_pass = () if timing else None
    if max_passes == 0:                                         # the hint-free start at the target, compacted
        start, _ = ufv_padded_frame(old_frame_data, tucker, tt, sharing=sharing, seed=seed)
        return ufv_compact_frame(start, level_widths), np.full((0,) + C, np.nan, dtype=dtype), no_pass
    if all(np.array_equal(s, o) for s, o in zip(target_stores, old)):   # nothing to complete
        return ufv_compact_frame(old_frame_data, level_widths), np.full((max_passes,) + C, np.nan, dtype=dtype), no_pass

    working = ranks.oversampled_ranks(shape, tucker, tt, oversampling, sharing)
    working_stores = ranks.compute_orthogonal_representation_ranks(shape, *working)
    same = all(np.array_equal(np.broadcast_to(w, t.shape), t) for w, t in zip(working_stores, target_stores))
    n_over = min(0 if same else oversampled_passes, max_passes - 1)   # the cap counts the truncating pass
    schedule = (tuple(_nested_tuple(np.asarray(r)) for r in working), (_nested_tuple(tucker), _nested_tuple(tt)),
                None if sharing is None else tuple(sharing), int(seed), int(n_over), int(max_passes), bool(alternate),
                level_widths)
    dynamic, skeleton = partition_static((old_frame_data, hint))
    clock = [] if timing and not jitted else None               # the whole-loop jit has no per-pass reading
    if jitted:
        out = _jitted(_ufv_aligned_loop_kernel, (2, 3, 4, 5))(dynamic, tol, skeleton, project, schedule, True)
    else:
        out = _ufv_aligned_loop_kernel(dynamic, tol, skeleton, project, schedule, False, clock)
    level_masks = ufv_masking.ufv_make_frame_masks(*target_stores, *level_widths)
    return tuple(out[:4]) + (shape, level_masks), out[4], None if clock is None else tuple(clock)
