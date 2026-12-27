"""PROTOTYPE P3: a rank increase of a frame at FIXED array widths, the ranks traced data. Stack shape C = (), unshared.

Plain tuples, as the backend passes them: frame = (D, U, L, R), masks = (down, up, left, right), shape a tuple of ints.

    D (d, nD, N)    U (d, rL, nU, rR)    L (d, rL, nD, rL)    R (d, rR, nD, rR)
    down, up (d, w) bool                 left, right (d+1, w) bool

Masks and target ranks may be traced. shape, every width, ka, kb, seed are static. A function that cannot raise on a
mask value returns a traced bool `ok`; where it is False the numbers are meaningless.
"""
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update('jax_enable_x64', True)

from t3toolbox.backend.base.common import partition_static
from t3toolbox.backend.algebra.augmented_frames import _unfold
from t3toolbox.backend.algebra.ufv_operations import _pad_trailing
from t3toolbox.backend.algebra.uniform_augmented_frames import _utv_align_kernel

_DOWN, _UP, _LEFT, _RIGHT = 1, 2, 3, 4  # seed stream tags


# --------------------------------------------------------------------------------------- mask arithmetic

def _prefix(counts, width):
    """Slot j is marked iff j < counts."""
    return jnp.arange(width) < jnp.asarray(counts)[..., None]


def _pairs(a, b):
    """The mask of a product index, a-major: (..., wa) & (..., wb) -> (..., wa*wb)."""
    return (a[..., :, None] & b[..., None, :]).reshape(a.shape[:-1] + (a.shape[-1] * b.shape[-1],))


def _box(a, n, b):
    """The mask of a core: (..., wa), (..., wn), (..., wb) -> (..., wa, wn, wb)."""
    return a[..., :, None, None] & n[..., None, :, None] & b[..., None, None, :]


def _counts(masks):
    return tuple(jnp.sum(m, axis=-1) for m in masks)


def representation_ranks(shape, tucker, tt):
    """ranks.compute_orthogonal_representation_ranks for traced ranks: the store ranks (nD, nU, rL, rR)."""
    d = len(shape)
    down = [jnp.minimum(tucker[i], shape[i]) for i in range(d)]
    left = [tt[i] for i in range(d + 1)]
    for i in range(d - 1):
        left[i + 1] = jnp.minimum(left[i] * down[i], tt[i + 1])
    left[d] = jnp.minimum(left[d - 1] * down[d - 1], tt[d])
    right = list(left)
    right[d] = tt[d]
    for i in range(d - 1, 0, -1):
        right[i] = jnp.minimum(left[i], down[i] * right[i + 1])
    right[0] = jnp.minimum(left[0], down[0] * right[1])
    up = [jnp.minimum(down[i], left[i] * right[i + 1]) for i in range(d)]
    return tuple(jnp.stack(x) for x in (down, up, left, right))


def _is_representation(shape, counts):
    """Do these store ranks have the layout of an orthogonal representation with boundary ranks 1?"""
    down, up, left, right = counts
    want = representation_ranks(shape, down, jnp.concatenate([left[:-1], right[-1:]]))
    same = jnp.all(jnp.stack([jnp.all(a == b) for a, b in zip(counts, want)]))
    return same & (left[0] == 1) & (right[-1] == 1)


def apply_masks(frame, masks, shape):
    """Zeros outside the marked slots."""
    D, U, L, R = frame
    down, up, left, right = masks
    mode = np.arange(D.shape[-1]) < np.asarray(shape)[:, None]
    return (D * (down[:, :, None] & mode[:, None, :]),
            U * _box(left[:-1], up, right[1:]),
            L * _box(left[:-1], down, left[1:]),
            R * _box(right[:-1], down, right[1:]))


# --------------------------------------------------------------------------------------- completion

def pinned_completion(pinned, pinned_mask, seeds, seed_mask, row_mask):
    """linalg.pad_safe_pinned_completion with traced masks: the same sorts and gathers in jnp, its count check dropped.

    Column j of the result is seed j made orthonormal against the marked pins and the earlier marked seeds where
    seed_mask[j], else zero; zero on unmarked rows. Requires sum(seed_mask) <= sum(row_mask) - sum(pinned_mask).
    """
    n, s, m = pinned.shape[-2], pinned.shape[-1], seeds.shape[-1]
    lead = pinned.shape[:-2]
    if n == 0 or m == 0:
        return jnp.zeros(lead + (n, m), dtype=pinned.dtype)
    pm, sm, rm = pinned_mask, seed_mask, row_mask
    A = jnp.concatenate([jnp.where(rm[..., :, None] & pm[..., None, :], pinned, 0.0),
                         jnp.where(rm[..., :, None] & sm[..., None, :], seeds, 0.0)], axis=-1)
    big = s + m                                                   # [marked pins | marked seeds | the rest]
    key = jnp.concatenate([jnp.where(pm, jnp.arange(s), big + jnp.arange(s)),
                           jnp.where(sm, s + jnp.arange(m), big + s + jnp.arange(m))], axis=-1)
    pc = jnp.argsort(key, axis=-1, stable=True)
    pr = jnp.argsort(jnp.where(rm, 0, n) + jnp.arange(n), axis=-1, stable=True)     # marked rows first
    A = jnp.take_along_axis(jnp.take_along_axis(A, pc[..., None, :], axis=-1), pr[..., :, None], axis=-2)
    Q, Rq = jnp.linalg.qr(A)
    sign = jnp.where(jnp.diagonal(Rq, axis1=-2, axis2=-1) >= 0, 1.0, -1.0)
    Q = jnp.take_along_axis(Q * sign[..., None, :], jnp.argsort(pr, axis=-1)[..., :, None], axis=-2)
    position = pm.sum(axis=-1)[..., None] + jnp.cumsum(sm, axis=-1) - 1             # each marked seed's QR column
    index = jnp.where(sm, jnp.minimum(position, Q.shape[-1] - 1), 0)
    return jnp.take_along_axis(Q, index[..., None, :], axis=-1) * sm[..., None, :]


def _seeds(seed, store, modes, first_slot, k, rows):
    """Gaussian seeds (len(modes), rows, k): column j of mode i is the stream of (store, modes[i], first_slot[i] + j)."""
    key = jax.random.fold_in(jax.random.PRNGKey(seed), store)

    def column(mode, slot):
        return jax.random.normal(jax.random.fold_in(jax.random.fold_in(key, mode), slot), (rows,))

    slots = first_slot[:, None] + jnp.arange(k)
    return jax.vmap(lambda mode, s: jax.vmap(lambda slot: column(mode, slot), out_axes=1)(s))(jnp.asarray(modes), slots)


def _end_core(old, empty, masks):
    """An end core: the old core; from the zero tensor, the unit core with its one at the first marked slot of each leg."""
    a, n, b = (m & (jnp.cumsum(m) == 1) for m in masks)
    return jnp.where(empty, _box(a, n, b).astype(old.dtype), old)


# --------------------------------------------------------------------------------------- the augmented frame

def augmented_frame(frame, frame_masks, shape, target_tucker_ranks, target_tt_ranks, ka, kb, seed):
    """The hint-free augmented frame in block layout [old | new]; the new blocks are ka (Tucker side) and kb (bonds) wide.

    Returns (frame, masks, ok). ok is False where the old masks are not an orthogonal representation's, or a store would
    shrink or grow by more than its new block.
    """
    d = len(shape)
    D0, U0, L0, R0 = apply_masks(frame, frame_masks, shape)
    old = _counts(frame_masks)
    target = representation_ranks(shape, jnp.asarray(target_tucker_ranks), jnp.asarray(target_tt_ranks))
    blocks = (ka, ka, kb, kb)
    ok = _is_representation(shape, old) & _is_representation(shape, target)
    for t, o, k in zip(target, old, blocks):
        ok = ok & jnp.all((t >= o) & (t - o <= k))
    kD, kU, kL, kR = (jnp.clip(t - o, 0, k) for t, o, k in zip(target, old, blocks))

    N = D0.shape[-1]
    Na, Rb = max(D0.shape[-2], U0.shape[-2]), max(L0.shape[-1], R0.shape[-1])
    nT, rT = Na + ka, Rb + kb
    D0, U0 = _pad_trailing(D0, (Na, N)), _pad_trailing(U0, (Rb, Na, Rb))
    L0, R0 = _pad_trailing(L0, (Rb, Na, Rb)), _pad_trailing(R0, (Rb, Na, Rb))
    mD0, mU0, mL0, mR0 = (_pad_trailing(m, (w,)) for m, w in zip(frame_masks, (Na, Na, Rb, Rb)))
    mD, mU, mL, mR = (jnp.concatenate([m, _prefix(k, K)], axis=-1)
                      for m, k, K in zip((mD0, mU0, mL0, mR0), (kD, kU, kL, kR), blocks))

    # Tucker: new rows of each factor
    mode = np.arange(N) < np.asarray(shape)[:, None]
    seeds = _seeds(seed, _DOWN, np.arange(d), old[0], ka, N)
    new_D = pinned_completion(D0.swapaxes(-2, -1), mD0, seeds, _prefix(kD, ka), jnp.asarray(mode))
    D = jnp.concatenate([D0, new_D.swapaxes(-2, -1)], axis=-2)

    # left cores 0..d-2: new columns of the (a, n) unfolding
    P = _unfold(_pad_trailing(L0[:-1], (rT, nT, Rb)), -1)
    new = pinned_completion(P, mL0[1:-1], _seeds(seed, _LEFT, np.arange(d - 1), old[2][1:-1], kb, rT * nT),
                            _prefix(kL[1:-1], kb), _pairs(mL[:-2], mD[:-1]))
    L_end = _end_core(_pad_trailing(L0[-1], (rT, nT, rT)), old[2][-1] == 0, (mL[-2], mD[-1], mL[-1]))
    L = jnp.concatenate([jnp.concatenate([P, new], axis=-1).reshape((d - 1, rT, nT, rT)), L_end[None]])

    # right cores 1..d-1: new rows of the (n, b) unfolding
    P = _unfold(_pad_trailing(R0[1:], (Rb, nT, rT)), -3)
    new = pinned_completion(P, mR0[1:-1], _seeds(seed, _RIGHT, np.arange(1, d), old[3][1:-1], kb, nT * rT),
                            _prefix(kR[1:-1], kb), _pairs(mD[1:], mR[2:]))
    R_end = _end_core(_pad_trailing(R0[0], (rT, nT, rT)), old[3][0] == 0, (mR[0], mD[0], mR[1]))
    R_rest = jnp.moveaxis(jnp.concatenate([P, new], axis=-1).reshape((d - 1, nT, rT, rT)), -1, -3)
    R = jnp.concatenate([R_end[None], R_rest])

    # up cores: new slots in the (a, b) bond space
    P = _unfold(_pad_trailing(U0, (rT, Na, rT)), -2)
    new = pinned_completion(P, mU0, _seeds(seed, _UP, np.arange(d), old[1], ka, rT * rT),
                            _prefix(kU, ka), _pairs(mL[:-1], mR[1:]))
    U = jnp.moveaxis(jnp.concatenate([P, new], axis=-1).reshape((d, rT, rT, nT)), -1, -2)
    return (D, U, L, R), (mD, mU, mL, mR), ok


def augmented_centers(old_centers, old_frame_masks, frame_masks, shape):
    """The old point's centers (Vc, Hc) at an augmented (or compacted) frame: on every rank axis the old marked slots,
    in order, go to the new frame's first marked slots; zeros elsewhere."""
    def coordinate_masks(m):
        return m[0], m[1], m[2][:-1], m[3][1:]

    old_down, old_up, old_left, old_right = coordinate_masks(old_frame_masks)
    down, up, left, right = coordinate_masks(frame_masks)
    V, H = old_centers
    mode = np.arange(V.shape[-1]) < np.asarray(shape)[:, None]
    V = V * (old_up[:, :, None] & mode[:, None, :])
    H = H * _box(old_left, old_down, old_right)

    def marked_first(m):
        return jnp.argsort(~m, axis=-1, stable=True)

    def back(m):
        return jnp.argsort(marked_first(m), axis=-1, stable=True)

    def take(A, index, axis):
        lead = index.shape[:1]
        shp = [1] * A.ndim
        shp[0], shp[axis] = lead[0], index.shape[1]
        return jnp.take_along_axis(A, index.reshape(shp), axis=axis)

    V = take(V, marked_first(old_up), 1)
    H = take(take(take(H, marked_first(old_left), 1), marked_first(old_down), 2), marked_first(old_right), 3)
    V = _pad_trailing(V, (up.shape[-1], V.shape[-1]))
    H = _pad_trailing(H, (left.shape[-1], down.shape[-1], right.shape[-1]))
    V = take(V, back(up), 1)
    H = take(take(take(H, back(left), 1), back(down), 2), back(right), 3)
    return V, H


# --------------------------------------------------------------------------------------- compaction

def compact_frame(frame, frame_masks, widths):
    """Marked slots moved to the front, arrays cut to widths = (nD, nU, rL, rR). The two tensor legs, left[0] and
    right[d], keep their slots (they are only cut or padded). The end cores' outer legs, left[d] and right[0], are
    bases and are moved like any other edge. Returns (frame, masks, ok); ok is False where a marked slot does not fit."""
    D, U, L, R = frame
    d = D.shape[0]
    old_widths = (D.shape[-2], U.shape[-2], L.shape[-1], R.shape[-1])
    wide = tuple(max(a, b) for a, b in zip(old_widths, widths))
    padded = tuple(_pad_trailing(m, (w,)) for m, w in zip(frame_masks, wide))
    legs = (None, None, 0, d)                                    # the row of each mask that is a tensor leg
    index, masks, ok = [], [], jnp.asarray(True)
    for m, W, leg in zip(padded, widths, legs):
        i = jnp.argsort(~m, axis=-1, stable=True)[:, :W]
        new = _prefix(m.sum(axis=-1), W)
        fits = m.sum(axis=-1) <= W
        if leg is not None:
            i = i.at[leg].set(jnp.arange(W))
            new = new.at[leg].set(m[leg, :W])
            fits = fits.at[leg].set(~jnp.any(m[leg, W:]))
        index.append(i)
        masks.append(new)
        ok = ok & jnp.all(fits)
    iD, iU, iL, iR = index
    wD, wU, wL, wR = wide
    D = _pad_trailing(D, (wD, D.shape[-1]))
    U = _pad_trailing(U, (wL, wU, wR))
    L = _pad_trailing(L, (wL, wD, wL))
    R = _pad_trailing(R, (wR, wD, wR))
    a3, b3, c3 = (lambda i: i[:, :, None, None]), (lambda i: i[:, None, :, None]), (lambda i: i[:, None, None, :])
    take = jnp.take_along_axis
    D = take(D, iD[:, :, None], axis=1)
    U = take(take(take(U, a3(iL[:-1]), 1), b3(iU), 2), c3(iR[1:]), 3)
    L = take(take(take(L, a3(iL[:-1]), 1), b3(iD), 2), c3(iL[1:]), 3)
    R = take(take(take(R, a3(iR[:-1]), 1), b3(iD), 2), c3(iR[1:]), 3)
    masks = tuple(masks)
    return apply_masks((D, U, L, R), masks, _full_shape(D)), masks, ok


def _full_shape(D):
    """Every mode slot, for a mask application that must not cut the mode axis again."""
    return (D.shape[-1],) * D.shape[0]


# --------------------------------------------------------------------------------------- the zero-point frame

def zero_point_frame(frame_masks, shape, N, seed):
    """An orthonormal frame on the marked slots, zero outside, drawn at the widths of the masks and the mode width N.

    As the library's: Haar Tucker factors (slot j from its own stream, so nested across ranks) and identity-prefix TT
    cores. Precondition: the masks count an orthogonal representation."""
    d = len(shape)
    down, up, left, right = frame_masks
    mode = jnp.asarray(np.arange(N) < np.asarray(shape)[:, None])
    seeds = _seeds(seed, _DOWN, np.arange(d), jnp.zeros(d, dtype=int), down.shape[-1], N)
    no_pins = jnp.zeros((d, N, 0))
    D = pinned_completion(no_pins, jnp.zeros((d, 0), dtype=bool), seeds, down, mode).swapaxes(-2, -1)

    def identity(rows, cols):
        """The k-th marked row and the k-th marked column hold the k-th one: (d, p), (d, q) -> (d, p, q)."""
        same = jnp.cumsum(rows, axis=-1)[:, :, None] == jnp.cumsum(cols, axis=-1)[:, None, :]
        return (same & rows[:, :, None] & cols[:, None, :]).astype(D.dtype)

    wl, wr, wD, wU = left.shape[-1], right.shape[-1], down.shape[-1], up.shape[-1]
    L = identity(_pairs(left[:-1], down), left[1:]).reshape((d, wl, wD, wl))
    U = jnp.moveaxis(identity(_pairs(left[:-1], right[1:]), up).reshape((d, wl, wr, wU)), -1, -2)
    R = jnp.moveaxis(identity(_pairs(down, right[1:]), right[:-1]).reshape((d, wD, wr, wr)), -1, -3)
    return D, U, L, R


# --------------------------------------------------------------------------------------- one aligning pass

def align_pass(frame, frame_masks, coordinates, shape, split, target_tucker_ranks=None, target_tt_ranks=None):
    """utv_align_augmented_frame (all four stores) with traced masks, at the input's widths. The arithmetic is the
    library's private kernel as it stands; only its mask preparation is redone here in jnp.

    split = (Na, Rb), static. Returns (frame, masks, movement, ok)."""
    D, U, L, R = frame
    d, N = D.shape[0], D.shape[-1]
    Na, Rb = split
    Ka, Kb = D.shape[-2] - Na, L.shape[-1] - Rb
    mD, mU, mL, mR = frame_masks
    old = _counts((mD[..., :Na], mU[..., :Na], mL[..., :Rb], mR[..., :Rb]))
    own = _counts(frame_masks)
    out = own if target_tucker_ranks is None else representation_ranks(
        shape, jnp.asarray(target_tucker_ranks), jnp.asarray(target_tt_ranks))
    ok = _is_representation(shape, old) & _is_representation(shape, own) & _is_representation(shape, out)
    for o, t, s in zip(old, out, own):
        ok = ok & jnp.all((o <= t) & (t <= s))
    k1 = tuple(t - o for t, o in zip(out, old))
    pD, pU, pL, pR = (_prefix(k, K) for k, K in zip(k1, (Ka, Ka, Kb, Kb)))
    mD1, mU1 = jnp.concatenate([mD[..., :Na], pD], -1), jnp.concatenate([mU[..., :Na], pU], -1)
    mL1, mR1 = jnp.concatenate([mL[..., :Rb], pL], -1), jnp.concatenate([mR[..., :Rb], pR], -1)

    def selection(pins, k_mask, A):
        K1 = k_mask.shape[-1]
        return (jnp.arange(A + K1)[:, None] == pins[..., None, None] + jnp.arange(K1)) & k_mask[..., None, :]

    rows = (jnp.asarray(np.arange(N) < np.asarray(shape)[:, None]),
            _pairs(mL1[:-1], mD1)[:-1], _pairs(mD1, mR1[1:])[1:], _pairs(mL1[:-1], mR1[1:]))
    pins = (mD[..., :Na], mL[1:-1][..., :Rb], mR[1:-1][..., :Rb], mU[..., :Na])
    sels = (selection(pins[0].sum(-1), pD, Na), selection(pins[1].sum(-1), pL[1:-1], Rb),
            selection(pins[2].sum(-1), pR[1:-1], Rb), selection(pins[3].sum(-1), pU, Na))
    ends = ((old[2][-1] == 0, (mL1[-2], mD1[-1], mL1[-1])), (old[3][0] == 0, (mR1[0], mD1[0], mR1[1])))
    one_each = tuple((i,) for i in range(d))                               # unshared: every mode its own group
    groups = (one_each, np.ones((d, 1), dtype=bool), tuple(range(d)), tuple(range(d)))
    # The kernel reads its `masks` only to zero the arrays at entry, through library functions that refuse traced
    # masks. So that is done here, and the kernel is handed constant all-true masks.
    frame = apply_masks(frame, frame_masks, shape)
    V, H = coordinates
    mode = np.arange(N) < np.asarray(shape)[:, None]
    coordinates = (V * (mU[:, :, None] & mode[:, None, :]), H * _box(mL[:-1], mD, mR[1:]))
    every = tuple(np.ones(m.shape, dtype=bool) for m in frame_masks)
    host = (shape, every, rows, pins, sels, groups, ends)
    dynamic, skeleton = partition_static((frame, coordinates, host))
    D1, U1, L1, R1, movement = _utv_align_kernel(dynamic, skeleton, split, ('D', 'U', 'L', 'R'))
    return (D1, U1, L1, R1), (mD1, mU1, mL1, mR1), movement, ok
