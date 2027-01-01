# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The augmented frame at a zero-padded rank increase, on uniform frame data, in BLOCK LAYOUT.

Every rank slot of an augmented frame is ``[old block | new block]``: the old frame's supercores as given (any mask pattern,
junk masked to zero once), then the completion, each padded to one width with its own mask. Tucker slots are
``[Na | Ka]`` and bond slots ``[Rb | Kb]``, so the only positional fact is the split ``(Na, Rb)``. The widths ``Ka`` and
``Kb`` of the new blocks are given (``tucker_block``, ``tt_block``), never read from the masks: other target ranks change
the masks, not the shapes.

``ufv_empty_frame`` is the frame of the zero tensor (``Na = 0``, ``Rb = 1``). ``ufv_augmented_frame`` is the hint-free start,
the uniform twin of ``augmented_frames.fv_augmented_frame``: the same seeds (every store's slot-indexed rows of its keyed Gaussian
stream, generated on the host at the size of the store's ragged matricization or unfolding and placed at the real rows in
their ragged row-major order), completed by ``linalg.pad_safe_pinned_completion``, one batched completion per store.
``utv_align_augmented_frame`` is one alignment step, the uniform twin of ``augmented_frames.tv_align_augmented_frame``: the maps over modes are batched contractions, the
sweeps scans with module-level bodies, and every edge's completion one ``linalg.pad_safe_svd``. The host prepares the
masks, selections and group tables; the arithmetic is one jittable kernel, run eagerly here.
``ufv_compact_frame`` gathers a frame junk-last at a level's widths; the tensor's boundary legs keep their slots.
``ufv_aligned_augmented_frame`` is the loop, the
twin of ``augmented_frames.fv_aligned_augmented_frame`` (the same schedule and pair stop rule), compacted at exit; it runs
eagerly, or under ``use_jit`` as ONE ``jax.jit`` of the whole loop.
"""
import functools as ft
from typing import Annotated, Any, Callable, Collection, Optional, Sequence, Tuple, Union
import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.sharing as sharing_module
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ufv_masking as ufv_masking
import t3toolbox.backend.algebra.ufv_operations as ufv_operations
from t3toolbox.backend.algebra.ufv_operations import _pad_trailing
from t3toolbox.backend.base.common import *
from t3toolbox.backend.algebra.fv_operations import ZERO_FRAME_SEED
from t3toolbox.backend.base.type_patterns import Spec, match_types
from t3toolbox.backend.algebra.augmented_frames import (ALIGN_OVERSAMPLING, ALIGN_OVERSAMPLED_PASSES, ALIGN_MAX_PASSES,
                                             ALIGN_TOL, ALIGN_ALTERNATE, _jitted)

__all__ = [
    'ufv_empty_frame',
    'ufv_augmented_frame',
    'ufv_augmented_centers',
    'utv_align_augmented_frame',
    'ufv_compact_frame',
    'ufv_aligned_augmented_frame',
]

# In the signatures below a family letter (nD, nU, rL, rR, N) is a true size and the array axis written with it is padded
# to one width (docs/type_patterns.md, section 5). The old frame's families are old_nD and so on, an alignment step's
# output's new_nD and so on. In a block layout the padded widths are nT = Na + Ka for nD and nU, and rT = Rb + Kb for
# rL and rR. A step's output has the same widths; its slots are written nT1 = Na + Ka1 and rT1 = Rb + Kb1.


_NO_STACK_NOTES = {'old_frame': 'The alignment loop takes no stack: it stops on a tolerance, so each element needs its own '
                                'number of passes. Align the elements one at a time.'}   # the loops' refusal of a stack


_STORE_LETTERS = ('D', 'U', 'L', 'R')                       # a frame's stores in physical order (T3Frame.data)
_COLOURS = (('D', 'L'), ('U', 'R'))                         # the two-colour passes (alternate=True), in pass order
_SEED_TAGS = {'down': 0, 'up': 1, 'left': 2, 'right': 3}    # the store-kind part of a seed stream's key


def _update_stores(
        update: Collection[str],  # single store letters, any order, e.g. ('D', 'L'): D down, U up, L left, R right
) -> Tuple[str, ...]:  # the same letters in _STORE_LETTERS order: one jit static per set
    """``update`` validated and canonicalized; ``ValueError`` otherwise, naming the letters."""
    if (isinstance(update, str) or not update or len(set(update)) != len(update)
            or not set(update) <= set(_STORE_LETTERS)):
        raise ValueError("update must be a non-empty tuple of the store letters 'D', 'U', 'L', 'R' without repeats "
                         "(D down, U up, L left, R right), e.g. ('D', 'L'); got %r" % (update,))
    return tuple(c for c in _STORE_LETTERS if c in update)


def _seed_rows(
        store:  str,  # 'down' | 'up' | 'left' | 'right'
        key:    int,  # the core's mode; for a Tucker factor, its sharing group's first mode
        seed:   int,
        w:      int,  # the old width: the slots already filled
        k:      int,  # the number of new slots
        p:      int,  # the seed length: the mode size (down) or the real rows of the core's matricization or unfolding
) -> Annotated[NDArray, Spec(tags='HOST float', shape='(k, p)')]:  # float64; rows w .. w+k-1 of the keyed stream (slot s
                                                                    #   seeded by row s)
    """The hint-free convention's seeds: slot-indexed rows of the keyed stream ``RandomState([seed, store tag, key])``."""
    return np.random.RandomState([seed, _SEED_TAGS[store], key]).standard_normal((w + k, p))[w:]


def _unfold(
        X:     Annotated[NDArray, Spec(shape='C+(a, n, b)')],
        axis:  int,  # -3 | -2 | -1: the slot that becomes the columns
) -> Annotated[NDArray, Spec(shape='C+(rows, cols)')]:  # the other two slots, row-major, as the rows
    """A core reshaped with one slot as the columns: an unfolding for an end slot, a matricization for the middle
    slot (core axes only)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(X))
    Y = xnp.moveaxis(X, axis, -1)
    return Y.reshape(Y.shape[:-3] + (Y.shape[-3] * Y.shape[-2], Y.shape[-1]))


def _fold(
        F:            Annotated[NDArray, Spec(shape='C+(rows, cols)')],  # a matricization or unfolding
        core_widths:  Annotated[Sequence[int], Spec(len='3')],           # a core's widths: the two off `axis` multiply to
                                                                         #   rows, the one at `axis` is not read
        axis:         int,                                               # -3 | -2 | -1: the slot the columns become
) -> Annotated[NDArray, Spec(shape='C+(a, n, b)')]:  # core_widths with cols at `axis`
    """The inverse of :py:func:`_unfold`."""
    xnp, _, _ = get_backend(False, tree_contains_jax(F))
    rows = tuple(int(n) for j, n in enumerate(core_widths) if j != 3 + axis)
    return xnp.moveaxis(F.reshape(F.shape[:-2] + rows + (F.shape[-1],)), -1, axis)


def _root(
        M: Annotated[NDArray, Spec(shape='C+(p, q)')],
) -> Annotated[NDArray, Spec(name='Xi', shape='C+(q, z)')]:  # Xi Xi^T = M^T M, z = min(p, q)
    """A square root of a Gram matrix, from the thin SVD (any factor will do; only Xi Xi^T is used)."""
    xnp, _, _ = get_backend(False, tree_contains_jax(M))
    _, ss, Vh = xnp.linalg.svd(M, full_matrices=False)
    return Vh.swapaxes(-2, -1) * ss[..., None, :]


def _new_coordinates(
        X:     Annotated[NDArray, Spec(shape='C+(a, n, b)')],  # a core in its old slot coordinates
        o:     Annotated[NDArray, Spec(shape='C+(k1, k)')],    # P+^T P of the frame indexing slot `axis`
        axis:  int,                                            # -3 | -2 | -1
) -> Annotated[NDArray, Spec(shape='C+(p, q, s)')]:  # X with slot `axis` in the new coordinates, of width X's - k + k1
    """Slot ``axis`` re-expressed in the new coordinates: its old block kept, its completion mapped by ``o``."""
    xnp, _, _ = get_backend(False, tree_contains_jax((X, o)))
    r = X.shape[axis] - o.shape[-1]
    if axis == -3:
        head, tail = X[..., :r, :, :], contractions.contract('Cxa,Canb->Cxnb', o, X[..., r:, :, :])
    elif axis == -2:
        head, tail = X[..., :r, :], contractions.contract('Cxn,Canb->Caxb', o, X[..., r:, :])
    else:
        head, tail = X[..., :r], contractions.contract('Cxb,Canb->Canx', o, X[..., r:])
    return xnp.concatenate([head, tail], axis=axis)


def _edge_content(
        g_old:   Annotated[NDArray, Spec(shape='C+(m, k)')],                                # the old completion in the
                                                                                             #   new coordinates
        g_news:  Annotated[Sequence[NDArray], Spec(len='members', elm_shape='C+(m, kf[i])')],  # near terms on the far
                                                                                             #   completion
        PhiPs:   Annotated[Sequence[NDArray], Spec(len='members', elm_shape='C+(k, kf[i])')],  # the far messages,
                                                                                             #   completion part
        Xis:     Annotated[Sequence[NDArray], Spec(len='members', elm_shape='C+(k, z[i])')],   # the far messages' Gram
                                                                                             #   roots
) -> Annotated[NDArray, Spec(name='Y', shape='C+(m, q)')]:  # the members side by side, q the sum of kf[i] + z[i]
    """An edge's normal content ``Y = [g_old Phi_P + g_new | g_old Xi]``, one block pair per sharing-group member."""
    xnp, _, _ = get_backend(False, tree_contains_jax((g_old, g_news, PhiPs, Xis)))
    parts = []
    for g_new, PhiP, Xi in zip(g_news, PhiPs, Xis):
        parts.append(contractions.contract('Cik,Ckb->Cib', g_old, PhiP) + g_new)
        parts.append(contractions.contract('Cik,Ckb->Cib', g_old, Xi))
    return xnp.concatenate(parts, axis=-1)


def _left_message_step(
        carry:  Tuple[NDArray, NDArray],                                      # (PhiL, XiL) of the edge c_j -> c_(j+1);
                                                                              #   shapes in the docstring
        x:      Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray],  # (H_P, bU, bL, R, PhiU, XiU) at core j;
                                                                              #   shapes in the docstring
) -> Tuple[
    Tuple[NDArray, NDArray],  # (PhiL, XiL) of the edge c_(j-1) -> c_j
    Tuple[NDArray, NDArray],  # the same, collected
]:
    """One core of the leftward message sweep (scan body; run on reversed inputs). At core j:

        carry  PhiL  C+(kL[j+1], rR[j+1])        the message of the edge c_j -> c_(j+1)
               XiL   C+(kL[j+1], zL[j+1])        (zeros past the right end, j = d-1, where zL[d] = 0)
        x      H_P   C+(kL[j], nD[j], rR[j+1])   the TT coordinate's completion rows
               bU    C+(kL[j], kU[j], rR[j+1])   the up core's completion block
               bL    C+(kL[j], nD[j], kL[j+1])   the left core's completion block
               R     C+(rR[j], nD[j], rR[j+1])   the right core
               PhiU  C+(kU[j], nD[j])
               XiU   C+(kU[j], zU[j])
        out    PhiL  C+(kL[j], rR[j])            the message of the edge c_(j-1) -> c_j
               XiL   C+(kL[j], zL[j])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
    PhiL, XiL = carry
    H_P, bU, bL, R, PhiU, XiU = x
    Vb = (H_P + contractions.contract('Cxkb,Ckn->Cxnb', bU, PhiU)
          + contractions.contract('Cxnk,Ckb->Cxnb', bL, PhiL))
    rows = [_unfold(contractions.contract('Cxkb,Ckz->Cxzb', bU, XiU), -3),
            _unfold(contractions.contract('Cxnk,Ckz->Cxnz', bL, XiL), -3)]
    PhiL_next = contractions.contract('Cxnb,Canb->Cxa', Vb, R)
    W = _unfold(Vb - contractions.contract('Cxa,Canb->Cxnb', PhiL_next, R), -3)
    out = (PhiL_next, _root(xnp.concatenate([W] + rows, axis=-2)))
    return out, out


def _right_message_step(
        carry:  Tuple[NDArray, NDArray],                                      # (PhiR, XiR) of the edge c_j -> c_(j-1);
                                                                              #   shapes in the docstring
        x:      Tuple[NDArray, NDArray, NDArray, NDArray, NDArray, NDArray],  # (H_P, bU, bR, L, PhiU, XiU) at core j;
                                                                              #   shapes in the docstring
) -> Tuple[
    Tuple[NDArray, NDArray],  # (PhiR, XiR) of the edge c_(j+1) -> c_j
    Tuple[NDArray, NDArray],  # the same, collected
]:
    """One core of the rightward message sweep (scan body). At core j:

        carry  PhiR  C+(kR[j], rL[j])            the message of the edge c_j -> c_(j-1)
               XiR   C+(kR[j], zR[j])            (zeros past the left end, j = 0, where zR[0] = 0)
        x      H_P   C+(rL[j], nD[j], kR[j+1])   the TT coordinate's completion columns
               bU    C+(rL[j], kU[j], kR[j+1])   the up core's completion block
               bR    C+(kR[j], nD[j], kR[j+1])   the right core's completion block
               L     C+(rL[j], nD[j], rL[j+1])   the left core
               PhiU  C+(kU[j], nD[j])
               XiU   C+(kU[j], zU[j])
        out    PhiR  C+(kR[j+1], rL[j+1])        the message of the edge c_(j+1) -> c_j
               XiR   C+(kR[j+1], zR[j+1])
    """
    xnp, _, _ = get_backend(False, tree_contains_jax((carry, x)))
    PhiR, XiR = carry
    H_P, bU, bR, L, PhiU, XiU = x
    Vb = (H_P + contractions.contract('Cakx,Ckn->Canx', bU, PhiU)
          + contractions.contract('Cknx,Cka->Canx', bR, PhiR))
    rows = [_unfold(contractions.contract('Cakx,Ckz->Cazx', bU, XiU), -1),
            _unfold(contractions.contract('Cknx,Ckz->Cznx', bR, XiR), -1)]
    PhiR_next = contractions.contract('Canx,Canb->Cxb', Vb, L)
    W = _unfold(Vb - contractions.contract('Cxb,Canb->Canx', PhiR_next, L), -1)
    out = (PhiR_next, _root(xnp.concatenate([W] + rows, axis=-2)))
    return out, out


def _rank_array(
        rank_spec:    Annotated[Union[Sequence[int], NDArray], Spec(len='length')],  # one rank per member, or a HOST int
                                                                                     #   array (length,)+C
        length:       int,                                                           # d or d+1
        stack_shape:  Annotated[Tuple[int, ...], Spec(value='C')],
        name:         str,                                                           # for the message
) -> Annotated[NDArray, Spec(tags='HOST int', shape='(length,)+C')]:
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


def _require_orthonormal_counts(
        what:   str,  # whose counts, for the message
        shape:  Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        counts: Tuple[
            Annotated[NDArray, Spec(name='down',  tags='HOST int', shape='(d,)+C')],
            Annotated[NDArray, Spec(name='up',    tags='HOST int', shape='(d,)+C')],
            Annotated[NDArray, Spec(name='left',  tags='HOST int', shape='(d+1,)+C')],
            Annotated[NDArray, Spec(name='right', tags='HOST int', shape='(d+1,)+C')],
        ],
) -> None:
    """``ValueError`` unless an orthonormal frame can have these ranks (:py:func:`~t3toolbox.backend.algebra.ranks.compute_orthonormal_frame_ranks`)."""
    for name, have, fit in zip(('down', 'up', 'left', 'right'), counts, ranks.compute_orthonormal_frame_ranks(shape, *counts)):
        if not np.array_equal(have, fit):
            raise ValueError('%s: the %s ranks are %s, and at most %s of these vectors can be orthonormal' % (what, name, have.tolist(), fit.tolist()))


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


def _store_seeds(
        store:   str,                                                               # 'up' | 'left' | 'right'
        keys:    Annotated[NDArray, Spec(tags='HOST int', shape='(M,)')],           # each core's mode
        rows_a:  Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(wa,)')],  # the matricization's or unfolding's
                                                                                    #   first row slot, real slots
        rows_b:  Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(wb,)')],  # the second row slot (a-major rows)
        pins:    Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(w,)')],   # the old columns' mask (its sum: the
                                                                                    #   old width)
        count:   Annotated[NDArray, Spec(tags='HOST int', shape='(M,)+C')],         # the new columns
        width:   int,                                                               # the completion block's width, >=
                                                                                    #   every count
        seed:    int,
) -> Tuple[
    Annotated[NDArray, Spec(name='seeds', tags='HOST float', shape='(M,)+C+(wa*wb, width)')],
    Annotated[NDArray, Spec(name='real',  tags='bool',  shape='(M,)+C+(wa*wb,)')],
]:  # seeds: the ragged convention's seed rows at the real rows, junk zero; real: the real rows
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
        P:            Annotated[NDArray, Spec(shape='(M,)+C+(rows, w)')],                         # the old cores matricized
                                                                                                  #   or unfolded at the new
                                                                                                  #   widths (zero off their
                                                                                                  #   real rows)
        pinned_mask:  Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(w,)')],            # the old columns' mask
        seeds:        Annotated[NDArray, Spec(tags='HOST float', shape='(M,)+C+(rows, width)')],  # from _store_seeds
        real:         Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(rows,)')],         # the real rows
        count:        Annotated[NDArray, Spec(tags='HOST int', shape='(M,)+C')],                  # the new columns
) -> Annotated[NDArray, Spec(shape='(M,)+C+(rows, width)')]:  # the completion, real columns first, junk bitwise zero
    """One store's completion, batched over its cores: the seeds completed against the old columns (pad-safe)."""
    xnp, _, _ = get_backend(True, tree_contains_jax(P))
    width = seeds.shape[-1]
    if width == 0:
        return xnp.zeros(P.shape[:-1] + (0,), dtype=P.dtype)
    return linalg.pad_safe_pinned_completion(P, pinned_mask, xnp.asarray(seeds, dtype=P.dtype),
                                             prefix_mask(count, width), real)


def ufv_empty_frame(
        shape:        Annotated[Sequence[int], Spec(value='(N[0],...,N[d-1])')],  # the real mode sizes
        N:            Optional[int] = None,                                       # the padded mode size; None = max(shape)
        stack_shape:  Annotated[Sequence[int], Spec(value='C')] = (),
        use_jax:      bool = False,                                               # the supercores' array type

        legs: Optional[Tuple[
            Annotated[NDArray, Spec(name='left_leg',  tags='bool', shape='C+(k,)')],
            Annotated[NDArray, Spec(name='right_leg', tags='bool', shape='C+(l,)')],
        ]] = None,  # the zero tensor's end masks, rows 0 and d of its TT masks; None: legs of one slot
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        Spec(properties='squashed if not legs, prefix masks')
    ],
]:  # frame, frame_masks: the frame of the zero tensor (default float), at the padded widths nD = nU = 0 and rL = rR = 1, or at the
    #   widths of the given end masks; the masks are True at left bond 0 and right bond d only
    """The frame of the zero tensor in block layout: its orthogonal representation's masks at widths (0, 0, 1, 1). With
    ``legs`` the frame has those end masks, at their own widths.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
    >>> (down, up, left, right), frame_masks = uniform_augmented_frames.ufv_empty_frame((5, 6, 7), stack_shape=(2,))
    >>> print(down.shape, up.shape)
    (3, 2, 0, 7) (3, 2, 1, 0, 1)
    >>> print(frame_masks[2][:, 0].ravel().tolist())         # left masks, stack element 0: real at bond 0 only
    [True, False, False, False]
    """
    s = match_types(ufv_empty_frame, locals())
    xnp, _, _ = get_backend(True, use_jax)
    d, C = s['d'], s['C']
    N = max(shape) if N is None else int(N)
    if N < max(shape):
        raise ValueError('N = %d is below the largest mode size %d' % (N, max(shape)))
    zeros = np.zeros((d,) + C, dtype=int)
    bonds = np.zeros((d + 1,) + C, dtype=int)
    left, right = (np.ones(C + (1,), dtype=bool),) * 2 if legs is None else \
        (np.asarray(m, dtype=bool) for m in legs)        # at the widths they are given: a width is not read from a mask
    bonds[0], bonds[d] = left.sum(axis=-1), right.sum(axis=-1)
    stores = ranks.compute_orthogonal_representation_ranks(shape, zeros, bonds)
    rL, rR = left.shape[-1], right.shape[-1]
    masks = ufv_masking.ufv_make_frame_masks(*stores, 0, 0, rL, rR)
    masks[2][0], masks[3][d] = left, right
    cores = tuple(xnp.zeros((d,) + C + (a, 0, b)) for a, b in ((rL, rR), (rL, rL), (rR, rR)))
    return (xnp.zeros((d,) + C + (0, N)),) + cores, masks


def ufv_augmented_frame(
        old_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(old_nD, N)',              real='(mold_nD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])')],
            ],
            Spec(properties='tied if sharing')
        ],  # at its own widths, any mask pattern
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_frame_masks: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(old_nD,)',   value='mold_nD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(old_nU,)',   value='mold_nU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(old_rL,)', value='mold_rL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(old_rR,)', value='mold_rR')],
            ],
            Spec(limitations='squashed')
        ],
        tucker_ranks:  Annotated[Union[Sequence[int], NDArray], Spec(len='d')],    # the target's: a rank per mode, or a HOST
        tt_ranks:      Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')],  #   int array (d,)+C, a rank per mode and
                                                                                   #   stack element; (d+1,)+C for the TT
                                                                                   #   ranks, the boundary ranks 1

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode
        seed:     int = ZERO_FRAME_SEED,                                # the keyed seed streams

        tucker_block:  Optional[int] = None,  # Ka, the width of the new block of the down and up stores, at least every
                                              #   completion count there; None: the old block's, Na
        tt_block:      Optional[int] = None,  # Kb, that of the left and right stores;                None: Rb
        who:           Optional[str] = None,  # the caller named in an error; None: this function
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame if old_frame, tied if sharing')
    ],  # block layout: [old block | new block] per slot, old frame as given (junk zeroed), completions real-first;
        #   nD = nU = Na + Ka and rL = rR = Rb + Kb
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
        Spec(properties='squashed')
    ],
    Annotated[Tuple[int, int], Spec(value='(Na, Rb)')],
]:  # frame, frame_masks, split: the static old-block widths
    """The hint-free augmented frame in block layout: the old frame in the old blocks, the completions by the hint-free convention.

    The widths of the result come from the old frame's widths and the two integers alone, so different target ranks give
    arrays of one shape. A store that gains more slots than its new block is wide raises ``ValueError``. The empty frame
    of the zero tensor has no old block to take a width from, so there the integers have to be given.

    Examples
    --------
    >>> import t3toolbox.backend.algebra.uniform_augmented_frames as uniform_augmented_frames
    >>> empty, empty_masks = uniform_augmented_frames.ufv_empty_frame((5, 6, 7))
    >>> for ranks in (((1, 1, 1), (1, 1, 1, 1)), ((3, 4, 3), (1, 3, 3, 1))):
    ...     frame, frame_masks, split = uniform_augmented_frames.ufv_augmented_frame(
    ...         empty, (5, 6, 7), empty_masks, *ranks, tucker_block=4, tt_block=3)
    ...     print(split, frame[0].shape, frame[2].shape, frame_masks[0].sum(axis=-1))
    (0, 1) (3, 4, 7) (3, 4, 4, 4) [1 1 1]
    (0, 1) (3, 4, 7) (3, 4, 4, 4) [3 4 3]
    """
    s = match_types(ufv_augmented_frame, locals(), who=who)
    who = who or 'ufv_augmented_frame'
    d, C = s['d'], s['C']
    D0, U0, L0, R0 = old_frame
    xnp, _, _ = get_backend(True, tree_contains_jax((D0, U0, L0, R0)))
    mD0, mU0, mL0, mR0 = (np.asarray(m, dtype=bool) for m in old_frame_masks)
    N = int(D0.shape[-1])
    dtype = D0.dtype

    old = (mD0.sum(axis=-1), mU0.sum(axis=-1), mL0.sum(axis=-1), mR0.sum(axis=-1))   # per element, HOST int
    _require_orthonormal_counts('%s: old_frame_masks: the old frame' % who, shape, old)
    tucker = _rank_array(tucker_ranks, d, C, '%s: tucker_ranks' % who)
    tt = _rank_array(tt_ranks, d + 1, C, '%s: tt_ranks' % who)
    if np.any(tt[0] != 1) or np.any(tt[-1] != 1):
        raise ValueError('%s: the target boundary TT ranks, the first and the last of tt_ranks, are not 1. The augmented frames are built for boundary TT '
                         'ranks of 1 only, a limitation of this implementation.' % who)
    target = ranks.compute_orthogonal_representation_ranks(shape, tucker, tt)
    kD, kU, kL, kR = (np.asarray(t) - o for t, o in zip(target, old))   # the completion counts, HOST int
    for name, k in zip(('down', 'up', 'left', 'right'), (kD, kU, kL, kR)):
        if np.any(k < 0):
            raise ValueError('%s: the target %s stores are below the old frame\'s: the target ranks must contain the old '
                             'structure' % (who, name))

    Na, Rb = max(D0.shape[-2], U0.shape[-2]), max(L0.shape[-1], R0.shape[-1])
    Ka, Kb = Na if tucker_block is None else int(tucker_block), Rb if tt_block is None else int(tt_block)
    for name, k, option, width in (('down', kD, 'tucker_block', Ka), ('up', kU, 'tucker_block', Ka),
                                   ('left', kL, 'tt_block', Kb), ('right', kR, 'tt_block', Kb)):
        if np.any(k > width):
            raise ValueError('%s: the %s store gains %d slots at an edge, and its new block is %s = %d wide (None: the width of '
                             'the old block). Give a larger %s, or widen the old point first: x_old.widened(n=, r=).'
                             % (who, name, k.max(), option, width, option))
    nT, rT = Na + Ka, Rb + Kb
    D0, U0, L0, R0 = ufv_masking.ufv_apply_frame_masks(old_frame, shape, old_frame_masks)             # masked once
    D0, U0 = _pad_trailing(D0, (Na, N)), _pad_trailing(U0, (Rb, Na, Rb))
    L0, R0 = _pad_trailing(L0, (Rb, Na, Rb)), _pad_trailing(R0, (Rb, Na, Rb))
    mD0, mU0, mL0, mR0 = _pad_mask(mD0, Na), _pad_mask(mU0, Na), _pad_mask(mL0, Rb), _pad_mask(mR0, Rb)
    mD = np.concatenate([mD0, prefix_mask(kD, Ka)], axis=-1)
    mU = np.concatenate([mU0, prefix_mask(kU, Ka)], axis=-1)
    mL = np.concatenate([mL0, prefix_mask(kL, Kb)], axis=-1)
    mR = np.concatenate([mR0, prefix_mask(kR, Kb)], axis=-1)

    # -- Tucker: one completion per sharing group, batched over the groups (a group's key is its first mode)
    groups = tuple((i,) for i in range(d)) if sharing is None else sharing_module.validate_sharing(sharing, shape, who)
    for group in groups:
        if any(not np.array_equal(mD0[i], mD0[group[0]]) or not np.array_equal(kD[i], kD[group[0]]) for i in group):
            raise ValueError('%s: sharing group %r: unequal old down masks or Tucker counts; a shared factor needs one '
                             'layout per group' % (who, group))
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
    return (D, U, L, R), (mD, mU, mL, mR), (Na, Rb)


def ufv_augmented_centers(
        old_centers: Optional[Tuple[
            Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(old_nU, old_N)',          real='(mold_nU[i], N[i])')],
            Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(old_rL, old_nD, old_rR)', real='(mold_rL[i], mold_nD[i], mold_rR[i+1])')],
        ]],  # the old point's centers, the second result of ut3_orthogonal_representations; None: the zero tensor
        frame: Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],  # an augmented frame of the old one: block layout, or compacted
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_masks: Optional[Tuple[
            Annotated[NDArray, Spec(name='down',  tags='bool', shape='(d,)+C+(old_nD,)', value='mold_nD')],
            Annotated[NDArray, Spec(name='up',    tags='bool', shape='(d,)+C+(old_nU,)', value='mold_nU')],
            Annotated[NDArray, Spec(name='left',  tags='bool', shape='(d,)+C+(old_rL,)', value='mold_rL')],
            Annotated[NDArray, Spec(name='right', tags='bool', shape='(d,)+C+(old_rR,)', value='mold_rR[i+1]')],
        ]],  # their legs' masks: the old frame's, gauge-shifted (ufv_coordinate_masks)
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
        ],
) -> Tuple[
    Annotated[NDArray, Spec(name='Vc', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
    Annotated[NDArray, Spec(name='Hc', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
]:  # at the frame's widths
    """The centers of the old point at an augmented frame: the uniform twin of
    :py:func:`~t3toolbox.backend.algebra.augmented_frames.fv_augmented_centers`.

    On every rank axis the old centers' real slots, in their order, go to the frame's first real slots, and every
    other slot is zero. That is where an augmented frame keeps the old frame, in both layouts: the block layout of
    :py:func:`ufv_augmented_frame` and of each alignment pass (the old block, then the completion), and the compacted
    result of :py:func:`ufv_aligned_augmented_frame` (real slots first). On the two boundary legs an augmented frame of the old one has
    the old frame's mask, so there every slot stays, and a frame with other real slots there raises ``ValueError``. Of traced masks
    the slots are not compared.
    In the frame's array type and dtype. From the zero tensor, which has no centers, ``old_centers`` and
    ``old_masks`` are both ``None`` and the result is zero. A store of the frame with fewer real slots than the old
    centers' raises ``ValueError``.

    Examples
    --------
    >>> import numpy as np
    >>> import t3toolbox.uniform as ut3
    >>> import t3toolbox.backend.algebra.ufv_conversions as ufvc
    >>> import t3toolbox.backend.algebra.ufv_masking as ufvm
    >>> import t3toolbox.backend.algebra.ufv_operations as ufvo
    >>> import t3toolbox.backend.algebra.uniform_augmented_frames as upf
    >>> np.random.seed(0)
    >>> x_old, x_masks = ut3.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 1))
    >>> shape = x_old.shape
    >>> old_frame, old_masks, old_centers = ufvc.ut3_orthogonal_representations(x_old.supercores, shape, x_masks.data)
    >>> frame, frame_masks, _split = upf.ufv_augmented_frame(old_frame, shape, old_masks, (3, 4, 3), (1, 3, 3, 1))
    >>> centers = upf.ufv_augmented_centers(old_centers, frame, shape, ufvm.ufv_coordinate_masks(old_masks), frame_masks)
    >>> y = ut3.UT3Supercores(*ufvo.ufv_point_cores(frame, centers), shape)
    >>> y_masks = ut3.UT3Masks(*ufvm.ufv_point_cores_masks(frame_masks))
    >>> bool(np.allclose(ut3.to_dense(y, y_masks), ut3.to_dense(x_old, x_masks)))
    True
    """
    match_types(ufv_augmented_centers, locals())
    xnp, _, _ = get_backend(True, tree_contains_jax(frame))
    dtype = frame[0].dtype
    shapes = ufv_operations.ufv_coordinate_shapes(frame)
    if old_centers is None:
        return tuple(xnp.zeros(s, dtype=dtype) for s in shapes)
    new_masks = ufv_masking.ufv_coordinate_masks(frame_masks)
    for name, old_mask, new_mask in zip(('down', 'up', 'left', 'right'), old_masks, new_masks):
        if not is_traced((old_mask, new_mask)) and np.any(np.sum(old_mask, axis=-1) > np.sum(new_mask, axis=-1)):
            raise ValueError("ufv_augmented_centers: old_masks.%s has more real slots than the frame's %s store. A padded "
                             "frame holds the old one, so each of its ranks is at least the old centers'." % (name, name))
    for leg, k, end in (('left[0]', 2, 0), ('right[d]', 3, -1)):                       # a leg's slots are not moved
        ut3_masking.ut3_require_same_slots(old_masks[k][end], new_masks[k][end], '%s of the old frame' % leg, '%s of the frame' % leg,
                                           'ufv_augmented_centers')
    first = real_slots_first_order
    place = lambda m: mask_numpy(m).argsort(first(m), axis=-1)                         # and back, at m's real slots
    take = lambda A, index, axis: xnp.take_along_axis(A, xnp.asarray(index), axis=axis)
    a3, b3, c3 = (lambda i: i[..., :, None, None]), (lambda i: i[..., None, :, None]), (lambda i: i[..., None, None, :])
    down, up, left, right = old_masks
    V, H = ufv_masking.ufv_apply_coordinates_masks(old_centers, shape, old_masks)
    V = take(V, first(up)[..., :, None], -2)
    H = take(take(take(H, a3(first(left)), -3), b3(first(down)), -2), c3(first(right)), -1)
    V = linalg.pad_or_truncate(V, [(0, 0)] * (V.ndim - 2) + [(0, t - a) for t, a in zip(shapes[0][-2:], V.shape[-2:])])
    H = linalg.pad_or_truncate(H, [(0, 0)] * (H.ndim - 3) + [(0, t - a) for t, a in zip(shapes[1][-3:], H.shape[-3:])])
    down, up, left, right = new_masks
    V = take(V, place(up)[..., :, None], -2)
    H = take(take(take(H, a3(place(left)), -3), b3(place(down)), -2), c3(place(right)), -1)
    return xnp.asarray(V, dtype=dtype), xnp.asarray(H, dtype=dtype)


# --------------------------------------------------------------------------------------------------
# One alignment step in block layout (the uniform twin of augmented_frames.tv_align_augmented_frame). Every slot is
# [old block | new block] at the static split (Na, Rb); the P-parts are static slices. Map sites (all modes, or all sharing
# groups, at once) use the d-prefixed contraction twins; scan bodies the plain strings, and they derive the split from
# their operands' shapes (Kb = o.shape[-1], Rb = rT - Kb). Every edge's completion: pad_safe_svd of
# [Abar | Y_perp / (4 |Y_perp|_F)], its triplets after the pins (the old-block mask sum) picked by a host one-hot.
# --------------------------------------------------------------------------------------------------
def _new_coordinates_d(
        X:     Annotated[NDArray, Spec(shape='(d,)+C+(a, n, b)')],  # cores in their old slot coordinates
        o:     Annotated[NDArray, Spec(shape='(d,)+C+(k1, k)')],    # the coordinate maps of the edges indexing slot
                                                                            #   `axis`
        axis:  int,                                                         # -3 | -1
) -> Annotated[NDArray, Spec(shape='(d,)+C+(a1, n, b1)')]:  # slot `axis` in the new coordinates
    """:py:func:`augmented_frames._new_coordinates` over all modes at once (a bond slot)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((X, o)))
    r = X.shape[axis] - o.shape[-1]
    if axis == -3:
        head, tail = X[..., :r, :, :], contractions.contract('dCxa,dCanb->dCxnb', o, X[..., r:, :, :])
    else:
        head, tail = X[..., :r], contractions.contract('dCxb,dCanb->dCanx', o, X[..., r:])
    return xnp.concatenate([head, tail], axis=axis)


def _pad_safe_basis(
        Abar:   Annotated[NDArray, Spec(shape='S+(m, a)')],             # the pinned old block, orthonormal on its real
                                                                        #   columns, junk zero
        pins:   Annotated[NDArray, Spec(tags='bool', shape='S+(a,)')],  # its real columns
        Yperp:  Annotated[NDArray, Spec(shape='S+(m, w)')],             # the content, orthogonal to Abar, zero on junk rows
        rows:   Annotated[NDArray, Spec(tags='bool', shape='S+(m,)')],  # the edge's real rows
) -> Annotated[NDArray, Spec(shape='S+(m, q)')]:  # q = min(m, a + w): the pins, the content by singular value, then real
                                                  #   completions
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
        Abar:   Annotated[NDArray, Spec(shape='C+(m, a)')],                 # the pinned old block
        pins:   Annotated[NDArray, Spec(tags='bool', shape='C+(a,)')],      # its real columns
        g_old:  Annotated[NDArray, Spec(shape='C+(m, k)')],                 # the old completion in the new coordinates
        Y:      Annotated[NDArray, Spec(shape='C+(m, w)')],                 # the content (g_old itself when the store is
                                                                            #   transported)
        rows:   Annotated[NDArray, Spec(tags='bool', shape='C+(m,)')],      # the edge's real rows
        sel:    Annotated[NDArray, Spec(tags='bool', shape='C+(p, k1)')],   # p = a + k1: the one-hot picking the triplets
                                                                            #   after the pins
) -> Tuple[
    Annotated[NDArray, Spec(name='P',        shape='C+(m, k1)')],  # P+: the new completion, junk rows and unselected columns
                                                                   #   exactly zero
    Annotated[NDArray, Spec(name='o',        shape='C+(k1, k)')],  # P+^T g_old
    Annotated[NDArray, Spec(name='movement', shape='C')],          # ||g_old - P+ o||_F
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
        Abar:   Annotated[NDArray, Spec(shape='(M,)+C+(m, a)')],                # M = d, or the number of sharing groups
        pins:   Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(a,)')],
        g_old:  Annotated[NDArray, Spec(shape='(M,)+C+(m, k)')],
        Y:      Annotated[NDArray, Spec(shape='(M,)+C+(m, w)')],
        rows:   Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(m,)')],
        sel:    Annotated[NDArray, Spec(tags='bool', shape='(M,)+C+(p, k1)')],  # p = a + k1
) -> Tuple[
    Annotated[NDArray, Spec(name='P',        shape='(M,)+C+(m, k1)')],
    Annotated[NDArray, Spec(name='o',        shape='(M,)+C+(k1, k)')],
    Annotated[NDArray, Spec(name='movement', shape='(M,)+C')],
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
        g_old:  Annotated[NDArray, Spec(shape='(d,)+C+(m, k)')],   # the old completion in the new coordinates
        g_new:  Annotated[NDArray, Spec(shape='(d,)+C+(m, kf)')],  # the near terms on the far completion
        PhiP:   Annotated[NDArray, Spec(shape='(d,)+C+(k, kf)')],  # the far messages, completion part
        Xi:     Annotated[NDArray, Spec(shape='(d,)+C+(k, z)')],   # the far messages' Gram roots
) -> Annotated[NDArray, Spec(name='Y', shape='(d,)+C+(m, kf+z)')]:
    """An edge's normal content ``Y = [g_old Phi_P + g_new | g_old Xi]`` for all modes at once."""
    xnp, _, _ = get_backend(True, tree_contains_jax((g_old, g_new, PhiP, Xi)))
    return xnp.concatenate([contractions.contract('dCik,dCkb->dCib', g_old, PhiP) + g_new,
                            contractions.contract('dCik,dCkb->dCib', g_old, Xi)], axis=-1)


def _u_up_messages(
        VP:  Annotated[NDArray, Spec(shape='(d,)+C+(Ka, N)')],  # the coordinates' completion rows
        D:   Annotated[NDArray, Spec(shape='(d,)+C+(nT, N)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='PhiU', shape='(d,)+C+(Ka, nT)')],
    Annotated[NDArray, Spec(name='XiU',  shape='(d,)+C+(Ka, z)')],  # z = min(Ka, the padded mode size)
]:
    """The messages of the edges core -> leaf, all modes at once."""
    PhiU = contractions.contract('dCkn,dCun->dCku', VP, D)
    return PhiU, _root(VP.swapaxes(-2, -1) - contractions.contract('dCun,dCku->dCnk', D, PhiU))


def _u_down_messages(
        H_P:   Annotated[NDArray, Spec(shape='(d,)+C+(rT, Ka, rT)')],  # the tangent cores at the Tucker completion
                                                                               #   slots
        bL:    Annotated[NDArray, Spec(shape='(d,)+C+(rT, Ka, Kb)')],
        bR:    Annotated[NDArray, Spec(shape='(d,)+C+(Kb, Ka, rT)')],
        U:     Annotated[NDArray, Spec(shape='(d,)+C+(rT, nT, rT)')],
        PhiL:  Annotated[NDArray, Spec(shape='(d,)+C+(Kb, rT)')],  # edge c_i -> c_(i+1); zero at d-1
        XiL:   Annotated[NDArray, Spec(shape='(d,)+C+(Kb, Kb)')],
        PhiR:  Annotated[NDArray, Spec(shape='(d,)+C+(Kb, rT)')],  # edge c_i -> c_(i-1); zero at 0
        XiR:   Annotated[NDArray, Spec(shape='(d,)+C+(Kb, Kb)')],
) -> Tuple[
    Annotated[NDArray, Spec(name='PhiD', shape='(d,)+C+(Ka, nT)')],
    Annotated[NDArray, Spec(name='XiD',  shape='(d,)+C+(Ka, z)')],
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
        carry: Tuple[
            Annotated[NDArray, Spec(name='o_L',   shape='C+(Kb1, Kb)')],
            Annotated[NDArray, Spec(name='Psi_L', shape='C+(rT1, Kb)')],
        ],  # of the edge c_(i-1) -> c_i
        x: Tuple[
            Annotated[NDArray, Spec(name='H_P',  shape='C+(rT, nT, Kb)')],
            Annotated[NDArray, Spec(name='U_P',  shape='C+(rT, Ka, Kb)')],
            Annotated[NDArray, Spec(name='R_P',  shape='C+(Kb, nT, Kb)')],
            Annotated[NDArray, Spec(name='L_P',  shape='C+(rT, nT, Kb)')],
            Annotated[NDArray, Spec(name='A',    shape='C+(rT1, nT1, Rb)')],
            Annotated[NDArray, Spec(name='o_D',  shape='C+(Ka1, Ka)')],
            Annotated[NDArray, Spec(name='PsiD', shape='C+(nT1, Ka)')],
            Annotated[NDArray, Spec(name='PhiP', shape='C+(Kb, Kb)')],
            Annotated[NDArray, Spec(name='Xi',   shape='C+(Kb, Kb)')],
            Annotated[NDArray, Spec(name='rows', tags='bool', shape='C+(p,)')],
            Annotated[NDArray, Spec(name='pins', tags='bool', shape='C+(Rb,)')],
            Annotated[NDArray, Spec(name='sel',  tags='bool', shape='C+(q, Kb1)')],
        ],  # at core i; p = rT1*nT1 and q = Rb + Kb1; the masks are traced inside a scan
        on: bool,  # False: the store is transported
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='o_L',   shape='C+(Kb1, Kb)')],
        Annotated[NDArray, Spec(name='Psi_L', shape='C+(rT1, Kb)')],
    ],  # of the edge c_i -> c_(i+1)
    Tuple[
        Annotated[NDArray, Spec(name='L',        shape='C+(rT1, nT1, rT1)')],
        Annotated[NDArray, Spec(name='o_L',      shape='C+(Kb1, Kb)')],
        Annotated[NDArray, Spec(name='Psi_L',    shape='C+(rT1, Kb)')],
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ],  # the new left core, the edge's coordinate map and message, its movement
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
        carry:  Tuple[NDArray, NDArray],  # as _u_left_edge
        x:      Tuple[NDArray, ...],      # as _u_left_edge
) -> Tuple[Tuple[NDArray, NDArray], Tuple[NDArray, NDArray, NDArray, NDArray]]:  # as _u_left_edge
    """One edge of the left sweep, the store updated (scan body)."""
    return _u_left_edge(carry, x, True)


def _u_left_edge_transport_step(
        carry:  Tuple[NDArray, NDArray],  # as _u_left_edge
        x:      Tuple[NDArray, ...],      # as _u_left_edge
) -> Tuple[Tuple[NDArray, NDArray], Tuple[NDArray, NDArray, NDArray, NDArray]]:  # as _u_left_edge
    """One edge of the left sweep, the store transported (scan body)."""
    return _u_left_edge(carry, x, False)


def _u_right_edge(
        carry: Tuple[
            Annotated[NDArray, Spec(name='o_R',   shape='C+(Kb1, Kb)')],
            Annotated[NDArray, Spec(name='Psi_R', shape='C+(rT1, Kb)')],
        ],  # of the edge c_(i+1) -> c_i
        x: Tuple[
            Annotated[NDArray, Spec(name='H_P',  shape='C+(Kb, nT, rT)')],
            Annotated[NDArray, Spec(name='U_P',  shape='C+(Kb, Ka, rT)')],
            Annotated[NDArray, Spec(name='L_P',  shape='C+(Kb, nT, Kb)')],
            Annotated[NDArray, Spec(name='R_P',  shape='C+(Kb, nT, rT)')],
            Annotated[NDArray, Spec(name='A',    shape='C+(Rb, nT1, rT1)')],
            Annotated[NDArray, Spec(name='o_D',  shape='C+(Ka1, Ka)')],
            Annotated[NDArray, Spec(name='PsiD', shape='C+(nT1, Ka)')],
            Annotated[NDArray, Spec(name='PhiP', shape='C+(Kb, Kb)')],
            Annotated[NDArray, Spec(name='Xi',   shape='C+(Kb, Kb)')],
            Annotated[NDArray, Spec(name='rows', tags='bool', shape='C+(p,)')],
            Annotated[NDArray, Spec(name='pins', tags='bool', shape='C+(Rb,)')],
            Annotated[NDArray, Spec(name='sel',  tags='bool', shape='C+(q, Kb1)')],
        ],  # at core i; p = nT1*rT1 and q = Rb + Kb1; the masks are traced inside a scan
        on: bool,  # False: the store is transported
) -> Tuple[
    Tuple[
        Annotated[NDArray, Spec(name='o_R',   shape='C+(Kb1, Kb)')],
        Annotated[NDArray, Spec(name='Psi_R', shape='C+(rT1, Kb)')],
    ],  # of the edge c_i -> c_(i-1)
    Tuple[
        Annotated[NDArray, Spec(name='R',        shape='C+(rT1, nT1, rT1)')],
        Annotated[NDArray, Spec(name='o_R',      shape='C+(Kb1, Kb)')],
        Annotated[NDArray, Spec(name='Psi_R',    shape='C+(rT1, Kb)')],
        Annotated[NDArray, Spec(name='movement', shape='C')],
    ],  # the new right core, the edge's coordinate map and message, its movement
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
        carry:  Tuple[NDArray, NDArray],  # as _u_right_edge
        x:      Tuple[NDArray, ...],      # as _u_right_edge
) -> Tuple[Tuple[NDArray, NDArray], Tuple[NDArray, NDArray, NDArray, NDArray]]:  # as _u_right_edge
    """One edge of the right sweep, the store updated (scan body)."""
    return _u_right_edge(carry, x, True)


def _u_right_edge_transport_step(
        carry:  Tuple[NDArray, NDArray],  # as _u_right_edge
        x:      Tuple[NDArray, ...],      # as _u_right_edge
) -> Tuple[Tuple[NDArray, NDArray], Tuple[NDArray, NDArray, NDArray, NDArray]]:  # as _u_right_edge
    """One edge of the right sweep, the store transported (scan body)."""
    return _u_right_edge(carry, x, False)


def _sweep(
        xscan:    Callable,             # the backend's scan
        body:     Callable,             # a module-level scan body
        init:     Tuple[NDArray, ...],  # the carry past the end
        xs:       Tuple[NDArray, ...],  # the per-step inputs, (n,)+... each
        empty:    Tuple[NDArray, ...],  # the outputs of a zero-length sweep (d = 1), (0,)+... each
        reverse:  bool,                 # True: from the last step to the first
) -> Tuple[NDArray, ...]:  # the stacked outputs, in step order
    """A sweep along the mode axis (``xscan`` on reversed inputs for a reverse sweep, outputs reversed back)."""
    if xs[0].shape[0] == 0:
        return empty
    if reverse:
        return tuple(y[::-1] for y in xscan(body, init, tuple(x[::-1] for x in xs))[1])
    return tuple(xscan(body, init, xs)[1])


def _selection(
        pins:    Annotated[NDArray, Spec(tags='HOST int', shape='S')],         # the pin count (the old-block mask sum)
        k_mask:  Annotated[NDArray, Spec(tags='bool', shape='S+(K1,)')],  # the output completion mask
        A:       int,                                                          # the old-block width
) -> Annotated[NDArray, Spec(tags='bool', shape='S+(p, K1)')]:  # p = A + K1; column j picks triplet pins + j where
                                                                     #   k_mask[j]
    """The static one-hot selecting an edge's completion triplets (they follow the pins in pad_safe_svd's order)."""
    K1 = k_mask.shape[-1]
    return (np.arange(A + K1)[:, None] == np.asarray(pins)[..., None, None] + np.arange(K1)) & k_mask[..., None, :]


def _end_core(
        old:    Annotated[NDArray, Spec(shape='C+(a, n, b)')],     # an end core of the old frame, masked
        empty:  Annotated[NDArray, Spec(tags='bool', shape='C')],  # the old frame has no slot on the outer leg (the zero
                                                                   #   tensor); traced inside the whole-loop jit when C = ()
        masks: Tuple[
            Annotated[NDArray, Spec(name='a_mask', tags='bool', shape='C+(wa,)')],
            Annotated[NDArray, Spec(name='n_mask', tags='bool', shape='C+(wn,)')],
            Annotated[NDArray, Spec(name='b_mask', tags='bool', shape='C+(wb,)')],
        ],  # the padded core's three legs' masks
        widths: Annotated[Tuple[int, int, int], Spec(value='(wa, wn, wb)')],  # the padded core's widths
) -> Annotated[NDArray, Spec(shape='C+(wa, wn, wb)')]:
    """An end core of an augmented frame: the old core, zero-padded; from the zero tensor, the unit core with its one at
    the first real slot of every leg. Its outer leg gains no slot from a nonzero old point."""
    xnp, _, _ = get_backend(True, tree_contains_jax(old))
    mnp = mask_numpy(masks)
    first = [(mnp.cumsum(m, axis=-1) == 1) & m for m in masks]         # one-hot at each leg's first real slot
    unit = first[0][..., :, None, None] & first[1][..., None, :, None] & first[2][..., None, None, :]
    return xnp.where(empty[..., None, None, None], xnp.asarray(unit, dtype=old.dtype), _pad_trailing(old, widths))


def _utv_align_kernel(
        dynamic:   Tuple[NDArray, ...],                                 # partition_static's dynamic leaves: the supercores and
                                                                        #   the coordinates
        skeleton:  StaticSkeleton,                                      # the rest: shape, masks, row masks, pins, selections,
                                                                        #   group tables
        split:     Annotated[Tuple[int, int], Spec(value='(Na, Rb)')],  # static
        update:    Tuple[str, ...],                                     # static: the stores updated (canonical letters); the
                                                                        #   rest transported
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(new_nD, N)',              real='(mnew_nD[i], N[i])')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(new_rL, new_nU, new_rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(new_rL, new_nD, new_rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(new_rR, new_nD, new_rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])')],
    Annotated[NDArray, Spec(name='movement',              shape='C')],
]:  # the new supercores, at the padded widths nT1 = Na + Ka1 (Tucker) and rT1 = Rb + Kb1 (bonds)
    """The arithmetic of :py:func:`utv_align_augmented_frame` (jittable: every static is in ``skeleton``, ``split``, ``update``). Masks on jax are among
    the dynamic leaves."""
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

    D, U, L, R = ufv_masking.ufv_apply_frame_masks((D, U, L, R), shape, masks)            # masked once
    V, H = ufv_masking.ufv_apply_coordinates_masks((V, H), shape, ufv_masking.ufv_coordinate_masks(masks))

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


def _step_structure(
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='HOST bool', shape='(d,)+C+(nT,)')],
            Annotated[NDArray, Spec(name='up_mask',          tags='HOST bool', shape='(d,)+C+(nT,)')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='HOST bool', shape='(d+1,)+C+(rT,)')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='HOST bool', shape='(d+1,)+C+(rT,)')],
        ],  # block layout
        split:         Annotated[Tuple[int, int], Spec(value='(Na, Rb)')],
        N:             int,                                                                  # the padded mode size
        tucker_ranks:  Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d')]],    # as utv_align_augmented_frame
        tt_ranks:      Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]],
        sharing:       Optional[Annotated[Sequence, Spec(len='d')]],
        update:        Tuple[str, ...],                                                      # canonical letters
) -> Tuple[
    Tuple,  # what _utv_align_kernel reads beside the arrays: shape, masks, row masks, pins, selections, group tables, end cores
    Tuple[NDArray, NDArray, NDArray, NDArray],  # the masks of the step's output
]:
    """What one alignment step needs to know of the ranks, worked out on the host and checked. The shapes of these arrays come from the widths, so on jax they
    are data, and one compiled step serves every set of ranks."""
    s = match_types(_step_structure, locals())
    d, C = s['d'], s['C']
    mD, mU, mL, mR = frame_masks
    Na, Rb = split

    old = (mD[..., :Na].sum(-1), mU[..., :Na].sum(-1), mL[..., :Rb].sum(-1), mR[..., :Rb].sum(-1))   # HOST int
    own = (mD.sum(-1), mU.sum(-1), mL.sum(-1), mR.sum(-1))
    for which, counts in (('old-block', old), ('frame', own)):
        _require_orthonormal_counts('the %s masks' % which, shape, counts)
        if np.any(counts[2][0] != 1) or np.any(counts[3][-1] != 1):               # the tensor's boundary legs
            raise ValueError('the boundary legs of the %s masks do not have size 1, a limitation of this implementation' % which)
    if (tucker_ranks is None) != (tt_ranks is None):
        raise ValueError('give both output rank sequences (tucker_ranks, tt_ranks) or neither')
    out = own
    if tucker_ranks is not None:
        tt = _rank_array(tt_ranks, d + 1, C, 'tt_ranks')
        if np.any(tt[0] != 1) or np.any(tt[-1] != 1):
            raise ValueError('the output boundary TT ranks are not 1. The augmented frames are built for boundary TT ranks of 1 only, a '
                             'limitation of this implementation.')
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
    Ka, Kb = mD.shape[-1] - Na, mL.shape[-1] - Rb                              # the new blocks keep their widths
    pD, pU, pL, pR = prefix_mask(k1[0], Ka), prefix_mask(k1[1], Ka), prefix_mask(k1[2], Kb), prefix_mask(k1[3], Kb)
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
    return host, (mD1, mU1, mL1, mR1)


def utv_align_augmented_frame(
        frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if sharing')
        ],  # block layout (the padded widths nD = nU and rL = rR), any mask pattern in either block
        coordinates: Tuple[
            Annotated[NDArray, Spec(name='V', space='X', shape='(d,)+C+(nU, N)',      real='(mnU[i], N[i])')],
            Annotated[NDArray, Spec(name='H', space='X', shape='(d,)+C+(rL, nD, rR)', real='(mrL[i], mnD[i], mrR[i+1])')],
        ],  # a tangent vector at the frame
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        frame_masks: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mrL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mrR')],
            ],
            Spec(limitations='squashed')
        ],
        split: Annotated[Tuple[int, int], Spec(value='(Na, Rb)')],  # the old-block widths, static

        tucker_ranks:  Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d')]] = None,    # the output's, as
        tt_ranks:      Optional[Annotated[Union[Sequence[int], NDArray], Spec(len='d+1')]] = None,  #   ufv_augmented_frame's
                                                                                                    #   target; None = the
                                                                                                    #   frame's own

        sharing:  Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode
        update:   Collection[str] = ('D', 'U', 'L', 'R'),               # static; as tv_align_augmented_frame
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+C+(nD, N)',      real='(mnew_nD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+C+(rL, nU, rR)', real='(mnew_rL[i], mnew_nU[i], mnew_rR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+C+(rL, nD, rL)', real='(mnew_rL[i], mnew_nD[i], mnew_rL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+C+(rR, nD, rR)', real='(mnew_rR[i], mnew_nD[i], mnew_rR[i+1])')],
        ],
        Spec(properties='orthonormal frame if frame, tied if sharing')
    ],  # at the widths of frame: new blocks real-first, truncation changing their masks alone; old blocks as given
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+C+(nD,)',   value='mnew_nD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+C+(nU,)',   value='mnew_nU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+C+(rL,)', value='mnew_rL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+C+(rR,)', value='mnew_rR')],
        ],
        Spec(properties='squashed')
    ],
    Annotated[NDArray, Spec(shape='C')],
]:  # frame, frame_masks, movement
    """One alignment step in block layout: the uniform twin of ``augmented_frames.tv_align_augmented_frame``."""
    s = match_types(utv_align_augmented_frame, locals())
    update = _update_stores(update)
    d, C = s['d'], s['C']
    D, U, L, R = frame
    V, H = coordinates
    mD, mU, mL, mR = host_masks(frame_masks, 'utv_align_augmented_frame', 'frame_masks')
    shape = tuple(int(n) for n in shape)
    nT, N = int(D.shape[-2]), int(D.shape[-1])
    rT = int(L.shape[-1])
    Na, Rb = (int(w) for w in split)
    core = (d,) + C + (rT, nT, rT)
    for name, A, want in (('down', D, (d,) + C + (nT, N)), ('up', U, core), ('left', L, core), ('right', R, core),
                          ('tucker coordinates', V, (d,) + C + (nT, N)), ('tt coordinates', H, core),
                          ('down mask', mD, (d,) + C + (nT,)), ('up mask', mU, (d,) + C + (nT,)),
                          ('left mask', mL, (d + 1,) + C + (rT,)), ('right mask', mR, (d + 1,) + C + (rT,))):
        if tuple(A.shape) != want:
            raise ValueError('%s has shape %s; block layout (nD = nU = %d, rL = rR = %d) gives %s'
                             % (name, tuple(A.shape), nT, rT, want))
    if not (0 <= Na <= nT and 1 <= Rb <= rT):
        raise ValueError('split %r is outside the widths (nT, rT) = (%d, %d)' % ((Na, Rb), nT, rT))

    host, new_masks = _step_structure(shape, (mD, mU, mL, mR), (Na, Rb), N, tucker_ranks, tt_ranks, sharing, update)
    dynamic, skeleton = partition_static(((D, U, L, R), (V, H), host))
    D1, U1, L1, R1, movement = _utv_align_kernel(dynamic, skeleton, (Na, Rb), update)
    return (D1, U1, L1, R1), new_masks, movement


# --------------------------------------------------------------------------------------------------
# Compaction and the loop. The loop core runs the schedule of augmented_frames.fv_aligned_augmented_frame (the same pair
# stop rule) with Python loops when eager, and with lax.fori_loop / while_loop / cond when the whole core is jitted.
# Its loop bodies are module-level; the static structure of a phase (project, the hint, the masks, the split, the
# output ranks, sharing, the colour) is bound explicitly. That binding is traced once per compiled program: the lax
# loops run only inside the one jax.jit of the core, whose cache is the core's identity and static arguments.
# --------------------------------------------------------------------------------------------------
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


def _record(
        movements:  Annotated[NDArray, Spec(shape='(passes,)')],  # passes = max_passes
        i:          Any,                                          # the pass index (int, or traced)
        movement:   Annotated[NDArray, Spec(shape='()')],
) -> Annotated[NDArray, Spec(shape='(passes,)')]:  # movements with slot i set
    """One pass's movement written into the fixed-length record (branch-free)."""
    xnp, _, _ = get_backend(True, tree_contains_jax((movements, movement)))
    return xnp.where(xnp.arange(movements.shape[0]) == i, movement, movements)


def _aligning_pass(
        statics:  Tuple,                # (project, hint, structure, split, update); structure: _step_structure's
        cores:    Tuple[NDArray, ...],  # (D, U, L, R) in block layout at the masks of the structure
) -> Tuple[
    Tuple[NDArray, ...],                    # the cores after the pass
    Annotated[NDArray, Spec(shape='()')],   # its movement
]:
    """One pass: project at the block-layout frame, then one step. Every pass of the loop runs here."""
    project, hint, structure, split, update = statics
    coordinates = tuple(project(cores, hint, *structure[:2]))
    have, want = tuple(tuple(a.shape) for a in coordinates), ufv_operations.ufv_coordinate_shapes(cores)
    if have != tuple(tuple(shape) for shape in want):
        raise ValueError('project gives coordinates of shapes %s; at this frame they have shapes %s' % (have, tuple(want)))
    dynamic, skeleton = partition_static((tuple(cores), coordinates, structure))
    *cores, movement = _utv_align_kernel(dynamic, skeleton, split, update)
    return tuple(cores), movement


def _oversampled_body(
        statics:  Tuple,                                # as _aligning_pass, at the working structure, all four stores
        i:        Any,                                  # the pass index
        state:    Tuple[Tuple[NDArray, ...], NDArray],  # the cores, the movements
) -> Tuple[Tuple[NDArray, ...], NDArray]:
    """One oversampled pass (fori body)."""
    cores, movements = state
    cores, movement = _aligning_pass(statics, cores)
    return cores, _record(movements, i, movement)


def _pairs_cond(
        state: Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Annotated[NDArray, Spec(tags='bool', shape='()')]:  # run another (('D', 'L'), ('U', 'R')) pair
    """Not stopped, and a whole pair fits under the cap."""
    i, _, _, stop, _, cap = state
    return ~stop & (i + 2 <= cap)


def _pairs_body(
        statics:  Tuple[Tuple, Tuple],                                      # the ('D', 'L') and ('U', 'R') statics, at the target structure
        state:    Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int]:  # the state after it
    """One (('D', 'L'), ('U', 'R')) pair; the stop: both movements below tol (a NaN never stops)."""
    xnp, _, _ = get_backend(True, tree_contains_jax(state[1:3]))
    i, cores, movements, _, tol, cap = state
    cores, a = _aligning_pass(statics[0], cores)
    cores, b = _aligning_pass(statics[1], cores)
    movements = _record(_record(movements, i, a), i + 1, b)
    return i + 2, cores, movements, xnp.maximum(a, b) < tol, tol, cap


def _final_pass(
        statics:  Tuple,                                                    # the ('D', 'L') pass's statics
        state:    Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int]:  # the state after it
    """The odd remainder's final ('D', 'L') pass."""
    i, cores, movements, stop, tol, cap = state
    cores, movement = _aligning_pass(statics, cores)
    return i + 1, cores, _record(movements, i, movement), stop, tol, cap


def _no_pass(
        state: Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int]:  # the same
    """The state unchanged (the other branch of the final pass)."""
    return state


def _single_cond(
        state: Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Annotated[NDArray, Spec(tags='bool', shape='()')]:
    """Not stopped, and under the cap."""
    i, _, _, stop, _, cap = state
    return ~stop & (i < cap)


def _single_body(
        statics:  Tuple,                                                    # the all-store pass's statics, at the target structure
        state:    Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int],  # pass index, cores, movements, stop, tol, max_passes
) -> Tuple[Any, Tuple[NDArray, ...], NDArray, Any, Any, int]:  # the state after it
    """One simultaneous pass; the stop: its movement below tol."""
    i, cores, movements, _, tol, cap = state
    cores, movement = _aligning_pass(statics, cores)
    return i + 1, cores, _record(movements, i, movement), movement < tol, tol, cap


def _fori(
        n:        Any,       # an int; traced where the ranks are data
        body:     Callable,  # body(i, state) -> the next state
        state:    Tuple,     # any tuple of arrays, tuples of arrays and numbers
        use_jit:  bool,      # inside jax.jit
) -> Tuple:  # the state after n iterations
    """``n`` iterations of ``body(i, state)``: ``jax.lax.fori_loop`` inside the jit, else a Python loop."""
    if use_jit:
        import jax
        return jax.lax.fori_loop(0, n, body, state)
    for i in range(n):
        state = body(i, state)
    return state


def _cond(
        pred:      Annotated[NDArray, Spec(tags='bool', shape='()')],
        true_fn:   Callable,  # state -> state
        false_fn:  Callable,  # state -> state
        state:     Tuple,
        use_jit:   bool,      # inside jax.jit
) -> Tuple:  # the branch's state
    """``jax.lax.cond`` inside the jit, else a Python branch."""
    if use_jit:
        import jax
        return jax.lax.cond(pred, true_fn, false_fn, state)
    return true_fn(state) if bool(pred) else false_fn(state)


def _ufv_aligned_loop_kernel(
        dynamic:   Tuple,           # partition_static's dynamic leaves of (start, hint, structures, n_over)
        tol:       Any,             # the stop threshold (traced under jit)
        skeleton:  StaticSkeleton,  # the rest of them
        project:   Callable,        # project(frame, hint, shape, frame_masks) -> coordinates (module-level under jit)
        schedule:  Tuple,           # (split, max_passes, alternate), hashable
        use_jit:   bool,            # True: inside jax.jit (lax loops); False: Python loops, eager
) -> Tuple[
    Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nT, N)')],
    Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rT, nT, rT)')],
    Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rT, nT, rT)')],
    Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rT, nT, rT)')],
    Annotated[NDArray, Spec(name='movements',             shape='(passes,)')],
    Any,
]:  # the aligned frame's supercores in block layout; passes = max_passes, NaN after the last pass; the number of passes run
    """The passes of :py:func:`ufv_aligned_augmented_frame` from its start, on the pair schedule. The ranks enter through the structures, one for each kind of
    pass, and the number of oversampled passes: with the masks on jax they are data.

    Its loop bodies are bound with ``functools.partial``; those partials reach a lax primitive only under
    ``use_jit=True``, inside the one memoized jit whose cache is keyed on ``skeleton``, ``project``, ``schedule`` and
    ``use_jit``; eagerly the loops are Python loops. This binding is accepted in this instance only and sets no
    precedent for other loop bodies."""
    frame, hint, (oversampled, truncating, aligned), n_over = rebuild_static(dynamic, skeleton)
    split, max_passes, alternate = schedule
    xnp, _, _ = get_backend(True, tree_contains_jax(frame))
    movements = xnp.full((max_passes,), np.nan, dtype=frame[0].dtype)

    statics = lambda structure, update: (project, hint, structure, split, update)
    cores, movements = _fori(n_over, ft.partial(_oversampled_body, statics(oversampled, _STORE_LETTERS)), (tuple(frame), movements), use_jit)
    cores, movement = _aligning_pass(statics(truncating, _STORE_LETTERS), cores)
    movements = _record(movements, n_over, movement)
    if alternate:
        state = (xnp.asarray(n_over + 1), cores, movements, xnp.asarray(False), tol, max_passes)
        state = xwhile(_pairs_cond, ft.partial(_pairs_body, tuple(statics(aligned, colour) for colour in _COLOURS)), state, use_jit)
        state = _cond(_single_cond(state), ft.partial(_final_pass, statics(aligned, _COLOURS[0])), _no_pass, state, use_jit)
    else:
        state = (xnp.asarray(n_over + 1), cores, movements, movement < tol, tol, max_passes)
        state = xwhile(_single_cond, ft.partial(_single_body, statics(aligned, _STORE_LETTERS)), state, use_jit)
    return (*state[1], state[2], state[0])


def ufv_aligned_augmented_frame(
        old_frame: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(old_nD, N)',              real='(mold_nD[i], N[i])')],
                Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(old_rL, old_nU, old_rR)', real='(mold_rL[i], mold_nU[i], mold_rR[i+1])')],
                Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(old_rL, old_nD, old_rL)', real='(mold_rL[i], mold_nD[i], mold_rL[i+1])')],
                Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(old_rR, old_nD, old_rR)', real='(mold_rR[i], mold_nD[i], mold_rR[i+1])')],
            ],
            Spec(properties='orthonormal frame, tied if sharing')
        ],  # the frame of the old point, whatever its ranks; ufv_empty_frame for the zero tensor. No stack: a limitation
        shape: Annotated[Tuple[int, ...], Spec(value='(N[0],...,N[d-1])')],
        old_frame_masks: Annotated[
            Tuple[
                Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+(old_nD,)',   value='mold_nD')],
                Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+(old_nU,)',   value='mold_nU')],
                Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(old_rL,)', value='mold_rL')],
                Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(old_rR,)', value='mold_rR')],
            ],
            Spec(limitations='squashed')
        ],
        tucker_ranks:  Annotated[Sequence[int], Spec(value='(n[0],...,n[d-1])')],  # the target's
        tt_ranks:      Annotated[Sequence[int], Spec(value='(r[0],...,r[d])')],    # the target's, r[0] = r[d] = 1
        hint:          Any,                                                        # opaque: handed to `project` unread
        project:       Callable,                                                   # project(frame, hint, shape, frame_masks)
                                                                                   #   -> (V, H); traceable and
                                                                                   #   module-level under use_jit
        level_widths:  Annotated[Tuple[int, int, int, int], Spec(value='(WD, WU, WL, WR)')],

        sharing:             Optional[Annotated[Sequence, Spec(len='d')]] = None,  # a group label per mode
        oversampling:        int   = ALIGN_OVERSAMPLING,                           # as fv_aligned_augmented_frame (constants
                                                                                   #   from augmented_frames)
        oversampled_passes:  int   = ALIGN_OVERSAMPLED_PASSES,
        max_passes:          int   = ALIGN_MAX_PASSES,                             # static under use_jit
        tol:                 float = ALIGN_TOL,                                    # traced under use_jit
        alternate:           bool  = ALIGN_ALTERNATE,
        seed:                int   = ZERO_FRAME_SEED,
        use_jit:             bool  = False,                                        # the WHOLE loop as one jax.jit; else a
                                                                                   #   host loop, eager kernel
) -> Tuple[
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_tucker_supercore', shape='(d,)+(nD, N)',      real='(mnD[i], N[i])')],
            Annotated[NDArray, Spec(name='up_tt_supercore',       shape='(d,)+(rL, nU, rR)', real='(mrL[i], mnU[i], mrR[i+1])')],
            Annotated[NDArray, Spec(name='left_tt_supercore',     shape='(d,)+(rL, nD, rL)', real='(mrL[i], mnD[i], mrL[i+1])')],
            Annotated[NDArray, Spec(name='right_tt_supercore',    shape='(d,)+(rR, nD, rR)', real='(mrR[i], mnD[i], mrR[i+1])')],
        ],
        Spec(properties='orthonormal frame if old_frame, tied if sharing')
    ],
    Annotated[
        Tuple[
            Annotated[NDArray, Spec(name='down_mask',        tags='bool', shape='(d,)+(nD,)',   value='mnD')],
            Annotated[NDArray, Spec(name='up_mask',          tags='bool', shape='(d,)+(nU,)',   value='mnU')],
            Annotated[NDArray, Spec(name='frame_left_mask',  tags='bool', shape='(d+1,)+(rL,)', value='mrL')],
            Annotated[NDArray, Spec(name='frame_right_mask', tags='bool', shape='(d+1,)+(rR,)', value='mrR')],
        ],
        Spec(properties='squashed, prefix masks')
    ],
    Annotated[NDArray, Spec(shape='(passes,)')],
]:  # frame, frame_masks: the aligned frame compacted to level_widths; the boundary legs' masks are the old frame's;
    #   movements: that of each pass
    """The aligned augmented frame in block layout, compacted to ``level_widths``: the uniform twin of
    ``fv_aligned_augmented_frame``, which it follows in its preconditions; it takes no stack either.

    Every pass runs at the widths of the old frame plus a new block of ``max(WD, WU) + oversampling`` Tucker slots (at
    most ``N``) and ``max(WL, WR) + oversampling`` bond slots: room for the oversampled ranks of any target that fits the level.
    So the shapes come from the widths and ``oversampling``, not from the ranks. Under ``use_jit`` with the masks on jax the loop is compiled once for every set
    of ranks at the same widths, and the masks come back on jax; with host masks they are constants of the program."""
    match_types(ufv_aligned_augmented_frame, locals(), notes={'old_frame': _NO_STACK_NOTES['old_frame']})
    for name, value in (('max_passes', max_passes), ('oversampled_passes', oversampled_passes),
                        ('oversampling', oversampling)):
        if value < 0:
            raise ValueError('%s must be a non-negative int, got %r' % (name, value))
    max_passes, oversampled_passes, oversampling = int(max_passes), int(oversampled_passes), int(oversampling)
    jitted = bool(use_jit) and jax_or_warn('use_jit=True')      # no jax: a warning, then eager on numpy
    if jitted:                                                  # asking for jit opts into jax: the old frame's
        old_frame = tuple(tree_to_jax(a) for a in old_frame)    #   supercores
    as_data = tree_contains_jax(tuple(old_frame_masks))         # masks on jax are data of the program, on the host constants of it
    given = lambda frame_masks: tree_to_jax(tuple(frame_masks)) if as_data else frame_masks
    D0, masks = old_frame[0], host_masks(old_frame_masks, 'ufv_aligned_augmented_frame', 'old_frame_masks')
    shape = tuple(int(n) for n in shape)
    d = len(shape)
    level_widths = tuple(int(w) for w in level_widths)
    old = tuple(np.asarray(m, dtype=bool).sum(axis=-1) for m in masks)
    tucker = _rank_array(tucker_ranks, d, (), 'tucker_ranks')
    tt = _rank_array(tt_ranks, d + 1, (), 'tt_ranks')
    if tt[0] != 1 or tt[-1] != 1:
        raise ValueError('the target boundary TT ranks are not 1. The augmented frames are built for boundary TT ranks of 1 only, a '
                         'limitation of this implementation.')
    target_stores = tuple(np.asarray(s) for s in ranks.compute_orthogonal_representation_ranks(shape, tucker, tt))
    for name, s, o, W in zip(('down', 'up', 'left', 'right'), target_stores, old, level_widths):
        if np.any(s < o):
            raise ValueError("the target %s stores are below the old frame's: the target ranks must contain the old "
                             "structure" % name)
        if np.any(s > W):
            raise ValueError('a target %s store (%d) exceeds its level width %d' % (name, int(np.max(s)), W))
    WD, WU, WL, WR = level_widths
    blocks = min(max(WD, WU) + int(oversampling), int(D0.shape[-1])), max(WL, WR) + int(oversampling)
    no_pass = np.zeros((0,), dtype=D0.dtype)
    def start(ranks_):                                          # on the host under use_jit: its many small steps would each be compiled
        frame, frame_masks, split = ufv_augmented_frame(tree_to_numpy(tuple(old_frame)) if jitted else old_frame, shape, masks, *ranks_, sharing, seed, *blocks,
                                                        who='ufv_aligned_augmented_frame')
        if not np.any(old[0]):                                  # no old vector: the zero tensor, whose frame in fitting is the canonical one
            frame = ufv_operations.ufv_zero_point_frame(shape, frame[0].shape[-1], frame_masks, sharing_module.canonical_groups(sharing, shape), seed,
                                                        frame[0].dtype, tree_contains_jax(frame))
        return tree_to_jax(frame) if jitted else frame, frame_masks, split

    def compacted(frame, frame_masks):
        frame, frame_masks = ufv_compact_frame(frame, shape, frame_masks, level_widths)
        return frame, given(frame_masks)

    if max_passes == 0:                                         # the hint-free start at the target, compacted
        return (*compacted(*start((tucker, tt))[:2]), no_pass)
    if all(np.array_equal(s, o) for s, o in zip(target_stores, old)):   # nothing to complete
        return (*compacted(old_frame, masks), no_pass)

    working = ranks.oversampled_ranks(shape, tucker, tt, oversampling, sharing)
    working_stores = ranks.compute_orthogonal_representation_ranks(shape, *working)
    same = all(np.array_equal(w, t) for w, t in zip(working_stores, target_stores))
    n_over = min(0 if same else oversampled_passes, max_passes - 1)   # the cap counts the truncating pass
    sharing = None if sharing is None else tuple(sharing)
    frame, working_masks, split = start(working)
    step = lambda frame_masks, *ranks_: _step_structure(shape, frame_masks, split, int(D0.shape[-1]), *ranks_, sharing, _STORE_LETTERS)
    truncating, target_masks = step(working_masks, tucker, tt)
    structures = step(working_masks, None, None)[0], truncating, step(target_masks, None, None)[0]
    if as_data:                                                 # all but the shape and the group tables
        structures = tuple((shape_, *tree_to_jax(arrays), groups, tree_to_jax(ends)) for shape_, *arrays, groups, ends in structures)
        n_over = tree_to_jax(np.asarray(n_over))
    dynamic, skeleton = partition_static((tuple(frame), hint, structures, n_over))
    schedule = (split, int(max_passes), bool(alternate))
    if jitted:
        out = _jitted(_ufv_aligned_loop_kernel, (2, 3, 4, 5))(dynamic, tol, skeleton, project, schedule, True)
    else:
        out = _ufv_aligned_loop_kernel(dynamic, tol, skeleton, project, schedule, False)
    movements = np.asarray(out[4])[:int(out[5])]                # cut on the host: on jax each length would be a program,
    if tree_contains_jax(out[4]):                               #   and so would asarray, but not device_put
        import jax
        movements = jax.device_put(movements)
    return (*compacted(tuple(out[:4]), target_masks), movements)
