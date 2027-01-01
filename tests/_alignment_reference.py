# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What it means to turn the new vectors of a frame towards a hint, in dense tensors. Helpers for the tests of the alignment (not a test file).

**The bases of a frame.** Cut the network at an edge. A frame ``(D, U, L, R)`` has an orthonormal basis on either side of the cut::

    ('D', i)   D[i]^T, for mode i                   ('U', i)   left[i] x U[i] x right[i+1], for all the other modes
    ('L', k)   left[k], for the modes before k      ('R', k)   right[k], for the modes from k on

An augmented frame has in each basis first the vectors ``A`` of an old frame, and then new ones, ``P``.

**One step.** Let ``Z`` be the projection of the hint onto the tangent space at the frame, as a matrix: the modes of a basis x all the others. With ``A`` the old vectors of that basis,
and ``B`` those of the basis on the other side of the cut, the new vectors ``P1`` that replace ``P`` span the leading left singular directions of ::

    Q Q^T (I - A A^T) Z (I - B B^T)

where ``Q`` is made of the finished bases one core further out: ``left[k-1] x D[k-1]^T`` for ``('L', k)``, and everything for ``('D', i)``. An edge that is not aligned
has ``Q Q^T P`` in place of this matrix. The movement is the largest ``||(I - P1 P1^T) Q Q^T P||`` over the bases. ``assert_step`` is this paragraph.
"""
import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_real_slots, frame_blocks, frame_real_slots, matricization, orthonormal_frame, random_frame, random_masks,
                                unfolding)

SHAPE = (4, 5, 6)
STORES = ('D', 'U', 'L', 'R')

# The ranks of the frame of a T3, at the edges of three modes: those of D and of U, and of the bonds of L and of R. A T3 of Tucker ranks n and TT ranks r:
OLD = (2, 3, 2), (2, 3, 2), (1, 2, 3, 1), (1, 2, 2, 1)              # n = (2, 3, 2), r = (1, 2, 3, 1), which is not minimal: L and R differ
NEW = (3, 4, 4), (3, 4, 4), (1, 3, 5, 1), (1, 3, 4, 1)              # n = (3, 4, 4), r = (1, 3, 5, 1)

OLD_ZERO = (0, 0, 0), (0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1)         # the zero tensor
NEW_ZERO = (2, 3, 2), (2, 3, 2), (1, 2, 2, 1), (1, 2, 2, 1)         # n = (2, 3, 2), r = (1, 2, 2, 1)

NEW_MINIMAL = (3, 4, 4), (3, 4, 4), (1, 3, 4, 1), (1, 3, 4, 1)      # n = (3, 4, 4), r = (1, 3, 4, 1)

FREE = (2, 1, 3), (1, 2, 1), (1, 2, 1, 1), (1, 1, 2, 1)             # of the frame of no T3: U < D and U > D, L > R and L < R
FREE_NEW = (2, 3, 2), (1, 4, 2), (1, 2, 3, 1), (1, 3, 2, 1)         # of no T3 either, and at least OLD_ONES

OLD_TIED = (1, 2, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)         # n = (1, 2, 1), r = (1, 1, 1, 1), not minimal: U and D differ. Modes 0 and 2 can share D
NEW_TIED = (3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1)         # n = (3, 4, 3), r = (1, 3, 3, 1)

OLD_ONES = (1, 1, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)         # n = (1, 1, 1), r = (1, 1, 1, 1)
NEW_SHARED = (3, 2, 3), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)       # n = (3, 2, 3), r = (1, 2, 2, 1), where modes 0 and 2 share D
ONES_5 = (1,) * 5, (1,) * 5, (1,) * 6, (1,) * 6                     # five modes, n = 1 and r = 1
TWOS_5 = (2,) * 5, (2,) * 5, (1, 2, 2, 2, 2, 1), (1, 2, 2, 2, 2, 1) # n = 2, r = (1, 2, 2, 2, 2, 1)

CUT = (2, 4, 3), (2, 4, 3), (1, 2, 4, 1), (1, 2, 3, 1)              # n = (2, 4, 3), r = (1, 2, 4, 1)
CUT_T3 = (2, 4, 3), (1, 2, 4, 1)
CUT_ZERO = (1, 2, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)         # n = (1, 2, 1), r = (1, 1, 1, 1)


# --------------------------------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------------------------------
def augmented_frame(rng, old, new, shape=SHAPE, stack=(), split=(5, 4), more=(3, 5), sharing=None):
    """``frame, masks``: random orthonormal frames whose first real slots, ``old`` of them, are a frame of their own. The slots are ``[old block | new block]``, of
    the widths ``split`` and ``more`` (Tucker edges, bonds), with gaps in both and junk in the padding. ``old`` and ``new`` are the ranks of the four stores,
    ``(edges,) + stack`` each. ``sharing``: a label for each mode, and modes of one label get one D."""
    first = [i if sharing is None else sharing.index(sharing[i]) for i in range(len(shape))]
    masks = [np.concatenate([random_masks(rng, len(a), stack, split[k // 2], np.asarray(a)),
                             random_masks(rng, len(a), stack, more[k // 2], np.asarray(b) - np.asarray(a))], axis=-1) for k, (a, b) in enumerate(zip(old, new))]
    masks[0] = masks[0][first]
    masks = ut3.UT3FrameMasks(*masks)
    frame, _ = random_frame(rng, shape, masks=masks)
    n, r = split
    # An old vector of a core has no part in the new slots beside it. In L, whose vectors stand along the right bond c, that is (a new or b new) and c old.
    for core, real, vectors in zip(frame.supercores[1:], frame_real_slots(shape, frame.N, masks)[1:], ('b', 'c', 'a')):       # U, L, R, of slots (a, b, c)
        new = {'a': (np.arange(core.shape[-3]) >= r)[:, None, None], 'b': (np.arange(core.shape[-2]) >= n)[:, None], 'c': np.arange(core.shape[-1]) >= r}
        old_vector = ~new.pop(vectors)
        beside, also_beside = new.values()
        core[real & old_vector & (beside | also_beside)] = 0.0
    D, U, L, R = orthonormal_frame(frame, masks).supercores
    frame = ut3.UT3FrameSupercores(D[first], U, L, R, shape)
    return frame, masks


def old_frame(rng, ranks, **options):
    """``frame, masks``: a random orthonormal frame of these ranks, four widths, gaps and junk."""
    masks = ut3.UT3FrameMasks(*(random_masks(rng, len(r), (), width, np.array(r)) for r, width in zip(ranks, (4, 5, 5, 6))))
    return random_frame(rng, masks=masks, orthonormal=True, **options)


def projection(frame, masks, S):
    """The orthogonal projection of a dense tensor ``S`` onto the tangent space at a frame, in gauged coordinates, with junk in the padding."""
    blocks = frame_blocks(frame, masks)
    D, _, L, _ = blocks
    E, T = bases(blocks), S[None, ..., None]
    real_V, real_H = coordinate_real_slots(frame.shape, frame.N, masks)
    V, H = np.where(real_V, 0.0, 1e3), np.where(real_H, 0.0, 1e3)
    for i, N_i in enumerate(frame.shape):
        M = matricization(T, i)
        V[i][real_V[i]] = (E['U', i].T @ (M - D[i].T @ (D[i] @ M)).T).ravel()
        H_i = np.einsum('xa,xny,jn,yb->ajb', E['L', i], S.reshape(len(E['L', i]), N_i, -1), D[i], E['R', i + 1])
        if i < frame.d - 1:
            H_i = H_i - np.einsum('ajc,ekc,ekb->ajb', L[i], L[i], H_i)
        H[i][real_H[i]] = H_i.ravel()
    return ut3.UT3TangentSupercores(frame, (V, H))


def values(blocks, Z):
    """The covector that pairs a tensor with ``Z``, by its values on the vectors of a frame: lists ``V[i][k, o] = h(U_k, e_o)`` and ``H[i][a, n, b] = h(L_a, D_n, R_b)``."""
    D, E = blocks[0], bases(blocks)
    V = [E['U', i].T @ matricization(Z, i).T for i in range(len(D))]
    H = [np.einsum('xa,xoy,no,yb->anb', E['L', i], Z.reshape(len(E['L', i]), D[i].shape[1], -1), D[i], E['R', i + 1]) for i in range(len(D))]
    return V, H


def values_at(frame, masks, Z, c=(), out=None):
    """:py:func:`values` of stack element ``c`` at the real slots of supercores, with junk in the padding. ``out``: supercores to write to, for the next element."""
    real = coordinate_real_slots(frame.shape, frame.N, masks)
    out = tuple(np.full(r.shape, 1e3) for r in real) if out is None else out
    for store, r, blocks in zip(out, real, values(frame_blocks(frame, masks, c), Z)):
        for i, block in enumerate(blocks):
            store[(i,) + c][r[(i,) + c]] = block.ravel()
    return out


def old_masks_of(masks, split=(5, 4)):
    """The masks of the old vectors of :py:func:`augmented_frame`: those of the first slots."""
    return ut3.UT3FrameMasks(*(m & (np.arange(m.shape[-1]) < split[k // 2]) for k, m in enumerate(masks.data)))


def fewer(old_masks, masks, ranks):
    """Masks between the two with these ranks: of the slots that are only in ``masks``, the first."""
    out = []
    for a, b, r in zip(old_masks.data, masks.data, ranks):
        added = b & ~a
        out.append(a | added & (np.cumsum(added, axis=-1) <= np.asarray(r)[..., None] - a.sum(axis=-1, keepdims=True)))
    return ut3.UT3FrameMasks(*out)


def after_the_last(mask, rank, width):
    """One edge's mask at a larger rank and width: the new slots follow the last real one."""
    out = np.zeros(width, dtype=bool)
    out[:len(mask)] = mask
    end = np.max(np.flatnonzero(mask), initial=-1) + 1
    out[end:end + rank - mask.sum()] = True
    return out


def stacked(*ranks):
    """The ranks of the elements of a stack ``(2, 3)``: the three given, and again in another order."""
    return [np.moveaxis(np.array([[of[k] for of in ranks], [ranks[j][k] for j in (1, 2, 0)]]), -1, 0) for k in range(4)]


# --------------------------------------------------------------------------------------------------
# What a step is
# --------------------------------------------------------------------------------------------------
def bases(blocks):
    """The basis at each cut, a matrix (modes of that side) x (slots). ``('L', 0)`` and ``('R', d)`` are the legs, of size 1, and ``('L', d)`` and ``('R', 0)`` whole chains."""
    D, U, L, R = blocks
    d = len(D)
    size = lambda modes: int(np.prod([D_i.shape[1] for D_i in modes]))
    out = {('L', 0): np.ones((1, 1)), ('R', d): np.ones((1, 1))}
    for k in range(d):
        out['D', k] = D[k].T
        out['L', k + 1] = chain(D[:k + 1], L[:k + 1]).reshape(size(D[:k + 1]), L[k].shape[2])
        out['R', k] = chain(D[k:], R[k:]).reshape(R[k].shape[0], size(D[k:])).T
    for i in range(d):
        out['U', i] = np.einsum('xa,aub,yb->xyu', out['L', i], U[i], out['R', i + 1]).reshape(size(D[:i] + D[i + 1:]), U[i].shape[1])
    return out


def cuts(Z):
    """For each basis but the whole chains: the basis on the other side of the cut, and ``Z`` as a matrix (modes of that side) x (the others)."""
    d = Z.ndim - 2
    out = {}
    for i in range(d):
        out['D', i], out['U', i] = (('U', i), matricization(Z, i)), (('D', i), matricization(Z, i).T)
    for k in range(1, d):
        out['L', k], out['R', k] = (('R', k), unfolding(Z, k)), (('L', k), unfolding(Z, k).T)
    return out


def assert_step(before, after, Z, old, movement, update=STORES, sharing=None):
    """``after`` is what one step makes of the frame ``before``, both as blocks, with the tensor ``Z`` of a tangent vector. ``old``: how many vectors of each store are old.
    ``sharing``: a label for each mode. Modes of one label have one ``D``, and their matrices stand side by side."""
    F, G, sides = bases(before), bases(after), cuts(Z)
    count = {key: old[STORES.index(key[0])][key[1]] for key in F}
    for key in F:
        assert_close(G[key].T @ G[key], np.eye(G[key].shape[1]), scale=1.0)
        assert_close(G[key][:, :count[key]], F[key][:, :count[key]], scale=1.0)
    A = {key: F[key][:, :count[key]] for key in F}
    P = {key: F[key][:, count[key]:] for key in F}
    d = Z.ndim - 2
    labels = range(d) if sharing is None else sharing
    off = lambda A, M: M - A @ (A.T @ M)
    moved = []
    for key, (other, M) in sides.items():
        store, i = key
        Q = {'D': lambda: np.eye(len(M)), 'U': lambda: np.kron(G['L', i], G['R', i + 1]),
             'L': lambda: np.kron(G['L', i - 1], G['D', i - 1]), 'R': lambda: np.kron(G['D', i], G['R', i + 1])}[store]()
        if store not in update:
            content = P[key]
        elif store == 'D':
            group = [j for j in range(d) if labels[j] == labels[i]]
            assert_close(G[key], G['D', group[0]])
            content = np.concatenate([off(A[key], off(A['U', j], sides['D', j][1].T).T) for j in group], axis=1)
        else:
            content = off(A[key], off(A[other], M.T).T)
        W, s, _ = np.linalg.svd(Q @ (Q.T @ content), full_matrices=False)
        P1 = G[key][:, count[key]:]
        k, rank = P1.shape[1], int(np.sum(s > 1e-10 * (np.linalg.norm(M) if store in update else 1.0)))
        assert k <= rank or not Z.any(), ('the matrix has fewer directions than are asked for', key, s)
        assert k == 0 or k >= rank or s[k] < 0.999 * s[k - 1], ('the leading directions are not unique', key, s)
        lead = W[:, :min(k, rank)]                                                    # all of P1; nothing for a zero vector, where any new vectors will do
        assert_close(P1 @ (P1.T @ lead), lead, scale=1.0, rtol=1e-7)                  # a small gap between s[k-1] and s[k] costs digits
        moved.append(np.linalg.norm(off(P1, Q @ (Q.T @ P[key]))))
    assert_close(movement, max(moved), scale=1.0, rtol=1e-7)


def assert_holds_the_span(after, before, old):
    """``after`` is an orthonormal frame, each of whose bases spans the first ``old`` vectors of the same basis of ``before``. Both are blocks."""
    F, G = bases(before), bases(after)
    for key in F:
        A = F[key][:, :old[STORES.index(key[0])][key[1]]]
        assert_close(G[key].T @ G[key], np.eye(G[key].shape[1]), scale=1.0)
        assert_close(G[key] @ (G[key].T @ A), A, scale=1.0)
