# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Turning the new directions of an augmented frame towards a hint, on raw arrays: one step, the loop, and the compaction of its result.

**The bases of a frame.** Cut the network at an edge. A frame ``(D, U, L, R)`` has an orthonormal basis on either side of the cut::

    ('D', i)   D[i]^T, for mode i                   ('U', i)   left[i] x U[i] x right[i+1], for all the other modes
    ('L', k)   left[k], for the modes before k      ('R', k)   right[k], for the modes from k on

An augmented frame has in each basis first the vectors ``A`` of an old frame, and then new ones, ``P``.

**One step.** Let ``Z`` be the tensor of a tangent vector at the frame, as a matrix: the modes of a basis x all the others. With ``A`` the old vectors of that basis,
and ``B`` those of the basis on the other side of the cut, the new vectors ``P1`` that replace ``P`` span the leading left singular directions of ::

    Q Q^T (I - A A^T) Z (I - B B^T)

where ``Q`` is made of the finished bases one core further out: ``left[k-1] x D[k-1]^T`` for ``('L', k)``, and everything for ``('D', i)``. A store that is not updated
is transported: it has ``Q Q^T P`` in place of this matrix. The movement is the largest ``||(I - P1 P1^T) Q Q^T P||`` over the bases. ``assert_step`` is this paragraph.

It is the step of section 5 of ``docs/padded_frame_cone.tex``, there written as messages between cores. ``Z`` is a sum of chains with one coordinate each. Where the
coordinate is beyond the cut, the rows are in the frame's basis ``[A P]``, and ``I - A A^T`` leaves ``P``; where it is on this side, the columns are in the basis across the cut,
and ``I - B B^T`` leaves its new vectors. ``Q Q^T`` writes what is left in the finished bases, and as ``A`` is in these, it commutes with ``I - A A^T``. The two sums are the two blocks of
the "edge identity" there.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_real_slots, dense_tangent_element, frame_blocks, frame_real_slots, matricization, orthonormal_frame,
                                random_frame, random_masks, random_tangent, unfolding)
from t3toolbox.backend.algebra.uniform_augmented_frames import ufv_aligned_augmented_frame, ufv_compact_frame, utv_align_augmented_frame

SHAPE = (4, 5, 6)
STORES = ('D', 'U', 'L', 'R')

# The ranks of the frame of a T3, at the edges of three modes: those of D and of U, and of the bonds of L and of R. A T3 of Tucker ranks n and TT ranks r:
OLD = (2, 3, 2), (2, 3, 2), (1, 2, 3, 1), (1, 2, 2, 1)              # n = (2, 3, 2), r = (1, 2, 3, 1), which is not minimal: L and R differ
CUT = (2, 4, 3), (2, 4, 3), (1, 2, 4, 1), (1, 2, 3, 1)              # n = (2, 4, 3), r = (1, 2, 4, 1)
CUT_T3 = (2, 4, 3), (1, 2, 4, 1)
NEW = (3, 4, 4), (3, 4, 4), (1, 3, 5, 1), (1, 3, 4, 1)              # n = (3, 4, 4), r = (1, 3, 5, 1)

OLD_ZERO = (0, 0, 0), (0, 0, 0), (1, 0, 0, 0), (0, 0, 0, 1)         # the zero tensor
CUT_ZERO = (1, 2, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)         # n = (1, 2, 1), r = (1, 1, 1, 1)
NEW_ZERO = (2, 3, 2), (2, 3, 2), (1, 2, 2, 1), (1, 2, 2, 1)         # n = (2, 3, 2), r = (1, 2, 2, 1)

OLD_TIED = (1, 2, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)         # n = (1, 2, 1), r = (1, 1, 1, 1), not minimal: U and D differ. Modes 0 and 2 can share D
NEW_TIED = (3, 4, 3), (3, 4, 3), (1, 3, 3, 1), (1, 3, 3, 1)         # n = (3, 4, 3), r = (1, 3, 3, 1)

ONES_5 = (1,) * 5, (1,) * 5, (1,) * 6, (1,) * 6                     # five modes, n = 1 and r = 1
TWOS_5 = (2,) * 5, (2,) * 5, (1, 2, 2, 2, 2, 1), (1, 2, 2, 2, 2, 1) # n = 2, r = (1, 2, 2, 2, 2, 1)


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


def projection(frame, S, shape, frame_masks):
    """The orthogonal projection of a dense tensor ``S`` onto the tangent space at a frame: its gauged coordinates, with junk in the padding. The ``project`` of the loop."""
    masks = ut3.UT3FrameMasks(*frame_masks)
    blocks = frame_blocks(ut3.UT3FrameSupercores(*frame, shape), masks)
    D, _, L, _ = blocks
    E, T = bases(blocks), S[None, ..., None]
    real_V, real_H = coordinate_real_slots(shape, frame[0].shape[-1], masks)
    V, H = np.where(real_V, 0.0, 1e3), np.where(real_H, 0.0, 1e3)
    for i, N_i in enumerate(shape):
        M = matricization(T, i)
        V[i][real_V[i]] = (E['U', i].T @ (M - D[i].T @ (D[i] @ M)).T).ravel()
        H_i = np.einsum('xa,xny,jn,yb->ajb', E['L', i], S.reshape(len(E['L', i]), N_i, -1), D[i], E['R', i + 1])
        if i < len(shape) - 1:
            H_i = H_i - np.einsum('ajc,ekc,ekb->ajb', L[i], L[i], H_i)
        H[i][real_H[i]] = H_i.ravel()
    return V, H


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


class TestUtvAlignAugmentedFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def check(self, old, new, out=None, ranks=(None, None), update=STORES, stack=(), sharing=None, size=1.0, **options):
        frame, masks = augmented_frame(self.rng, old, new, stack=stack, sharing=sharing, **options)
        v = random_tangent(self.rng, frame, masks)
        v = ut3.UT3TangentSupercores(frame, tuple(size * A for A in v.coordinates))
        cores, new_masks, movement = utv_align_augmented_frame(frame.supercores, v.coordinates, v.shape, masks.data, (5, 4), *ranks, sharing=sharing, update=update)
        after, new_masks = ut3.UT3FrameSupercores(*cores, v.shape), ut3.UT3FrameMasks(*new_masks)
        out = new if out is None else out
        for k, width in enumerate((5, 5, 4, 4)):                                  # the old slots stay, and the new block has its real slots first
            np.testing.assert_array_equal(new_masks.data[k][..., :width], masks.data[k][..., :width])
            more = np.asarray(out[k]) - np.asarray(old[k])
            np.testing.assert_array_equal(new_masks.data[k][..., width:], np.arange(masks.data[k].shape[-1] - width) < more[..., None])
        self.assertEqual(np.shape(movement), stack)
        for c in np.ndindex(*stack):
            here = [np.asarray(o)[(slice(None),) + c] for o in old]
            assert_step(frame_blocks(frame, masks, c), frame_blocks(after, new_masks, c), dense_tangent_element(v, masks, c, 'open', 'open'), here,
                        np.asarray(movement)[c], update, sharing)
        return frame_blocks(after, new_masks) if stack == () else None

    def test_definition(self):
        """All stores updated, at the ranks of the frame."""
        for name, old, new, options in [
                ('three modes', OLD, NEW, dict()),
                ('from the zero tensor', OLD_ZERO, NEW_ZERO, dict()),
                ('a very small vector', OLD, NEW, dict(size=1e-10)),
                ('two modes', ((2, 2), (2, 2), (1, 2, 1), (1, 2, 1)), ((3, 3), (3, 3), (1, 3, 1), (1, 3, 1)), dict(shape=(5, 6))),
                ('one mode, from the zero tensor', ((0,), (0,), (1, 0), (0, 1)), ((1,), (1,), (1, 1), (1, 1)), dict(shape=(5,))),
                ('a stack of different ranks', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), dict(stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_lower_output_ranks(self):
        """Fewer new vectors are kept: the leading ones. The ranks are given for the whole stack, or for each element."""
        each = stacked(CUT, CUT_ZERO, NEW_TIED)
        for name, old, new, out, ranks, stack in [
                ('three modes', OLD, NEW, CUT, ((2, 4, 3), (1, 2, 4, 1)), ()),
                ('from the zero tensor', OLD_ZERO, NEW_ZERO, CUT_ZERO, ((1, 2, 1), (1, 1, 1, 1)), ()),
                ('one for a stack', [np.stack([r] * 2, -1) for r in OLD], [np.stack([r] * 2, -1) for r in NEW], [np.stack([r] * 2, -1) for r in CUT],
                 ((2, 4, 3), (1, 2, 4, 1)), (2,)),
                ('one for each element', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), each, (each[0], each[2]), (2, 3))]:
            with self.subTest(name):
                self.check(old, new, out, ranks, stack=stack)

    def test_update(self):
        """Only some stores are updated, and the others transported. A store that is updated can lose vectors at the same time."""
        for update in ('D', 'U', 'L', 'R', 'DL', 'RU'):
            with self.subTest(update):
                self.check(OLD, NEW, update=tuple(update))
        with self.subTest('L loses a vector'):
            self.check(OLD, NEW, (NEW[0], NEW[1], (1, 3, 4, 1), NEW[3]), ((3, 4, 4), (1, 3, 4, 1)), update=('L', 'D'))

    def test_sharing(self):
        """Modes of one label get one new D, from their matrices side by side."""
        for name, old, new, options in [
                ('a group and a single mode', OLD_TIED, NEW_TIED, dict(shape=(5, 6, 5), sharing='aba')),
                ('groups of three and of two', ONES_5, TWOS_5, dict(shape=(5, 4, 5, 5, 4), sharing='abaab')),
                ('a stack', stacked(OLD_TIED, OLD_ZERO, OLD_TIED), stacked(NEW_TIED, NEW_ZERO, NEW_ZERO), dict(shape=(5, 6, 5), sharing='aba', stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_vector_with_nothing_new(self):
        """A zero vector has no directions to offer. The result is an orthonormal frame with the old one in it all the same."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        for A, real in zip(v.coordinates, coordinate_real_slots(SHAPE, frame.N, masks)):
            A[real] = 0.0
        cores, new_masks, movement = utv_align_augmented_frame(frame.supercores, v.coordinates, SHAPE, masks.data, (5, 4))
        assert_step(frame_blocks(frame, masks), frame_blocks(ut3.UT3FrameSupercores(*cores, SHAPE), ut3.UT3FrameMasks(*new_masks)),
                    np.zeros((1,) + SHAPE + (1,)), OLD, movement)

    def test_refusals(self):
        """What is asked for does not fit the frame, each in one respect."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        call = lambda split=(5, 4), **options: utv_align_augmented_frame(frame.supercores, v.coordinates, SHAPE, masks.data, split, **options)
        n, r = CUT_T3
        for name, options, error in [
                ('below the old ranks',               dict(tucker_ranks=(2, 2, 3), tt_ranks=r), 'down'),
                ('above the ranks of the frame',      dict(tucker_ranks=(3, 5, 4), tt_ranks=(1, 3, 5, 1)), 'down'),
                ('a store transported and lowered',   dict(tucker_ranks=n, tt_ranks=r, update=('D', 'L')), 'up'),
                ('only the Tucker ranks',             dict(tucker_ranks=n), 'tt_ranks'),
                ('only the TT ranks',                 dict(tt_ranks=r), 'tucker_ranks'),
                ('no store',                          dict(update=()), 'update'),
                ('a store twice',                     dict(update=('D', 'D')), 'update'),
                ('an unknown store',                  dict(update=('D', 'X')), 'update'),
                ('a word',                            dict(update='DL'), 'update'),
                ('a split past the width',            dict(split=(9, 4)), 'split')]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                call(**options)

    def test_refuses_ranks_that_no_orthonormal_frame_has(self):
        """More vectors at one edge than fit in the space they lie in, of each store, in the old block or in the new one."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        for (k, store), edge in zip(enumerate(STORES), (0, 0, 1, 2)):
            width = (5, 4)[k // 2]
            for block, free in [('old', slice(None, width)), ('new', slice(width, None))]:
                wrong = [m.copy() for m in masks.data]
                wrong[k][edge][free] = True
                with self.subTest(store=store, block=block), self.assertRaisesRegex(ValueError, 'masks'):
                    utv_align_augmented_frame(frame.supercores, v.coordinates, SHAPE, wrong, (5, 4))

    def test_refuses_modes_that_cannot_share(self):
        """Modes that share D have one size and one mask of old slots. Each mode of a group is looked at."""
        ones, twos = ((1, 1, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 1)), ((2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1))
        for sizes, rolled in [((5, 5, 5), None), ((5, 6, 5), None), ((5, 5, 6), None), ((5, 5, 5), 1), ((5, 5, 5), 2)]:
            frame, masks = augmented_frame(self.rng, ones, twos, shape=sizes, sharing='aaa')
            v = random_tangent(self.rng, frame, masks)
            down = masks.down_mask.copy()
            if rolled is not None:
                down[rolled, :5] = np.roll(down[rolled, :5], 1)
            call = lambda: utv_align_augmented_frame(frame.supercores, v.coordinates, sizes, (down,) + masks.data[1:], (5, 4), sharing='aaa')
            with self.subTest(sizes=sizes, rolled=rolled):
                if sizes == (5, 5, 5) and rolled is None:
                    call()
                else:
                    self.assertRaisesRegex(ValueError, 'shar', call)

    def test_limitation_boundary_legs(self):
        """A limitation: the boundary legs of the frame, and the boundary ranks asked for, are 1."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        for tt_ranks in [(2, 2, 4, 1), (1, 2, 4, 2)]:
            with self.subTest(tt_ranks=tt_ranks), self.assertRaisesRegex(ValueError, 'boundary'):
                utv_align_augmented_frame(frame.supercores, v.coordinates, SHAPE, masks.data, (5, 4), CUT_T3[0], tt_ranks)
        for name, old, new in [('left', (OLD[0], OLD[1], (2, 2, 3, 1), (2, 2, 2, 1)), (NEW[0], NEW[1], (2, 3, 5, 1), (2, 3, 4, 1))),
                               ('right', (OLD[0], OLD[1], (1, 2, 3, 2), (1, 2, 3, 2)), (NEW[0], NEW[1], (1, 3, 5, 2), (1, 3, 5, 2)))]:
            frame, masks = augmented_frame(self.rng, old, new)
            v = random_tangent(self.rng, frame, masks)
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'bound'):
                utv_align_augmented_frame(frame.supercores, v.coordinates, SHAPE, masks.data, (5, 4))


class TestUfvCompactFrame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The same cores, at the widths asked for. The real slots of every edge come first, but those of the two boundary legs stay where they are."""
        legs = np.array([False, True, False, True, False, False]), np.array([True, False, True, False, False, False])
        for name, options, widths in [
                ('no stack',        dict(), (3, 4, 4, 5)),
                ('two stack axes',  dict(stack=(2, 3)), (3, 4, 4, 5)),
                ('one mode',        dict(shape=(4,)), (5, 2, 7, 5)),
                ('all narrower',    dict(nD=6, nU=5, rL=6, rR=6, stack=(2,)), (5, 4, 5, 5)),
                ('all wider',       dict(stack=(2,)), (6, 5, 8, 9)),
                ('the widths kept', dict(rL=6, stack=(2,)), (4, 3, 6, 6))]:
            with self.subTest(name):
                frame, masks = random_frame(self.rng, legs=(legs[0][:options.get('rL', 5)], legs[1]), **options)
                cores, new_masks = ufv_compact_frame(frame.supercores, frame.shape, masks.data, widths)
                after, new_masks = ut3.UT3FrameSupercores(*cores, frame.shape), ut3.UT3FrameMasks(*new_masks)
                self.assertEqual((after.nD, after.nU, after.rL, after.rR), widths)
                for k, (mask, new_mask) in enumerate(zip(masks.data, new_masks.data)):
                    for index in np.ndindex(*mask.shape[:-1]):
                        slots = np.flatnonzero(mask[index]).tolist()
                        leg = (k, index[0]) in ((2, 0), (3, frame.d))
                        self.assertEqual(np.flatnonzero(new_mask[index]).tolist(), slots if leg else list(range(len(slots))))
                for c in np.ndindex(*frame.stack_shape):
                    for store, new_store in zip(frame_blocks(frame, masks, c), frame_blocks(after, new_masks, c)):
                        for core, new_core in zip(store, new_store):
                            assert_close(new_core, core)

    def test_refuses_widths_that_do_not_hold_the_frame(self):
        """A width below the rank of an edge of its store, in one element of a stack; a leg with a real slot past the width, though its rank would fit."""
        ranks = [np.array(r)[:, None] + [[0, 1]] for r in ((2, 3, 2), (2, 1, 2), (1, 2, 3, 1), (1, 2, 2, 1))]                 # the largest: 4, 3, 4, 3
        masks = [random_masks(self.rng, len(r), (2,), 6, r) for r in ranks]
        masks[2][0], masks[3][-1] = np.arange(6) < 1, np.arange(6) < 1
        masks = ut3.UT3FrameMasks(*masks)
        frame, _ = random_frame(self.rng, masks=masks)
        ufv_compact_frame(frame.supercores, SHAPE, masks.data, (4, 3, 4, 3))
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            widths = [4, 3, 4, 3]
            widths[k] -= 1
            with self.subTest(name), self.assertRaisesRegex(ValueError, name):
                ufv_compact_frame(frame.supercores, SHAPE, masks.data, tuple(widths))
        for name, k, end in [('left', 2, 0), ('right', 3, -1)]:
            wrong = [m.copy() for m in masks.data]
            wrong[k][end] = np.arange(6) == 5
            with self.subTest('the %s leg' % name), self.assertRaisesRegex(ValueError, name + ' boundary leg'):
                ufv_compact_frame(frame.supercores, SHAPE, wrong, (4, 3, 4, 3))


class TestUfvAlignedAugmentedFrame(unittest.TestCase):
    """The loop: from a random completion at ranks above the target, steps with the projection of the hint at each frame. The first of them that is not at those working
    ranks goes down to the target."""

    # From the ranks of old to those of a T3 with n = (2, 3, 2), r = (1, 2, 2, 1). One more of each: n = (3, 4, 3), r = (1, 3, 3, 1).
    OLD, TARGET, TARGET_T3, ABOVE = OLD_TIED, NEW_ZERO, ((2, 3, 2), (1, 2, 2, 1)), NEW_TIED
    WIDTHS = (4, 3, 7, 6)

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def run_loop(self, frame, masks, hint, project=projection, ranks=TARGET_T3, widths=WIDTHS, **options):
        """The result as objects, and what ``project`` was given and gave in each pass."""
        seen = []

        def recorded(cores, hint, shape, frame_masks):
            coordinates = project(cores, hint, shape, frame_masks)
            at = ut3.UT3FrameSupercores(*cores, shape)
            seen.append((ut3.UT3TangentSupercores(at, coordinates), ut3.UT3FrameMasks(*frame_masks)))
            return coordinates

        cores, new_masks, movements = ufv_aligned_augmented_frame(frame.supercores, frame.shape, masks.data, *ranks, hint, recorded, widths, **options)
        return ut3.UT3FrameSupercores(*cores, frame.shape), ut3.UT3FrameMasks(*new_masks), movements, seen

    def assert_holds(self, after, new_masks, frame, masks, ranks, widths=WIDTHS):
        """``after`` is an orthonormal frame of these ranks and widths. Its first vectors are those of ``frame``, its real slots come first, and its legs are the old ones."""
        self.assertEqual((after.nD, after.nU, after.rL, after.rR), widths)
        for k, mask in enumerate(new_masks.data):
            expected = np.arange(widths[k]) < np.array(ranks[k])[:, None]
            if k >= 2:
                end, leg = (0, -1)[k - 2], masks.data[k][(0, -1)[k - 2]]
                expected[end] = np.isin(np.arange(widths[k]), np.flatnonzero(leg))
            np.testing.assert_array_equal(mask, expected)
        F, G = bases(frame_blocks(frame, masks)), bases(frame_blocks(after, new_masks))
        for key in F:
            assert_close(G[key].T @ G[key], np.eye(G[key].shape[1]), scale=1.0)
            assert_close(G[key][:, :F[key].shape[1]], F[key], scale=1.0)
        return F, G

    def test_passes(self):
        """Each pass is one step from the frame that ``project`` got, with the tensor that it gave: at the working ranks up to the first pass that lowers them, and then at the
        target. After that, the stores D, L and the stores U, R in turn; or all of them with ``alternate=False``. ``max_passes`` counts them all, and no pass moves less
        than ``tol = 0``."""
        every, down_left, up_right = STORES, ('D', 'L'), ('U', 'R')
        hint = self.rng.standard_normal(SHAPE)
        for name, old, options, updates, above in [
                ('in turn',               self.OLD, dict(oversampled_passes=2, max_passes=6), [every, every, every, down_left, up_right, down_left], 3),
                ('all stores',            self.OLD, dict(oversampled_passes=1, max_passes=4, alternate=False), [every] * 4, 2),
                ('no oversampled pass',   self.OLD, dict(oversampled_passes=0, max_passes=3), [every, down_left, up_right], 1),
                ('no oversampling',       self.OLD, dict(oversampling=0, max_passes=2), [every, down_left], 0),
                ('one pass',              self.OLD, dict(max_passes=1), [every], 1),
                ('from the zero tensor',  OLD_ZERO, dict(oversampled_passes=1, max_passes=4), [every, every, down_left, up_right], 2)]:
            with self.subTest(name):
                frame, masks = old_frame(self.rng, old)
                after, new_masks, movements, seen = self.run_loop(frame, masks, hint, tol=0.0, **{'oversampling': 1, **options})
                self.assertEqual((len(seen), np.shape(movements)), (len(updates), (len(updates),)))
                frames = [(v.frame, m) for v, m in seen] + [(after, new_masks)]
                for k, (v, m) in enumerate(seen):
                    for mask, ranks in zip(m.data, self.ABOVE if k < above else self.TARGET):
                        np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
                    assert_step(frame_blocks(v.frame, m), frame_blocks(*frames[k + 1]), dense_tangent_element(v, m, (), 'open', 'open'), old, movements[k], updates[k])

    def test_result(self):
        """An orthonormal frame of the ranks and widths asked for, with the old one in it."""
        hint = self.rng.standard_normal(SHAPE)
        for name, old, target, ranks in [('from the zero tensor', OLD_ZERO, self.TARGET, self.TARGET_T3),
                                         ('old ranks that are not minimal', OLD, NEW, ((3, 4, 4), (1, 3, 5, 1)))]:
            with self.subTest(name):
                frame, masks = old_frame(self.rng, old)
                after, new_masks, _, _ = self.run_loop(frame, masks, hint, ranks=ranks, widths=(4, 5, 7, 6))
                self.assert_holds(after, new_masks, frame, masks, target, (4, 5, 7, 6))

    def test_stop(self):
        """After the first pair of passes that both move less than ``tol``, or the first single pass with ``alternate=False``. Whether the pass that lowers the ranks may stop
        the loop is not asked here: it moves more than ``tol``."""
        frame, masks = old_frame(self.rng, self.OLD)
        hint = self.rng.standard_normal(SHAPE)
        for alternate in (True, False):
            with self.subTest(alternate=alternate):
                _, _, movements, _ = self.run_loop(frame, masks, hint, oversampling=1, oversampled_passes=1, tol=0.1, max_passes=200, alternate=alternate)
                self.assertLess(len(movements), 200)
                self.assertGreater(movements[1], 0.1)
                largest = movements[2:].reshape(-1, 2).max(axis=1) if alternate else movements[2:]
                self.assertGreater(len(largest), 1)
                np.testing.assert_array_equal(largest < 0.1, np.arange(len(largest)) == len(largest) - 1)

    def test_captures_a_hint_that_fits(self):
        """A hint whose ranks are the ranks gained, n = (1, 1, 1) and r = (1, 1, 1, 1): in the end every basis spans it.

        This rests on the default oversampling, 5, which at these sizes makes the working ranks full. The first projections are then the hint itself, and the pass that lowers
        the ranks finds its one direction at each cut. From there on the hint is its own projection, and nothing moves. With less oversampling the hint may be missed by a little."""
        frame, masks = old_frame(self.rng, self.OLD)
        hint = np.einsum('i,j,k->ijk', *(self.rng.standard_normal(N) for N in SHAPE))
        after, new_masks, movements, _ = self.run_loop(frame, masks, hint)
        F, G = self.assert_holds(after, new_masks, frame, masks, self.TARGET)
        for key, (_, M) in cuts(hint[None, ..., None]).items():
            self.assertGreater(np.linalg.norm(M - F[key] @ (F[key].T @ M)), 0.1 * np.linalg.norm(M))        # the old frame does not
            assert_close(G[key] @ (G[key].T @ M), M)

    def test_sharing(self):
        """Modes 0 and 2 share D, in the old frame and in the result. Each pass gives them one new D, from their two matrices side by side."""
        shape = (5, 6, 5)
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=shape, sharing='aba')
        after, new_masks, movements, seen = self.run_loop(frame, masks, self.rng.standard_normal(shape), widths=(4, 3, 9, 9), sharing='aba', oversampling=1, max_passes=4, tol=0.0)
        frames = [(v.frame, m) for v, m in seen[1:]] + [(after, new_masks)]
        for k, (v, m) in enumerate(seen):
            assert_step(frame_blocks(v.frame, m), frame_blocks(*frames[k]), dense_tangent_element(v, m, (), 'open', 'open'), self.OLD, movements[k],
                        STORES if k < 3 else ('D', 'L'), sharing='aba')

    def test_no_passes(self):
        """``max_passes=0``: the random completion, from ``seed``, and the hint is not looked at."""
        frame, masks = old_frame(self.rng, self.OLD)
        G = {}
        for seed in (1, 2):
            after, new_masks, movements, seen = self.run_loop(frame, masks, None, max_passes=0, seed=seed)
            self.assertEqual((np.shape(movements), seen), ((0,), []))
            _, G[seed] = self.assert_holds(after, new_masks, frame, masks, self.TARGET)
        for key in cuts(np.zeros((1,) + SHAPE + (1,))):
            self.assertGreater(np.abs(G[1][key] @ G[1][key].T - G[2][key] @ G[2][key].T).max(), 1e-3)

    def test_nothing_to_complete(self):
        """The target has the ranks of the old frame: that frame comes back, and no pass is made."""
        frame, masks = old_frame(self.rng, self.OLD)
        after, new_masks, movements, seen = self.run_loop(frame, masks, None, ranks=((1, 2, 1), (1, 1, 1, 1)))
        self.assertEqual((np.shape(movements), seen), ((0,), []))
        self.assert_holds(after, new_masks, frame, masks, self.OLD)

    def test_refusals(self):
        """Ranks, widths and numbers that do not fit, each in one respect, and a projection whose coordinates are not of the frame's widths."""
        frame, masks = old_frame(self.rng, self.OLD)
        hint = self.rng.standard_normal(SHAPE)
        for name, options, error in [
                ('below the old ranks',         dict(ranks=((2, 1, 2), (1, 2, 2, 1))), 'down'),
                ('wider than the level',        dict(widths=(4, 2, 7, 6)), 'up'),
                ('a negative max_passes',       dict(max_passes=-1), 'max_passes'),
                ('a negative oversampling',     dict(oversampling=-1), 'oversampling')]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, error):
                self.run_loop(frame, masks, hint, **options)
        with self.subTest('half a pass'), self.assertRaisesRegex(TypeError, 'oversampled_passes'):
            self.run_loop(frame, masks, hint, oversampled_passes=0.5)
        tied_frame, tied_masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, sharing='aba')
        with self.subTest('modes of two sizes, shared'), self.assertRaisesRegex(ValueError, 'shar'):
            self.run_loop(tied_frame, tied_masks, None, widths=(4, 3, 9, 9), max_passes=0, sharing='aba')
        with self.subTest('coordinates cut short'), self.assertRaisesRegex(ValueError, 'project'):
            ufv_aligned_augmented_frame(frame.supercores, SHAPE, masks.data, *self.TARGET_T3, hint, lambda *a: tuple(A[..., 1:] for A in projection(*a)), self.WIDTHS)

    def test_limitations(self):
        """Limitations: no stack, and boundary legs and boundary ranks of 1."""
        hint = self.rng.standard_normal(SHAPE)
        frame, masks = old_frame(self.rng, self.OLD)
        for tt_ranks in [(2, 2, 2, 1), (1, 2, 2, 2)]:
            with self.subTest(tt_ranks=tt_ranks), self.assertRaisesRegex(ValueError, 'boundary'):
                self.run_loop(frame, masks, hint, ranks=((2, 3, 2), tt_ranks))
        for name, wide in [('left', ((1, 2, 1), (1, 1, 1), (2, 1, 1, 1), (1, 1, 1, 1))), ('right', ((1, 2, 1), (1, 1, 1), (1, 1, 1, 1), (1, 1, 1, 2)))]:
            wide_frame, wide_masks = old_frame(self.rng, wide)
            with self.subTest('a wide %s leg' % name), self.assertRaises(ValueError):
                self.run_loop(wide_frame, wide_masks, hint)
        frame, masks = augmented_frame(self.rng, *([np.stack([r] * 2, -1) for r in ranks] for ranks in (OLD_ZERO, self.OLD)), stack=(2,))
        with self.subTest('a stack'), self.assertRaisesRegex(ValueError, 'stack'):
            self.run_loop(frame, masks, hint, widths=(4, 3, 9, 9))


if __name__ == '__main__':
    unittest.main()
