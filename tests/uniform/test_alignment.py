# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Turning the new directions of an augmented frame towards a hint, one step of it and the loop.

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

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_real_slots, dense_tangent_element, frame_blocks, frame_real_slots, matricization, orthonormal_frame,
                                random_frame, random_masks, random_tangent, unfolding)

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
    """The orthogonal projection of a dense tensor ``S`` onto the tangent space at a frame, in gauged coordinates, with junk in the padding. The ``project`` of the loop."""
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


class TestTangentAlignAugmented(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def check(self, old, new, out=None, ranks=(None, None), update=STORES, stack=(), sharing=None, size=1.0, **options):
        """The result is one step, at the ranks ``out``, at the widths of the frame, and the old slots stay real."""
        frame, masks = augmented_frame(self.rng, old, new, stack=stack, sharing=sharing, **options)
        v = random_tangent(self.rng, frame, masks)
        v = ut3.UT3TangentSupercores(frame, tuple(size * A for A in v.coordinates))
        after, new_masks, movement = ut3.tangent_align_augmented(v, masks, (5, 4), *ranks, sharing=sharing, update=update)
        for k, (before, now, width) in enumerate(zip(masks.data, new_masks.data, (5, 5, 4, 4))):
            self.assertEqual(now.shape, before.shape)
            np.testing.assert_array_equal(now[..., :width], before[..., :width])
            np.testing.assert_array_equal(now.sum(axis=-1), (new if out is None else out)[k])
        self.assertEqual(np.shape(movement), stack)
        for c in np.ndindex(*stack):
            assert_step(frame_blocks(frame, masks, c), frame_blocks(after, new_masks, c), dense_tangent_element(v, masks, c, 'open', 'open'),
                        [np.asarray(o)[(slice(None),) + c] for o in old], np.asarray(movement)[c], update, sharing)
        return after, new_masks

    def test_definition(self):
        """All stores updated, at the ranks of the frame."""
        for name, old, new, options in [
                ('three modes', OLD, NEW, dict()),
                ('from the zero tensor', OLD_ZERO, NEW_ZERO, dict()),
                ('a very small vector', OLD, NEW, dict(size=1e-10)),
                ('one mode, from the zero tensor', ((0,), (0,), (1, 0), (0, 1)), ((1,), (1,), (1, 1), (1, 1)), dict(shape=(5,))),
                ('a stack of different ranks', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), dict(stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_lower_output_ranks(self):
        """The leading new vectors are kept, as many as asked for: one number for each edge, or one for each edge and element."""
        cut, cut_t3 = ((2, 4, 3), (2, 4, 3), (1, 2, 3, 1), (1, 2, 3, 1)), ((2, 4, 3), (1, 2, 3, 1))
        each = stacked(cut, OLD_ONES, NEW_TIED)
        for name, old, new, out, ranks, stack in [
                ('one number', OLD, NEW, cut, cut_t3, ()),
                ('from ranks of one', OLD_ONES, NEW_ZERO, ((2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)), ((2, 2, 2), (1, 2, 2, 1)), ()),
                ('one for each element', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), each, (each[0], each[2]), (2, 3))]:
            with self.subTest(name):
                self.check(old, new, out, ranks, stack=stack)

    def test_update(self):
        """Only some stores are updated, and the others transported."""
        for update in ('D', 'U', 'L', 'R', 'DL', 'RU'):
            with self.subTest(update):
                self.check(OLD, NEW, update=tuple(update))

    def test_sharing(self):
        """Modes of one label get one new D, from their matrices side by side."""
        for name, old, new, options in [
                ('a group and a single mode', OLD_TIED, NEW_TIED, dict(shape=(5, 6, 5), sharing='aba')),
                ('groups of three and of two', ONES_5, TWOS_5, dict(shape=(5, 4, 5, 5, 4), sharing='abaab')),
                ('a stack', stacked(OLD_TIED, OLD_ZERO, OLD_TIED), stacked(NEW_TIED, NEW_ZERO, NEW_ZERO), dict(shape=(5, 6, 5), sharing='aba', stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)

    def test_ranks_that_no_manifold_has(self):
        """They are lowered, with a warning: of a bond of 5 beside a mode of Tucker rank 4 and a leg of 1, 4 are left."""
        with self.assertWarnsRegex(RuntimeWarning, 'tangent_align_augmented'):
            self.check(OLD, NEW, (NEW[0], NEW[1], (1, 3, 4, 1), (1, 3, 4, 1)), ((3, 4, 4), (1, 3, 5, 1)))

    def test_output_ranks_of_an_old_frame_that_is_not_minimal(self):
        """The output has the ranks of the old frame, bond 2 of L and of R differing: all new vectors go."""
        self.check(OLD, NEW, OLD, ((2, 3, 2), (1, 2, 3, 1)))

    def test_without_masks(self):
        """``None``: every slot is real. With legs of 1 that is a frame of rank 1 at every edge, and with an old block of that width there is nothing to turn."""
        frame, masks = augmented_frame(self.rng, OLD_ONES, OLD_ONES, split=(1, 1), more=(0, 0))
        v = random_tangent(self.rng, frame, masks)
        after, new_masks, movement = ut3.tangent_align_augmented(v, None, (1, 1))
        for mask in new_masks.data:
            self.assertTrue(mask.all())
        assert_step(frame_blocks(frame, masks), frame_blocks(after, new_masks), dense_tangent_element(v, masks, (), 'open', 'open'), OLD_ONES, movement)

    def test_ranks_that_only_a_shared_factor_has(self):
        """Modes 0 and 2 share D and fill its rank 3 together. Alone, between bonds of 1 and 2, each could fill 2: ranks that are not to be lowered here."""
        self.check(OLD_ONES, NEW_SHARED, ranks=((3, 2, 3), (1, 2, 2, 1)), shape=(8, 3, 8), sharing='aba')

    def test_refuses_one_kind_of_ranks_alone(self):
        """Tucker ranks without TT ranks, or the reverse."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        for given, missing in [(dict(tucker_ranks=(2, 4, 3)), 'tt_ranks'), (dict(tt_ranks=(1, 2, 3, 1)), 'tucker_ranks')]:
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, missing):
                ut3.tangent_align_augmented(v, masks, (5, 4), **given)

    def test_refuses_what_does_not_fit(self):
        """Masks of another width, stack or number of modes, and a stack K of vectors: also in unsafe mode."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        v = random_tangent(self.rng, frame, masks)
        cases = [('the width of ' + name, v, masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d', v, tuple(m[1:] for m in masks.data)), ('a stack', v, tuple(np.stack([m] * 2, 1) for m in masks.data)),
                  ('K', random_tangent(self.rng, frame, masks, (2,)), masks.data)]
        for name, w, m in cases:
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'align_augmented'):
                ut3.tangent_align_augmented(w, ut3.UT3FrameMasks(*m), (5, 4))

    def test_a_frame_that_is_not_orthonormal(self):
        """The result is an orthonormal frame of the same ranks that holds the old one all the same."""
        frame, masks = augmented_frame(self.rng, OLD, NEW)
        D, U, L, R = frame.supercores
        frame = ut3.UT3FrameSupercores(D, U, 1.5 * L, R, SHAPE)
        after, new_masks, _ = ut3.tangent_align_augmented(random_tangent(self.rng, frame, masks), masks, (5, 4))
        for mask, ranks in zip(new_masks.data, NEW):
            np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), OLD)

    def test_numbers_in_the_new_slots_of_the_end_cores(self):
        """They are not kept, whatever they are: with them the frame is not orthonormal, and the result is an orthonormal frame of the same ranks, whose end cores are unit
        vectors along those of the old frame. So it is with boundary legs of size 1, a limitation."""
        for name, old, new, options in [('plain', OLD, NEW, dict()),
                                        ('sharing', OLD_TIED, NEW_TIED, dict(shape=(5, 6, 5), sharing='aba')),
                                        ('a stack', stacked(OLD, OLD_ZERO, OLD_TIED), stacked(NEW, NEW_ZERO, NEW_TIED), dict(stack=(2, 3)))]:
            frame, masks = augmented_frame(self.rng, old, new, **options)
            D, U, L, R = frame.supercores
            U, L, R = (S * self.rng.uniform(0.5, 2.0, S.shape) for S in (U, L, R))                    # zeros stay: the old vectors are a frame
            frame = ut3.UT3FrameSupercores(D, U, L, R, frame.shape)                                   # with no part of an old vector in the new slots
            v = random_tangent(self.rng, frame, masks)
            seen = []
            for size in (0.0, 1.0, 100.0):
                L1, R1 = L.copy(), R.copy()
                for part in (L1[-1, ..., 4:, :, :4], L1[-1, ..., 5:, :4], R1[0, ..., :4, 5:, :], R1[0, ..., :4, :, 4:]):      # views: an old vector, a new slot
                    part[:] = size * self.rng.standard_normal(part.shape)
                given = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(D, U, L1, R1, frame.shape), v.coordinates)
                after, new_masks, _ = ut3.tangent_align_augmented(given, masks, (5, 4), sharing=options.get('sharing'))
                seen.append({c: bases(frame_blocks(after, new_masks, c)) for c in np.ndindex(*options.get('stack', ()))})
                for mask, ranks in zip(new_masks.data, new):
                    np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
                for c, G in seen[-1].items():
                    with self.subTest(name, size=size, element=str(c)):
                        assert_holds_the_span(frame_blocks(after, new_masks, c), frame_blocks(frame, masks, c), [np.asarray(o)[(slice(None),) + c] for o in old])
                        for key, F in seen[0][c].items():                                             # the same spaces as with zeros there
                            assert_close(G[key] @ G[key].T, F @ F.T, scale=1.0)

    def test_shared_modes_that_are_not_tied(self):
        """They are refused, or the result is an orthonormal frame that holds the old one all the same."""
        frame, masks = augmented_frame(self.rng, OLD_TIED, NEW_TIED, shape=(5, 6, 5), sharing='aba')
        frame.down_tucker_supercore[2, :, :5] = np.roll(frame.down_tucker_supercore[2, :, :5], 1, axis=-1)            # still orthonormal
        try:
            after, new_masks, _ = ut3.tangent_align_augmented(random_tangent(self.rng, frame, masks), masks, (5, 4), sharing='aba')
        except ValueError:
            return
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), OLD_TIED)

    def test_space_of_an_old_block_that_is_not_orthonormal(self):
        """Every number of the frame is multiplied by another, in a stack. The result is orthonormal, and each basis contains the span of the old vectors."""
        old = stacked(OLD, OLD_ZERO, OLD_TIED)
        frame, masks = augmented_frame(self.rng, old, stacked(NEW, NEW_ZERO, NEW_TIED), stack=(2, 3))
        frame = ut3.UT3FrameSupercores(*(S * self.rng.uniform(0.5, 2.0, S.shape) for S in frame.supercores), SHAPE)       # zeros stay: the old vectors are a frame
        after, new_masks, _ = ut3.tangent_align_augmented(random_tangent(self.rng, frame, masks), masks, (5, 4))
        for c in np.ndindex(2, 3):
            assert_holds_the_span(frame_blocks(after, new_masks, c), frame_blocks(frame, masks, c), [o[(slice(None),) + c] for o in old])

    def test_old_vectors_that_depend_on_each_other(self):
        """One old vector of a core of mode 1 is zero, or a multiple of another, or all are zero. The result is orthonormal, and holds the span of the old vectors."""
        for store, axis in zip(range(4), (-2, -2, -1, -3)):                                                     # the vectors of D, U, L, R
            for scales in ((1, 0), (0, 1), (0, 0), None):                                                       # None: two parallel vectors
                frame, masks = augmented_frame(self.rng, OLD, NEW)
                slots = np.flatnonzero(masks.data[store][2 if store == 2 else 1][:(5, 5, 4, 4)[store]])
                vectors = np.moveaxis(frame.supercores[store][1], axis, 0)                                      # a view
                if scales is None:
                    vectors[slots[1]] = 3.0 * vectors[slots[0]]
                else:
                    for slot, scale in zip(slots, scales + scales):
                        vectors[slot] *= scale
                after, new_masks, _ = ut3.tangent_align_augmented(random_tangent(self.rng, frame, masks), masks, (5, 4))
                with self.subTest(store=STORES[store], scales=str(scales)):
                    assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), OLD)

    def test_ranks_of_the_frame_of_no_t3(self):
        """The old blocks have other ranks than the frame of a T3 has: at an edge either of its two bases can be the larger."""
        for name, old, new, options in [('all stores', FREE, NEW_MINIMAL, dict()), ('two stores', FREE, NEW_MINIMAL, dict(update=('U', 'R'))),
                                        ('a stack', stacked(FREE, OLD, OLD_ZERO), stacked(NEW_MINIMAL, NEW, NEW_ZERO), dict(stack=(2, 3)))]:
            with self.subTest(name):
                self.check(old, new, **options)
        # The frame itself. A vector has fewer directions than there are new slots at an edge where the other basis is the smaller, so more than one result is right.
        frame, masks = augmented_frame(self.rng, OLD_ONES, FREE_NEW)
        after, new_masks, _ = ut3.tangent_align_augmented(random_tangent(self.rng, frame, masks), masks, (5, 4))
        for mask, ranks in zip(new_masks.data, FREE_NEW):
            np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), OLD_ONES)

    def test_sharing_is_checked(self):
        """In safe mode, a frame whose down cores are not tied is refused, in each element of a stack."""
        old, new = ([np.stack([ranks, ranks], axis=1) for ranks in stores] for stores in (OLD_TIED, NEW_TIED))
        for c in range(2):
            frame, masks = augmented_frame(self.rng, old, new, shape=(5, 6, 5), stack=(2,), sharing='aba')
            v = random_tangent(self.rng, frame, masks)
            ut3.tangent_align_augmented(v, masks, (5, 4), sharing='aba')
            frame.down_tucker_supercore[2, c] *= 1.1
            with self.subTest(element=c):
                with self.assertRaisesRegex(ValueError, 'tangent_align_augmented'):
                    ut3.tangent_align_augmented(v, masks, (5, 4), sharing='aba')
                with safety.unsafe():
                    ut3.tangent_align_augmented(v, masks, (5, 4), sharing='aba')


class TestAlignedAugmentedFrame(unittest.TestCase):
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

        def recorded(at, at_masks, hint):
            v = project(at, at_masks, hint)
            seen.append((v, at_masks))
            return v

        return (*ut3.aligned_augmented_frame(frame, masks, *ranks, hint, recorded, widths, **options), seen)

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
        every_slot = random_frame(self.rng, masks=ut3.UT3FrameMasks(*(np.ones((k, 1), dtype=bool) for k in (3, 3, 4, 4))), orthonormal=True)
        for name, (frame, masks), given in [('from the zero tensor', old_frame(self.rng, OLD_ZERO), True), ('no masks: every slot is real', every_slot, False)]:
            with self.subTest(name):
                after, new_masks, _ = ut3.aligned_augmented_frame(frame, masks if given else None, *self.TARGET_T3, hint, projection, self.WIDTHS)
                self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_ranks_that_no_manifold_has(self):
        """They are lowered, with a warning: of a bond of 5 beside a mode of Tucker rank 2 and a leg of 1, 2 are left."""
        frame, masks = old_frame(self.rng, self.OLD)
        with self.assertWarnsRegex(RuntimeWarning, 'aligned_augmented_frame'):
            after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 3, 2), (1, 2, 5, 1)))
        self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_from_ranks_of_one(self):
        frame, masks = old_frame(self.rng, OLD_ONES)
        after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 2, 2), (1, 2, 2, 1)))
        self.assert_holds(after, new_masks, frame, masks, ((2, 2, 2), (2, 2, 2), (1, 2, 2, 1), (1, 2, 2, 1)))

    def test_refuses_one_rank_for_all(self):
        """Ranks are a sequence: one integer in its place is a ``TypeError`` that names the argument."""
        frame, masks = old_frame(self.rng, OLD_ONES)
        for name, ranks in [('tucker_ranks', (2, (1, 2, 2, 1))), ('tt_ranks', ((2, 2, 2), 2))]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, name):
                self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=ranks)

    def test_old_ranks_that_are_not_minimal(self):
        """The old frame may have any ranks: here bond 2 has 3 beside a mode of Tucker rank 2 and a leg of 1, and only mode 1 gains a vector."""
        frame, masks = old_frame(self.rng, OLD)
        after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=((2, 4, 2), (1, 2, 3, 1)), widths=(4, 4, 7, 6))
        self.assert_holds(after, new_masks, frame, masks, ((2, 4, 2), (2, 4, 2), (1, 2, 3, 1), (1, 2, 2, 1)), (4, 4, 7, 6))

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

    def test_ranks_that_only_a_shared_factor_has(self):
        """Modes 0 and 2 share D and fill its rank 3 together. Alone, between bonds of 1 and 2, each could fill 2: ranks that are not to be lowered here."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, OLD_ONES, shape=(8, 3, 8), sharing='aba')
        widths = (4, 3, 9, 9)
        after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal((8, 3, 8)), ranks=((3, 2, 3), (1, 2, 2, 1)), widths=widths, sharing='aba')
        self.assert_holds(after, new_masks, frame, masks, NEW_SHARED, widths)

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
        frame, masks = old_frame(self.rng, self.TARGET)
        after, new_masks, movements, seen = self.run_loop(frame, masks, None)
        self.assertEqual((np.shape(movements), seen), ((0,), []))
        self.assert_holds(after, new_masks, frame, masks, self.TARGET)

    def test_refuses_masks_that_do_not_fit(self):
        """Masks of another width or number of modes: also in unsafe mode."""
        frame, masks = old_frame(self.rng, self.OLD)
        cases = [('the width of ' + name, masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        for name, m in cases + [('d', tuple(m[1:] for m in masks.data))]:
            with self.subTest(name), safety.unsafe(), self.assertRaisesRegex(ValueError, 'aligned_augmented_frame'):
                self.run_loop(frame, ut3.UT3FrameMasks(*m), None, max_passes=0)

    def test_a_frame_that_is_not_orthonormal(self):
        """The result is an orthonormal frame of the target's ranks that holds the old one all the same."""
        frame, masks = old_frame(self.rng, self.OLD)
        D, U, L, R = frame.supercores
        frame = ut3.UT3FrameSupercores(1.5 * D, U, L, R, SHAPE)
        after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE))
        for mask, ranks in zip(new_masks.data, self.TARGET):
            np.testing.assert_array_equal(mask.sum(axis=-1), ranks)
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_shared_modes_that_are_not_tied(self):
        """They are refused, or the result is an orthonormal frame that holds the old one all the same."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=(5, 6, 5), sharing='aba')
        frame.down_tucker_supercore[2, :, :5] = np.roll(frame.down_tucker_supercore[2, :, :5], 1, axis=-1)            # still orthonormal
        try:
            after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal((5, 6, 5)), widths=(4, 3, 9, 9), sharing='aba')
        except ValueError:
            return
        assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_space_of_an_old_frame_of_any_cores(self):
        """The old frame has normal cores. The result is orthonormal, and each basis contains the span of the old one's: so does its space. Also where no pass is made, and
        where nothing is to complete."""
        old = ut3.UT3FrameMasks(*(random_masks(self.rng, len(r), (), width, np.array(r)) for r, width in zip(self.OLD, (4, 5, 5, 6))))
        frame, masks = random_frame(self.rng, masks=old)
        for name, ranks, options in [('passes', self.TARGET_T3, {}), ('no passes', self.TARGET_T3, dict(max_passes=0)), ('nothing to complete', ((1, 2, 1), (1, 1, 1, 1)), {})]:
            with self.subTest(name):
                after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=ranks, **options)
                assert_holds_the_span(frame_blocks(after, new_masks), frame_blocks(frame, masks), self.OLD)

    def test_old_ranks_of_the_frame_of_no_t3(self):
        """The old frame has other ranks than the frame of a T3 has: at an edge either of its two bases can be the larger. The result has those of the target's frame, and each
        old vector in its place; without passes too."""
        for old in (FREE, FREE_NEW):
            frame, masks = old_frame(self.rng, old)
            for passes in (0, 1, 10):
                with self.subTest(old=str(old), passes=passes):
                    after, new_masks, _, _ = self.run_loop(frame, masks, self.rng.standard_normal(SHAPE), ranks=((3, 4, 4), (1, 3, 4, 1)), widths=(5, 5, 7, 6), max_passes=passes)
                    self.assert_holds(after, new_masks, frame, masks, NEW_MINIMAL, (5, 5, 7, 6))

    def test_refuses_a_target_below_an_old_rank(self):
        """One store of the old frame has more than the frame of the target: the right chain at bond 1, where three vectors do not fit beside a mode of Tucker rank 2."""
        frame, masks = old_frame(self.rng, ((1, 2, 2), (1, 1, 1), (1, 1, 1, 1), (1, 3, 2, 1)))
        with self.assertRaisesRegex(ValueError, 'right'):
            self.run_loop(frame, masks, None, ranks=((2, 4, 3), (1, 3, 3, 1)), widths=(5, 5, 7, 6), max_passes=0)
        self.run_loop(frame, masks, None, ranks=((3, 4, 3), (1, 3, 3, 1)), widths=(5, 5, 7, 6), max_passes=0)

    def test_sharing_is_checked(self):
        """In safe mode, a frame whose down cores are not tied is refused."""
        frame, masks = augmented_frame(self.rng, OLD_ZERO, self.OLD, shape=(5, 6, 5), sharing='aba')
        frame.down_tucker_supercore[2] *= 1.1
        options = dict(widths=(4, 3, 9, 9), sharing='aba', max_passes=0)
        with self.assertRaisesRegex(ValueError, 'aligned_augmented_frame'):
            self.run_loop(frame, masks, None, **options)
        with safety.unsafe():
            self.run_loop(frame, masks, None, **options)


if __name__ == '__main__':
    unittest.main()
