# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The T3-SVD on raw arrays: :py:func:`ut3svd`, and the sweep it is made of, :py:func:`ut3svd_supercores`.

``T`` is the tensor of one stack element with its boundary legs open, of shape ``(left leg, N_0, ..., N_{d-1}, right leg)``. The singular values at an
edge are those of ``T`` as a matrix between the two sides of that edge.
"""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, dense_element, random_t3, real_blocks

SHAPE = (4, 5, 6)


def singular_values(T):
    """The singular values of ``T`` at its Tucker edges, ``d`` arrays, and at its bonds, ``d + 1`` arrays with the two legs."""
    d = T.ndim - 2
    tucker = [np.linalg.svd(np.moveaxis(T, i + 1, 0).reshape(T.shape[i + 1], -1), compute_uv=False) for i in range(d)]
    tt = [np.linalg.svd(T.reshape(np.prod(T.shape[:i + 1]), -1), compute_uv=False) for i in range(d + 1)]
    return tucker, tt


def rank(s):
    return int(np.sum(s > 1e-10 * s[0]))


def tail(s, k):
    """The norm of what is left of ``s`` without its ``k`` largest: the least error of a matrix of rank ``k``."""
    return np.linalg.norm(s[k:])


def open_dense(cores, masks, c=(), shape=SHAPE):
    return dense_element(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c, 'open', 'open')


def assert_left_orthogonal(cores, masks, c=(), shape=SHAPE):
    tucker_cores, tt_cores = real_blocks(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c)
    for B in tucker_cores:
        assert_close(B @ B.T, np.eye(B.shape[0]), scale=1.0)
    for G in tt_cores[:-1]:
        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]), scale=1.0)


def stacked_t3(rng, junk=1e3):
    """``(cores, masks)`` of two elements of different ranks, neither of them minimal. In the first a Tucker rank is above its mode size. In the second
    bond 1 is above what its left side allows, and bond 2 above what its right side does. ``RANKS`` are the ranks of the unfoldings."""
    x, masks = random_t3(rng, SHAPE, (2,), n=6, r=6, tucker_ranks=np.array([[5, 2], [3, 4], [4, 3]]),
                         tt_ranks=np.array([[2, 1], [4, 5], [5, 4], [3, 1]]), junk=junk)
    return x.supercores, masks.data


RANKS = np.array([[4, 2], [3, 4], [4, 3]]), np.array([[2, 1], [4, 2], [5, 3], [3, 1]])


def right_orthogonal_t3(rng, r, junk=1e3):
    """Tucker cores with orthonormal rows, and TT cores with orthonormal rows as matrices ``r_i x (n_i r_{i+1})``, all but the first. The inner bonds have
    rank 4: at the width ``r=4`` they have no padding and no gaps."""
    x, masks = random_t3(rng, SHAPE, n=5, r=r, tucker_ranks=np.array([3, 4, 3]), tt_ranks=np.array([2, 4, 4, 3]), junk=junk)
    B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
    for i, (B_i, G_i) in enumerate(zip(*real_blocks(x, masks))):
        mn, ml, mr = masks.tucker_edge_mask[i], masks.tt_edge_mask[i], masks.tt_edge_mask[i + 1]
        B[i][mn, :SHAPE[i]] = np.linalg.qr(B_i.T)[0].T
        if i > 0:
            G[i][np.ix_(ml, mn, mr)] = np.linalg.qr(G_i.reshape(G_i.shape[0], -1).T)[0].T.reshape(G_i.shape)
    return (B, G), masks.data


def assert_exact(cores, masks, new_cores, new_masks, c=()):
    """The tensor is the same, and the new cores are left-orthogonal."""
    assert_close(open_dense(new_cores, new_masks, c), open_dense(cores, masks, c))
    assert_left_orthogonal(new_cores, new_masks, c)


class TestUt3svd(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_without_caps(self):
        """The same tensor, left-orthogonal, with the singular values and the ranks of its unfoldings. The boundary legs keep their slots."""
        cores, masks = stacked_t3(self.rng)
        y, y_masks, ss_tucker, ss_tt = ut3_svd.ut3svd(cores, SHAPE, masks)
        np.testing.assert_array_equal(y_masks[1][[0, -1]], masks[1][[0, -1]])
        for c in range(2):
            assert_exact(cores, masks, y, y_masks, (c,))
            for ss, mask, expected in zip((ss_tucker, ss_tt), y_masks, singular_values(open_dense(cores, masks, (c,)))):
                for i, s in enumerate(expected):
                    assert_close(ss[i, c][mask[i, c]], s[:rank(s)])

    def test_assume_orthogonal(self):
        """On right-orthogonal cores the result is as exact without the first sweep, gaps between the real slots included."""
        cores, masks = right_orthogonal_t3(self.rng, r=6)
        y, y_masks, _, ss_tt = ut3_svd.ut3svd(cores, SHAPE, masks, assume_orthogonal=True)
        assert_exact(cores, masks, y, y_masks)
        for ss, mask, s in zip(ss_tt, y_masks[1], singular_values(open_dense(cores, masks))[1]):
            assert_close(ss[mask], s[:rank(s)])

    def test_truncation_bounds(self):
        """With caps on many edges, the ranks are at most the caps, and the error is at least the largest tail that one cap forces (Eckart-Young) and at
        most the root of the sum of the squares of all of them (docs/contributor/t3svd_verification.md, section 1; what a step discards for a cap lies
        beyond that cap)."""
        cores, masks = stacked_t3(self.rng)
        caps = np.array([[2, 1], [2, 3], [3, 2], [2, 1], [3, 2]])                   # the modes, then the inner bonds, for each element
        y, y_masks, _, _ = ut3_svd.ut3svd(cores, SHAPE, masks, max_tucker_ranks=caps[:3], max_tt_ranks=(None, caps[3], caps[4], None))
        for c in range(2):
            with self.subTest(element=c):
                T, S = open_dense(cores, masks, (c,)), open_dense(y, y_masks, (c,))
                assert_left_orthogonal(y, y_masks, (c,))
                self.assertTrue(np.all(np.concatenate([y_masks[0], y_masks[1][1:-1]])[:, c].sum(axis=-1) <= caps[:, c]))
                s_tucker, s_tt = singular_values(T)
                tails = [tail(s, cap) for s, cap in zip(s_tucker + s_tt[1:-1], caps[:, c])]
                error, room = np.linalg.norm(S - T), 1e-9 * np.linalg.norm(T)
                self.assertGreater(max(tails), 0.01 * np.linalg.norm(T))             # the caps do truncate
                self.assertGreaterEqual(error, max(tails) - room)
                self.assertLessEqual(error, np.linalg.norm(tails) + room)

    def test_sharing(self):
        """Modes 0 and 2 share one Tucker factor. It stays shared, and its singular values are those of ``[T_(0) | T_(2)]``, the two unfoldings side by
        side (docs/sharing.md). Capped at ``k`` alone, it makes an error between their tail over ``sqrt(2)`` and their tail: ``[S_(0) | S_(2)]`` has rank
        ``k`` and is ``sqrt(2)`` times the error away; and projecting both modes makes an error whose square is at most the sum of the squares for each."""
        shape = (5, 6, 5)
        x, masks = random_t3(self.rng, shape, tucker_ranks=4, tt_ranks=np.array([2, 4, 3, 3]))         # every Tucker slot is real
        cores, masks = (x.tucker_supercore[[0, 1, 0]], x.tt_supercore), masks.data
        T = open_dense(cores, masks, shape=shape)
        s = np.linalg.svd(np.concatenate([np.moveaxis(T, i, 0).reshape(5, -1) for i in (1, 3)], axis=1), compute_uv=False)
        for cap, k in [(None, rank(s)), (2, 2)]:
            with self.subTest(cap=cap):
                y, y_masks, ss_tucker, _ = ut3_svd.ut3svd(cores, shape, masks, max_tucker_ranks=(cap, None, cap), sharing=(0, 1, 0))
                assert_left_orthogonal(y, y_masks, shape=shape)
                assert_close(y[0][2][y_masks[0][2], :5], y[0][0][y_masks[0][0], :5])
                for i in (0, 2):
                    assert_close(ss_tucker[i][y_masks[0][i]], s[:k])
                error, room = np.linalg.norm(open_dense(y, y_masks, shape=shape) - T), 1e-9 * np.linalg.norm(T)
                self.assertGreaterEqual(error, tail(s, k) / np.sqrt(2) - room)
                self.assertLessEqual(error, tail(s, k) + room)

    def test_structural_refusals(self):
        x, masks = random_t3(self.rng, (5, 6, 5), (2,), tucker_ranks=4)              # every Tucker slot is real
        for name, options in [('caps for a stack that x does not have', dict(max_tt_ranks=np.full((4, 1), 2))),
                              ('unequal caps in a group', dict(sharing=(0, 1, 0), max_tucker_ranks=(2, 2, 3))),
                              ('a group of modes of different sizes', dict(sharing=(0, 0, 1)))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_svd.ut3svd(x.supercores, x.shape, masks.data, **options)

    def test_refuses_a_negative_cap(self):
        """A rank is at least 0, so a cap below that is refused."""
        x, masks = random_t3(self.rng, (5, 6, 5), (2,))
        for name, caps in [('one', -1), ('one for each mode', (2, -1, 2)), ('one for each mode and element', np.array([[2, 2], [2, -1], [2, 2]]))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'max_tucker_ranks'):
                ut3_svd.ut3svd(x.supercores, x.shape, masks.data, max_tucker_ranks=caps)
        with self.assertRaisesRegex(ValueError, 'max_tt_ranks'):
            ut3_svd.ut3svd(x.supercores, x.shape, masks.data, max_tt_ranks=(None, 2, -1, None))


def keep_first(tucker_ranks, tt_ranks, masks):
    """The truncation masks: at each edge the first slots, as many as these ranks."""
    return tuple(np.arange(mask.shape[-1]) < np.asarray(ranks)[..., None] for ranks, mask in zip((tucker_ranks, tt_ranks), masks))


def to_read(keep, masks):
    """The masks through which a result is read: the truncation masks, but at the boundary legs those of the input."""
    return keep[0], np.concatenate([masks[1][:1], keep[1][1:-1], masks[1][-1:]])


class TestUt3svdSupercores(unittest.TestCase):
    """The sweep takes zero padding, and in place of ranks the masks of the slots it keeps. It returns no masks."""
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_all_ranks_kept(self):
        """At the ranks of the unfoldings: the same tensor, left-orthogonal, with its singular values. They stand first at every edge, a leg included."""
        cores, masks = stacked_t3(self.rng, junk=0.0)
        keep = keep_first(*RANKS, masks)
        for content in (None, (SHAPE,) + masks):
            y, *ss = ut3_svd.ut3svd_supercores(cores, keep, content=content)
            for c in range(2):
                with self.subTest(content=content is not None, element=c):
                    assert_exact(cores, masks, y, to_read(keep, masks), (c,))
                    for reported, ranks, expected in zip(ss, RANKS, singular_values(open_dense(cores, masks, (c,)))):
                        for i, s in enumerate(expected):
                            k = ranks[i, c]
                            assert_close(reported[i, c][:k], s[:k])

    def test_the_row_at_the_left_leg_cuts_nothing(self):
        """The boundary legs are kept as they are. So with every other rank kept, the tensor is the same whatever the masks say at the left leg."""
        cores, masks = stacked_t3(self.rng, junk=0.0)                               # the left leg of element 0 has two real slots
        keep = keep_first(RANKS[0], [[1, 1], *RANKS[1][1:]], masks)
        for content in (None, (SHAPE,) + masks):
            with self.subTest(content=content is not None):
                y, _, _ = ut3_svd.ut3svd_supercores(cores, keep, content=content)
                assert_close(open_dense(y, to_read(keep, masks), (0,)), open_dense(cores, masks, (0,)))

    @unittest.expectedFailure   # the row at the right leg cuts the tensor as if the leg were an inner bond; the row at the left leg does not
    def test_the_row_at_the_right_leg_cuts_nothing(self):
        """The same at the right leg."""
        cores, masks = stacked_t3(self.rng, junk=0.0)                               # the right leg of element 0 has three real slots
        keep = keep_first(RANKS[0], [*RANKS[1][:-1], [1, 1]], masks)
        y, _, _ = ut3_svd.ut3svd_supercores(cores, keep)
        assert_close(open_dense(y, to_read(keep, masks), (0,)), open_dense(cores, masks, (0,)))

    def test_skip_orthogonalization(self):
        """On right-orthogonal cores the result is as exact without the first sweep. The Tucker edges and the legs have gaps, the inner bonds none."""
        cores, masks = right_orthogonal_t3(self.rng, r=4, junk=0.0)
        keep = keep_first([3, 4, 3], [2, 4, 4, 3], masks)
        for content in (None, (SHAPE,) + masks):
            with self.subTest(content=content is not None):
                y, _, _ = ut3_svd.ut3svd_supercores(cores, keep, skip_orthogonalization=True, content=content)
                assert_exact(cores, masks, y, to_read(keep, masks))

    @unittest.expectedFailure   # it returns a wrong tensor: the content's inner bonds are read as if their real slots came first
    def test_skip_orthogonalization_with_gaps_at_the_inner_bonds(self):
        """The same, where the inner bonds have gaps too."""
        cores, masks = right_orthogonal_t3(self.rng, r=6, junk=0.0)
        keep = keep_first([3, 4, 3], [2, 4, 4, 3], masks)
        y, _, _ = ut3_svd.ut3svd_supercores(cores, keep, skip_orthogonalization=True, content=(SHAPE,) + masks)
        assert_exact(cores, masks, y, to_read(keep, masks))

    def test_truncation_bounds(self):
        """The error is between the largest tail and the root of the sum of the squares of all, as for :py:func:`ut3svd`, and the cores are
        left-orthogonal."""
        cores, masks = stacked_t3(self.rng, junk=0.0)
        kept = np.array([[2, 1], [3, 2], [2, 2], [2, 1], [3, 2]])                   # the modes, then the inner bonds, for each element
        keep = keep_first(kept[:3], [[2, 1], *kept[3:], [3, 1]], masks)
        for content in (None, (SHAPE,) + masks):
            y, _, _ = ut3_svd.ut3svd_supercores(cores, keep, content=content)
            for c in range(2):
                with self.subTest(content=content is not None, element=c):
                    T, S = open_dense(cores, masks, (c,)), open_dense(y, to_read(keep, masks), (c,))
                    assert_left_orthogonal(y, to_read(keep, masks), (c,))
                    s_tucker, s_tt = singular_values(T)
                    tails = [tail(s, k) for s, k in zip(s_tucker + s_tt[1:-1], kept[:, c])]
                    error, room = np.linalg.norm(S - T), 1e-9 * np.linalg.norm(T)
                    self.assertGreater(max(tails), 0.01 * np.linalg.norm(T))         # the masks do truncate
                    self.assertGreaterEqual(error, max(tails) - room)
                    self.assertLessEqual(error, np.linalg.norm(tails) + room)

    def test_content_keeps_zero_directions_real(self):
        """A tensor of lower rank than its cores: where a singular value is zero, any completion of the basis will do. Given the ``content`` it is
        taken from the real slots, so that the new cores are orthonormal there."""
        (B, G), masks = stacked_t3(self.rng, junk=0.0)
        G = G.copy()
        k, l = np.flatnonzero(masks[1][1, 0])[:2]
        G[0, 0][:, :, k] = G[0, 0][:, :, l]                                         # bond 1 of element 0 keeps 4 slots and has rank 3
        keep = keep_first(*RANKS, masks)
        y, _, _ = ut3_svd.ut3svd_supercores((B, G), keep, content=(SHAPE,) + masks)
        assert_exact((B, G), masks, y, to_read(keep, masks), (0,))


if __name__ == '__main__':
    unittest.main()
