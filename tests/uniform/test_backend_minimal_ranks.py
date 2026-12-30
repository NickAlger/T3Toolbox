# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The sweep that removes surplus ranks, on raw arrays: :py:func:`ut3_rank_adjustment_sweep`.

``T`` is the tensor of one stack element with its boundary legs open, of shape ``(left leg, N_0, ..., N_{d-1}, right leg)``. The rank that ``T`` needs at
an edge is that of ``T`` as a matrix between the two sides of the edge.
"""
import unittest

import numpy as np

import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, dense_element, matricization, orthogonal_t3, random_t3, real_blocks, tied, unfolding


def rank(M):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > 1e-10 * s[0]))


def open_dense(cores, shape, masks, c):
    return dense_element(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c, 'open', 'open')


def needed_ranks(T, sharing):
    """The ranks ``T`` needs at its Tucker edges and at its bonds, where a boundary leg counts with its size. Modes of equal label share one edge: the
    matrix there is their matricizations side by side."""
    d = T.ndim - 2
    return ([rank(np.concatenate([matricization(T, j) for j in range(d) if sharing[j] == sharing[i]], axis=1)) for i in range(d)],
            [T.shape[0]] + [rank(unfolding(T, k)) for k in range(1, d)] + [T.shape[-1]])


# Each direction, with the step that mirrors an input for it: a left-orthogonal T3 for the first, its mirror image, right-orthogonal, for the second.
DIRECTIONS = [('right_to_left', 1), ('left_to_right', -1)]


class TestUt3RankAdjustmentSweep(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def assert_minimal(self, x, masks, direction, sharing=None):
        """The same tensor in the ranks it needs, orthogonal the other way round, with the boundary legs at their slots."""
        y, y_masks = ut3_svd.ut3_rank_adjustment_sweep(x.supercores, x.shape, masks.data, direction, sharing=sharing)
        np.testing.assert_array_equal(y_masks[1][[0, -1]], masks.tt_edge_mask[[0, -1]])
        for c in np.ndindex(*x.stack_shape):
            i = (slice(None),) + c
            T = open_dense(x.supercores, x.shape, masks.data, c)
            assert_close(open_dense(y, x.shape, y_masks, c), T)
            expected = needed_ranks(T, range(x.d) if sharing is None else sharing)
            self.assertTrue(np.any(masks.tucker_ranks[i] > expected[0]) or np.any(masks.tt_ranks[i] > expected[1]))           # there was a surplus rank
            for mask, needed in zip(y_masks, expected):
                np.testing.assert_array_equal(mask[i].sum(axis=-1), needed)
            tucker_cores, tt_cores = real_blocks(ut3.UT3Supercores(*y, x.shape), ut3.UT3Masks(*y_masks), c)
            for B in tucker_cores:
                assert_close(B @ B.T, np.eye(B.shape[0]), scale=1.0)
            for G in tt_cores[1:] if direction == 'right_to_left' else tt_cores[:-1]:
                gram = np.einsum('anb,cnb->ac', G, G) if direction == 'right_to_left' else np.einsum('anb,anc->bc', G, G)
                assert_close(gram, np.eye(gram.shape[0]), scale=1.0)
        return y, y_masks

    def test_minimal_from_orthogonal(self):
        """Against the direction in which the cores are orthogonal, one sweep removes every surplus rank. Some appear only when the next edge has lost its
        own."""
        n = np.array([[4, 1, 2], [3, 4, 1]]).T                     # a row for each element; it needs (4, 1, 2) and (1, 2, 1)
        r = np.array([[2, 5, 4, 1], [1, 1, 4, 2]]).T               #                         it needs (2, 2, 2, 1) and (1, 1, 2, 2)
        for direction, step in DIRECTIONS:
            for stack, n_, r_ in [((2,), n, r), ((), n[:, 0], r[:, 0])]:
                with self.subTest(direction, stack=stack):
                    x, masks = random_t3(self.rng, (4, 5, 6)[::step], stack, n=5, r=6, tucker_ranks=n_[::step], tt_ranks=r_[::step])
                    self.assert_minimal(orthogonal_t3(x, masks, toward=2 if step == 1 else 0), masks, direction)

    def test_minimal_with_sharing(self):
        """The same with one factor for three of four modes, which stays shared. In element 0 it has rank 4, of which mode 0 alone could use 2; in element 1
        rank 5, of which the three modes together can use 4."""
        n = np.array([[4, 3, 4, 4], [5, 2, 5, 5]]).T               # a row for each element; it needs (4, 3, 4, 4) and (4, 1, 4, 4)
        r = np.array([[2, 1, 3, 5, 1], [1, 1, 1, 1, 2]]).T         #                         it needs (2, 1, 3, 4, 1) and (1, 1, 1, 1, 2)
        for direction, step in DIRECTIONS:
            with self.subTest(direction):
                sharing = ('a', 'b', 'a', 'a')[::step]
                x, masks = random_t3(self.rng, (5, 4, 5, 5)[::step], (2,), n=6, r=6, tucker_ranks=n[::step], tt_ranks=r[::step], junk=1.0)
                x, masks = tied(x, masks, sharing)
                (B, _), (mn, _) = self.assert_minimal(orthogonal_t3(x, masks, toward=3 if step == 1 else 0), masks, direction, sharing)
                first, *others = [i for i in range(4) if sharing[i] == 'a']
                for i in others:
                    for c in range(2):
                        assert_close(B[i, c][mn[i, c], :5], B[first, c][mn[first, c], :5])

    def test_the_default_is_for_left_orthogonal_cores(self):
        """Without a direction, left-orthogonal cores lose their surplus rank: bond 2 can use ``2 * 1`` of its 4."""
        x, masks = random_t3(self.rng, n=5, tucker_ranks=[3, 4, 2], tt_ranks=[2, 3, 4, 1])
        x = orthogonal_t3(x, masks, toward=2)
        _, y_masks = ut3_svd.ut3_rank_adjustment_sweep(x.supercores, x.shape, masks.data)
        np.testing.assert_array_equal(y_masks[1].sum(axis=-1), [2, 3, 2, 1])

    def test_same_tensor(self):
        """On any cores the tensor stays, in ranks that are no larger and arrays of the same shapes, where ``n`` is above ``N`` too. The
        Tucker ranks of modes 0 and 2 are above their size."""
        for stack in [(), (2, 3)]:
            x, masks = random_t3(self.rng, (4, 5, 4), stack, n=7, tucker_ranks=[6, 3, 5], junk=1.0)
            for sharing in (None, (0, 1, 0)):
                z, z_masks = (x, masks) if sharing is None else tied(x, masks, sharing)
                for direction, _ in DIRECTIONS:
                    with self.subTest(direction, stack=stack, sharing=sharing):
                        y, y_masks = ut3_svd.ut3_rank_adjustment_sweep(z.supercores, z.shape, z_masks.data, direction, sharing=sharing)
                        self.assertEqual([A.shape for A in y], [A.shape for A in z.supercores])
                        for c in np.ndindex(*stack):
                            assert_close(open_dense(y, z.shape, y_masks, c), open_dense(z.supercores, z.shape, z_masks.data, c))
                        for mask, old in zip(y_masks, z_masks.data):
                            self.assertTrue(np.all(mask.sum(axis=-1) <= old.sum(axis=-1)))

    def test_structural_refusals(self):
        """Another word for the direction, and a group whose modes differ in their real slots alone, or in their sizes alone."""
        x, masks = random_t3(self.rng, (5, 6, 5), (2,), tucker_ranks=2)
        mn = masks.tucker_edge_mask.copy()
        mn[2] = np.roll(mn[0], 1, axis=-1)                                           # as many real slots as mode 0, in other places
        for name, new_masks, options in [('a direction that is none', masks.data, dict(direction='up')),
                                         ('real slots of a group in different places', (mn, masks.tt_edge_mask), dict(sharing=(0, 1, 0))),
                                         ('a group of modes of different sizes', (masks.tucker_edge_mask[[0, 0, 2]], masks.tt_edge_mask), dict(sharing=(0, 0, 1)))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3_svd.ut3_rank_adjustment_sweep(x.supercores, x.shape, new_masks, **options)


if __name__ == '__main__':
    unittest.main()
