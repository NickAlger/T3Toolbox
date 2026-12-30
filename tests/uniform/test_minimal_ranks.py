# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The ranks that a uniform T3 can use: ``minimal_ranks``, ``has_minimal_ranks``, ``oversampled_ranks`` and ``rank_adjustment_sweep`` of
:py:mod:`t3toolbox.uniform`.

``T`` is the tensor of one stack element with its boundary legs open, of shape ``(left leg, N_0, ..., N_{d-1}, right leg)``. The rank that ``T`` needs at
an edge is that of ``T`` as a matrix between the two sides of the edge. The rank that the structure can use there is the largest that any cores of these
sizes need, and random cores need it, since a rank less than the largest is an algebraic condition on the entries (docs/t3svd_minimal_ranks.md).
"""
import dataclasses
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, dense_element, matricization, orthogonal_t3, random_t3, real_blocks, tied, unfolding


def rank(M):
    s = np.linalg.svd(M, compute_uv=False)
    return int(np.sum(s > 1e-10 * s.max(initial=0.0)))


def needed_ranks(x, masks, sharing=None):
    """The ranks that each ``T`` needs at the Tucker edges, ``(d,) + C``, and at the bonds, ``(d+1,) + C``, where a boundary leg counts with its size. Modes
    of equal label share one edge: the matrix there is their matricizations side by side."""
    labels = range(x.d) if sharing is None else sharing
    tucker_ranks, tt_ranks = np.zeros((x.d,) + x.stack_shape, dtype=int), np.zeros((x.d + 1,) + x.stack_shape, dtype=int)
    for c in np.ndindex(*x.stack_shape):
        T = dense_element(x, masks, c, 'open', 'open')
        for i in range(x.d):
            tucker_ranks[(i,) + c] = rank(np.concatenate([matricization(T, j) for j in range(x.d) if labels[j] == labels[i]], axis=1))
        tt_ranks[(slice(None),) + c] = [T.shape[0]] + [rank(unfolding(T, k)) for k in range(1, x.d)] + [T.shape[-1]]
    return tucker_ranks, tt_ranks


def assert_ranks(actual, expected):
    for a, e in zip(actual, expected):
        np.testing.assert_array_equal(a, e)


SHAPE, SHARING = (5, 6, 5, 5), ('a', 'b', 'a', 'a')


def many_t3s(rng, sharing=None):
    """A stack of 2 x 30 T3s with random ranks, 1 to 6 at the Tucker edges and 1 to 5 at the bonds, the boundary legs included. Some Tucker ranks are above
    their mode size, and none is above the largest.

    The first element is not random. Mode 1 lowers bond 2 from 5 to 2, and only then are the three modes of ``SHARING`` together, with 1 + 2 + 1 columns,
    short of the rank 5 of their factor."""
    stack = (2, 30)
    n, r = rng.integers(1, 7, (4,) + stack), rng.choice([1, 1, 1, 2, 5], (5,) + stack)
    n[:, 0, 0], r[:, 0, 0] = (5, 2, 5, 5), (1, 1, 5, 1, 1)
    x, masks = random_t3(rng, SHAPE, stack, n=7, r=6, tucker_ranks=n, tt_ranks=r, junk=1.0)
    return (x, masks) if sharing is None else tied(x, masks, sharing)


class TestMinimalRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """They are the ranks that a tensor with random cores needs. The boundary legs keep their sizes."""
        for name, (x, masks) in [('a stack', many_t3s(self.rng)),
                                 ('one mode', random_t3(self.rng, (5,), n=6, tucker_ranks=5, legs=(2, 2))),
                                 ('every slot real', (random_t3(self.rng, n=7, r=4, N=6, junk=1.0)[0], None)),
                                 ('every slot real, a stack', (random_t3(self.rng, stack=(2, 3), n=7, r=4, N=6, junk=1.0)[0], None)),
                                 ('a bond of rank 0', random_t3(self.rng, tt_ranks=np.array([2, 3, 0, 3]))),
                                 ('a Tucker edge of rank 0', random_t3(self.rng, tucker_ranks=np.array([3, 0, 3])))]:
            with self.subTest(name):
                assert_ranks(ut3.minimal_ranks(x, masks), needed_ranks(x, masks))

    def test_sharing(self):
        """With tied factors, the Tucker rank of a group is that of its matricizations side by side. It can be more than one mode alone could use."""
        x, masks = many_t3s(self.rng, SHARING)
        expected = needed_ranks(x, masks, SHARING)
        self.assertTrue(np.any(expected[0] > needed_ranks(x, masks)[0]))
        self.assertEqual(expected[0][0, 0, 0], 4)                                    # the first element: the group loses a rank to the bonds
        assert_ranks(ut3.minimal_ranks(x, masks, sharing=SHARING), expected)

    def test_a_group_has_one_rank(self):
        """Tucker ranks that differ within a group, in one element of the stack, are refused, and so is a group of different mode sizes."""
        for name, tucker_ranks, sharing in [('ranks', np.array([[3, 3], [2, 2], [3, 2]]), (0, 1, 0)), ('mode sizes', 3, (0, 0, 1))]:
            x, masks = random_t3(self.rng, (5, 6, 5), (2,), tucker_ranks=tucker_ranks)
            with self.subTest(name), self.assertRaises(ValueError):
                ut3.minimal_ranks(x, masks, sharing=sharing)


class TestHasMinimalRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """Whether the ranks are those that a tensor with random cores needs, for each element. Half of the elements are made to have such ranks."""
        for sharing in (None, SHARING):
            with self.subTest(sharing=sharing):
                x, masks = many_t3s(self.rng, sharing)
                n, r = needed_ranks(x, masks, sharing)
                n[:, 1], r[:, 1] = masks.tucker_ranks[:, 1], masks.tt_ranks[:, 1]
                x, masks = random_t3(self.rng, SHAPE, x.stack_shape, n=7, r=6, tucker_ranks=n, tt_ranks=r, junk=1.0)
                if sharing is not None:
                    x, masks = tied(x, masks, sharing)
                tucker_ranks, tt_ranks = needed_ranks(x, masks, sharing)
                expected = np.all(tucker_ranks == masks.tucker_ranks, axis=0) & np.all(tt_ranks == masks.tt_ranks, axis=0)
                self.assertTrue(np.any(expected) and not np.all(expected))
                np.testing.assert_array_equal(ut3.has_minimal_ranks(x, masks, sharing=sharing), expected)

    def test_one_surplus_rank(self):
        """One edge that is too large is enough, whichever it is."""
        n, r = [2, 3, 2], [1, 2, 2, 1]                                              # minimal for the shape (4, 3, 6)
        for name, tucker_ranks, tt_ranks, expected in [
                ('none', n, r, True), ('a wide leg', n, [9, 2, 2, 1], True), ('the middle mode', [2, 4, 2], r, False), ('the first mode', [3, 3, 2], r, False),
                ('the last mode', [2, 3, 3], r, False), ('bond 1', n, [1, 3, 2, 1], False), ('bond 2', n, [1, 2, 3, 1], False)]:
            with self.subTest(name):
                x, masks = random_t3(self.rng, (4, 3, 6), n=5, r=10, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks)
                self.assertEqual(ut3.has_minimal_ranks(x, masks), expected)

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths."""
        x, _ = random_t3(self.rng, (4, 5), n=2, r=2, tucker_ranks=2, tt_ranks=1)
        self.assertTrue(ut3.has_minimal_ranks(x, None))
        x, _ = random_t3(self.rng, (4, 5), n=5, r=2, tt_ranks=1)
        self.assertFalse(ut3.has_minimal_ranks(x, None))

    def test_unequal_ranks_in_a_group(self):
        """They are not the ranks of tied factors, minimal as they are for factors that are not. Here they differ in the second element."""
        x, masks = random_t3(self.rng, (5, 6, 5), (2,), tucker_ranks=np.array([[3, 3], [3, 3], [3, 2]]), tt_ranks=[2, 3, 3, 2])
        np.testing.assert_array_equal(ut3.has_minimal_ranks(x, masks), [True, True])
        np.testing.assert_array_equal(ut3.has_minimal_ranks(x, masks, sharing=(0, 1, 0)), [True, False])


class TestOversampledRanks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """What a random tensor needs that has ``p`` more at each Tucker edge and inner bond, or the present rank where that is larger."""
        for sharing in (None, SHARING):
            x, masks = many_t3s(self.rng, sharing)
            n, r = masks.tucker_ranks, masks.tt_ranks
            for p in (0, 1, 3):
                with self.subTest(sharing=sharing, p=p):
                    more = r + p * np.array([0, 1, 1, 1, 0])[:, None, None]
                    y, y_masks = random_t3(self.rng, SHAPE, x.stack_shape, n=10, r=9, tucker_ranks=n + p, tt_ranks=more, junk=1.0)
                    if sharing is not None:
                        y, y_masks = tied(y, y_masks, sharing)
                    usable = needed_ranks(y, y_masks, sharing)
                    self.assertTrue(np.any(usable[0] < n) and (p == 0 or np.any(usable[0] > n)))        # some edges have surplus, some have room
                    expected = np.maximum(n, usable[0]), np.maximum(r, usable[1])
                    assert_ranks(ut3.oversampled_ranks(x, masks, p, sharing=sharing), expected)
                    for e in range(4):                                               # and one T3 alone, without a stack
                        i = (slice(None), 0, e)
                        one, one_masks = ut3.UT3Supercores(x.tucker_supercore[i], x.tt_supercore[i], SHAPE), ut3.UT3Masks(*(m[i] for m in masks.data))
                        assert_ranks(ut3.oversampled_ranks(one, one_masks, p, sharing=sharing), [ranks[i] for ranks in expected])

    def test_every_slot_real(self):
        """``masks=None``: the ranks are the widths, and the new ones are larger."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                x, _ = random_t3(self.rng, (4, 9, 9), stack, n=3, r=2, tt_ranks=1)
                everywhere = np.ones(stack, dtype=int)
                assert_ranks(ut3.oversampled_ranks(x, None, 2), [np.multiply.outer(ranks, everywhere) for ranks in ([4, 5, 5], [2, 4, 4, 2])])

    def test_refusals(self):
        """The increment is not negative, and a group has one rank and one mode size."""
        x, masks = random_t3(self.rng, (5, 6, 5), tucker_ranks=[3, 3, 2])
        for name, p, sharing in [('p < 0', -1, None), ('unequal ranks in a group', 1, (0, 1, 0)), ('unequal mode sizes in a group', 1, (0, 0, 1))]:
            with self.subTest(name), self.assertRaises(ValueError):
                ut3.oversampled_ranks(x, masks, p, sharing=sharing)


DIRECTIONS = [('right_to_left', 1), ('left_to_right', -1)]        # each with the step that mirrors the inputs below for it


def surplus_t3(rng, step):
    """Two elements of different ranks, each with surplus ranks. Some of them only appear when the next edge has lost its own. The T3 is left-orthogonal, or
    for ``step=-1`` its mirror image, right-orthogonal."""
    n = np.array([[4, 1, 2], [3, 4, 1]]).T                         # a row for each element; it needs (4, 1, 2) and (1, 2, 1)
    r = np.array([[2, 5, 4, 1], [1, 1, 4, 2]]).T                   #                         it needs (2, 2, 2, 1) and (1, 1, 2, 2)
    x, masks = random_t3(rng, (4, 5, 6)[::step], (2,), n=5, r=6, tucker_ranks=n[::step], tt_ranks=r[::step])
    return orthogonal_t3(x, masks, toward=2 if step == 1 else 0), masks


def surplus_tied_t3(rng, step):
    """The same with one factor for three of four modes, ``(x, masks, sharing)``. In element 0 it has rank 4, of which mode 0 alone could use 2; in element
    1 rank 5, of which the three modes together can use 4."""
    n = np.array([[4, 3, 4, 4], [5, 2, 5, 5]]).T                   # a row for each element; it needs (4, 3, 4, 4) and (4, 1, 4, 4)
    r = np.array([[2, 1, 3, 5, 1], [1, 1, 1, 1, 2]]).T             #                         it needs (2, 1, 3, 4, 1) and (1, 1, 1, 1, 2)
    sharing = SHARING[::step]
    x, masks = random_t3(rng, (5, 4, 5, 5)[::step], (2,), n=6, r=6, tucker_ranks=n[::step], tt_ranks=r[::step], junk=1.0)
    x, masks = tied(x, masks, sharing)
    return orthogonal_t3(x, masks, toward=3 if step == 1 else 0), masks, sharing


def assert_orthogonal(x, masks, direction, c=()):
    """Tucker cores with orthonormal rows, and TT cores that are orthogonal toward the end of the sweep, all but the last one it reaches."""
    tucker_cores, tt_cores = real_blocks(x, masks, c)
    for B in tucker_cores:
        assert_close(B @ B.T, np.eye(B.shape[0]), scale=1.0)
    for G in tt_cores[1:] if direction == 'right_to_left' else tt_cores[:-1]:
        gram = np.einsum('anb,cnb->ac', G, G) if direction == 'right_to_left' else np.einsum('anb,anc->bc', G, G)
        assert_close(gram, np.eye(gram.shape[0]), scale=1.0)


class TestRankAdjustmentSweep(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def assert_same_tensor(self, x, masks, y, y_masks, scale=None):
        """``T`` stays, in ranks that are no larger. The boundary legs keep their slots, and at the other edges the real slots come first."""
        for c in np.ndindex(*x.stack_shape):
            assert_close(dense_element(y, y_masks, c, 'open', 'open'), dense_element(x, masks, c, 'open', 'open'), scale=scale)
        old = ut3.UT3Masks(*(np.ones(m.shape, dtype=bool) for m in y_masks.data)) if masks is None else masks
        self.assertTrue(np.all(y_masks.tucker_ranks <= old.tucker_ranks) and np.all(y_masks.tt_ranks <= old.tt_ranks))
        np.testing.assert_array_equal(y_masks.tt_edge_mask[[0, -1]], old.tt_edge_mask[[0, -1]])
        for mask in (y_masks.tucker_edge_mask, y_masks.tt_edge_mask[1:-1]):
            self.assertFalse(np.any(mask[..., 1:] & ~mask[..., :-1]))

    def assert_minimal(self, x, masks, direction, sharing=None):
        """The same tensor in the ranks it needs, orthogonal the other way round."""
        y, y_masks = ut3.rank_adjustment_sweep(x, masks, direction, sharing=sharing)
        self.assert_same_tensor(x, masks, y, y_masks)
        assert_ranks((y_masks.tucker_ranks, y_masks.tt_ranks), needed_ranks(x, masks, sharing))
        for c in np.ndindex(*x.stack_shape):
            assert_orthogonal(y, y_masks, direction, c)
        return y, y_masks

    def test_minimal_from_orthogonal(self):
        """Against the direction in which ``x`` is orthogonal, one sweep leaves the ranks that ``T`` needs, in cores orthogonal the other way round."""
        minimal, minimal_masks = random_t3(self.rng, tucker_ranks=2, tt_ranks=[2, 3, 3, 2])
        one, one_masks = random_t3(self.rng, (5,), n=6, tucker_ranks=5, legs=(2, 2))
        for direction, step in DIRECTIONS:
            for name, (x, masks) in [('surplus ranks', surplus_t3(self.rng, step)),
                                     ('no surplus', (orthogonal_t3(minimal, minimal_masks, toward=2 if step == 1 else 0), minimal_masks)),
                                     ('one mode', (orthogonal_t3(one, one_masks, toward=0), one_masks))]:
                with self.subTest(name, direction=direction):
                    self.assert_minimal(x, masks, direction)

    def test_the_default_is_for_a_left_orthogonal_t3(self):
        """Without a direction, a left-orthogonal T3 loses every surplus rank."""
        x, masks = surplus_t3(self.rng, 1)
        _, y_masks = ut3.rank_adjustment_sweep(x, masks)
        assert_ranks((y_masks.tucker_ranks, y_masks.tt_ranks), needed_ranks(x, masks))

    def test_minimal_with_sharing(self):
        """The same with a shared factor, to the ranks that the group can use, and the factor stays shared."""
        for direction, step in DIRECTIONS:
            with self.subTest(direction):
                x, masks, sharing = surplus_tied_t3(self.rng, step)
                self.assertTrue(np.any(needed_ranks(x, masks, sharing)[0] > needed_ranks(x, masks)[0]))
                y, y_masks = self.assert_minimal(x, masks, direction, sharing)
                for c in range(2):
                    first, *others = [B for B, label in zip(real_blocks(y, y_masks, (c,))[0], sharing) if label == 'a']
                    for B in others:
                        assert_close(B, first)

    def test_there_and_back(self):
        """On any input, a sweep and a second one back remove every surplus rank: the TT cores that the first leaves are orthogonal for the second."""
        for sharing in (None, SHARING):
            x, masks = many_t3s(self.rng, sharing)
            expected = needed_ranks(x, masks, sharing)
            self.assertTrue(np.any(expected[0] < masks.tucker_ranks) and np.any(expected[1] < masks.tt_ranks))
            for there, back in [('right_to_left', 'left_to_right'), ('left_to_right', 'right_to_left')]:
                with self.subTest(there, sharing=sharing):
                    y, y_masks = ut3.rank_adjustment_sweep(x, masks, there, sharing=sharing)
                    z, z_masks = ut3.rank_adjustment_sweep(y, y_masks, back, sharing=sharing)
                    self.assert_same_tensor(x, masks, z, z_masks)
                    assert_ranks((z_masks.tucker_ranks, z_masks.tt_ranks), expected)

    def test_same_tensor(self):
        """On any input, the tensor stays."""
        for name, (x, masks), sharing in [('a stack of two axes', random_t3(self.rng, stack=(2, 3), n=7, tucker_ranks=[6, 3, 5]), None),
                                          ('two groups', tied(*random_t3(self.rng, (4, 3, 4, 3), (2, 3), n=7, junk=1.0), (0, 1, 0, 1)), (0, 1, 0, 1)),
                                          ('every slot real', (random_t3(self.rng, N=6, junk=1.0)[0], None), None)]:
            for direction, _ in DIRECTIONS:
                with self.subTest(name, direction=direction):
                    self.assert_same_tensor(x, masks, *ut3.rank_adjustment_sweep(x, masks, direction, sharing=sharing))

    def test_gaps_in_some_places(self):
        """The tensor stays where the real slots have gaps at the Tucker edges alone, or in one element of the stack alone."""
        first_n, gaps_n, first_r, gaps_r = np.arange(4) < 2, np.arange(4) % 2 == 1, np.arange(5) < 3, np.arange(5) >= 2
        for name, slots_n, slots_r in [('the Tucker edges', (gaps_n, gaps_n), (first_r, first_r)),
                                       ('the second element', (first_n, gaps_n), (first_r, gaps_r))]:
            x, masks = random_t3(self.rng, (4, 5, 5), (2,), tucker_ranks=2, tt_ranks=[2, 3, 3, 2], junk=1.0)
            mn, mr = masks.tucker_edge_mask.copy(), masks.tt_edge_mask.copy()
            mn[:], mr[1:-1] = slots_n, slots_r
            x, masks = tied(x, ut3.UT3Masks(mn, mr), (0, 1, 1))
            for direction, _ in DIRECTIONS:
                for sharing in (None, (0, 1, 1)):
                    with self.subTest(name, direction=direction, sharing=sharing):
                        self.assert_same_tensor(x, masks, *ut3.rank_adjustment_sweep(x, masks, direction, sharing=sharing))

    def test_singular_values_that_are_zero(self):
        """A tensor that needs less than its structure allows, or is zero, is kept, and its cores are orthonormal in their real slots."""
        for direction, step in DIRECTIONS:
            x, masks, sharing = surplus_tied_t3(self.rng, step)
            G = x.tt_supercore.copy()
            G[1] = 1.0                                                               # every real block of mode 1 has rank one
            for name, G in [('a core of rank one', G), ('zero', np.zeros_like(G))]:
                z = dataclasses.replace(x, tt_supercore=G)
                for labels in (None, sharing):
                    with self.subTest(name, direction=direction, sharing=labels):
                        y, y_masks = ut3.rank_adjustment_sweep(z, masks, direction, sharing=labels)
                        self.assert_same_tensor(z, masks, y, y_masks, scale=1.0)
                        for c in range(2):
                            assert_orthogonal(y, y_masks, direction, (c,))

    def test_rank_zero(self):
        """One edge of rank 0 makes the tensor zero, and it stays so."""
        x, masks = random_t3(self.rng, tucker_ranks=[3, 0, 3], tt_ranks=[2, 3, 3, 3])
        for direction, _ in DIRECTIONS:
            with self.subTest(direction):
                y, y_masks = ut3.rank_adjustment_sweep(x, masks, direction)
                self.assert_same_tensor(x, masks, y, y_masks, scale=1.0)

    def test_widths(self):
        """The widths stay, and so does the tensor, also where the width ``n`` is above ``N`` and Tucker ranks are above their mode size."""
        x, masks = tied(*random_t3(self.rng, (4, 5, 4), n=9, tucker_ranks=[6, 3, 6], junk=1.0), (0, 1, 0))
        for direction, _ in DIRECTIONS:
            for sharing in (None, (0, 1, 0)):
                with self.subTest(direction, sharing=sharing):
                    y, y_masks = ut3.rank_adjustment_sweep(x, masks, direction, sharing=sharing)
                    self.assert_same_tensor(x, masks, y, y_masks)
                    self.assertEqual((y.shape, y.n, y.r, y.N), (x.shape, x.n, x.r, x.N))

    def test_tied_factors_are_checked(self):
        """In safe mode the factors of a group must be equal in every element. In unsafe mode nothing is refused."""
        x, masks, sharing = surplus_tied_t3(self.rng, 1)
        B = x.tucker_supercore.copy()
        B[2, 1] *= 2.0                                                               # mode 2, element 1
        untied = dataclasses.replace(x, tucker_supercore=B)
        with self.assertRaises(ValueError):
            ut3.rank_adjustment_sweep(untied, masks, sharing=sharing)
        with safety.unsafe():
            ut3.rank_adjustment_sweep(untied, masks, sharing=sharing)

    def test_structural_refusals(self):
        """Arguments that do not fit raise in both modes."""
        x, masks, sharing = surplus_tied_t3(self.rng, 1)
        mn = masks.tucker_edge_mask.copy()
        mn[2] = np.roll(mn[2], 1, axis=-1)                                           # as many real slots as mode 0, in other places
        for name, args, options in [('a direction that is none', (x, masks), dict(direction='up')),
                                    ('masks of another width', (x, ut3.UT3Masks(masks.tucker_edge_mask[..., :5], masks.tt_edge_mask)), {}),
                                    ('real slots of a group in different places', (x, ut3.UT3Masks(mn, masks.tt_edge_mask)), dict(sharing=sharing)),
                                    ('a group of modes of different sizes', random_t3(self.rng, tucker_ranks=4), dict(sharing=(0, 0, 1)))]:
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    ut3.rank_adjustment_sweep(*args, **options)
                with safety.unsafe(), self.assertRaises(ValueError):
                    ut3.rank_adjustment_sweep(*args, **options)


if __name__ == '__main__':
    unittest.main()
