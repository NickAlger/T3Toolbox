# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's functions of the masks of a uniform T3: making them from ranks, reading supercores and boundary vectors through them, and
comparing those of two legs that are to be joined.

A mask says of each slot of an edge whether it is real. ``ut3_make_masks`` makes the first ``rank`` slots real. ``ut3_apply_masks`` and
``ut3_boundary_vector`` put zeros where a slot is not. Two legs fit (``ut3_require_same_slots``) where the same slots are real in both, and a slot
that is not stored is not real.
"""
import unittest

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks, ut3_boundary_vector, ut3_make_masks, ut3_require_same_slots


class TestUt3MakeMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_from_sequences(self):
        """Slot j of an edge is real if j < rank: here for ranks from 0 to the width."""
        tucker_edge_mask, tt_edge_mask = ut3_make_masks((2, 0, 3), [1, 4, 2, 0], n=3, r=4)
        T, F = True, False
        np.testing.assert_array_equal(tucker_edge_mask, [[T, T, F], [F, F, F], [T, T, T]])
        np.testing.assert_array_equal(tt_edge_mask, [[T, F, F, F], [T, T, T, T], [T, T, F, F], [F, F, F, F]])
        self.assertEqual((tucker_edge_mask.dtype, tt_edge_mask.dtype), (bool, bool))

    def test_ranks_that_vary_over_a_stack(self):
        """The same for each edge of each element, at widths that no rank reaches."""
        tucker_ranks, tt_ranks = self.rng.integers(0, 5, (3, 2, 6)), self.rng.integers(0, 4, (4, 2, 6))
        masks = ut3_make_masks(tucker_ranks, tt_ranks, n=7, r=5)
        self.assertEqual([m.shape for m in masks], [(3, 2, 6, 7), (4, 2, 6, 5)])
        for ranks, mask in zip((tucker_ranks, tt_ranks), masks):
            for edge in np.ndindex(*ranks.shape):
                self.assertEqual(np.flatnonzero(mask[edge]).tolist(), list(range(ranks[edge])))

    def test_refuses_a_width_below_a_rank(self):
        """One edge of one element is enough. The error names the function and the width."""
        tucker_ranks, tt_ranks = np.ones((3, 2), dtype=int), np.ones((4, 2), dtype=int)
        tucker_ranks[1, 1], tt_ranks[2, 0] = 3, 4
        ut3_make_masks(tucker_ranks, tt_ranks, n=3, r=4)                        # these are wide enough
        for name, n, r in [('n', 2, 4), ('r', 3, 3)]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'ut3_make_masks: .*\b%s=' % name):
                ut3_make_masks(tucker_ranks, tt_ranks, n=n, r=r)

    def test_refuses_ranks_that_do_not_fit(self):
        """There is one more bond than there are modes, the two have one stack, and a rank is an integer."""
        ones = lambda *shape: np.ones(shape, dtype=int)
        for name, tucker_ranks, tt_ranks, error in [('as many bonds as modes', [1, 1, 1], [1, 1, 1], ValueError),
                                                    ('two stacks', ones(3, 2), ones(4, 3), ValueError),
                                                    ('a stack of one', ones(3, 2), ones(4, 1), ValueError),
                                                    ('a stack in one of them', ones(3, 2), ones(4), ValueError),
                                                    ('Tucker ranks that are no integers', 1.5 * ones(3), ones(4), ValueError),
                                                    ('one rank for all edges', 1, ones(4), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ut3_make_masks'):
                ut3_make_masks(tucker_ranks, tt_ranks, n=3, r=3)

    def test_refuses_a_negative_rank(self):
        """A rank is at least 0. One edge of one element is enough."""
        tucker_ranks, tt_ranks = np.ones((3, 2), dtype=int), np.ones((4, 2), dtype=int)
        for name, ranks in [('tucker_ranks', tucker_ranks), ('tt_ranks', tt_ranks)]:
            ranks[1, 1] = -1
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_make_masks.*%s' % name):
                ut3_make_masks(tucker_ranks, tt_ranks, n=3, r=3)
            ranks[1, 1] = 1


class TestUt3ApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The real entries as they are, and zero elsewhere: at the slots that are not real, and past the mode sizes. The input stays as it was."""
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('one mode', dict(shape=(4,), stack=(2,))),
                              ('every mode as wide as the axis', dict(shape=(5, 5), N=5)), ('the largest mode as wide as the axis', dict(N=6)),
                              ('a wide mode axis', dict(shape=(4, 5), N=10)),
                              ('an edge of rank 0', dict(tucker_ranks=[2, 0, 4])), ('a bond of rank 0', dict(tt_ranks=[2, 0, 5, 3])),
                              ('Tucker ranks above the modes', dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3)))]:
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                B, G = (A.copy() for A in x.supercores)
                B_masked, G_masked = ut3_apply_masks(x.supercores, x.shape, masks.data)
                real_B, real_G = ref.real_slots(x.shape, x.N, masks)
                assert_close(B_masked, np.where(real_B, B, 0.0))
                assert_close(G_masked, np.where(real_G, G, 0.0))
                assert_close(x.tucker_supercore, B)
                assert_close(x.tt_supercore, G)

    def test_a_stack_of_directions_at_each_point(self):
        """Supercores with a stack K in front of the masks' C: each of the K is masked with the same masks."""
        for K, C in [((4,), (2, 3)), ((4, 5), (2,)), ((2,), (2,)), ((4,), ())]:
            with self.subTest(K=K, C=C):
                x, masks = ref.random_t3(self.rng, stack=C)
                over_K = tuple(range(1, 1 + len(K)))
                dB, dG = (self.rng.standard_normal(A.shape[:1] + K + A.shape[1:]) for A in x.supercores)
                masked = ut3_apply_masks((dB, dG), x.shape, masks.data)
                for A, A_masked, real in zip((dB, dG), masked, ref.real_slots(x.shape, x.N, masks)):
                    assert_close(A_masked, np.where(np.expand_dims(real, over_K), A, 0.0))

    def test_refuses_what_does_not_fit(self):
        """Each size that the masks or the mode sizes share with the supercores, wrong in one of them."""
        x, masks = ref.random_t3(self.rng, stack=(2, 3))
        (B, G), (mn, mr), shape = x.supercores, masks.data, x.shape
        for name, args, error in [('the Tucker width', ((B, G), shape, (mn[..., 1:], mr)), ValueError),
                                  ('the TT width', ((B, G), shape, (mn, mr[..., 1:])), ValueError),
                                  ('d of the masks', ((B, G), shape, (mn[1:], mr[1:])), ValueError),
                                  ('d bonds', ((B, G), shape, (mn, mr[1:])), ValueError),
                                  ('a stack axis of size one', ((B, G), shape, (mn[:, :, 1:2], mr[:, :, 1:2])), ValueError),
                                  ('the first stack axis alone', ((B, G), shape, (mn[:, :, 0], mr[:, :, 0])), ValueError),
                                  ('masks of numbers', ((B, G), shape, (1 * mn, mr)), ValueError),
                                  ('a mode size too few', ((B, G), shape[1:], (mn, mr)), ValueError),
                                  ('a mode larger than N', ((B, G), (4, 5, 8), (mn, mr)), ValueError),
                                  ('no masks', ((B, G), shape, None), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ut3_apply_masks'):
                ut3_apply_masks(*args)


class TestUt3BoundaryVector(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)
        self.like = np.zeros(())                                                # a numpy array, so the vector is one

    def test_definition(self):
        """Entry k is a[k] at a real slot k of the leg, and 0 elsewhere, for each element of the stack: with a vector of ones, with one vector for all
        elements, and with one for each."""
        for C in [(), (2, 3)]:
            end_mask = ref.random_masks(self.rng, 1, C, 5)[0]
            one, each = self.rng.standard_normal(5), self.rng.standard_normal(C + (5,))
            for name, boundary, a in [('ones', 'ones', 1.0), ('one vector', one, one), ('one for each', each, each)]:
                with self.subTest(name, C=C):
                    assert_close(ut3_boundary_vector(boundary, end_mask, 'left', self.like), np.where(end_mask, a, 0.0))

    def test_an_open_leg_stays_open(self):
        """There is no vector to give."""
        self.assertEqual(ut3_boundary_vector('open', ref.random_masks(self.rng, 1, (2,), 5)[0], 'left', self.like), 'open')

    def test_refuses_a_vector_that_does_not_fit(self):
        """It is as wide as the leg, its padding included: as many entries as real slots are not enough, nor is one entry for all. The error names
        the side."""
        end_mask = np.array([[True, False, True, False], [False, True, True, False]])
        for side in ('left', 'right'):
            for name, shape in [('the rank', (2,)), ('one entry', (1,)), ('too wide', (5,)), ('one for each, the rank', (2, 2))]:
                with self.subTest(name, side=side), self.assertRaisesRegex(ValueError, side):
                    ut3_boundary_vector(np.ones(shape), end_mask, side, self.like)
        for name, boundary, error in [('another stack', np.ones((3, 4)), ValueError), ('a stack of one', np.ones((1, 4)), ValueError),
                                      ('two stack axes', np.ones((1, 2, 4)), ValueError), ('another word', 'closed', TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ut3_boundary_vector'):
                ut3_boundary_vector(boundary, end_mask, 'left', self.like)


class TestUt3RequireSameSlots(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    @staticmethod
    def compare(mask_x, mask_y, **options):
        return ut3_require_same_slots(mask_x, mask_y, 'the leg of x', 'the leg of y', 'my_function', **options)

    def test_accepts_the_same_slots(self):
        """In every element of the stack. The widths may differ, by slots that are not real."""
        for C in [(), (2, 3)]:
            mask = ref.random_masks(self.rng, 1, C, 5)[0]
            wider = np.concatenate([mask, np.zeros(C + (2,), dtype=bool)], axis=-1)
            for name, mask_x, mask_y in [('one width', mask, mask.copy()), ('y wider', mask, wider), ('x wider', wider, mask)]:
                with self.subTest(name, C=C):
                    self.compare(mask_x, mask_y)

    def test_refuses_other_slots(self):
        """As many real slots at other places do not fit, nor does a leg without a real slot, nor a real slot past the other's width. The error names
        the caller and both legs, and has the hint."""
        mask, turned, full, none = np.array([[1, 0, 1], [0, 1, 1], [1, 1, 1], [0, 0, 0]], dtype=bool)
        for name, one, other in [('as many slots', mask, turned), ('one more', mask, full), ('none', mask, none),
                                 ('past the width', mask, np.append(mask, True))]:
            for turn, legs in [('one, other', (one, other)), ('other, one', (other, one))]:
                with self.subTest(name, legs=turn):
                    with self.assertRaises(ValueError) as caught:
                        self.compare(*legs, hint='Look at the legs.')
                    for words in ('my_function', 'the leg of x', 'the leg of y', 'Look at the legs.'):
                        self.assertIn(words, str(caught.exception))

    def test_one_slot_of_one_element(self):
        """A stack fits only if every element does."""
        mask = ref.random_masks(self.rng, 1, (2, 3), 5)[0]
        for c in np.ndindex(2, 3):
            other = mask.copy()
            other[c][3] ^= True
            with self.subTest(c=c), self.assertRaisesRegex(ValueError, 'my_function'):
                self.compare(mask, other)

    def test_stacks_of_two_shapes(self):
        """x can have a stack K in front of the stack C of y, and size one along an axis of C: each leg of x is compared with those of y
        that it meets."""
        mask_y = ref.random_masks(self.rng, 1, (2, 3), 5)[0]
        mask_y[1] = mask_y[0]                                                   # the same over the first axis of C, and different over the second
        mask_y[:, 0], mask_y[:, 1] = [1, 0, 1, 0, 0], [0, 1, 1, 0, 0]
        for name, mask_x in [('K + C', np.broadcast_to(mask_y, (4, 2, 3, 5)).copy()), ('size one in C', mask_y[:1].copy()),
                             ('both', np.broadcast_to(mask_y[:1], (4, 1, 3, 5)).copy())]:
            with self.subTest(name):
                self.compare(mask_x, mask_y)
                mask_x[-1, ..., 1, 4] ^= True                                   # one slot, in some of the elements
                with self.assertRaisesRegex(ValueError, 'my_function'):
                    self.compare(mask_x, mask_y)

    def test_a_stack_beside_one_leg(self):
        """x with a stack K and y without any: each leg of x is compared with the one of y, whichever of the two is wider."""
        mask_y = ref.random_masks(self.rng, 1, (), 5)[0]
        for K in [(4,), (3, 2)]:
            mask_x = np.broadcast_to(mask_y, K + (5,)).copy()
            wrong = mask_x.copy()
            wrong[-1, ..., 3] ^= True                                           # one slot, in some of the elements
            for name, y in [('one width', mask_y), ('y wider', np.append(mask_y, False))]:
                with self.subTest(name, K=K):
                    self.compare(mask_x, y)
                    with self.assertRaisesRegex(ValueError, 'my_function'):
                        self.compare(wrong, y)

    def test_refuses_what_is_not_two_masks(self):
        """Stacks that do not fit, y with more stack axes than x, and masks of numbers."""
        mask = ref.random_masks(self.rng, 1, (3,), 5)[0]
        for name, mask_x, mask_y in [('two stacks', mask[:2], mask), ('more stack axes on y', mask[0], mask), ('numbers in x', 1 * mask, mask),
                                     ('numbers in y', mask, 1 * mask)]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'my_function'):
                self.compare(mask_x, mask_y)

    def test_legs_that_store_no_slot(self):
        """No slot is real in either, so they fit."""
        self.compare(np.zeros((2, 0), dtype=bool), np.zeros((2, 0), dtype=bool))


if __name__ == '__main__':
    unittest.main()
