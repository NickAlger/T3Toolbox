# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The boundary legs of a uniform T3, a frame, and coordinates at one, closed for good, on raw arrays.

The functions of the supercores take no masks: every slot of a leg is summed, with the entry of the closing vector for that slot. What was a leg is then in
slot 0, and its other slots are zero. The vectors go into the cores that have the leg: ``a`` into ``G_0`` of a T3, and at a frame into ``L_0``, ``U_0``
and ``H_0``; ``b`` into ``G_{d-1}``, and ``R_{d-1}``, ``U_{d-1}`` and ``H_{d-1}``.

The functions of the masks say the same of the real slots: slot 0 alone at a closed leg.
"""
import unittest

import numpy as np

from t3toolbox.backend.algebra.ufv_masking import ufv_squash_tails_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_squash_tails
from t3toolbox.backend.algebra.ut3_masking import ut3_squash_tails_masks
from t3toolbox.backend.algebra.ut3_operations import ut3_squash_tails
from t3toolbox.backend.algebra.utv_operations import utv_squash_tails
from _uniform_reference import assert_close, random_masks

STACKS = [((), ()), ((), (2,)), ((2, 3), ()), ((2, 3), (4, 2))]     # C and K
N, nD, nU, rL, rR = 7, 4, 3, 5, 6


def closings(rng, stack, left_width, right_width):
    """What closes the two legs, in each form: a word, one vector for the whole stack, and one for each element."""
    a, b = rng.standard_normal(left_width), rng.standard_normal(right_width)
    a_C, b_C = rng.standard_normal(stack + (left_width,)), rng.standard_normal(stack + (right_width,))
    return [('ones', 'ones'), (a, b), (a_C, b_C), ('ones', b_C), (a_C, 'ones'), ('open', b), (a, 'open'), ('open', 'open')]


def is_open(boundary):
    return isinstance(boundary, str) and boundary == 'open'


def form(boundary):
    """A name for a boundary argument, for the label of a subtest."""
    return boundary if isinstance(boundary, str) else 'vector %s' % (boundary.shape,)


def closed(G, left, right):
    """The supercore ``(d,) + stack + (r, n, r')`` with each leg closed, by the definition. The ``...`` are lined up from the right, so a vector for each
    frame ``C`` meets coordinates ``K + C`` as it should."""
    G = G.copy()
    if not is_open(left):
        a = np.ones(G.shape[-3]) if isinstance(left, str) else left
        summed = np.einsum('...a,...anb->...nb', a, G[0])
        G[0] = 0.0
        G[0][..., 0, :, :] = summed
    if not is_open(right):
        b = np.ones(G.shape[-1]) if isinstance(right, str) else right
        summed = np.einsum('...anb,...b->...an', G[-1], b)
        G[-1] = 0.0
        G[-1][..., 0] = summed
    return G


def random_frame_arrays(rng, d, C):
    return [rng.standard_normal((d,) + C + core) for core in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))]


def assert_same(actual, expected):
    assert len(actual) == len(expected)
    for A, E in zip(actual, expected):
        assert_close(A, E)


def assert_slot_0_alone(mask):
    """The mask of a closed leg."""
    expected = np.zeros_like(mask)
    expected[..., 0] = True
    np.testing.assert_array_equal(mask, expected)


def misfits(width):
    """Boundary arguments that do not fit a leg of ``width`` slots at a stack of 2, each wrong in one respect, and the error of each. The vector for a stack
    of 1 is one that numpy would broadcast."""
    return [(np.ones(width - 1), ValueError), (np.ones(width + 1), ValueError), (np.ones(1), ValueError), (np.ones((1, width)), ValueError),
            ('closed', (TypeError, ValueError))]


# --------------------------------------------------------------------------------------------------
# A T3
# --------------------------------------------------------------------------------------------------
class TestUt3SquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def random_cores(self, d, C):
        return self.rng.standard_normal((d,) + C + (nD, N)), self.rng.standard_normal((d,) + C + (rL, nD, rL))

    def test_definition(self):
        """a is contracted into G_0 and b into G_{d-1}; the rest stays. With one mode both go into one core."""
        for d, C in [(3, ()), (3, (2, 3)), (1, (2,))]:
            B, G = self.random_cores(d, C)
            for left, right in closings(self.rng, C, rL, rL):
                with self.subTest(d=d, C=C, left=form(left), right=form(right)):
                    assert_same(ut3_squash_tails((B, G), left, right), (B, closed(G, left, right)))

    def test_default_is_ones(self):
        B, G = self.random_cores(3, ())
        assert_same(ut3_squash_tails((B, G)), (B, closed(G, 'ones', 'ones')))

    def test_refuses_what_does_not_fit(self):
        """A vector of another width or another stack, and a word that is not one of the two."""
        for bad, error in misfits(rL):
            for side in ('left_boundary', 'right_boundary'):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\but3_squash_tails: .*%s' % side.split('_')[0]):
                    ut3_squash_tails(self.random_cores(3, (2,)), **{side: bad})


class TestUt3SquashTailsMasks(unittest.TestCase):
    def test_definition(self):
        """Slot 0 alone at a closed leg. An open leg and the other edges stay."""
        rng = np.random.default_rng(1)
        for d, C in [(3, ()), (3, (2, 3)), (1, (2,))]:
            mn, mr = random_masks(rng, d, C, nD), random_masks(rng, d + 1, C, rL)
            tucker_before, bonds_before = mn.copy(), mr.copy()                  # so that a change made in the caller's masks shows
            for left, right in closings(rng, C, rL, rL):
                with self.subTest(d=d, C=C, left=form(left), right=form(right)):
                    tucker, bonds = ut3_squash_tails_masks((mn, mr), left, right)
                    np.testing.assert_array_equal(tucker, tucker_before)
                    np.testing.assert_array_equal(bonds[1:-1], bonds_before[1:-1])
                    for end, boundary in [(0, left), (-1, right)]:
                        if is_open(boundary):
                            np.testing.assert_array_equal(bonds[end], bonds_before[end])
                        else:
                            assert_slot_0_alone(bonds[end])

    def test_default_is_closed(self):
        """Also where the leg had no real slot: a closed leg has rank 1."""
        rng = np.random.default_rng(2)
        _, bonds = ut3_squash_tails_masks((random_masks(rng, 3, (), nD), random_masks(rng, 4, (), rL, ranks=0)))
        assert_slot_0_alone(bonds[[0, -1]])

    def test_refuses_what_does_not_fit(self):
        """A vector of another width or another stack, and a word that is not one of the two."""
        rng = np.random.default_rng(7)
        masks = random_masks(rng, 3, (2,), nD), random_masks(rng, 4, (2,), rL)
        for bad, error in misfits(rL):
            for side in ('left_boundary', 'right_boundary'):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\but3_squash_tails_masks: .*%s' % side.split('_')[0]):
                    ut3_squash_tails_masks(masks, **{side: bad})


# --------------------------------------------------------------------------------------------------
# A frame, and coordinates at one
# --------------------------------------------------------------------------------------------------
class TestUfvSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """a is contracted into L_0 and U_0, b into R_{d-1} and U_{d-1}. The other cores stay, and so do the outer bonds of R_0 and L_{d-1}."""
        for d, C in [(3, ()), (3, (2, 3)), (1, (2,))]:
            D, U, L, R = random_frame_arrays(self.rng, d, C)
            for left, right in closings(self.rng, C, rL, rR):
                with self.subTest(d=d, C=C, left=form(left), right=form(right)):
                    assert_same(ufv_squash_tails((D, U, L, R), left, right), (D, closed(U, left, right), closed(L, left, 'open'), closed(R, 'open', right)))

    def test_default_is_ones(self):
        D, U, L, R = random_frame_arrays(self.rng, 3, ())
        assert_same(ufv_squash_tails((D, U, L, R)), (D, closed(U, 'ones', 'ones'), closed(L, 'ones', 'open'), closed(R, 'open', 'ones')))

    def test_refuses_what_does_not_fit(self):
        """The left leg has the width of the left basis, the right leg that of the right one."""
        for side, width in [('left_boundary', rL), ('right_boundary', rR)]:
            for bad, error in misfits(width):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\bufv_squash_tails: .*%s' % side.split('_')[0]):
                    ufv_squash_tails(random_frame_arrays(self.rng, 3, (2,)), **{side: bad})


class TestUfvSquashTailsMasks(unittest.TestCase):
    def test_definition(self):
        """Slot 0 alone at a closed leg, which is the first left bond or the last right bond. The other edges stay."""
        rng = np.random.default_rng(4)
        for d, C in [(3, ()), (3, (2, 3)), (1, (2,))]:
            masks = tuple(random_masks(rng, edges, C, width) for edges, width in [(d, nD), (d, nU), (d + 1, rL), (d + 1, rR)])
            before = [m.copy() for m in masks]                                  # so that a change made in the caller's masks shows
            for left, right in closings(rng, C, rL, rR):
                with self.subTest(d=d, C=C, left=form(left), right=form(right)):
                    down, up, left_bonds, right_bonds = ufv_squash_tails_masks(masks, left, right)
                    for actual, expected in [(down, before[0]), (up, before[1]), (left_bonds[1:], before[2][1:]), (right_bonds[:-1], before[3][:-1])]:
                        np.testing.assert_array_equal(actual, expected)
                    for actual, leg_before, boundary in [(left_bonds[0], before[2][0], left), (right_bonds[-1], before[3][-1], right)]:
                        if is_open(boundary):
                            np.testing.assert_array_equal(actual, leg_before)
                        else:
                            assert_slot_0_alone(actual)

    def test_default_is_closed(self):
        """Also where the leg had no real slot: a closed leg has rank 1."""
        rng = np.random.default_rng(5)
        masks = tuple(random_masks(rng, edges, (), width, ranks=0) for edges, width in [(3, nD), (3, nU), (4, rL), (4, rR)])
        _, _, left_bonds, right_bonds = ufv_squash_tails_masks(masks)
        assert_slot_0_alone(left_bonds[0])
        assert_slot_0_alone(right_bonds[-1])

    def test_refuses_what_does_not_fit(self):
        """A vector of another width or another stack, and a word that is not one of the two."""
        rng = np.random.default_rng(8)
        masks = tuple(random_masks(rng, edges, (2,), width) for edges, width in [(3, nD), (3, nU), (4, rL), (4, rR)])
        for side, width in [('left_boundary', rL), ('right_boundary', rR)]:
            for bad, error in misfits(width):
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\bufv_squash_tails_masks: .*%s' % side.split('_')[0]):
                    ufv_squash_tails_masks(masks, **{side: bad})


class TestUtvSquashTails(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def random_coordinates(self, d, K, C):
        return self.rng.standard_normal((d,) + K + C + (nU, N)), self.rng.standard_normal((d,) + K + C + (rL, nD, rR))

    def test_definition(self):
        """The frame closed, and a contracted into H_0, b into H_{d-1}, for each of the vectors K with the a and b of its frame. V stays."""
        for d, (C, K) in [(3, stacks) for stacks in STACKS] + [(1, STACKS[-1])]:
            D, U, L, R = random_frame_arrays(self.rng, d, C)
            V, H = self.random_coordinates(d, K, C)
            for left, right in closings(self.rng, C, rL, rR):
                with self.subTest(d=d, C=C, K=K, left=form(left), right=form(right)):
                    frame, coordinates = utv_squash_tails((D, U, L, R), (V, H), left, right)
                    assert_same(frame, (D, closed(U, left, right), closed(L, left, 'open'), closed(R, 'open', right)))
                    assert_same(coordinates, (V, closed(H, left, right)))

    def test_default_is_ones(self):
        D, U, L, R = random_frame_arrays(self.rng, 3, ())
        V, H = self.random_coordinates(3, (2,), ())
        frame, coordinates = utv_squash_tails((D, U, L, R), (V, H))
        assert_same(frame, (D, closed(U, 'ones', 'ones'), closed(L, 'ones', 'open'), closed(R, 'open', 'ones')))
        assert_same(coordinates, (V, closed(H, 'ones', 'ones')))

    def test_refuses_what_does_not_fit(self):
        """One vector for each of the stack K is refused too: the legs are the frame's, and all vectors at a frame share them."""
        frame, coordinates = random_frame_arrays(self.rng, 3, (2,)), self.random_coordinates(3, (3,), (2,))
        for side, width in [('left_boundary', rL), ('right_boundary', rR)]:
            for bad, error in misfits(width) + [(np.ones((3, 2, width)), ValueError)]:
                with self.subTest(side, bad=form(bad)), self.assertRaisesRegex(error, r'\butv_squash_tails: .*%s' % side.split('_')[0]):
                    utv_squash_tails(tuple(frame), coordinates, **{side: bad})


if __name__ == '__main__':
    unittest.main()
