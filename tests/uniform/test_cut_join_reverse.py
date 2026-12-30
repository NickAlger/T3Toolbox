# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform T3 reversed, a piece cut out of it, and pieces joined.

``T`` is the tensor of one stack element with both boundary legs open, ``(left leg, N_0, ..., N_{d-1}, right leg)``:

- ``reverse`` transposes ``T``: all its axes in the opposite order;
- ``segment`` is the ``T`` of the cores at the sites it keeps, whose legs are the bonds that were cut;
- ``concatenate`` contracts the ``T`` of each piece with that of the next, over the legs where they meet.

Each is a method of the arrays and one of the masks. In the tests of the arrays, the masks of the result are written out in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import assert_close, chain, dense_element, orthogonal_t3, random_t3, real_blocks

SHAPE = (4, 5, 6, 3)

INPUTS = {
    'no stack':       dict(),
    'two stack axes': dict(stack=(2, 3)),
}

SLICES = [  # start, stop, and the sites start <= i < stop that they mean in a chain of four
    (None, None, 0, 4),
    (1, 3, 1, 3),
    (None, 2, 0, 2),
    (2, None, 2, 4),
    (-3, -1, 1, 3),
    (-9, 9, 0, 4),
    (3, 4, 3, 4),
]

NO_SITES = [(2, 2), (3, 1), (4, None), (None, 0)]


def open_dense(x, masks, c):
    return dense_element(x, masks, c, 'open', 'open')


def assert_orthogonal_toward(x, masks, toward):
    """The Tucker cores have orthonormal rows; the TT cores before ``toward`` are left-orthogonal, and those after it right-orthogonal."""
    tucker_cores, tt_cores = real_blocks(x, masks)
    for B in tucker_cores:
        assert_close(B @ B.T, np.eye(B.shape[0]))
    for G in tt_cores[:toward]:
        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]))
    for G in tt_cores[toward + 1:]:
        assert_close(np.einsum('anb,cnb->ac', G, G), np.eye(G.shape[0]))


def random_orthogonal(rng, toward):
    x, masks = random_t3(rng, SHAPE, r=6, tucker_ranks=[2, 3, 3, 2], tt_ranks=[2, 3, 4, 3, 2])
    return orthogonal_t3(x, masks, toward), masks


ONE_WIDTH = [dict(n=5, r=6, N=8)] * 3
OWN_WIDTHS = [dict(n=3, r=4, N=5), dict(n=5, r=6, N=8), dict(n=4, r=5, N=7)]


def fitting_pieces(rng, stack=(), seam_rank=None, widths=ONE_WIDTH):
    """Three pieces ``(xs, masks)`` of 2, 1 and 2 modes, whose legs have the same real slots where they meet: as many as ``seam_rank``, or 1 to 3 at random."""
    left, right = rng.integers(1, 4, (2,) + stack) if seam_rank is None else (seam_rank, seam_rank)
    x, x_masks = random_t3(rng, (4, 5), stack, legs=(2, left), **widths[0])
    z, z_masks = random_t3(rng, (6, 2), stack, legs=(right, 3), **widths[2])
    y, y_masks = random_t3(rng, (3,), stack, legs=(x_masks.tt_edge_mask[-1], z_masks.tt_edge_mask[0]), **widths[1])
    return [x, y, z], [x_masks, y_masks, z_masks]


def joined(masks, n=5, r=6):
    """The masks of the chain of the three pieces, edge by edge, at widths ``n`` and ``r``: a slot that a piece does not store is not real."""
    def padded(edges, width):
        return np.stack([np.concatenate([e, np.zeros(e.shape[:-1] + (width - e.shape[-1],), dtype=bool)], axis=-1) for e in edges])
    (xn, xr), (yn, yr), (zn, zr) = (m.data for m in masks)
    return ut3.UT3Masks(padded([xn[0], xn[1], yn[0], zn[0], zn[1]], n), padded([xr[0], xr[1], yr[0], yr[1], zr[1], zr[2]], r))


def assert_same_masks(actual, expected):
    np.testing.assert_array_equal(actual.tucker_edge_mask, expected.tucker_edge_mask)
    np.testing.assert_array_equal(actual.tt_edge_mask, expected.tt_edge_mask)


class TestSupercoresReverse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """T with its axes in the opposite order, the two legs among them, for each element of the stack."""
        for name, options in [*INPUTS.items(), ('one mode', dict(shape=(4,), stack=(2,)))]:
            x, masks = random_t3(self.rng, **{'shape': SHAPE, **options})
            y, y_masks = x.reverse(), ut3.UT3Masks(masks.tucker_edge_mask[::-1], masks.tt_edge_mask[::-1])
            self.assertEqual(y.shape, x.shape[::-1])
            for c in np.ndindex(*x.stack_shape):
                with self.subTest(name, element=c):
                    assert_close(open_dense(y, y_masks, c), np.transpose(open_dense(x, masks, c)))

    def test_orthogonality(self):
        """Left-orthogonal cores become right-orthogonal ones and conversely: orthogonal toward core i becomes orthogonal toward core d-1-i."""
        x, masks = random_orthogonal(self.rng, toward=1)
        assert_orthogonal_toward(x.reverse(), ut3.UT3Masks(masks.tucker_edge_mask[::-1], masks.tt_edge_mask[::-1]), 2)


class TestSupercoresSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The tensor of the cores at the sites of the piece, the cut bonds its open legs, for each element of the stack. The padded widths stay."""
        for name, options in INPUTS.items():
            x, masks = random_t3(self.rng, SHAPE, **options)
            for start, stop, first, last in SLICES:
                y = x.segment(start, stop)
                y_masks = ut3.UT3Masks(masks.tucker_edge_mask[first:last], masks.tt_edge_mask[first:last + 1])
                self.assertEqual(y.shape, SHAPE[first:last])
                self.assertEqual((y.N, y.n, y.r), (x.N, x.n, x.r))
                for c in np.ndindex(*x.stack_shape):
                    with self.subTest(name, start=start, stop=stop, element=c):
                        tucker_cores, tt_cores = real_blocks(x, masks, c)
                        assert_close(open_dense(y, y_masks, c), chain(tucker_cores[first:last], tt_cores[first:last]))

    def test_orthogonality(self):
        """A piece of a right-orthogonal chain is right-orthogonal, and one of a left-orthogonal chain is left-orthogonal."""
        for toward, piece_toward in [(0, 0), (3, 1)]:
            with self.subTest(toward=toward):
                x, masks = random_orthogonal(self.rng, toward)
                piece_masks = ut3.UT3Masks(masks.tucker_edge_mask[1:3], masks.tt_edge_mask[1:4])
                assert_orthogonal_toward(x.segment(1, 3), piece_masks, piece_toward)

    def test_refuses_a_piece_without_a_site(self):
        x, _ = random_t3(self.rng, SHAPE)
        for start, stop in NO_SITES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'UT3Supercores.segment: .*start.*stop'):
                x.segment(start, stop)


class TestSupercoresConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The tensors of the pieces, contracted over the legs where they meet, for each element of the stack: for pieces stored at one set of widths, and for
        pieces of different widths that are widened first."""
        for name, options in [*INPUTS.items(), ('widened first', dict(stack=(2,), widths=OWN_WIDTHS))]:
            xs, masks = fitting_pieces(self.rng, **options)
            y, y_masks = ut3.UT3Supercores.concatenate([x.widened(n=5, r=6, N=8) for x in xs] if 'widths' in options else xs), joined(masks)
            self.assertEqual(y.shape, (4, 5, 3, 6, 2))
            self.assertEqual((y.N, y.n, y.r), (8, 5, 6))
            for c in np.ndindex(*y.stack_shape):
                with self.subTest(name, element=c):
                    X, Y, Z = (open_dense(x, m, c) for x, m in zip(xs, masks))
                    assert_close(open_dense(y, y_masks, c), np.einsum('aijb,bkc,clme->aijklme', X, Y, Z))

    def test_one_piece(self):
        """One piece is the whole chain."""
        x, masks = random_t3(self.rng)
        y = ut3.UT3Supercores.concatenate([x])
        assert_close(open_dense(y, masks, ()), open_dense(x, masks, ()))

    def test_refuses_what_does_not_fit(self):
        """No piece, two stacks, and a piece that is not a UT3Supercores."""
        x, masks = random_t3(self.rng)
        y, _ = random_t3(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 'concatenate'):
            ut3.UT3Supercores.concatenate([])
        with self.assertRaisesRegex(ValueError, 'UT3Supercores.concatenate.*stack'):
            ut3.UT3Supercores.concatenate([x, y])
        with self.assertRaisesRegex(TypeError, 'concatenate'):
            ut3.UT3Supercores.concatenate([x, masks])

    def test_refuses_different_widths(self):
        """A piece that is wider in one of n, r and N alone: that width is named."""
        x, _ = random_t3(self.rng, n=4, r=5, N=7)
        for name, width in [('n', 5), ('r', 6), ('N', 8)]:
            y, _ = random_t3(self.rng, **{**dict(n=4, r=5, N=7), name: width})
            for pieces in ([x, y], [y, x]):
                with self.subTest(name), self.assertRaisesRegex(ValueError, r'UT3Supercores.concatenate.*\b%s = .*widened' % name):
                    ut3.UT3Supercores.concatenate(pieces)

    def test_refuses_pieces_that_are_not_a_flat_sequence(self):
        """A nested tuple of pieces, a generator, and a piece by itself."""
        (x, y, _), _ = fitting_pieces(self.rng)
        for name, pieces in [('nested', ((x,), y)), ('generator', (piece for piece in (x, y))), ('one piece', x)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'UT3Supercores.concatenate'):
                ut3.UT3Supercores.concatenate(pieces)


class TestMasksReverse(unittest.TestCase):
    def test_definition(self):
        """The Tucker edge of mode i is that of mode d-1-i, and bond i is bond d-i: the two legs change places."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), ())]:
            _, masks = random_t3(np.random.default_rng(3), shape, stack)
            d = len(shape)
            with self.subTest(d=d, stack=stack):
                expected = ut3.UT3Masks(masks.tucker_edge_mask[[d - 1 - i for i in range(d)]], masks.tt_edge_mask[[d - i for i in range(d + 1)]])
                assert_same_masks(masks.reverse(), expected)


class TestMasksSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The Tucker edges start, ..., stop - 1 and the bonds start, ..., stop, one more, with their slots as they were."""
        for stack in [(), (2, 3)]:
            _, masks = random_t3(self.rng, SHAPE, stack)
            for start, stop, first, last in SLICES:
                with self.subTest(stack=stack, start=start, stop=stop):
                    expected = ut3.UT3Masks(masks.tucker_edge_mask[first:last], masks.tt_edge_mask[first:last + 1])
                    assert_same_masks(masks.segment(start, stop), expected)

    def test_refuses_a_piece_without_a_site(self):
        _, masks = random_t3(self.rng, SHAPE)
        for start, stop in NO_SITES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'UT3Masks.segment: .*start.*stop'):
                masks.segment(start, stop)


class TestMasksConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The edges of the pieces in order, the bond where two pieces meet once: for pieces stored at one set of widths, and for pieces of different widths that
        are widened first."""
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('legs without a real slot', dict(seam_rank=0)),
                              ('widened first', dict(stack=(2,), widths=OWN_WIDTHS))]:
            _, masks = fitting_pieces(self.rng, **options)
            with self.subTest(name):
                assert_same_masks(ut3.UT3Masks.concatenate([m.widened(n=5, r=6) for m in masks] if 'widths' in options else masks), joined(masks))

    def test_one_piece(self):
        """One piece is the whole chain."""
        _, masks = random_t3(self.rng)
        assert_same_masks(ut3.UT3Masks.concatenate([masks]), masks)

    def test_refuses_legs_with_different_real_slots(self):
        """Slot k of one leg is joined with slot k of the other. So two legs do not fit if as many slots are real but others, if one has more, or if a slot is
        real that the other did not store before it was widened; at either bond where pieces meet, and in the second of two stack elements alone."""
        def masks(*legs, r):
            return random_t3(self.rng, (4, 5), (2,), r=r, legs=legs)[1]
        leg = np.array([[1, 1, 0, 0], [1, 0, 1, 0]], dtype=bool)
        x, y, z = (m.widened(r=6) for m in (masks(2, leg, r=4), masks(leg, leg, r=4), masks(leg, 3, r=4)))
        for name, slots in [('other slots', [0, 1, 1, 0, 0, 0]), ('more slots', [1, 1, 1, 0, 0, 0]),
                            ('a slot that was not stored', [1, 0, 1, 0, 0, 1])]:
            wrong = np.array([[1, 1, 0, 0, 0, 0], slots], dtype=bool)
            for bond, pieces in [(2, [masks(2, wrong, r=6), y, z]), (4, [x, y, masks(wrong, 3, r=6)])]:
                with self.subTest(name, bond=bond), self.assertRaisesRegex(ValueError, 'UT3Masks.concatenate, at bond %d' % bond):
                    ut3.UT3Masks.concatenate(pieces)

    def test_refuses_what_does_not_fit(self):
        """No piece, two stacks although the legs that meet are equal in every element, and a piece that is not a UT3Masks."""
        x, masks = random_t3(self.rng)
        _, stacked = random_t3(self.rng, stack=(2,), legs=(masks.tt_edge_mask[-1], 3))
        with self.assertRaisesRegex(ValueError, 'concatenate'):
            ut3.UT3Masks.concatenate([])
        with self.assertRaisesRegex(ValueError, 'UT3Masks.concatenate.*stack'):
            ut3.UT3Masks.concatenate([masks, stacked])
        with self.assertRaisesRegex(TypeError, 'concatenate'):
            ut3.UT3Masks.concatenate([masks, x])

    def test_refuses_different_widths(self):
        """A piece that is wider in n or in r alone, although the legs that meet have the same real slots: that width is named."""
        _, masks = random_t3(self.rng, n=4, r=5)
        for name, width in [('n', 5), ('r', 6)]:
            _, other = random_t3(self.rng, legs=(masks.tt_edge_mask[-1], 3), **{**dict(n=4, r=5), name: width})
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'UT3Masks.concatenate.*\b%s = .*widened' % name):
                ut3.UT3Masks.concatenate([masks, other])

    def test_refuses_pieces_that_are_not_a_flat_sequence(self):
        """A nested tuple of pieces, a generator, and a piece by itself."""
        _, (x, y, _) = fitting_pieces(self.rng)
        for name, pieces in [('nested', ((x,), y)), ('generator', (piece for piece in (x, y))), ('one piece', x)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'UT3Masks.concatenate'):
                ut3.UT3Masks.concatenate(pieces)


if __name__ == '__main__':
    unittest.main()
