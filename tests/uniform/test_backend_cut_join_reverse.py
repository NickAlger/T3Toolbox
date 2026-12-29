# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform T3 reversed, a piece cut out of it, and pieces joined, on raw arrays.

``T`` is the tensor of one stack element with both boundary legs open, ``(left leg, N_0, ..., N_{d-1}, right leg)``. Reversing transposes ``T``, a piece
is the ``T`` of its own cores, and joining contracts each ``T`` with the next over the legs where they meet.

The functions of the supercores take no masks, and every slot stays in its place on its edge: a caller who knows the real slots finds them there again. So
the inputs here have masks, and a result is read through those masks, put in order in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ut3_masking import ut3_concatenate_masks, ut3_reverse_masks, ut3_segment_masks
from t3toolbox.backend.algebra.ut3_operations import ut3_concatenate, ut3_reverse, ut3_segment
from _uniform_reference import assert_close, chain, dense_element, orthogonal_t3, random_t3, real_blocks

SHAPE = (4, 5, 6, 3)

INPUTS = {
    'no stack':         dict(),
    'two stack axes':   dict(stack=(2, 3)),
    'single precision': dict(dtype=np.float32),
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


def open_dense(cores, shape, masks, c):
    return dense_element(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks), c, 'open', 'open')


def assert_orthogonal_toward(cores, shape, masks, toward):
    """The Tucker cores have orthonormal rows; the TT cores before ``toward`` are left-orthogonal, and those after it right-orthogonal."""
    tucker_cores, tt_cores = real_blocks(ut3.UT3Supercores(*cores, shape), ut3.UT3Masks(*masks))
    for B in tucker_cores:
        assert_close(B @ B.T, np.eye(B.shape[0]))
    for G in tt_cores[:toward]:
        assert_close(np.einsum('anb,anc->bc', G, G), np.eye(G.shape[2]))
    for G in tt_cores[toward + 1:]:
        assert_close(np.einsum('anb,cnb->ac', G, G), np.eye(G.shape[0]))


def random_orthogonal(rng, toward):
    """``(cores, masks)`` of a T3 of shape ``SHAPE``."""
    x, masks = random_t3(rng, SHAPE, r=6, tucker_ranks=[2, 3, 3, 2], tt_ranks=[2, 3, 4, 3, 2])
    return orthogonal_t3(x, masks, toward).supercores, masks.data


def fitting_pieces(rng, stack=(), seam_rank=None, dtype=np.float64):
    """Three pieces ``(xs, masks)`` of 2, 1 and 2 modes and of one ``N``, ``n`` and ``r``, whose legs have the same real slots where they meet: as many as
    ``seam_rank``, or 1 to 4 at random."""
    left, right = rng.integers(1, 5, (2,) + stack) if seam_rank is None else (seam_rank, seam_rank)
    x, x_masks = random_t3(rng, (4, 5), stack, N=7, legs=(2, left), dtype=dtype)
    z, z_masks = random_t3(rng, (6, 2), stack, N=7, legs=(right, 3), dtype=dtype)
    y, y_masks = random_t3(rng, (3,), stack, N=7, legs=(x_masks.tt_edge_mask[-1], z_masks.tt_edge_mask[0]), dtype=dtype)
    return [x, y, z], [x_masks.data, y_masks.data, z_masks.data]


def joined(masks):
    """The masks of the chain of the three pieces, edge by edge."""
    (xn, xr), (yn, yr), (zn, zr) = masks
    return np.stack([xn[0], xn[1], yn[0], zn[0], zn[1]]), np.stack([xr[0], xr[1], yr[0], yr[1], zr[1], zr[2]])


def assert_same_masks(actual, expected):
    for a, b in zip(actual, expected):
        np.testing.assert_array_equal(a, b)


class TestUt3Reverse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """T with its axes in the opposite order, the two legs among them, for each element of the stack."""
        for name, options in [*INPUTS.items(), ('one mode', dict(shape=(4,), stack=(2,)))]:
            x, masks = random_t3(self.rng, **{'shape': SHAPE, **options})
            y, y_masks = ut3_reverse(x.supercores), (masks.tucker_edge_mask[::-1], masks.tt_edge_mask[::-1])
            self.assertEqual([A.dtype for A in y], [A.dtype for A in x.supercores])
            for c in np.ndindex(*x.stack_shape):
                with self.subTest(name, element=c):
                    assert_close(open_dense(y, x.shape[::-1], y_masks, c), np.transpose(open_dense(x.supercores, x.shape, masks.data, c)))

    def test_orthogonality(self):
        """Left-orthogonal cores become right-orthogonal ones and conversely: orthogonal toward core i becomes orthogonal toward core d-1-i."""
        cores, (mn, mr) = random_orthogonal(self.rng, toward=1)
        assert_orthogonal_toward(ut3_reverse(cores), SHAPE[::-1], (mn[::-1], mr[::-1]), 2)


class TestUt3Segment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The tensor of the cores at the sites of the piece, the cut bonds its open legs, for each element of the stack. The padded widths stay."""
        for name, options in INPUTS.items():
            x, masks = random_t3(self.rng, SHAPE, **options)
            for start, stop, first, last in SLICES:
                y = ut3_segment(x.supercores, start, stop)
                y_masks = masks.tucker_edge_mask[first:last], masks.tt_edge_mask[first:last + 1]
                self.assertEqual(y[0].shape[1:], x.tucker_supercore.shape[1:])
                self.assertEqual([A.dtype for A in y], [A.dtype for A in x.supercores])
                for c in np.ndindex(*x.stack_shape):
                    with self.subTest(name, start=start, stop=stop, element=c):
                        tucker_cores, tt_cores = real_blocks(x, masks, c)
                        assert_close(open_dense(y, SHAPE[first:last], y_masks, c), chain(tucker_cores[first:last], tt_cores[first:last]))

    def test_orthogonality(self):
        """A piece of a right-orthogonal chain is right-orthogonal, and one of a left-orthogonal chain is left-orthogonal."""
        for toward, piece_toward in [(0, 0), (3, 1)]:
            with self.subTest(toward=toward):
                cores, (mn, mr) = random_orthogonal(self.rng, toward)
                assert_orthogonal_toward(ut3_segment(cores, 1, 3), SHAPE[1:3], (mn[1:3], mr[1:4]), piece_toward)

    def test_refuses_a_piece_without_a_site(self):
        x, _ = random_t3(self.rng, SHAPE)
        for start, stop in NO_SITES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'start.*stop'):
                ut3_segment(x.supercores, start, stop)


class TestUt3Concatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The tensors of the pieces, contracted over the legs where they meet, for each element of the stack."""
        for name, options in INPUTS.items():
            xs, masks = fitting_pieces(self.rng, **options)
            y = ut3_concatenate([x.supercores for x in xs])
            self.assertEqual([A.dtype for A in y], [A.dtype for A in xs[0].supercores])
            for c in np.ndindex(*xs[0].stack_shape):
                with self.subTest(name, element=c):
                    X, Y, Z = (open_dense(x.supercores, x.shape, m, c) for x, m in zip(xs, masks))
                    assert_close(open_dense(y, (4, 5, 3, 6, 2), joined(masks), c), np.einsum('aijb,bkc,clme->aijklme', X, Y, Z))

    def test_one_piece(self):
        """One piece is the whole chain."""
        x, masks = random_t3(self.rng)
        y = ut3_concatenate([x.supercores])
        assert_close(open_dense(y, x.shape, masks.data, ()), open_dense(x.supercores, x.shape, masks.data, ()))

    def test_refuses_what_does_not_fit(self):
        """No piece, two stacks, and pieces that differ in one of the widths N, n and r."""
        x, _ = random_t3(self.rng, N=7, n=4, r=5)
        with self.assertRaisesRegex(ValueError, 'ut3_concatenate'):
            ut3_concatenate([])
        for word, options in [('stack', dict(stack=(2,))), ('width', dict(N=8)), ('width', dict(n=5)), ('width', dict(r=6))]:
            y, _ = random_t3(self.rng, **{**dict(N=7, n=4, r=5), **options})
            with self.subTest(**options), self.assertRaisesRegex(ValueError, 'ut3_concatenate.*' + word):
                ut3_concatenate([x.supercores, y.supercores])


class TestUt3ReverseMasks(unittest.TestCase):
    def test_definition(self):
        """The Tucker edge of mode i is that of mode d-1-i, and bond i is bond d-i: the two legs change places."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), ())]:
            mn, mr = random_t3(np.random.default_rng(3), shape, stack)[1].data
            d = len(shape)
            with self.subTest(d=d, stack=stack):
                assert_same_masks(ut3_reverse_masks((mn, mr)), (mn[[d - 1 - i for i in range(d)]], mr[[d - i for i in range(d + 1)]]))


class TestUt3SegmentMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The Tucker edges start, ..., stop - 1 and the bonds start, ..., stop, one more, with their slots as they were."""
        for stack in [(), (2, 3)]:
            mn, mr = random_t3(self.rng, SHAPE, stack)[1].data
            for start, stop, first, last in SLICES:
                with self.subTest(stack=stack, start=start, stop=stop):
                    assert_same_masks(ut3_segment_masks((mn, mr), start, stop), (mn[first:last], mr[first:last + 1]))

    def test_refuses_a_piece_without_a_site(self):
        _, masks = random_t3(self.rng, SHAPE)
        for start, stop in NO_SITES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'start.*stop'):
                ut3_segment_masks(masks.data, start, stop)


class TestUt3ConcatenateMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The edges of the pieces in order; the bond where two pieces meet counts once."""
        for name, options in [('no stack', dict()), ('two stack axes', dict(stack=(2, 3))), ('legs without a real slot', dict(seam_rank=0))]:
            _, masks = fitting_pieces(self.rng, **options)
            with self.subTest(name):
                assert_same_masks(ut3_concatenate_masks(masks), joined(masks))

    def test_one_piece(self):
        """One piece is the whole chain."""
        _, masks = random_t3(self.rng)
        assert_same_masks(ut3_concatenate_masks([masks.data]), masks.data)

    def test_refuses_legs_with_different_real_slots(self):
        """Slot k of one leg is joined with slot k of the other, so two legs do not fit if as many slots are real but others, or if one has more; at either
        bond where pieces meet, and in the second of two stack elements alone."""
        def masks(*legs):
            return random_t3(self.rng, (4, 5), (2,), r=6, legs=legs)[1].data
        leg = np.array([[1, 1, 0, 0, 0, 0], [1, 0, 1, 0, 0, 0]], dtype=bool)
        x, y, z = masks(2, leg), masks(leg, leg), masks(leg, 3)
        for name, slots in [('other slots', [0, 1, 1, 0, 0, 0]), ('more slots', [1, 1, 1, 0, 0, 0])]:
            wrong = np.array([[1, 1, 0, 0, 0, 0], slots], dtype=bool)
            for bond, pieces in [(2, [masks(2, wrong), y, z]), (4, [x, y, masks(wrong, 3)])]:
                with self.subTest(name, bond=bond), self.assertRaisesRegex(ValueError, 'bond %d' % bond):
                    ut3_concatenate_masks(pieces)

    def test_refuses_what_does_not_fit(self):
        """No piece; and, although the legs that meet have the same real slots, two stacks and pieces that differ in the width n or r."""
        _, masks = random_t3(self.rng, n=4, r=5)
        with self.assertRaisesRegex(ValueError, 'ut3_concatenate_masks'):
            ut3_concatenate_masks([])
        for word, options in [('stack', dict(stack=(2,))), ('width', dict(n=5)), ('width', dict(r=6))]:
            _, other = random_t3(self.rng, legs=(masks.tt_edge_mask[-1], 3), **{**dict(n=4, r=5), **options})
            with self.subTest(**options), self.assertRaisesRegex(ValueError, 'ut3_concatenate_masks.*' + word):
                ut3_concatenate_masks([masks.data, other.data])


if __name__ == '__main__':
    unittest.main()
