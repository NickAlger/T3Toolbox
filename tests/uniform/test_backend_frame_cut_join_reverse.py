# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform frame, and the coordinates of vectors at one: reversed, a piece cut out, and pieces joined, on raw arrays.

A frame is a list of modes, each with four cores ``D_i, U_i, L_i, R_i``, and coordinates add two, ``V_i, H_i``. On them:

- reversing puts the modes in the opposite order and exchanges the two bonds of each TT core. A left chain read backwards is a right one, so the new ``L``
  comes from ``R``, and the new ``R`` from ``L``;
- a piece keeps the modes ``start, ..., stop - 1``;
- joining puts the modes of the pieces one after the other.

What that means for the tensor of a vector is tested in ``test_frame_cut_join_reverse.py``.

The functions of the supercores take no masks, and every slot stays in its place on its edge: a caller who knows the real slots finds them there again. So
the inputs here have masks, and a result is read through those masks, put in order in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_masking import ufv_concatenate_masks, ufv_frame_reverse_masks, ufv_segment_masks, ufv_widened_masks
from t3toolbox.backend.algebra.ufv_operations import ufv_concatenate, ufv_coordinates_reverse, ufv_frame_reverse, ufv_segment, ufv_widened
from t3toolbox.backend.algebra.utv_operations import utv_concatenate, utv_segment, utv_widened
from _uniform_reference import assert_close, coordinate_blocks, frame_blocks, random_frame, random_masks, random_tangent

SHAPE = (4, 5, 6, 3)

STACKS = [((), ()), ((), (4, 2)), ((2, 3), ()), ((2, 3), (4, 2))]               # C and K

FRAME_PIECES = [dict(), dict(stack=(2, 3)), dict(empty_bond=True), dict(stack=(2,), own_widths=True)]              # for fitting_pieces
PIECES = [(dict(), ()), (dict(), (4, 2)), (dict(stack=(2, 3)), ()), (dict(stack=(2, 3)), (4, 2)), (dict(empty_bond=True), ()),
          (dict(stack=(2,), own_widths=True), (3,))]                             # and K

SLICES = [  # start, stop, and the modes first <= i < last that they mean in a chain of four
    (None, None, 0, 4),
    (1, 3, 1, 3),
    (None, 2, 0, 2),
    (2, None, 2, 4),
    (-3, -1, 1, 3),
    (-9, 9, 0, 4),
    (3, 4, 3, 4),
]

NO_MODES = [(2, 2), (3, 1), (4, None), (None, 0)]


def frame_cores(arrays, shape, masks, c):
    """The four lists of cores ``D, U, L, R`` of the frame at place ``c`` of the stack ``C``, without their padding."""
    return frame_blocks(ut3.UT3FrameSupercores(*arrays, shape), masks, c)


def cores_at(v, masks, s):
    """The six lists of cores ``D, U, L, R, V, H`` at place ``s`` of the stack ``K + C`` of vectors, without their padding."""
    return (*frame_blocks(v.frame, masks, s[len(s) - len(v.frame.stack_shape):]), *coordinate_blocks(v, masks, s))


def assert_same_cores(actual, expected):
    """The same lists of cores, core by core."""
    assert [len(A) for A in actual] == [len(E) for E in expected]
    for A, E in zip(actual, expected):
        for a, e in zip(A, E):
            assert_close(a, e)


def assert_same_masks(actual, expected):
    assert len(actual) == len(expected.data)
    for a, e in zip(actual, expected.data):
        np.testing.assert_array_equal(a, e)


def turned(tt_cores):
    """TT cores in the opposite order, the two bonds of each exchanged."""
    return [np.transpose(G) for G in reversed(tt_cores)]


def reversed_masks(masks):
    mD, mU, mL, mR = masks.data
    return ut3.UT3FrameMasks(mD[::-1], mU[::-1], mR[::-1], mL[::-1])


def piece_masks(masks, first, last):
    mD, mU, mL, mR = masks.data
    return ut3.UT3FrameMasks(mD[first:last], mU[first:last], mL[first:last + 1], mR[first:last + 1])


WHOLE_SHAPE = (4, 5, 3, 6, 2)                       # of three pieces joined, with the modes 0, then 1 and 2, then 3 and 4
WIDTHS = dict(nD=6, nU=5, rL=6, rR=7)                # of its edges


def fitting_pieces(rng, stack=(), empty_bond=False, own_widths=False):
    """Three frames that fit end to end: ``(frames, their masks, the masks of the whole chain)``, at the widths ``WIDTHS``.

    The masks of the whole are drawn first, and a piece has its rows of them, so the two bonds where pieces meet, 1 and 3, are the same on both sides. The
    last slot is real on the edges that the middle piece does not share, and the last two are padding on every other. ``own_widths``: the first and the last
    piece are stored without those two. ``empty_bond``: left bond 1 has no real slot."""
    def edges(count, width, of_the_middle):
        rows = np.concatenate([random_masks(rng, count, stack, width), np.zeros((count,) + stack + (2,), dtype=bool)], axis=-1)
        rows[of_the_middle, ..., -1] = True
        return rows
    mD, mU, mL, mR = edges(5, 4, [1, 2]), edges(5, 3, [1, 2]), edges(6, 4, [2]), edges(6, 5, [2])
    if empty_bond:
        mL[1] = False
    whole = ut3.UT3FrameMasks(mD, mU, mL, mR)
    x_masks, y_masks, z_masks = piece_masks(whole, 0, 1), piece_masks(whole, 1, 3), piece_masks(whole, 3, 5)
    if own_widths:
        x_masks, z_masks = (ut3.UT3FrameMasks(*(m[..., :-2] for m in masks.data)) for masks in (x_masks, z_masks))
    x, y, z = (random_frame(rng, WHOLE_SHAPE[first:last], N=N if own_widths else 8, masks=masks)[0]
               for first, last, N, masks in [(0, 1, 5, x_masks), (1, 3, 8, y_masks), (3, 5, 7, z_masks)])
    return [x, y, z], [x_masks, y_masks, z_masks], whole


def one_wider(rng, K=(), cls=ut3.UT3TangentSupercores):
    """For each width of a frame, its name and two pieces of a chain that differ in that width alone: ``(name, vectors, masks)``. The bonds where they meet have
    the same real slots."""
    base = dict(nD=4, nU=3, rL=5, rR=6)
    _, whole = random_frame(rng, WHOLE_SHAPE, **base)
    for k, name in enumerate([*base, 'N']):
        rows = [m.copy() for m in piece_masks(whole, 2, 5).data]
        if name != 'N':
            rows[k] = np.pad(rows[k], [(0, 0)] * (rows[k].ndim - 1) + [(0, 1)])
        masks = [piece_masks(whole, 0, 2), ut3.UT3FrameMasks(*rows)]
        frames = [random_frame(rng, WHOLE_SHAPE[:2], N=7, masks=masks[0])[0], random_frame(rng, WHOLE_SHAPE[2:], N=8 if name == 'N' else 7, masks=masks[1])[0]]
        yield name, [random_tangent(rng, f, m, K, cls=cls) for f, m in zip(frames, masks)], masks


# --------------------------------------------------------------------------------------------------
# ufv_operations
# --------------------------------------------------------------------------------------------------
class TestUfvFrameReverse(unittest.TestCase):
    def test_definition(self):
        """The modes in the opposite order, the bonds of each TT core exchanged, and the left cores in place of the right ones and conversely."""
        rng = np.random.default_rng(0)
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), (2,))]:
            frame, masks = random_frame(rng, shape, stack)
            back = ufv_frame_reverse(frame.supercores)
            for c in np.ndindex(*stack):
                with self.subTest(d=len(shape), element=c):
                    D, U, L, R = frame_blocks(frame, masks, c)
                    assert_same_cores(frame_cores(back, shape[::-1], reversed_masks(masks), c), (D[::-1], turned(U), turned(R), turned(L)))


class TestUfvCoordinatesReverse(unittest.TestCase):
    def test_definition(self):
        """V in the opposite order, and H too, with the two bonds of each core exchanged. They are read at a frame that has the reversed masks."""
        rng = np.random.default_rng(1)
        for shape, (C, K) in [(SHAPE, stacks) for stacks in STACKS] + [((4,), STACKS[-1])]:
            frame, masks = random_frame(rng, shape, C)
            v = random_tangent(rng, frame, masks, K)
            back = ufv_coordinates_reverse(v.coordinates)
            other, other_masks = random_frame(rng, shape[::-1], N=frame.N, masks=reversed_masks(masks))
            for s in np.ndindex(*K + C):
                with self.subTest(d=len(shape), element=s):
                    V, H = coordinate_blocks(v, masks, s)
                    assert_same_cores(coordinate_blocks(ut3.UT3TangentSupercores(other, back), other_masks, s), (V[::-1], turned(H)))


class TestUfvSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The cores of the modes of the piece. The padded widths stay."""
        for stack in ((), (2, 3)):
            frame, masks = random_frame(self.rng, SHAPE, stack)
            for start, stop, first, last in SLICES:
                piece = ufv_segment(frame.supercores, start, stop)
                self.assertEqual([A.shape[1:] for A in piece], [A.shape[1:] for A in frame.supercores])
                for c in np.ndindex(*stack):
                    with self.subTest(start=start, stop=stop, element=c):
                        assert_same_cores(frame_cores(piece, SHAPE[first:last], piece_masks(masks, first, last), c),
                                          [A[first:last] for A in frame_blocks(frame, masks, c)])

    def test_refuses_a_piece_without_a_mode(self):
        frame, _ = random_frame(self.rng, SHAPE)
        for start, stop in NO_MODES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'ufv_segment: .*start.*stop'):
                ufv_segment(frame.supercores, start, stop)


class TestUfvConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The cores of the pieces, one piece after the other: for pieces stored at one set of widths, and for pieces of different widths that are widened
        first."""
        for options in FRAME_PIECES:
            frames, masks, whole_masks = fitting_pieces(self.rng, **options)
            whole = ufv_concatenate([ufv_widened(f.supercores, **WIDTHS, N=8) if 'own_widths' in options else f.supercores for f in frames])
            self.assertEqual([A.shape[1:] for A in whole], [A.shape[1:] for A in frames[1].supercores])
            for c in np.ndindex(*frames[1].stack_shape):
                with self.subTest(**options, element=c):
                    x, y, z = (frame_blocks(f, m, c) for f, m in zip(frames, masks))
                    assert_same_cores(frame_cores(whole, WHOLE_SHAPE, whole_masks, c), [X + Y + Z for X, Y, Z in zip(x, y, z)])

    def test_one_piece(self):
        """One piece is the whole chain."""
        frame, masks = random_frame(self.rng)
        assert_same_cores(frame_cores(ufv_concatenate([frame.supercores]), frame.shape, masks, ()), frame_blocks(frame, masks))

    def test_refuses_what_does_not_fit(self):
        """No piece, and two stacks."""
        frame, _ = random_frame(self.rng)
        other, _ = random_frame(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 'ufv_concatenate'):
            ufv_concatenate([])
        with self.assertRaisesRegex(ValueError, 'ufv_concatenate.*stack'):
            ufv_concatenate([frame.supercores, other.supercores])

    def test_refuses_different_widths(self):
        """A piece that is wider in one of the five widths alone: that width is named."""
        for name, (v, w), _ in one_wider(self.rng):
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'ufv_concatenate.*\b%s = .*ufv_widened' % name):
                ufv_concatenate([v.frame.supercores, w.frame.supercores])


# --------------------------------------------------------------------------------------------------
# utv_operations
# --------------------------------------------------------------------------------------------------
class TestUtvSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The cores of the frame, and V and H, at the modes of the piece."""
        for C, K in STACKS:
            frame, masks = random_frame(self.rng, SHAPE, C)
            v = random_tangent(self.rng, frame, masks, K)
            for start, stop, first, last in SLICES:
                arrays, coordinates = utv_segment(frame.supercores, v.coordinates, start, stop)
                piece = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*arrays, SHAPE[first:last]), coordinates)
                for s in np.ndindex(*K + C):
                    with self.subTest(start=start, stop=stop, element=s):
                        assert_same_cores(cores_at(piece, piece_masks(masks, first, last), s), [A[first:last] for A in cores_at(v, masks, s)])

    def test_refuses_a_piece_without_a_mode(self):
        frame, masks = random_frame(self.rng, SHAPE)
        v = random_tangent(self.rng, frame, masks)
        for start, stop in NO_MODES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'utv_segment: .*start.*stop'):
                utv_segment(frame.supercores, v.coordinates, start, stop)


class TestUtvConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The cores of the frames, and the V and H, of the pieces, one piece after the other: for pieces stored at one set of widths, and for pieces of different
        widths that are widened first."""
        for options, K in PIECES:
            frames, masks, whole_masks = fitting_pieces(self.rng, **options)
            pieces = [random_tangent(self.rng, f, m, K) for f, m in zip(frames, masks)]
            arrays, coordinates = utv_concatenate([utv_widened(v.frame.supercores, v.coordinates, **WIDTHS, N=8) if 'own_widths' in options
                                                   else (v.frame.supercores, v.coordinates) for v in pieces])
            whole = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*arrays, WHOLE_SHAPE), coordinates)
            for s in np.ndindex(*whole.stack_shape):
                with self.subTest(**options, element=s):
                    x, y, z = (cores_at(v, m, s) for v, m in zip(pieces, masks))
                    assert_same_cores(cores_at(whole, whole_masks, s), [X + Y + Z for X, Y, Z in zip(x, y, z)])

    def test_one_piece(self):
        """One piece is the whole chain."""
        frame, masks = random_frame(self.rng)
        v = random_tangent(self.rng, frame, masks)
        arrays, coordinates = utv_concatenate([(frame.supercores, v.coordinates)])
        whole = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*arrays, frame.shape), coordinates)
        assert_same_cores(cores_at(whole, masks, ()), cores_at(v, masks, ()))

    def test_refuses_coordinates_that_do_not_fit_their_frame(self):
        """In the second piece, one axis of V or of H has one entry more than the frame says: the modes, a bond, or an edge."""
        frame, masks = random_frame(self.rng)
        v = random_tangent(self.rng, frame, masks)
        for which, name, axes in [(0, 'V', (0, 1, 2)), (1, 'H', (0, 1, 2, 3))]:
            for axis in axes:
                wrong = list(v.coordinates)
                wrong[which] = np.concatenate([wrong[which], np.take(wrong[which], [0], axis)], axis)
                with self.subTest(name, axis=axis), self.assertRaisesRegex(ValueError, r'coordinates.*\b%s\b' % name):
                    utv_concatenate([(frame.supercores, v.coordinates), (frame.supercores, tuple(wrong))])

    def test_refuses_what_does_not_fit(self):
        """No piece; two stacks C; two stacks K at frames of one stack; and one K + C that is made of two different K and C."""
        def piece(C, K):
            frame, masks = random_frame(self.rng, stack=C)
            return frame.supercores, random_tangent(self.rng, frame, masks, K).coordinates
        with self.assertRaisesRegex(ValueError, 'utv_concatenate'):
            utv_concatenate([])
        for name, x, y in [('C', piece((), ()), piece((2,), ())), ('K', piece((), (2,)), piece((), (3,))), ('K and C', piece((), (2,)), piece((2,), ()))]:
            with self.subTest(differ=name), self.assertRaisesRegex(ValueError, 'concatenate.*stack'):
                utv_concatenate([x, y])

    def test_refuses_different_widths(self):
        """A piece at a frame that is wider in one of the five widths alone: that width is named."""
        for name, pieces, _ in one_wider(self.rng, (2,)):
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'utv_concatenate.*\b%s = .*utv_widened' % name):
                utv_concatenate([(v.frame.supercores, v.coordinates) for v in pieces])


# --------------------------------------------------------------------------------------------------
# ufv_masking
# --------------------------------------------------------------------------------------------------
class TestUfvFrameReverseMasks(unittest.TestCase):
    def test_definition(self):
        """The down and up edges of mode i are those of mode d-1-i. Left bond i is right bond d-i, and conversely."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), ())]:
            masks = random_frame(np.random.default_rng(6), shape, stack)[1].data
            mD, mU, mL, mR = masks
            d = len(shape)
            modes, bonds = [d - 1 - i for i in range(d)], [d - i for i in range(d + 1)]
            with self.subTest(d=d, stack=stack):
                assert_same_masks(ufv_frame_reverse_masks(masks), ut3.UT3FrameMasks(mD[modes], mU[modes], mR[bonds], mL[bonds]))


class TestUfvSegmentMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """The down and up edges start, ..., stop - 1, and the left and right bonds start, ..., stop, one more."""
        for stack in ((), (2, 3)):
            _, masks = random_frame(self.rng, SHAPE, stack)
            for start, stop, first, last in SLICES:
                with self.subTest(stack=stack, start=start, stop=stop):
                    assert_same_masks(ufv_segment_masks(masks.data, start, stop), piece_masks(masks, first, last))

    def test_refuses_a_piece_without_a_mode(self):
        _, masks = random_frame(self.rng, SHAPE)
        for start, stop in NO_MODES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'ufv_segment_masks: .*start.*stop'):
                ufv_segment_masks(masks.data, start, stop)


class TestUfvConcatenateMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_definition(self):
        """The edges of the pieces in order, the left and the right bond where two pieces meet once: for pieces stored at one set of widths, and for pieces of
        different widths that are widened first."""
        for options in FRAME_PIECES:
            _, masks, whole_masks = fitting_pieces(self.rng, **options)
            with self.subTest(**options):
                pieces = [ufv_widened_masks(m.data, **WIDTHS) if 'own_widths' in options else m.data for m in masks]
                assert_same_masks(ufv_concatenate_masks(pieces), whole_masks)

    def test_one_piece(self):
        """One piece is the whole chain."""
        _, masks = random_frame(self.rng)
        assert_same_masks(ufv_concatenate_masks([masks.data]), masks)

    def test_refuses_bonds_with_different_real_slots(self):
        """Where two pieces meet, slot k is joined with slot k, on the left bond and on the right one. So they do not fit if as many slots are real but others, if
        one has more, or if a slot is real that the other did not store before it was widened: on either bond, where either pair of pieces meets, in the second of two stack elements
        alone."""
        changes = {
            'other slots':           lambda slots: np.roll(slots, 1),
            'one more slot':         lambda slots: slots | (np.arange(slots.size) == np.argmin(slots)),
            'a slot that was not stored': lambda slots: slots | (np.arange(slots.size) == slots.size - 1),
        }
        x, y, z = (ufv_widened_masks(m.data, **WIDTHS) for m in fitting_pieces(self.rng, (2,), own_widths=True)[1])
        for name, change in changes.items():
            for family, side in [(2, 'left'), (3, 'right')]:
                for end in (0, -1):
                    wrong = [m.copy() for m in y]
                    wrong[family][end, 1] = change(wrong[family][end, 1])
                    with self.subTest(name, side=side, end=end), self.assertRaisesRegex(ValueError, side):
                        ufv_concatenate_masks([x, tuple(wrong), z])

    def test_refuses_what_does_not_fit(self):
        """No piece, and two stacks although the bonds that meet are equal in every element."""
        _, masks = random_frame(self.rng)
        twice = ut3.UT3FrameMasks(*(np.stack([m, m], axis=1) for m in masks.data))
        with self.assertRaisesRegex(ValueError, 'ufv_concatenate_masks'):
            ufv_concatenate_masks([])
        with self.assertRaisesRegex(ValueError, 'ufv_concatenate_masks.*stack'):
            ufv_concatenate_masks([piece_masks(masks, 0, 1).data, piece_masks(twice, 1, 3).data])

    def test_refuses_different_widths(self):
        """A piece that is wider in one of the four widths alone, although the bonds that meet have the same real slots: that width is named."""
        for name, _, masks in one_wider(self.rng):
            if name != 'N':                                                     # the modes have no mask
                with self.subTest(name), self.assertRaisesRegex(ValueError, r'ufv_concatenate_masks.*\b%s = .*ufv_widened_masks' % name):
                    ufv_concatenate_masks([m.data for m in masks])


if __name__ == '__main__':
    unittest.main()
