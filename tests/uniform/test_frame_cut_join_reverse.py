# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform frame, and a point, vectors or covectors at one: reversed, a piece cut out, and pieces joined.

A frame is a list of modes, each with four cores ``D_i, U_i, L_i, R_i``, and what stands at a frame adds two, ``V_i, H_i``. On them:

- ``reverse`` puts the modes in the opposite order and exchanges the two bonds of each TT core. A left chain read backwards is a right one, so the new ``L``
  comes from ``R``, and the new ``R`` from ``L``;
- ``segment`` keeps the modes ``start, ..., stop - 1``;
- ``concatenate`` puts the modes of the pieces one after the other.

What that means for the tensor of a vector, with both boundary legs open, is a test of its own, for each of the three.

Each is a method of the arrays and one of the masks. In the tests of the arrays, the masks of the result are written out in numpy.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from _uniform_reference import (assert_close, chain, coordinate_blocks, dense_tangent_element, frame_blocks, random_frame, random_masks,
                                random_tangent)

SHAPE = (4, 5, 6, 3)
POINT, VECTOR, COVECTOR = AT_A_FRAME = (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)

STACKS = [((), ()), ((), (4, 2)), ((2, 3), ()), ((2, 3), (4, 2))]               # C and K; a point has no K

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


def widths(frame):
    return frame.N, frame.nD, frame.nU, frame.rL, frame.rR


def frame_index(p, s):
    """The place in the stack ``C`` of what stands at place ``s`` of ``K + C``."""
    return s[len(s) - len(p.frame.stack_shape):]


def cores_at(p, masks, s):
    """The six lists of cores ``D, U, L, R, V, H`` at place ``s`` of the stack of a point, vectors or covectors, without their padding."""
    return (*frame_blocks(p.frame, masks, frame_index(p, s)), *coordinate_blocks(p, masks, s))


def assert_same_cores(actual, expected):
    """The same lists of cores, core by core."""
    assert [len(A) for A in actual] == [len(E) for E in expected]
    for A, E in zip(actual, expected):
        for a, e in zip(A, E):
            assert_close(a, e)


def assert_same_masks(actual, expected):
    for a, e in zip(actual.data, expected.data):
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
# The frame
# --------------------------------------------------------------------------------------------------
class TestFrameReverse(unittest.TestCase):
    def test_definition(self):
        """The modes in the opposite order, the bonds of each TT core exchanged, and the left cores in place of the right ones and conversely."""
        rng = np.random.default_rng(0)
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), (2,))]:
            frame, masks = random_frame(rng, shape, stack)
            back = frame.reverse()
            self.assertEqual(back.shape, shape[::-1])
            self.assertEqual(widths(back), (frame.N, frame.nD, frame.nU, frame.rR, frame.rL))
            for c in np.ndindex(*stack):
                with self.subTest(d=len(shape), element=c):
                    D, U, L, R = frame_blocks(frame, masks, c)
                    assert_same_cores(frame_blocks(back, reversed_masks(masks), c), (D[::-1], turned(U), turned(R), turned(L)))


class TestFrameSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The cores of the modes of the piece. The padded widths stay."""
        for stack in ((), (2, 3)):
            frame, masks = random_frame(self.rng, SHAPE, stack)
            for start, stop, first, last in SLICES:
                piece = frame.segment(start, stop)
                self.assertEqual(piece.shape, SHAPE[first:last])
                self.assertEqual(widths(piece), widths(frame))
                for c in np.ndindex(*stack):
                    with self.subTest(start=start, stop=stop, element=c):
                        assert_same_cores(frame_blocks(piece, piece_masks(masks, first, last), c), [A[first:last] for A in frame_blocks(frame, masks, c)])

    def test_refuses_a_piece_without_a_mode(self):
        frame, _ = random_frame(self.rng, SHAPE)
        for start, stop in NO_MODES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'UT3FrameSupercores.segment: .*start.*stop'):
                frame.segment(start, stop)


class TestFrameConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """The cores of the pieces, one piece after the other: for pieces stored at one set of widths, and for pieces of different widths that are widened
        first."""
        for options in FRAME_PIECES:
            frames, masks, whole_masks = fitting_pieces(self.rng, **options)
            whole = ut3.UT3FrameSupercores.concatenate([f.widened(**WIDTHS, N=8) for f in frames] if 'own_widths' in options else frames)
            self.assertEqual(whole.shape, WHOLE_SHAPE)
            self.assertEqual(widths(whole), widths(frames[1]))
            for c in np.ndindex(*whole.stack_shape):
                with self.subTest(**options, element=c):
                    x, y, z = (frame_blocks(f, m, c) for f, m in zip(frames, masks))
                    assert_same_cores(frame_blocks(whole, whole_masks, c), [X + Y + Z for X, Y, Z in zip(x, y, z)])

    def test_one_piece(self):
        """One piece is the whole chain."""
        frame, masks = random_frame(self.rng)
        assert_same_cores(frame_blocks(ut3.UT3FrameSupercores.concatenate([frame]), masks), frame_blocks(frame, masks))

    def test_refuses_what_does_not_fit(self):
        """No piece, two stacks, and a piece that is not a frame's arrays."""
        frame, masks = random_frame(self.rng)
        other, _ = random_frame(self.rng, stack=(2,))
        with self.assertRaisesRegex(ValueError, 'concatenate'):
            ut3.UT3FrameSupercores.concatenate([])
        with self.assertRaisesRegex(ValueError, 'UT3FrameSupercores.concatenate.*stack'):
            ut3.UT3FrameSupercores.concatenate([frame, other])
        with self.assertRaisesRegex(TypeError, 'concatenate'):
            ut3.UT3FrameSupercores.concatenate([frame, masks])

    def test_refuses_different_widths(self):
        """A piece that is wider in one of the five widths alone: that width is named."""
        for name, (v, w), _ in one_wider(self.rng):
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'UT3FrameSupercores.concatenate.*\b%s = .*widened' % name):
                ut3.UT3FrameSupercores.concatenate([v.frame, w.frame])

    def test_refuses_pieces_that_are_not_a_flat_sequence(self):
        """A nested tuple of pieces, a generator, and a piece by itself."""
        (x, y, _), _, _ = fitting_pieces(self.rng)
        for name, pieces in [('nested', ((x,), y)), ('generator', (piece for piece in (x, y))), ('one piece', x)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'UT3FrameSupercores.concatenate'):
                ut3.UT3FrameSupercores.concatenate(pieces)


# --------------------------------------------------------------------------------------------------
# The masks
# --------------------------------------------------------------------------------------------------
class TestMasksReverse(unittest.TestCase):
    def test_definition(self):
        """The down and up edges of mode i are those of mode d-1-i. Left bond i is right bond d-i, and conversely."""
        for shape, stack in [(SHAPE, ()), (SHAPE, (2, 3)), ((4,), ())]:
            _, masks = random_frame(np.random.default_rng(3), shape, stack)
            d = len(shape)
            modes, bonds = [d - 1 - i for i in range(d)], [d - i for i in range(d + 1)]
            with self.subTest(d=d, stack=stack):
                assert_same_masks(masks.reverse(), ut3.UT3FrameMasks(masks.down_mask[modes], masks.up_mask[modes],
                                                                     masks.frame_right_mask[bonds], masks.frame_left_mask[bonds]))


class TestMasksSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The down and up edges start, ..., stop - 1, and the left and right bonds start, ..., stop, one more."""
        for stack in ((), (2, 3)):
            _, masks = random_frame(self.rng, SHAPE, stack)
            for start, stop, first, last in SLICES:
                with self.subTest(stack=stack, start=start, stop=stop):
                    assert_same_masks(masks.segment(start, stop), piece_masks(masks, first, last))

    def test_refuses_a_piece_without_a_mode(self):
        _, masks = random_frame(self.rng, SHAPE)
        for start, stop in NO_MODES:
            with self.subTest(start=start, stop=stop), self.assertRaisesRegex(ValueError, 'UT3FrameMasks.segment: .*start.*stop'):
                masks.segment(start, stop)


class TestMasksConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The edges of the pieces in order, the left and the right bond where two pieces meet once: for pieces stored at one set of widths, and for pieces of
        different widths that are widened first."""
        for options in FRAME_PIECES:
            _, masks, whole_masks = fitting_pieces(self.rng, **options)
            with self.subTest(**options):
                assert_same_masks(ut3.UT3FrameMasks.concatenate([m.widened(**WIDTHS) for m in masks] if 'own_widths' in options else masks), whole_masks)

    def test_one_piece(self):
        """One piece is the whole chain."""
        _, masks = random_frame(self.rng)
        assert_same_masks(ut3.UT3FrameMasks.concatenate([masks]), masks)

    def test_refuses_bonds_with_different_real_slots(self):
        """Where two pieces meet, slot k is joined with slot k, on the left bond and on the right one. So they do not fit if as many slots are real but others, if
        one has more, or if a slot is real that the other did not store before it was widened: on either bond, where either pair of pieces meets, in the second of two stack elements
        alone."""
        changes = {
            'other slots':           lambda slots: np.roll(slots, 1),
            'one more slot':         lambda slots: slots | (np.arange(slots.size) == np.argmin(slots)),
            'a slot that was not stored': lambda slots: slots | (np.arange(slots.size) == slots.size - 1),
        }
        x, y, z = (m.widened(**WIDTHS) for m in fitting_pieces(self.rng, (2,), own_widths=True)[1])
        for name, change in changes.items():
            for side in ('left', 'right'):
                for end in (0, -1):
                    bonds = {'left': y.frame_left_mask.copy(), 'right': y.frame_right_mask.copy()}
                    bonds[side][end, 1] = change(bonds[side][end, 1])
                    wrong = ut3.UT3FrameMasks(y.down_mask, y.up_mask, bonds['left'], bonds['right'])
                    with self.subTest(name, side=side, end=end), self.assertRaisesRegex(ValueError, 'UT3FrameMasks.concatenate.*' + side):
                        ut3.UT3FrameMasks.concatenate([x, wrong, z])

    def test_refuses_what_does_not_fit(self):
        """No piece, two stacks although the bonds that meet are equal in every element, and a piece that is not a frame's masks."""
        frame, masks = random_frame(self.rng)
        twice = ut3.UT3FrameMasks(*(np.stack([m, m], axis=1) for m in masks.data))
        with self.assertRaisesRegex(ValueError, 'concatenate'):
            ut3.UT3FrameMasks.concatenate([])
        with self.assertRaisesRegex(ValueError, 'UT3FrameMasks.concatenate.*stack'):
            ut3.UT3FrameMasks.concatenate([piece_masks(masks, 0, 1), piece_masks(twice, 1, 3)])
        with self.assertRaisesRegex(TypeError, 'concatenate'):
            ut3.UT3FrameMasks.concatenate([masks, frame])

    def test_refuses_different_widths(self):
        """A piece that is wider in one of the four widths alone, although the bonds that meet have the same real slots: that width is named."""
        for name, _, masks in one_wider(self.rng):
            if name != 'N':                                                     # the modes have no mask
                with self.subTest(name), self.assertRaisesRegex(ValueError, r'UT3FrameMasks.concatenate.*\b%s = .*widened' % name):
                    ut3.UT3FrameMasks.concatenate(masks)

    def test_refuses_pieces_that_are_not_a_flat_sequence(self):
        """A nested tuple of pieces, a generator, and a piece by itself."""
        _, (x, y, _), _ = fitting_pieces(self.rng)
        for name, pieces in [('nested', ((x,), y)), ('generator', (piece for piece in (x, y))), ('one piece', x)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'UT3FrameMasks.concatenate'):
                ut3.UT3FrameMasks.concatenate(pieces)


# --------------------------------------------------------------------------------------------------
# A point, vectors and covectors at a frame
# --------------------------------------------------------------------------------------------------
class TestAtAFrameReverse(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """At the reversed frame: V in the opposite order, and H too, with the two bonds of each core exchanged."""
        for cls in AT_A_FRAME:
            for shape, (C, K) in [(SHAPE, stacks) for stacks in STACKS] + [((4,), STACKS[-1])]:
                frame, masks = random_frame(self.rng, shape, C)
                p = random_tangent(self.rng, frame, masks, () if cls is POINT else K, cls=cls)
                back = p.reverse()
                self.assertIs(type(back), cls)
                self.assertEqual(back.shape, shape[::-1])
                self.assertEqual(back.stack_shape, p.stack_shape)
                for s in np.ndindex(*p.stack_shape):
                    with self.subTest(cls.__name__, d=len(shape), element=s):
                        D, U, L, R, V, H = cores_at(p, masks, s)
                        assert_same_cores(cores_at(back, reversed_masks(masks), s), (D[::-1], turned(U), turned(R), turned(L), V[::-1], turned(H)))

    def test_tensor(self):
        """The tensor of a vector with its axes in the opposite order, the two legs among them."""
        frame, masks = random_frame(self.rng, SHAPE, (2,))
        v = random_tangent(self.rng, frame, masks, (3,))
        for s in np.ndindex(3, 2):
            with self.subTest(element=s):
                assert_close(dense_tangent_element(v.reverse(), reversed_masks(masks), s, 'open', 'open'),
                             np.transpose(dense_tangent_element(v, masks, s, 'open', 'open')))


class TestAtAFrameSegment(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(7)

    def test_definition(self):
        """At that piece of the frame, V and H at its modes."""
        for cls in AT_A_FRAME:
            for C, K in STACKS:
                frame, masks = random_frame(self.rng, SHAPE, C)
                p = random_tangent(self.rng, frame, masks, () if cls is POINT else K, cls=cls)
                for start, stop, first, last in SLICES:
                    piece = p.segment(start, stop)
                    self.assertIs(type(piece), cls)
                    self.assertEqual(piece.shape, SHAPE[first:last])
                    self.assertEqual(piece.stack_shape, p.stack_shape)
                    for s in np.ndindex(*p.stack_shape):
                        with self.subTest(cls.__name__, start=start, stop=stop, element=s):
                            assert_same_cores(cores_at(piece, piece_masks(masks, first, last), s), [A[first:last] for A in cores_at(p, masks, s)])

    def test_tensor(self):
        """A vector cut in two after its first two modes, a and b, is ``a R_b + L_a b``: each piece, joined with the right chain of the modes after it or with the
        left chain of the modes before it."""
        frame, masks = random_frame(self.rng, SHAPE, (2,))
        v = random_tangent(self.rng, frame, masks, (3,))
        for s in np.ndindex(3, 2):
            with self.subTest(element=s):
                D, _, L, R = frame_blocks(frame, masks, frame_index(v, s))
                a = dense_tangent_element(v.segment(None, 2), piece_masks(masks, 0, 2), s, 'open', 'open')
                b = dense_tangent_element(v.segment(2, None), piece_masks(masks, 2, 4), s, 'open', 'open')
                assert_close(np.tensordot(a, chain(D[2:], R[2:]), axes=1) + np.tensordot(chain(D[:2], L[:2]), b, axes=1),
                             dense_tangent_element(v, masks, s, 'open', 'open'))

    def test_refuses_a_piece_without_a_mode(self):
        frame, masks = random_frame(self.rng, SHAPE)
        for cls in AT_A_FRAME:
            p = random_tangent(self.rng, frame, masks, cls=cls)
            for start, stop in NO_MODES:
                with self.subTest(cls.__name__, start=start, stop=stop), self.assertRaisesRegex(ValueError, cls.__name__ + '.segment: .*start.*stop'):
                    p.segment(start, stop)


class TestAtAFrameConcatenate(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(8)

    def test_definition(self):
        """At the joined frame, the V and H of the pieces, one piece after the other: for pieces stored at one set of widths, and for pieces of different widths
        that are widened first."""
        for cls in AT_A_FRAME:
            for options, K in PIECES:
                frames, masks, whole_masks = fitting_pieces(self.rng, **options)
                pieces = [random_tangent(self.rng, f, m, () if cls is POINT else K, cls=cls) for f, m in zip(frames, masks)]
                whole = cls.concatenate([p.widened(**WIDTHS, N=8) for p in pieces] if 'own_widths' in options else pieces)
                self.assertIs(type(whole), cls)
                self.assertEqual(whole.shape, WHOLE_SHAPE)
                self.assertEqual(widths(whole.frame), widths(frames[1]))
                self.assertEqual(whole.stack_shape, pieces[0].stack_shape)
                for s in np.ndindex(*whole.stack_shape):
                    with self.subTest(cls.__name__, **options, element=s):
                        x, y, z = (cores_at(p, m, s) for p, m in zip(pieces, masks))
                        assert_same_cores(cores_at(whole, whole_masks, s), [X + Y + Z for X, Y, Z in zip(x, y, z)])

    def test_tensor(self):
        """The product rule. Vectors x, y, z join to ``x R_y R_z + L_x y R_z + L_x L_y z``: one of the pieces is varied, between the left chains of the pieces before
        it and the right chains of those after it."""
        frames, masks, whole_masks = fitting_pieces(self.rng, (2,))
        pieces = [random_tangent(self.rng, f, m, (3,)) for f, m in zip(frames, masks)]
        whole = VECTOR.concatenate(pieces)
        for s in np.ndindex(3, 2):
            with self.subTest(element=s):
                x, y, z = (dense_tangent_element(v, m, s, 'open', 'open') for v, m in zip(pieces, masks))
                (Dx, _, Lx, _), (Dy, _, Ly, Ry), (Dz, _, _, Rz) = (frame_blocks(f, m, s[1:]) for f, m in zip(frames, masks))
                expected = sum(np.einsum('aib,bjkc,clme->aijklme', *terms) for terms in [(x, chain(Dy, Ry), chain(Dz, Rz)),
                                                                                         (chain(Dx, Lx), y, chain(Dz, Rz)),
                                                                                         (chain(Dx, Lx), chain(Dy, Ly), z)])
                assert_close(dense_tangent_element(whole, whole_masks, s, 'open', 'open'), expected)

    def test_one_piece(self):
        """One piece is the whole chain."""
        frame, masks = random_frame(self.rng)
        for cls in AT_A_FRAME:
            with self.subTest(cls.__name__):
                p = random_tangent(self.rng, frame, masks, cls=cls)
                assert_same_cores(cores_at(cls.concatenate([p]), masks, ()), cores_at(p, masks, ()))

    def test_refuses_what_does_not_fit(self):
        """No piece, a piece of another class, and frames with two stacks C."""
        frame, masks = random_frame(self.rng)
        stacked, stacked_masks = random_frame(self.rng, stack=(2,))
        for cls, other in zip(AT_A_FRAME, (VECTOR, COVECTOR, VECTOR)):
            p = random_tangent(self.rng, frame, masks, cls=cls)
            with self.subTest(cls.__name__):
                with self.assertRaisesRegex(ValueError, 'concatenate'):
                    cls.concatenate([])
                with self.assertRaisesRegex(TypeError, 'concatenate'):
                    cls.concatenate([p, random_tangent(self.rng, frame, masks, cls=other)])
                with self.assertRaisesRegex(ValueError, cls.__name__ + '.concatenate.*stack'):
                    cls.concatenate([p, random_tangent(self.rng, stacked, stacked_masks, cls=cls)])

    def test_refuses_pieces_that_are_not_a_flat_sequence(self):
        """A nested tuple of pieces, a generator, and a piece by itself."""
        frame, masks = random_frame(self.rng, legs=(2, 2))
        for cls in AT_A_FRAME:
            v = random_tangent(self.rng, frame, masks, cls=cls)
            for name, pieces in [('nested', ((v,), v)), ('generator', (piece for piece in (v, v))), ('one piece', v)]:
                with self.subTest(cls.__name__, given=name), self.assertRaisesRegex(TypeError, cls.__name__ + '.concatenate'):
                    cls.concatenate(pieces)

    def test_refuses_different_widths(self):
        """A piece at a frame that is wider in one of the five widths alone: that width is named."""
        for cls in AT_A_FRAME:
            for name, pieces, _ in one_wider(self.rng, () if cls is POINT else (2,), cls):
                with self.subTest(cls.__name__, wider=name), self.assertRaisesRegex(ValueError, cls.__name__ + r'.concatenate.*\b%s = .*widened' % name):
                    cls.concatenate(pieces)

    def test_refuses_two_stacks_of_vectors(self):
        """Two stacks K at frames of one stack C; and one K + C that is made of two different K and C."""
        frame, masks = random_frame(self.rng)
        stacked, stacked_masks = random_frame(self.rng, stack=(2,))
        for cls in (VECTOR, COVECTOR):
            two = random_tangent(self.rng, frame, masks, (2,), cls=cls)
            for name, other in [('K', random_tangent(self.rng, frame, masks, (3,), cls=cls)),
                                ('K and C', random_tangent(self.rng, stacked, stacked_masks, cls=cls))]:
                with self.subTest(cls.__name__, differ=name), self.assertRaisesRegex(ValueError, cls.__name__ + '.concatenate.*stack'):
                    cls.concatenate([two, other])


if __name__ == '__main__':
    unittest.main()
