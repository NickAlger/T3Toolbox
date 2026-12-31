# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Frames, points, vectors and covectors, from ragged to uniform and back.

A uniform object is, for each element of its stack, its *real blocks*: the entries of its arrays at the real slots, in order. A conversion keeps them. The
real blocks of the uniform object are the arrays of the ragged one, core by core and number by number, and so the tensor of a vector is the same too.

The arrays of a frame are its cores ``D, U, L, R``. A point has its centers beside them, and a vector or a covector its coordinates.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox as t3t
import t3toolbox.uniform as ut3

SHAPE = (4, 6, 5)
RANKS = dict(nD=(2, 3, 1), nU=(1, 2, 1), rL=(3, 1, 2, 4), rR=(5, 2, 1, 3))      # the largest rL and rR are at the bonds where no coordinate stands
ONE_MODE = dict(shape=(4,), nD=(3,), nU=(2,), rL=(2, 4), rR=(5, 3))
SOME_ZERO = dict(nD=(2, 0, 1), nU=(0, 2, 1), rL=(0, 1, 2, 3), rR=(4, 2, 0, 1))
ALL_ZERO = dict(nD=(0,) * 3, nU=(0,) * 3, rL=(0,) * 4, rR=(0,) * 4)
WIDE_RIGHT_LEG = dict(rR=(1, 2, 1, 6))                                           # wider than every left bond
ABOVE_THE_MODES = dict(nD=(5, 3, 7))                                             # down ranks above the sizes of modes 0 and 2


def ragged_frame(rng, C=(), shape=SHAPE, nD=RANKS['nD'], nU=RANKS['nU'], rL=RANKS['rL'], rR=RANKS['rR']):
    """A ragged frame of the given ranks with standard normal cores: it is not orthonormal."""
    modes = range(len(shape))
    return t3t.T3Frame(tuple(rng.standard_normal(C + (nD[i], shape[i])) for i in modes),
                       tuple(rng.standard_normal(C + (rL[i], nU[i], rR[i + 1])) for i in modes),
                       tuple(rng.standard_normal(C + (rL[i], nD[i], rL[i + 1])) for i in modes),
                       tuple(rng.standard_normal(C + (rR[i], nD[i], rR[i + 1])) for i in modes))


def ragged_pair(rng, frame, K=()):
    """Standard normal arrays ``(V, H)`` in the slots of a ragged frame: the up core and the down core say the sizes."""
    D, U, _, _ = frame.data
    S = K + frame.stack_shape
    return (tuple(rng.standard_normal(S + (U_i.shape[-2], D_i.shape[-1])) for D_i, U_i in zip(D, U)),
            tuple(rng.standard_normal(S + (U_i.shape[-3], D_i.shape[-2], U_i.shape[-1])) for D_i, U_i in zip(D, U)))


def element(families, c):
    """Element ``c`` of the stack of every array."""
    return [[A[c] for A in family] for family in families]


def every_slot(frame):
    """The masks of a uniform frame that say that every slot is real."""
    d, C = frame.d, frame.stack_shape
    return ut3.UT3FrameMasks(*(np.ones((edges,) + C + (width,), dtype=bool)
                               for edges, width in ((d, frame.nD), (d, frame.nU), (d + 1, frame.rL), (d + 1, frame.rR))))


def assert_same(actual, expected):
    """Families of arrays, of the same shapes and numbers."""
    assert len(actual) == len(expected)
    for family, expected_family in zip(actual, expected):
        assert len(family) == len(expected_family)
        for A, B in zip(family, expected_family):
            ref.assert_close(A, B)


def assert_first_slots_real(masks, stack, nD=RANKS['nD'], nU=RANKS['nU'], rL=RANKS['rL'], rR=RANKS['rR'], shape=SHAPE):
    """On each edge, in every element of the stack, the first slots are real, as many as its rank."""
    for mask, ranks in zip(masks.data, (nD, nU, rL, rR)):
        assert mask.shape[:-1] == (len(ranks),) + stack
        for i, rank in enumerate(ranks):
            np.testing.assert_array_equal(mask[i], np.broadcast_to(np.arange(mask.shape[-1]) < rank, mask.shape[1:]))


def widths_of(frame):
    return dict(N=frame.N, nD=frame.nD, nU=frame.nU, rL=frame.rL, rR=frame.rR)


def masks_with_rank_0():
    """Masks for a stack of two frames of three modes, whose ranks differ at every edge, some of them 0. The last slots of each edge are the real ones."""
    down, up = [[2, 1], [0, 3], [1, 0]], [[1, 0], [2, 1], [0, 2]]
    left, right = [[0, 3], [2, 1], [1, 0], [4, 2]], [[3, 1], [0, 2], [2, 4], [1, 0]]
    return ut3.UT3FrameMasks(*(np.arange(width) >= width - np.array(ranks)[..., None] for ranks, width in ((down, 4), (up, 3), (left, 5), (right, 6))))


def frames_to_convert(rng):
    """Uniform frames with their masks: one, a stack with two axes, one mode in a stack of size one, edges of rank 0, and down ranks above the modes."""
    return [ref.random_frame(rng), ref.random_frame(rng, stack=(2, 3)), ref.random_frame(rng, shape=(4,), stack=(1,)),
            ref.random_frame(rng, masks=masks_with_rank_0()), ref.random_frame(rng, shape=(2, 3, 6), stack=(2, 3), nD=7)]


def elements(tree, stack):
    """The leaves of nested tuples of shape ``stack``, by their index."""
    if not stack:
        return {(): tree}
    assert isinstance(tree, tuple) and len(tree) == stack[0]
    return {(k,) + c: leaf for k, branch in enumerate(tree) for c, leaf in elements(branch, stack[1:]).items()}


DEFAULT_WIDTHS = dict(N=6, nD=3, nU=2, rL=4, rR=5)                               # the largest sizes of SHAPE and RANKS
GIVEN_WIDTHS = [({}, dict(N=8)), ({}, dict(nD=5)), ({}, dict(nU=4)), ({}, dict(rL=6)), ({}, dict(rR=7)), ({}, dict(N=7, nD=4, nU=5, rL=8, rR=6)),
                (WIDE_RIGHT_LEG, dict(rL=4, rR=6))]                              # rL holds every left bond, and is less than the right leg
FRAMES = [((), {}), ((2, 3), {}), ((2,), ONE_MODE), ((2,), SOME_ZERO), ((), ALL_ZERO), ((), WIDE_RIGHT_LEG),
          ((2,), ABOVE_THE_MODES)]            # the stack C, and the sizes


class TestFromT3Frame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The real blocks are the cores, for each element of the stack. The first slots of each edge are real, as many as its rank."""
        for C, sizes in FRAMES:
            a = ragged_frame(self.rng, C, **sizes)
            with self.subTest(C=C, **sizes):
                frame, masks = ut3.from_t3frame(a)
                self.assertEqual((frame.shape, frame.stack_shape), (sizes.get('shape', SHAPE), C))
                assert_first_slots_real(masks, C, **sizes)
                for c in np.ndindex(*C):
                    assert_same(ref.frame_blocks(frame, masks, c), element(a.data, c))

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the frames of the stack stay the same. One that is not given is the
        largest size of its kind."""
        for sizes, widths in GIVEN_WIDTHS:
            a = ragged_frame(self.rng, (2,), **sizes)
            with self.subTest(**sizes, given=str(widths)):
                frame, masks = ut3.from_t3frame(a, **widths)
                self.assertEqual(widths_of(frame), {**DEFAULT_WIDTHS, **widths})
                for c in np.ndindex(2):
                    assert_same(ref.frame_blocks(frame, masks, c), element(a.data, c))

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest size of its kind."""
        a = ragged_frame(self.rng)
        for name, width in DEFAULT_WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                ut3.from_t3frame(a, **{name: width - 1})

    def test_refuses_what_is_not_a_ragged_frame(self):
        a = ragged_frame(self.rng)
        for x in [ref.random_frame(self.rng)[0], t3t.T3Tangent(a, ragged_pair(self.rng, a)), a.data]:
            with self.subTest(type(x).__name__), self.assertRaisesRegex(TypeError, 'from_t3frame'):
                ut3.from_t3frame(x)


class TestToT3Frame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The cores are the real blocks. A stack, whose elements differ in rank, gives nested tuples of its shape."""
        for frame, masks in frames_to_convert(self.rng):
            with self.subTest(C=frame.stack_shape, shape=frame.shape):
                for c, a in elements(ut3.to_t3frame(frame, masks), frame.stack_shape).items():
                    self.assertIsInstance(a, t3t.T3Frame)
                    assert_same(a.data, ref.frame_blocks(frame, masks, c))

    def test_without_masks_every_slot_is_real(self):
        for C in [(), (2, 3)]:
            frame, _ = ref.random_frame(self.rng, stack=C, junk=1.0)
            for c, a in elements(ut3.to_t3frame(frame, None), C).items():
                with self.subTest(element=c):
                    assert_same(a.data, ref.frame_blocks(frame, every_slot(frame), c))


class _FromRagged:
    """The tests of ``from_t3basepoint``, ``from_t3tangent`` and ``from_t3cotangent``, which differ in the classes they convert between."""
    stacks_K = [(), (4,), (3, 2)]       # of vectors at one frame

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def assert_converted(self, u, masks, frame, pair, S):
        """The real blocks of ``u`` are the arrays of the ragged ``frame`` and ``pair``, at each place of the stack ``S = K + C``."""
        self.assertIs(type(u), self.uniform_class)
        self.assertEqual((u.shape, u.stack_shape, u.frame.stack_shape), (frame.shape, S, frame.stack_shape))
        for c in np.ndindex(*frame.stack_shape):
            assert_same(ref.frame_blocks(u.frame, masks, c), element(frame.data, c))
        for s in np.ndindex(*S):
            assert_same(ref.coordinate_blocks(u, masks, s), element(pair, s))

    def test_definition(self):
        """The real blocks are the arrays, those of the frame for each frame of the stack C, and the others for each vector of the stack K there. The first slots of
        each edge are real, as many as its rank."""
        for K in self.stacks_K:
            for C, sizes in FRAMES:
                frame = ragged_frame(self.rng, C, **sizes)
                pair = ragged_pair(self.rng, frame, K)
                with self.subTest(K=K, C=C, **sizes):
                    u, masks = self.convert(self.ragged_class(frame, pair))
                    assert_first_slots_real(masks, C, **sizes)
                    self.assert_converted(u, masks, frame, pair, K + C)

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the objects of the stack stay the same. One that is not given is the
        largest size of its kind."""
        K = self.stacks_K[-1]
        for sizes, widths in GIVEN_WIDTHS:
            frame = ragged_frame(self.rng, (2,), **sizes)
            pair = ragged_pair(self.rng, frame, K)
            with self.subTest(**sizes, given=str(widths)):
                u, masks = self.convert(self.ragged_class(frame, pair), **widths)
                self.assertEqual(widths_of(u.frame), {**DEFAULT_WIDTHS, **widths})
                self.assert_converted(u, masks, frame, pair, K + (2,))

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest size of its kind."""
        frame = ragged_frame(self.rng)
        x = self.ragged_class(frame, ragged_pair(self.rng, frame))
        for name, width in DEFAULT_WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                self.convert(x, **{name: width - 1})

    def test_refuses_the_other_kinds(self):
        """A point, a vector and a covector are three things, although their arrays are alike."""
        frame = ragged_frame(self.rng)
        pair = ragged_pair(self.rng, frame)
        for cls in {t3t.T3BasePoint, t3t.T3Tangent, t3t.T3Cotangent} - {self.ragged_class}:
            with self.subTest(cls.__name__), self.assertRaisesRegex(TypeError, self.convert.__name__):
                self.convert(cls(frame, pair))


class TestFromT3BasePoint(_FromRagged, unittest.TestCase):
    convert = staticmethod(ut3.from_t3basepoint)
    ragged_class, uniform_class = t3t.T3BasePoint, ut3.UT3BasePointSupercores
    stacks_K = [()]


class TestFromT3Tangent(_FromRagged, unittest.TestCase):
    convert = staticmethod(ut3.from_t3tangent)
    ragged_class, uniform_class = t3t.T3Tangent, ut3.UT3TangentSupercores


class TestFromT3Cotangent(_FromRagged, unittest.TestCase):
    convert = staticmethod(ut3.from_t3cotangent)
    ragged_class, uniform_class = t3t.T3Cotangent, ut3.UT3CotangentSupercores


class _ToRagged:
    """The tests of ``to_t3basepoint``, ``to_t3tangent`` and ``to_t3cotangent``, which differ in the classes they convert between."""
    stacks_K = [(), (4,), (3, 2)]       # of vectors at one frame

    def setUp(self):
        self.rng = np.random.default_rng(3)

    def assert_converted(self, tree, u, masks):
        """The leaves of ``tree`` hold the real blocks of ``u``: at place ``s = k + c``, those of frame ``c`` and of the pair at ``s``."""
        for s, x in elements(tree, u.stack_shape).items():
            self.assertIs(type(x), self.ragged_class)
            c = s[len(s) - len(u.frame.stack_shape):]
            assert_same(x.frame.data, ref.frame_blocks(u.frame, masks, c))
            assert_same(x.centers if self.ragged_class is t3t.T3BasePoint else x.coordinates, ref.coordinate_blocks(u, masks, s))

    def test_definition(self):
        """The arrays are the real blocks, the frame's and those that stand at it. A stack gives nested tuples of its shape K + C, since the frames can differ in
        rank."""
        for K in self.stacks_K:
            for frame, masks in frames_to_convert(self.rng):
                u = ref.random_tangent(self.rng, frame, masks, K, cls=self.uniform_class)
                with self.subTest(K=K, C=frame.stack_shape, shape=frame.shape):
                    self.assert_converted(self.convert(u, masks), u, masks)

    def test_without_masks_every_slot_is_real(self):
        for C in [(), (2,)]:
            frame, masks = ref.random_frame(self.rng, stack=C, junk=1.0)
            u = ref.random_tangent(self.rng, frame, masks, self.stacks_K[-1], junk=1.0, cls=self.uniform_class)
            with self.subTest(C=C):
                self.assert_converted(self.convert(u, None), u, every_slot(frame))


class TestToT3BasePoint(_ToRagged, unittest.TestCase):
    convert = staticmethod(ut3.to_t3basepoint)
    ragged_class, uniform_class = t3t.T3BasePoint, ut3.UT3BasePointSupercores
    stacks_K = [()]


class TestToT3Tangent(_ToRagged, unittest.TestCase):
    convert = staticmethod(ut3.to_t3tangent)
    ragged_class, uniform_class = t3t.T3Tangent, ut3.UT3TangentSupercores


class TestToT3Cotangent(_ToRagged, unittest.TestCase):
    convert = staticmethod(ut3.to_t3cotangent)
    ragged_class, uniform_class = t3t.T3Cotangent, ut3.UT3CotangentSupercores


class TestWhatToRaggedRefuses(unittest.TestCase):
    """One table for the four functions that take masks."""

    def setUp(self):
        rng = np.random.default_rng(4)
        self.frame, self.masks = ref.random_frame(rng, stack=(2, 3))
        kinds = (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)
        p, v, g = (ref.random_tangent(rng, self.frame, self.masks, cls=cls) for cls in kinds)
        self.table = [(ut3.to_t3frame, self.frame), (ut3.to_t3basepoint, p), (ut3.to_t3tangent, v), (ut3.to_t3cotangent, g)]

    def test_masks_that_do_not_fit(self):
        """Whatever is not a ``UT3FrameMasks`` of the frame's layout, except ``None``, which says that every slot is real."""
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                         (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one',  (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('no stack',                  (ut3.UT3FrameMasks(*(m[:, 0, 0] for m in arrays)),), ValueError),
                  ('bare masks',                (arrays,), TypeError),
                  ('masks left out',            (), TypeError)]
        for function, x in self.table:
            for name, given, error in cases:
                with self.subTest(name, function=function.__name__), self.assertRaisesRegex(error, function.__name__):
                    function(x, *given)

    def test_the_other_kinds(self):
        """A frame, a point, a vector and a covector are four things."""
        for function, own in self.table:
            for _, x in self.table:
                if x is not own:
                    with self.subTest(function=function.__name__, kind=type(x).__name__), self.assertRaisesRegex(TypeError, function.__name__):
                        function(x, self.masks)


if __name__ == '__main__':
    unittest.main()
