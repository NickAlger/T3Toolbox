# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The arrays of a frame, and the coordinates that stand at it, from ragged to uniform and back.

A uniform object is, for each element of its stack, its *real blocks*: the entries of its supercores at the real slots, in order. A conversion keeps them:
the real blocks are the ragged arrays, core by core and number by number.

A frame is ``(D, U, L, R)`` and coordinates are ``(V, H)``. The legs of ``V[i]`` are the edge ``up[i]`` and mode ``i``, and those of ``H[i]`` are the edges
``left[i]``, ``down[i]`` and ``right[i+1]``. So the bonds ``left[d]`` and ``right[0]`` are on the frame's cores only.
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_conversions import (t3coordinates_to_ut3coordinates, t3frame_to_ut3frame, t3tangent_to_ut3tangent,
                                                       ut3coordinates_to_t3coordinates, ut3frame_to_t3frame, ut3tangent_to_t3tangent)

SHAPE = (4, 6, 5)
RANKS = dict(nD=(2, 3, 1), nU=(1, 2, 1), rL=(3, 1, 2, 4), rR=(5, 2, 1, 3))      # the largest rL and rR are at the bonds where no coordinate stands
WIDTHS = dict(N=6, nD=3, nU=2, rL=4, rR=5)                                       # the largest sizes of these
ONE_MODE = dict(shape=(4,), nD=(3,), nU=(2,), rL=(2, 4), rR=(5, 3))
SOME_ZERO = dict(nD=(2, 0, 1), nU=(0, 2, 1), rL=(0, 1, 2, 3), rR=(4, 2, 0, 1))
ALL_ZERO = dict(nD=(0,) * 3, nU=(0,) * 3, rL=(0,) * 4, rR=(0,) * 4)
WIDE_RIGHT_LEG = dict(rR=(1, 2, 1, 6))                                           # wider than every left bond
ABOVE_THE_MODES = dict(nD=(5, 3, 7))                                             # down ranks above the sizes of modes 0 and 2
FRAMES = [((), {}), ((2, 3), {}), ((2,), ONE_MODE), ((2,), SOME_ZERO), ((), ALL_ZERO), ((), WIDE_RIGHT_LEG),
          ((2,), ABOVE_THE_MODES)]     # the stack C, and the sizes
GIVEN_WIDTHS = [({}, dict(N=8)), ({}, dict(nD=5)), ({}, dict(nU=4)), ({}, dict(rL=6)), ({}, dict(rR=7)), ({}, dict(N=7, nD=4, nU=5, rL=8, rR=6)),
                (WIDE_RIGHT_LEG, dict(rL=4, rR=6))]                              # rL holds every left bond, and is less than the right leg
# the sizes, and the default widths
NOT_GIVEN = [({}, WIDTHS), (WIDE_RIGHT_LEG, dict(N=6, nD=3, nU=2, rL=6, rR=6)), (ALL_ZERO, dict(N=6, nD=1, nU=1, rL=1, rR=1))]


def ragged_frame(rng, C=(), shape=SHAPE, nD=RANKS['nD'], nU=RANKS['nU'], rL=RANKS['rL'], rR=RANKS['rR']):
    """The cores ``(D, U, L, R)`` of a ragged frame, standard normal: it is not orthonormal."""
    modes = range(len(shape))
    return (tuple(rng.standard_normal(C + (nD[i], shape[i])) for i in modes),
            tuple(rng.standard_normal(C + (rL[i], nU[i], rR[i + 1])) for i in modes),
            tuple(rng.standard_normal(C + (rL[i], nD[i], rL[i + 1])) for i in modes),
            tuple(rng.standard_normal(C + (rR[i], nD[i], rR[i + 1])) for i in modes))


def ragged_coordinates(rng, S=(), shape=SHAPE, nD=RANKS['nD'], nU=RANKS['nU'], rL=RANKS['rL'], rR=RANKS['rR']):
    """Standard normal ragged coordinates ``(V, H)`` with the stack ``S``, at a frame of these ranks."""
    modes = range(len(shape))
    return (tuple(rng.standard_normal(S + (nU[i], shape[i])) for i in modes),
            tuple(rng.standard_normal(S + (rL[i], nD[i], rR[i + 1])) for i in modes))


def element(families, c):
    """Element ``c`` of the stack of every array."""
    return [[A[c] for A in family] for family in families]


def frame_blocks(cores, shape, masks, c):
    return ref.frame_blocks(ut3.UT3FrameSupercores(*cores, shape), ut3.UT3FrameMasks(*masks), c)


def coordinate_blocks(cores, coordinates, shape, masks, s):
    return ref.coordinate_blocks(ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, shape), coordinates), ut3.UT3FrameMasks(*masks), s)


def assert_same(actual, expected):
    """Families of arrays, of the same shapes and numbers."""
    assert len(actual) == len(expected)
    for family, expected_family in zip(actual, expected):
        assert len(family) == len(expected_family)
        for A, B in zip(family, expected_family):
            ref.assert_close(A, B)


def assert_first_slots_real(masks, stack, nD=RANKS['nD'], nU=RANKS['nU'], rL=RANKS['rL'], rR=RANKS['rR'], shape=SHAPE):
    """On each edge, in every element of the stack, the first slots are real, as many as its rank."""
    for mask, ranks in zip(masks, (nD, nU, rL, rR)):
        assert mask.shape[:-1] == (len(ranks),) + stack
        for i, rank in enumerate(ranks):
            np.testing.assert_array_equal(mask[i], np.broadcast_to(np.arange(mask.shape[-1]) < rank, mask.shape[1:]))


def frame_shapes(d, C, N, nD, nU, rL, rR):
    """The shapes of ``D, U, L, R`` at the padded widths."""
    return [(d,) + C + tail for tail in ((nD, N), (rL, nU, rR), (rL, nD, rL), (rR, nD, rR))]


def coordinate_shapes(d, S, N, nD, nU, rL, rR):
    """The shapes of ``V, H`` at the padded widths."""
    return [(d,) + S + (nU, N), (d,) + S + (rL, nD, rR)]


def shapes(arrays):
    return [A.shape for A in arrays]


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


class TestT3FrameToUt3Frame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The real blocks are the cores, for each element of the stack. The first slots of each edge are real, as many as its rank."""
        for C, sizes in FRAMES:
            a = ragged_frame(self.rng, C, **sizes)
            with self.subTest(C=C, **sizes):
                cores, shape, masks = t3frame_to_ut3frame(a)
                self.assertEqual(shape, sizes.get('shape', SHAPE))
                assert_first_slots_real(masks, C, **sizes)
                for c in np.ndindex(*C):
                    assert_same(frame_blocks(cores, shape, masks, c), element(a, c))

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the frames of the stack stay the same."""
        for sizes, widths in GIVEN_WIDTHS:
            a = ragged_frame(self.rng, (2,), **sizes)
            with self.subTest(**sizes, given=str(widths)):
                cores, shape, masks = t3frame_to_ut3frame(a, **widths)
                self.assertEqual(shapes(cores), frame_shapes(3, (2,), **{**WIDTHS, **widths}))
                for c in np.ndindex(2):
                    assert_same(frame_blocks(cores, shape, masks, c), element(a, c))

    def test_default_widths(self):
        """The largest size of each kind, a rank at least 1; the left width holds the right leg too."""
        for sizes, widths in NOT_GIVEN:
            with self.subTest(**sizes):
                cores, _, _ = t3frame_to_ut3frame(ragged_frame(self.rng, **sizes))
                self.assertEqual(shapes(cores), frame_shapes(3, (), **widths))

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest size of its kind."""
        a = ragged_frame(self.rng)
        for name, width in WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                t3frame_to_ut3frame(a, **{name: width - 1})

    def test_refuses_cores_that_do_not_fit(self):
        """One family of cores from a frame that differs in one rank, or in the stack."""
        a = ragged_frame(self.rng, (2,))
        for k, name, other in [(0, 'nD', dict(nD=(2, 2, 1))), (1, 'rL', dict(rL=(3, 1, 3, 4))), (2, 'rL', dict(rL=(3, 2, 2, 4))),
                               (3, 'rR', dict(rR=(5, 2, 1, 2))), (1, 'stack', dict(C=(3,)))]:
            b = ragged_frame(self.rng, **{'C': (2,), **other})
            with self.subTest(name, family=k), self.assertRaisesRegex(ValueError, 't3frame_to_ut3frame'):
                t3frame_to_ut3frame(a[:k] + (b[k],) + a[k + 1:])


class TestUt3FrameToT3Frame(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """The cores are the real blocks. A stack, whose elements differ in rank, gives nested tuples of its shape."""
        for frame, masks in frames_to_convert(self.rng):
            with self.subTest(C=frame.stack_shape, shape=frame.shape):
                for c, cores in elements(ut3frame_to_t3frame(frame.supercores, frame.shape, masks.data), frame.stack_shape).items():
                    assert_same(cores, ref.frame_blocks(frame, masks, c))

    def test_refuses_masks_of_another_layout(self):
        """Another width on one kind of edge, or another stack."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        cases = [(name, masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        for name, others in cases + [('stack', tuple(m[:, 1:] for m in masks.data))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3frame_to_t3frame'):
                ut3frame_to_t3frame(frame.supercores, frame.shape, others)

    def test_refuses_a_mode_wider_than_the_arrays(self):
        frame, masks = ref.random_frame(self.rng, SHAPE, N=6)
        with self.assertRaisesRegex(ValueError, 'ut3frame_to_t3frame'):
            ut3frame_to_t3frame(frame.supercores, (4, 7, 5), masks.data)


class TestT3CoordinatesToUt3Coordinates(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def assert_in_the_first_slots(self, V, H, coordinates):
        """The first slots of each axis of ``V[i]`` and ``H[i]`` hold the ragged arrays, for every element of the stack at once."""
        assert_same([[V[i][..., :a.shape[-2], :a.shape[-1]] for i, a in enumerate(coordinates[0])],
                     [H[i][..., :a.shape[-3], :a.shape[-2], :a.shape[-1]] for i, a in enumerate(coordinates[1])]], coordinates)

    def test_definition(self):
        """The arrays stand in the first slots of each axis, for each element of the stack."""
        for S, sizes in FRAMES + [((4, 2, 3), {})]:
            coordinates = ragged_coordinates(self.rng, S, **sizes)
            with self.subTest(S=S, **sizes):
                self.assert_in_the_first_slots(*t3coordinates_to_ut3coordinates(coordinates), coordinates)

    def test_widths(self):
        """Each padded width can be given, alone or with the others. One that is not given is the largest size that the
        arrays show, 3 on the left and on the right."""
        for sizes, widths in GIVEN_WIDTHS:
            coordinates = ragged_coordinates(self.rng, (2,), **sizes)
            with self.subTest(**sizes, given=str(widths)):
                uniform = t3coordinates_to_ut3coordinates(coordinates, **widths)
                self.assertEqual(shapes(uniform), coordinate_shapes(3, (2,), **{**WIDTHS, 'rL': 3, 'rR': 3, **widths}))
                self.assert_in_the_first_slots(*uniform, coordinates)

    def test_default_widths(self):
        """The largest size of each kind, a rank at least 1; the left width holds the right leg too. The bonds left[d] and right[0] do
        not show in the arrays."""
        for sizes, widths in [({}, {**WIDTHS, 'rL': 3, 'rR': 3})] + NOT_GIVEN[1:]:
            with self.subTest(**sizes):
                uniform = t3coordinates_to_ut3coordinates(ragged_coordinates(self.rng, **sizes))
                self.assertEqual(shapes(uniform), coordinate_shapes(3, (), **widths))

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest size of its kind."""
        coordinates = ragged_coordinates(self.rng)
        for name, width in dict(N=5, nD=2, nU=1, rL=2, rR=2).items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                t3coordinates_to_ut3coordinates(coordinates, **{name: width})


class TestUt3CoordinatesToT3Coordinates(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def coordinates(self, S, d=3):
        """Standard normal numbers at every slot, of the widths nU = 3, N = 7, rL = 5, nD = 4, rR = 6."""
        return self.rng.standard_normal((d,) + S + (3, 7)), self.rng.standard_normal((d,) + S + (5, 4, 6))

    def leg_masks(self, S, d=3):
        """Masks ``(down, up, left, right)`` of the legs of such coordinates."""
        return tuple(ref.random_masks(self.rng, d, S, width) for width in (4, 3, 5, 6))

    def test_definition(self):
        """The arrays are the entries at the real slots of the legs, which can differ over the whole stack; it gives nested tuples of its shape."""
        down, up, left, right = masks_with_rank_0().data
        for shape, masks in [(SHAPE, self.leg_masks(())), (SHAPE, self.leg_masks((2, 3))), ((4,), self.leg_masks((1,), d=1)),
                             (SHAPE, (down, up, left[:-1], right[1:])), ((1, 2, 5), self.leg_masks((2, 3)))]:       # the last: Tucker ranks above the modes
            S = masks[0].shape[1:-1]
            V, H = self.coordinates(S, len(shape))
            with self.subTest(S=S, shape=shape):
                for s, leaf in elements(ut3coordinates_to_t3coordinates((V, H), shape, masks), S).items():
                    D, U, L, R = (m[(slice(None),) + s] for m in masks)
                    assert_same(leaf, [[V[(i,) + s][U[i], :N_i] for i, N_i in enumerate(shape)],
                                       [H[(i,) + s][np.ix_(L[i], D[i], R[i])] for i in range(len(shape))]])

    def test_refuses_masks_of_another_layout(self):
        """Another width on one leg, another stack, or the d + 1 rows that a frame's left and right masks have."""
        coordinates, masks = self.coordinates((2,)), self.leg_masks((2,))
        cases = [(name, masks[:k] + (masks[k][..., 1:],) + masks[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('stack', tuple(m[:, 1:] for m in masks)), ('masks of a frame', masks[:2] + tuple(np.concatenate([m, m[:1]]) for m in masks[2:]))]
        for name, others in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3coordinates_to_t3coordinates'):
                ut3coordinates_to_t3coordinates(coordinates, SHAPE, others)

    def test_refuses_a_mode_wider_than_the_arrays(self):
        coordinates, masks = self.coordinates(()), self.leg_masks(())
        with self.assertRaisesRegex(ValueError, 'ut3coordinates_to_t3coordinates'):
            ut3coordinates_to_t3coordinates(coordinates, (4, 8, 5), masks)


class TestT3TangentToUt3Tangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def assert_converted(self, uniform, frame, coordinates, K, C):
        """The real blocks of the uniform frame and coordinates are the ragged arrays, at each place of the stack K + C."""
        cores, pair, shape, masks = uniform
        for c in np.ndindex(*C):
            assert_same(frame_blocks(cores, shape, masks, c), element(frame, c))
        for s in np.ndindex(*K + C):
            assert_same(coordinate_blocks(cores, pair, shape, masks, s), element(coordinates, s))

    def test_definition(self):
        """The real blocks are the arrays, those of the frame for each frame of the stack C, and the coordinates for each vector of the stack K there. The first slots
        of each edge are real, as many as its rank."""
        for K in [(), (4,), (3, 2)]:
            for C, sizes in FRAMES:
                frame, coordinates = ragged_frame(self.rng, C, **sizes), ragged_coordinates(self.rng, K + C, **sizes)
                with self.subTest(K=K, C=C, **sizes):
                    uniform = t3tangent_to_ut3tangent(frame, coordinates)
                    self.assertEqual(uniform[2], sizes.get('shape', SHAPE))
                    assert_first_slots_real(uniform[3], C, **sizes)
                    self.assert_converted(uniform, frame, coordinates, K, C)

    def test_widths(self):
        """Each padded width can be given, alone or with the others, and the vectors of the stack stay the same."""
        for sizes, widths in GIVEN_WIDTHS:
            frame, coordinates = ragged_frame(self.rng, (2,), **sizes), ragged_coordinates(self.rng, (3, 2), **sizes)
            with self.subTest(**sizes, given=str(widths)):
                uniform = t3tangent_to_ut3tangent(frame, coordinates, **widths)
                self.assertEqual(shapes(uniform[0]), frame_shapes(3, (2,), **{**WIDTHS, **widths}))
                self.assertEqual(shapes(uniform[1]), coordinate_shapes(3, (3, 2), **{**WIDTHS, **widths}))
                self.assert_converted(uniform, frame, coordinates, (3,), (2,))

    def test_default_widths(self):
        """The largest size of each kind, a rank at least 1; the left width holds the right leg too. The coordinates have the widths of
        the frame."""
        for sizes, widths in NOT_GIVEN:
            with self.subTest(**sizes):
                cores, pair, _, _ = t3tangent_to_ut3tangent(ragged_frame(self.rng, **sizes), ragged_coordinates(self.rng, **sizes))
                self.assertEqual(shapes(cores), frame_shapes(3, (), **widths))
                self.assertEqual(shapes(pair), coordinate_shapes(3, (), **widths))

    def test_refuses_a_width_that_would_truncate(self):
        """One less than the largest size of its kind."""
        frame, coordinates = ragged_frame(self.rng), ragged_coordinates(self.rng)
        for name, width in WIDTHS.items():
            with self.subTest(name), self.assertRaisesRegex(ValueError, r'\b%s\b' % name):
                t3tangent_to_ut3tangent(frame, coordinates, **{name: width - 1})

    def test_refuses_coordinates_of_another_frame(self):
        """Another mode size, another rank on one kind of edge, or a stack that does not end with that of the frame."""
        frame = ragged_frame(self.rng, (2,))
        for name, other in [('mode size', dict(shape=(4, 6, 4))), ('down', dict(nD=(2, 2, 1))), ('up', dict(nU=(1, 2, 2))), ('left', dict(rL=(3, 2, 2, 4))),
                            ('right', dict(rR=(5, 2, 1, 2))), ('stack', dict(S=(2, 3)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 't3tangent_to_ut3tangent'):
                t3tangent_to_ut3tangent(frame, ragged_coordinates(self.rng, **{'S': (2,), **other}))


class TestUt3TangentToT3Tangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """At place k + c of the nested tuples stand the real blocks of frame c, and those of vector k there."""
        for K in [(), (4,), (3, 2)]:
            for frame, masks in frames_to_convert(self.rng):
                v = ref.random_tangent(self.rng, frame, masks, K)
                with self.subTest(K=K, C=frame.stack_shape, shape=frame.shape):
                    tree = ut3tangent_to_t3tangent(frame.supercores, v.coordinates, frame.shape, masks.data)
                    for s, (cores, coordinates) in elements(tree, v.stack_shape).items():
                        assert_same(cores, ref.frame_blocks(frame, masks, s[len(K):]))
                        assert_same(coordinates, ref.coordinate_blocks(v, masks, s))

    def test_refuses_parts_that_do_not_fit(self):
        """Masks of another width on one kind of edge or of another stack, and coordinates whose stack does not end with that of the frame."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        V, H = ref.random_tangent(self.rng, frame, masks, (3,)).coordinates
        cases = [(name, (V, H), masks.data[:k] + (masks.data[k][..., 1:],) + masks.data[k + 1:]) for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('stack of the masks', (V, H), tuple(m[:, 1:] for m in masks.data)),
                  ('stack of the coordinates', (V.swapaxes(1, 2), H.swapaxes(1, 2)), masks.data)]
        for name, coordinates, others in cases:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3tangent_to_t3tangent'):
                ut3tangent_to_t3tangent(frame.supercores, coordinates, frame.shape, others)

    def test_refuses_a_mode_wider_than_the_arrays(self):
        frame, masks = ref.random_frame(self.rng, SHAPE, N=6)
        v = ref.random_tangent(self.rng, frame, masks)
        with self.assertRaisesRegex(ValueError, 'ut3tangent_to_t3tangent'):
            ut3tangent_to_t3tangent(frame.supercores, v.coordinates, (4, 7, 5), masks.data)


if __name__ == '__main__':
    unittest.main()
