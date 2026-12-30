# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's functions of the masks and the sizes of a uniform frame and of coordinates at it.

The masks of a frame are ``down``, ``up``, ``left`` and ``right``, a row for each edge: d rows of the first two, d + 1 of the others. The coordinates
``V[i]`` and ``H[i]`` have legs on the edges ``up[i]``, and ``left[i]``, ``down[i]``, ``right[i+1]``: so there are d rows of each for them.

``ufv_make_frame_masks`` makes the first ``rank`` slots real. The functions ``*_apply_*`` put zeros where a slot is not real.
"""
import unittest

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_masking import (ufv_apply_coordinates_masks, ufv_apply_frame_masks, ufv_coordinate_masks, ufv_coordinate_masks_over_stack,
                                                   ufv_frame_widths, ufv_make_frame_masks)
from t3toolbox.backend.algebra.ufv_operations import ufv_coordinate_shapes
from t3toolbox.backend.algebra.utv_operations import utv_apply_masks

FRAMES = {
    'no stack':                              dict(),
    'two stack axes':                        dict(stack=(2, 3)),
    'one mode':                              dict(shape=(4,), stack=(2,)),
    'every mode as wide as the axis':        dict(shape=(5, 5), N=5),
    'the largest mode as wide as the axis':  dict(N=6),
    'a wide mode axis':                      dict(shape=(4, 5), N=10),
    'legs of rank 0, and of the width':      dict(stack=(2,), legs=(np.array([0, 5]), np.array([6, 0]))),
}

VECTORS = {                                       # the frame, and the stack K of vectors there
    'one vector':                             (dict(), ()),
    'two axes of vectors at one frame':       (dict(N=6), (4, 2)),
    'a vector at each frame of two axes':     (dict(stack=(2, 3)), ()),
    'vectors at each frame':                  (dict(stack=(2, 3)), (4,)),
    'as many vectors as frames, one mode':    (dict(shape=(4,), stack=(2,)), (2,)),
}


def random_frame_masks(rng, stack=()):
    """The four masks of a frame with d = 3, nD = 4, nU = 5, rL = 6 and rR = 7."""
    return tuple(ref.random_masks(rng, edges, stack, width) for edges, width in ((3, 4), (3, 5), (4, 6), (4, 7)))


def coordinate_real_slots(shape, N, down, up, left, right):
    """Which entries of ``V`` and ``H`` are real, from the masks of their legs, d rows of each: ``up x mode``, and ``left x down x right``."""
    in_mode = np.reshape(np.arange(N) < np.reshape(shape, (-1, 1)), (len(shape),) + (1,) * (up.ndim - 1) + (N,))
    return up[..., :, None] & in_mode, left[..., :, None, None] & down[..., None, :, None] & right[..., None, None, :]


class TestUfvCoordinateMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Row i is down[i], up[i], left[i] and right[i+1]: the edges at mode i."""
        for C in [(), (2, 3)]:
            with self.subTest(C=C):
                down, up, left, right = frame_masks = random_frame_masks(self.rng, C)
                masks = ufv_coordinate_masks(frame_masks)
                self.assertEqual([len(m) for m in masks], [3] * 4)
                for i in range(3):
                    for mask, expected in zip(masks, (down[i], up[i], left[i], right[i + 1])):
                        np.testing.assert_array_equal(mask[i], expected)

    def test_refuses_masks_that_are_not_a_frames(self):
        """As many bonds as modes, as the result has, for the left or the right masks; two stacks; and three masks."""
        down, up, left, right = random_frame_masks(self.rng, (2,))
        for name, frame_masks, error in [('d rows of left', (down, up, left[:-1], right), ValueError), ('d rows of right', (down, up, left, right[1:]), ValueError),
                                         ('two stacks', (down, up[:, :1], left, right), ValueError), ('three masks', (down, left, right), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ufv_coordinate_masks'):
                ufv_coordinate_masks(frame_masks)


class TestUfvCoordinateMasksOverStack(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """For each vector k of the stack K, the edges at mode i of the frame it stands at: down[i], up[i], left[i], right[i+1]."""
        for K, C in [((), ()), ((4,), ()), ((), (2, 3)), ((4,), (2, 3)), ((4, 5), (2,)), ((2,), (2,))]:
            with self.subTest(K=K, C=C):
                down, up, left, right = frame_masks = random_frame_masks(self.rng, C)
                masks = ufv_coordinate_masks_over_stack(frame_masks, C, K + C)
                for mask, expected in zip(masks, (down, up, left[:-1], right[1:])):
                    self.assertEqual(mask.shape, (3,) + K + expected.shape[1:])
                    for i in range(3):
                        for k in np.ndindex(*K):
                            np.testing.assert_array_equal(mask[(i,) + k], expected[i])

    def test_refuses_stacks_that_do_not_fit(self):
        """The whole stack ends with that of the frames, which is that of the masks."""
        frame_masks = random_frame_masks(self.rng, (2, 3))
        for name, frame_stack, out_stack in [('C + K', (2, 3), (2, 3, 4)), ('C turned', (2, 3), (3, 2)), ('a part of C', (2, 3), (3,)),
                                             ('another frame stack', (3,), (2, 3)), ('size one in C', (2, 3), (4, 1, 3))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_coordinate_masks_over_stack'):
                ufv_coordinate_masks_over_stack(frame_masks, frame_stack, out_stack)


class TestUfvFrameWidths(unittest.TestCase):
    def test_definition(self):
        """The widths hold the frame of any point padded to N, n, r. Its cores B, (n, N), and G, (r, n, r), are random, so they need all of it:

        - down: the rank of the Tucker core B;
        - up: the rank of what stands in the slot of B, the core G with B under it as a matrix from its bonds to the mode;
        - left and right: the rank of that core as a matrix from one bond to the mode and the other bond."""
        rng = np.random.default_rng(2)
        for name, N, n, r in [('n is least', 8, 5, 3), ('N is least', 4, 6, 3), ('r r is least, then n', 9, 7, 2), ('r r is least, then N', 7, 9, 2),
                              ('bonds of one slot', 5, 3, 1)]:
            with self.subTest(name):
                B, G = rng.standard_normal((n, N)), rng.standard_normal((r, n, r))
                GB = np.einsum('anb,nN->aNb', G, B)
                rank = np.linalg.matrix_rank
                expected = rank(B), rank(GB.swapaxes(1, 2).reshape(r * r, N)), rank(GB.reshape(-1, r)), rank(GB.reshape(r, -1))
                self.assertEqual(tuple(ufv_frame_widths(N, n, r)), tuple(int(k) for k in expected))


class TestUfvMakeFrameMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_from_sequences(self):
        """Slot j of an edge is real if j < rank: here for ranks from 0 to the width."""
        T, F = True, False
        down, up, left, right = ufv_make_frame_masks((2, 0), [1, 3], (1, 4, 2), [0, 2, 1], nD=2, nU=3, rL=4, rR=5)
        np.testing.assert_array_equal(down, [[T, T], [F, F]])
        np.testing.assert_array_equal(up, [[T, F, F], [T, T, T]])
        np.testing.assert_array_equal(left, [[T, F, F, F], [T, T, T, T], [T, T, F, F]])
        np.testing.assert_array_equal(right, [[F, F, F, F, F], [T, T, F, F, F], [T, F, F, F, F]])

    def test_ranks_that_vary_over_a_stack(self):
        """The same for each edge of each element, at widths that no rank reaches."""
        ranks = [self.rng.integers(0, width, (edges, 2, 6)) for edges, width in ((3, 4), (3, 5), (4, 6), (4, 7))]
        masks = ufv_make_frame_masks(*ranks, nD=4, nU=5, rL=6, rR=7)
        self.assertEqual([m.shape for m in masks], [(3, 2, 6, 4), (3, 2, 6, 5), (4, 2, 6, 6), (4, 2, 6, 7)])
        for rank, mask in zip(ranks, masks):
            for edge in np.ndindex(*rank.shape):
                self.assertEqual(np.flatnonzero(mask[edge]).tolist(), list(range(rank[edge])))

    def test_refuses_a_width_below_a_rank(self):
        """One edge of one element is enough, whichever edge it is, a boundary leg too. The error names the function and the width."""
        widths = dict(nD=3, nU=4, rL=5, rR=6)
        for k, (name, width) in enumerate(widths.items()):
            for edge in range(3 if name in ('nD', 'nU') else 4):
                ranks = [np.ones((edges, 2), dtype=int) for edges in (3, 3, 4, 4)]
                ranks[k][edge, 1] = width
                ufv_make_frame_masks(*ranks, **widths)                          # wide enough
                ranks[k][edge, 1] = width + 1
                with self.subTest(name, edge=edge), self.assertRaisesRegex(ValueError, r'ufv_make_frame_masks: .*\b%s=' % name):
                    ufv_make_frame_masks(*ranks, **widths)

    def test_refuses_ranks_that_do_not_fit(self):
        """There is one more bond than there are modes, the four have one stack, and a rank is an integer: each wrong in one of the four."""
        good = [np.ones((edges, 2), dtype=int) for edges in (3, 3, 4, 4)]
        for k, name in enumerate(('down', 'up', 'left', 'right')):
            for what, wrong, error in [('an edge too few', good[k][1:], ValueError), ('a stack of one', good[k][:, :1], ValueError),
                                       ('no stack', good[k][:, 0], ValueError), ('no integers', 1.5 * good[k], ValueError),
                                       ('one rank for all edges', 1, TypeError)]:
                with self.subTest(what, ranks=name), self.assertRaisesRegex(error, 'ufv_make_frame_masks'):
                    ufv_make_frame_masks(*good[:k], wrong, *good[k + 1:], nD=3, nU=3, rL=3, rR=3)

    def test_refuses_a_negative_rank_in_a_sequence(self):
        """A rank is at least 0."""
        with self.assertRaisesRegex(ValueError, 'ufv_make_frame_masks'):
            ufv_make_frame_masks([1, -1], [1, 1], [1, 1, 1], [1, 1, 1], nD=3, nU=3, rL=3, rR=3)

    def test_refuses_a_negative_rank_in_an_array(self):
        """The same for ranks over a stack. One edge of one element is enough."""
        for k, name in enumerate(('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks')):
            ranks = [np.ones((edges, 2), dtype=int) for edges in (3, 3, 4, 4)]
            ranks[k][1, 1] = -1
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_make_frame_masks.*%s' % name):
                ufv_make_frame_masks(*ranks, nD=3, nU=3, rL=3, rR=3)


class TestUfvApplyFrameMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The real entries as they are, and zero elsewhere: at the slots that are not real, and past the mode sizes. The input stays as it was."""
        for name, options in FRAMES.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                arrays = [A.copy() for A in frame.supercores]
                masked = ufv_apply_frame_masks(frame.supercores, frame.shape, masks.data)
                for A, given, before, real in zip(masked, frame.supercores, arrays, ref.frame_real_slots(frame.shape, frame.N, masks)):
                    assert_close(A, np.where(real, before, 0.0))
                    assert_close(given, before)

    def test_refuses_what_does_not_fit(self):
        """Each width of the four masks, their d and stack, and the mode sizes."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3))
        cores, shape, arrays = frame.supercores, frame.shape, masks.data
        cases = [('the width of ' + name, (cores, shape, arrays[:k] + (arrays[k][..., 1:],) + arrays[k + 1:]), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d of the masks',              (cores, shape, tuple(m[1:] for m in arrays)), ValueError),
                  ('d rows of left',              (cores, shape, (arrays[0], arrays[1], arrays[2][:-1], arrays[3])), ValueError),
                  ('a stack axis of size one',    (cores, shape, tuple(m[:, :, 1:2] for m in arrays)), ValueError),
                  ('the first stack axis alone',  (cores, shape, tuple(m[:, :, 0] for m in arrays)), ValueError),
                  ('a mode size too few',         (cores, shape[1:], arrays), ValueError),
                  ('a mode larger than N',        (cores, (4, 5, 8), arrays), ValueError),
                  ('no masks',                    (cores, shape, None), TypeError)]
        for name, args, error in cases:
            with self.subTest(name), self.assertRaisesRegex(error, 'ufv_apply_frame_masks'):
                ufv_apply_frame_masks(*args)


class TestUfvApplyCoordinatesMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(5)

    def test_definition(self):
        """The entries whose legs are all real, and within the mode sizes, as they are, and zero elsewhere. The masks differ over the whole stack S. The
        input stays as it was."""
        for shape, N, S in [((7, 8, 9), 10, ()), ((7, 8, 9), 9, (2, 3)), ((7,), 8, (2,)), ((8, 8), 8, (4, 2, 3))]:
            with self.subTest(shape=shape, N=N, S=S):
                d = len(shape)
                V, H = self.rng.standard_normal((d,) + S + (5, N)), self.rng.standard_normal((d,) + S + (6, 4, 7))
                before = V.copy(), H.copy()
                masks = tuple(ref.random_masks(self.rng, d, S, width) for width in (4, 5, 6, 7))
                masked = ufv_apply_coordinates_masks((V, H), shape, masks)
                for A, given, A_before, real in zip(masked, (V, H), before, coordinate_real_slots(shape, N, *masks)):
                    assert_close(A, np.where(real, A_before, 0.0))
                    assert_close(given, A_before)

    def test_refuses_what_does_not_fit(self):
        """Each width of the four masks, their stack, the mode sizes, and the masks of a frame, which have a row more."""
        pair, shape = (np.zeros((3, 4, 2, 5, 9)), np.zeros((3, 4, 2, 6, 4, 7))), (7, 8, 9)
        arrays = tuple(ref.random_masks(self.rng, 3, (4, 2), width) for width in (4, 5, 6, 7))
        cases = [('the width of ' + name, (pair, shape, arrays[:k] + (arrays[k][..., 1:],) + arrays[k + 1:]), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('the masks of a frame',  (pair, shape, random_frame_masks(self.rng, (4, 2))), ValueError),
                  ('the masks of C alone',  (pair, shape, tuple(m[:, 0] for m in arrays)), ValueError),
                  ('K of size one',         (pair, shape, tuple(m[:, :1] for m in arrays)), ValueError),
                  ('a mode size too few',   (pair, shape[1:], arrays), ValueError),
                  ('a mode larger than N',  (pair, (7, 8, 10), arrays), ValueError),
                  ('no masks',              (pair, shape, None), TypeError)]
        for name, args, error in cases:
            with self.subTest(name), self.assertRaisesRegex(error, 'ufv_apply_coordinates_masks'):
                ufv_apply_coordinates_masks(*args)


class TestUfvCoordinateShapes(unittest.TestCase):
    def frame(self, C):
        """Four arrays that fit together, with d = 3, nD = 4, N = 9, nU = 5, rL = 6 and rR = 7."""
        return tuple(np.zeros((3,) + C + core) for core in ((4, 9), (6, 5, 7), (6, 4, 6), (7, 4, 7)))

    def test_definition(self):
        """V has the up edge and a mode, and H the left, the down and the right edge, each with the frame's d and stack."""
        for C in [(), (2,), (2, 8)]:
            with self.subTest(C=C):
                self.assertEqual(ufv_coordinate_shapes(self.frame(C)), ((3,) + C + (5, 9), (3,) + C + (6, 4, 7)))

    def test_refuses_what_is_not_a_frame(self):
        """Cores whose widths differ, and a T3's two supercores."""
        D, U, L, R = self.frame((2,))
        for name, frame, error in [('nD', (D[..., 1:, :], U, L, R), ValueError), ('rL', (D, U[..., 1:, :, :], L, R), ValueError),
                                   ('rR', (D, U[..., 1:], L, R), ValueError), ('two supercores', (D, L), TypeError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'ufv_coordinate_shapes'):
                ufv_coordinate_shapes(frame)


class TestUtvApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(6)

    def test_definition(self):
        """The real entries of the frame and of the coordinates as they are, and zero elsewhere, for each of a stack K of vectors at each frame. The input
        stays as it was."""
        for name, (options, K) in VECTORS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                pair, (down, up, left, right) = ref.random_tangent(self.rng, frame, masks, K).coordinates, masks.data
                before = [A.copy() for A in frame.supercores + pair]
                masked_frame, masked_pair = utv_apply_masks(frame.supercores, pair, frame.shape, masks.data)
                over_K = tuple(range(1, 1 + len(K)))
                real = ref.frame_real_slots(frame.shape, frame.N, masks)
                real += tuple(np.expand_dims(m, over_K) for m in coordinate_real_slots(frame.shape, frame.N, down, up, left[:-1], right[1:]))
                for A, given, A_before, m in zip(masked_frame + masked_pair, frame.supercores + pair, before, real):
                    assert_close(A, np.where(m, A_before, 0.0))
                    assert_close(given, A_before)

    def test_refuses_what_does_not_fit(self):
        """Each width of the four masks, coordinates of another frame's widths or stack, the mode sizes, and no masks."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3))
        (V, H), cores, shape, arrays = ref.random_tangent(self.rng, frame, masks, K=(4,)).coordinates, frame.supercores, frame.shape, masks.data
        cases = [('the width of ' + name, (cores, (V, H), shape, arrays[:k] + (arrays[k][..., 1:],) + arrays[k + 1:]), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('nU of V',                   (cores, (V[..., 1:, :], H), shape, arrays), ValueError),
                  ('rL of H',                   (cores, (V, H[..., 1:, :, :]), shape, arrays), ValueError),
                  ('the last axis of C alone',  (cores, (V[:, 0, 0], H[:, 0, 0]), shape, arrays), ValueError),
                  ('size one in C',             (cores, (V[:, :, :1], H[:, :, :1]), shape, arrays), ValueError),
                  ('a mode larger than N',      (cores, (V, H), (4, 5, 8), arrays), ValueError),
                  ('no masks',                  (cores, (V, H), shape, None), TypeError)]
        for name, args, error in cases:
            with self.subTest(name), self.assertRaisesRegex(error, 'utv_apply_masks'):
                utv_apply_masks(*args)


if __name__ == '__main__':
    unittest.main()
