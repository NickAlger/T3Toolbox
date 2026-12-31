# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""A uniform frame, its masks, and what stands at a frame, as objects: the arrays they hold, the sizes that are read from them, and what they refuse.

- ``UT3FrameSupercores`` is four arrays and the mode sizes ``shape``, each at most ``N``: ``D``, ``(d,) + C + (nD, N)``; ``U``, ``(d,) + C + (rL, nU, rR)``;
  ``L``, ``(d,) + C + (rL, nD, rL)``; ``R``, ``(d,) + C + (rR, nD, rR)``.
- ``UT3FrameMasks`` is four boolean arrays, ``(d,) + C + (nD,)``, ``(d,) + C + (nU,)``, ``(d+1,) + C + (rL,)`` and ``(d+1,) + C + (rR,)``. The rank of an edge is
  the number of its real slots.
- A vector and a covector are a frame and a pair ``(V, H)`` of arrays, ``(d,) + K + C + (nU, N)`` and ``(d,) + K + C + (rL, nD, rR)``. A point is a frame and
  such a pair, its centers, without ``K``.
- ``frame_apply_masks`` and ``tangent_apply_masks`` put zeros in the padding.
"""
import dataclasses
import importlib.util
import itertools
import unittest

import numpy as np

import t3toolbox.safety as safety
import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

HAS_JAX = importlib.util.find_spec('jax') is not None
POINT, VECTOR, COVECTOR = AT_A_FRAME = (ut3.UT3BasePointSupercores, ut3.UT3TangentSupercores, ut3.UT3CotangentSupercores)
K_AND_C = [((), ()), ((4,), ()), ((), (2,)), ((4,), (2,))]

FRAMES = {
    'no stack':                              dict(),
    'two stack axes':                        dict(stack=(2, 3)),
    'one mode':                              dict(shape=(4,), stack=(2,)),
    'every mode as wide as the axis':        dict(shape=(5, 5), N=5),
    'the largest mode as wide as the axis':  dict(N=6),
    'a mode axis much wider than any mode':  dict(shape=(4, 5), N=10),
    'legs of rank 0, and of the width':      dict(stack=(2,), legs=(np.array([0, 5]), np.array([6, 0]))),
    'down ranks above the modes':            dict(shape=(2, 3, 6), stack=(2, 3), nD=7),
}

VECTORS = {                                       # the frame, and the stack K of vectors there
    'one vector':                             (dict(), ()),
    'two axes of vectors at one frame':       (dict(N=6), (4, 2)),
    'a vector at each frame of two axes':     (dict(stack=(2, 3)), ()),
    'vectors at each frame':                  (dict(stack=(2, 3)), (4,)),
    'as many vectors as frames, one mode':    (dict(shape=(4,), stack=(2,)), (2,)),
    'down ranks above the modes':             (dict(shape=(2, 3, 6), stack=(2, 3), nD=7), (4,)),
}


def random_arrays(rng, stack=()):
    """Four arrays that fit together as ``D, U, L, R``, with d = 3, N = 9, nD = 4, nU = 5, rL = 6 and rR = 7. They are for the mode sizes ``(7, 8, 9)``."""
    return [rng.standard_normal((3,) + stack + core) for core in ((4, 9), (6, 5, 7), (6, 4, 6), (7, 4, 7))]


def random_pair(rng, stack=()):
    """Two arrays that fit in the slots of that frame, as ``V, H``."""
    return tuple(rng.standard_normal((3,) + stack + core) for core in ((5, 9), (6, 4, 7)))


def pair_of(p):
    """The two arrays that stand at the frame of ``p``."""
    return p.centers if isinstance(p, POINT) else p.coordinates


def random_at_a_frame(rng, cls, K=(4,), C=(2,)):
    """A point, or a stack ``K`` of vectors or covectors, at a frame with the stack ``C``."""
    frame, masks = ref.random_frame(rng, stack=C)
    return cls(frame, ref.random_tangent(rng, frame, masks, K=() if cls is POINT else K).coordinates)


def assert_same(arrays, expected, shape):
    """The arrays of a frame, or a pair at one, are the expected ones. The first, ``D`` or ``V``, is compared within the mode sizes."""
    assert len(arrays) == len(expected)
    for i, N_i in enumerate(shape):
        assert_close(arrays[0][i, ..., :N_i], expected[0][i, ..., :N_i])
    for A, B in zip(arrays[1:], expected[1:]):
        assert_close(A, B)


class TestUT3FrameSupercores(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_parts_and_sizes(self):
        """The four arrays as given; d, the widths, the stack and the mode sizes, all different from one another."""
        for stack in [(), (2,), (2, 8)]:
            with self.subTest(stack=stack):
                arrays = random_arrays(self.rng, stack)
                frame = ut3.UT3FrameSupercores(*arrays, (7, 8, 9))
                assert_same(frame.supercores, arrays, (7, 8, 9))
                assert_same((frame.down_tucker_supercore, frame.up_tt_supercore, frame.left_tt_supercore, frame.right_tt_supercore), arrays, (7, 8, 9))
                self.assertEqual((frame.d, frame.N, frame.nD, frame.nU, frame.rL, frame.rR), (3, 9, 4, 5, 6, 7))
                self.assertEqual((frame.stack_shape, frame.shape), (stack, (7, 8, 9)))

    def test_mode_sizes_given_otherwise(self):
        """Mode sizes in a list, or integers of numpy, are held as a tuple with a hash: under jax they are part of the key of a compiled program."""
        for name, shape in [('a list', [7, 8, 9]), ('an array', np.array([7, 8, 9]))]:
            with self.subTest(name):
                held = ut3.UT3FrameSupercores(*random_arrays(self.rng), shape).shape
                self.assertEqual((held, type(held), hash(held)), ((7, 8, 9), tuple, hash((7, 8, 9))))

    def test_coordinate_shapes(self):
        """The shapes of V and H at the frame, without its stack: V has the up edge and a mode, H the left, the down and the right edge."""
        for stack in [(), (2, 8)]:
            with self.subTest(stack=stack):
                frame = ut3.UT3FrameSupercores(*random_arrays(self.rng, stack), (7, 8, 9))
                self.assertEqual(frame.coordinate_shapes, ((3, 5, 9), (3, 6, 4, 7)))

    def test_repr(self):
        """It names the class and each size."""
        text = repr(ut3.UT3FrameSupercores(*random_arrays(self.rng, (2, 8)), (7, 8, 9)))
        for part in ('UT3FrameSupercores', '(7, 8, 9)', 'N=9', 'nD=4', 'nU=5', 'rL=6', 'rR=7', '(2, 8)'):
            with self.subTest(part):
                self.assertIn(part, text)

    def test_refuses_parts_that_do_not_fit(self):
        """Each size that two of the parts share, wrong in one of them; also in unsafe mode."""
        D, U, L, R = random_arrays(self.rng, (2, 8))
        shape = (7, 8, 9)
        ut3.UT3FrameSupercores(D, U, L, R, shape)                               # these fit
        for name, parts, error in [
            ('d of D',                          (D[1:], U, L, R, shape), ValueError),
            ('d of U',                          (D, U[1:], L, R, shape), ValueError),
            ('d of L',                          (D, U, L[1:], R, shape), ValueError),
            ('d of R',                          (D, U, L, R[1:], shape), ValueError),
            ('a stack axis of size one in D',   (D[:, 1:], U, L, R, shape), ValueError),
            ('a stack axis of size one in U',   (D, U[:, 1:], L, R, shape), ValueError),
            ('a stack axis of size one in L',   (D, U, L[:, 1:], R, shape), ValueError),
            ('a stack axis of size one in R',   (D, U, L, R[:, 1:], shape), ValueError),
            ('a stack axis too few in R',       (D, U, L, R[:, 0], shape), ValueError),
            ('nD of D',                         (D[..., 1:, :], U, L, R, shape), ValueError),
            ('nD of L',                         (D, U, L[..., 1:, :], R, shape), ValueError),
            ('nD of R',                         (D, U, L, R[..., 1:, :], shape), ValueError),
            ('rL of U',                         (D, U[..., 1:, :, :], L, R, shape), ValueError),
            ('rL of L, its left bond',          (D, U, L[..., 1:, :, :], R, shape), ValueError),
            ('rL of L, its right bond',         (D, U, L[..., 1:], R, shape), ValueError),
            ('rR of U',                         (D, U[..., 1:], L, R, shape), ValueError),
            ('rR of R, its left bond',          (D, U, L, R[..., 1:, :, :], shape), ValueError),
            ('rR of R, its right bond',         (D, U, L, R[..., 1:], shape), ValueError),
            ('U, L, D, R',                      (U, L, D, R, shape), ValueError),
            ('ragged Tucker cores',             (tuple(D), U, L, R, shape), TypeError),
            ('ragged TT cores',                 (D, U, tuple(L), R, shape), TypeError),
            ('no U',                            (D, None, L, R, shape), TypeError),
            ('a mode size too few',             (D, U, L, R, (7, 8)), ValueError),
            ('a mode larger than N',            (D, U, L, R, (7, 10, 9)), ValueError),
            ('a negative mode size',            (D, U, L, R, (7, -8, 9)), ValueError),
            ('a mode size that is no integer',  (D, U, L, R, (7, 8.5, 9)), TypeError),
        ]:
            with self.subTest(name):
                with self.assertRaisesRegex(error, 'UT3FrameSupercores'):
                    ut3.UT3FrameSupercores(*parts)
                with safety.unsafe(), self.assertRaisesRegex(error, 'UT3FrameSupercores'):
                    ut3.UT3FrameSupercores(*parts)

    def test_smallest_sizes(self):
        """At least one mode: a limitation. A width may be 0."""
        with self.assertRaisesRegex(ValueError, 'UT3FrameSupercores'):
            ut3.UT3FrameSupercores(*(np.zeros((0,) + core) for core in ((2, 5), (3, 2, 3), (3, 2, 3), (3, 2, 3))), ())
        ut3.UT3FrameSupercores(*(np.zeros((2,) + core) for core in ((0, 5), (0, 0, 0), (0, 0, 0), (0, 0, 0))), (4, 5))

    def test_every_rank_zero(self):
        """At widths of 1 without a real slot, whatever stands in the padding, the tensor of a vector is zero."""
        masks = ut3.UT3FrameMasks(*(np.zeros((edges, 1), dtype=bool) for edges in (3, 3, 4, 4)))
        frame, _ = ref.random_frame(self.rng, masks=masks)
        v = ref.random_tangent(self.rng, frame, masks)
        np.testing.assert_array_equal(ut3.tangent_to_dense(v, masks), np.zeros(frame.shape))

    def test_parts_are_not_replaced(self):
        """The object is frozen, so parts that fitted when it was made still do."""
        frame, _ = ref.random_frame(self.rng)
        for field in dataclasses.fields(frame):
            with self.subTest(field.name), self.assertRaises(dataclasses.FrozenInstanceError):
                setattr(frame, field.name, getattr(frame, field.name))

    def test_copy(self):
        """The same numbers, in arrays of its own: writing to the arrays of the one leaves the other as it was."""
        for stack in ((), (2,)):
            with self.subTest(stack=stack):
                frame, _ = ref.random_frame(self.rng, stack=stack)
                arrays = [A.copy() for A in frame.supercores]
                copy = frame.copy()
                for A in frame.supercores:
                    A[:] = 0.0
                assert_same(copy.supercores, arrays, frame.shape)
                self.assertEqual(copy.shape, frame.shape)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same numbers on the other library."""
        for stack in ((), (2,)):
            with self.subTest(stack=stack):
                frame = ut3.UT3FrameSupercores(*random_arrays(self.rng, stack), (7, 8, 9))
                on_jax = frame.to_jax()
                back = on_jax.to_numpy()
                for other in (on_jax, back):
                    assert_same(other.supercores, frame.supercores, frame.shape)
                    self.assertEqual(other.shape, frame.shape)
                self.assertNotIn(np.ndarray, [type(A) for A in on_jax.supercores])
                self.assertEqual([type(A) for A in back.supercores], [np.ndarray] * 4)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_contains_jax(self):
        """True if one of the four arrays is on jax, whichever it is."""
        frame, _ = ref.random_frame(self.rng)
        on_jax = frame.to_jax()
        self.assertIs(frame.contains_jax, False)
        self.assertIs(on_jax.contains_jax, True)
        for k, name in enumerate('DULR'):
            arrays = list(frame.supercores)
            arrays[k] = on_jax.supercores[k]
            with self.subTest(name):
                self.assertIs(ut3.UT3FrameSupercores(*arrays, frame.shape).contains_jax, True)

    def test_equality_is_refused(self):
        """``==`` could mean several things: the error names the function to call. An object is equal to itself, and has no hash."""
        frame, _ = ref.random_frame(self.rng)
        self.assertTrue(frame == frame)
        for name, call in [('==', lambda: frame == frame.copy()), ('!=', lambda: frame != frame.copy())]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, r'ut3\.frame_allclose'):
                call()
        with self.assertRaises(TypeError):
            hash(frame)


class TestPointsVectorsAndCovectors(unittest.TestCase):
    """What the three classes of things at a frame hold, and what they refuse."""

    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_parts_and_sizes_of_vectors_and_covectors(self):
        """The frame and the two arrays as given; d and the mode sizes; the stacks K, of vectors, and K + C, the whole."""
        for cls in (VECTOR, COVECTOR):
            for K, C in [((), ()), ((8,), ()), ((), (2, 8)), ((2,), (2,)), ((4,), (2, 8)), ((4, 3), (2,))]:
                with self.subTest(cls=cls.__name__, K=K, C=C):
                    frame, pair = ut3.UT3FrameSupercores(*random_arrays(self.rng, C), (7, 8, 9)), random_pair(self.rng, K + C)
                    v = cls(frame, pair)
                    assert_same(v.frame.supercores, frame.supercores, frame.shape)
                    assert_same(v.coordinates, pair, frame.shape)
                    assert_same((v.tucker_coordinates, v.tt_coordinates), pair, frame.shape)
                    self.assertEqual((v.d, v.shape, v.stack_shape, v.tangent_stack_shape), (3, (7, 8, 9), K + C, K))

    def test_parts_and_sizes_of_points(self):
        """The frame and the two centers as given; d, the mode sizes, and the stack C."""
        for C in [(), (2,), (2, 8)]:
            with self.subTest(C=C):
                frame, pair = ut3.UT3FrameSupercores(*random_arrays(self.rng, C), (7, 8, 9)), random_pair(self.rng, C)
                p = POINT(frame, pair)
                assert_same(p.frame.supercores, frame.supercores, frame.shape)
                assert_same(p.centers, pair, frame.shape)
                assert_same((p.tucker_centers, p.tt_centers), pair, frame.shape)
                self.assertEqual((p.d, p.shape, p.stack_shape), (3, (7, 8, 9), C))

    def test_repr(self):
        """It names the class, and what the frame prints; of vectors and covectors also K, here with sizes that no other axis has."""
        frame = ut3.UT3FrameSupercores(*random_arrays(self.rng, (2, 8)), (7, 8, 9))
        for cls, K in [(POINT, ()), (VECTOR, (11, 12)), (COVECTOR, (11, 12))]:
            text = repr(cls(frame, random_pair(self.rng, K + (2, 8))))
            for part in [cls.__name__, repr(frame)] + [str(K)] * (cls is not POINT):
                with self.subTest(part, cls=cls.__name__):
                    self.assertIn(part, text)

    def test_a_pair_given_as_a_list(self):
        """It is taken, and held as a tuple, which cannot be written to."""
        frame = ut3.UT3FrameSupercores(*random_arrays(self.rng), (7, 8, 9))
        for cls in AT_A_FRAME:
            with self.subTest(cls=cls.__name__):
                self.assertIs(type(pair_of(cls(frame, list(random_pair(self.rng))))), tuple)

    def test_refuses_parts_that_do_not_fit(self):
        """Each size that the pair shares with the frame or within itself, wrong in one of the two arrays; also in unsafe mode."""
        frame, (V, H) = ut3.UT3FrameSupercores(*random_arrays(self.rng, (2, 8)), (7, 8, 9)), random_pair(self.rng, (2, 8))
        K_V, K_H = random_pair(self.rng, (4, 2, 8))
        cases = [('d of V',                       frame, (V[1:], H), ValueError),
                 ('d of H',                       frame, (V, H[1:]), ValueError),
                 ('nU of V',                      frame, (V[..., 1:, :], H), ValueError),
                 ('N of V',                       frame, (V[..., 1:], H), ValueError),
                 ('rL of H',                      frame, (V, H[..., 1:, :, :]), ValueError),
                 ('nD of H',                      frame, (V, H[..., 1:, :]), ValueError),
                 ('rR of H',                      frame, (V, H[..., 1:]), ValueError),
                 ('a stack axis of size one',     frame, (V[:, 1:], H[:, 1:]), ValueError),
                 ('the first stack axis alone',   frame, (V[:, :, 0], H[:, :, 0]), ValueError),
                 ('the second stack axis alone',  frame, (V[:, 0], H[:, 0]), ValueError),
                 ('the stack C turned',           frame, (V.swapaxes(1, 2), H.swapaxes(1, 2)), ValueError),
                 ('K on V alone',                 frame, (K_V, H), ValueError),
                 ('K on H alone',                 frame, (V, K_H), ValueError),
                 ('H, V',                         frame, (H, V), ValueError),
                 ('one array',                    frame, (V,), TypeError),
                 ('three arrays',                 frame, (V, H, H), TypeError),
                 ('ragged coordinates',           frame, (tuple(V), H), TypeError),
                 ('no pair',                      frame, None, TypeError),
                 ('the bare arrays of a frame',   frame.supercores, (V, H), TypeError),
                 ('no frame',                     None, (V, H), TypeError)]
        of_a_point = [('a stack K of centers', frame, (K_V, K_H), ValueError)]
        of_vectors = [('two K', frame, (K_V, K_H[:, 1:]), ValueError), ('C + K', frame, tuple(np.moveaxis(A, 1, 3) for A in (K_V, K_H)), ValueError)]
        for cls in AT_A_FRAME:
            for name, given_frame, pair, error in cases + (of_a_point if cls is POINT else of_vectors):
                with self.subTest(name, cls=cls.__name__):
                    with self.assertRaisesRegex(error, cls.__name__):
                        cls(given_frame, pair)
                    with safety.unsafe(), self.assertRaisesRegex(error, cls.__name__):
                        cls(given_frame, pair)

    def test_parts_are_not_replaced(self):
        """The objects are frozen."""
        for cls in AT_A_FRAME:
            p = random_at_a_frame(self.rng, cls)
            for field in dataclasses.fields(p):
                with self.subTest(field.name, cls=cls.__name__), self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(p, field.name, getattr(p, field.name))

    def test_copy(self):
        """The same numbers in the same class, in arrays of its own, those of the frame included."""
        for cls, (K, C) in itertools.product(AT_A_FRAME, K_AND_C):
            with self.subTest(cls=cls.__name__, K=K, C=C):
                p = random_at_a_frame(self.rng, cls, K, C)
                cores, pair = [A.copy() for A in p.frame.supercores], [A.copy() for A in pair_of(p)]
                copy = p.copy()
                for A in p.frame.supercores + pair_of(p):
                    A[:] = 0.0
                self.assertIs(type(copy), cls)
                assert_same(copy.frame.supercores, cores, p.shape)
                assert_same(pair_of(copy), pair, p.shape)
                self.assertEqual(copy.shape, p.shape)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same numbers in the same class on the other library, those of the frame included."""
        for cls, (K, C) in itertools.product(AT_A_FRAME, K_AND_C):
            with self.subTest(cls=cls.__name__, K=K, C=C):
                p = random_at_a_frame(self.rng, cls, K, C)
                on_jax = p.to_jax()
                back = on_jax.to_numpy()
                for other in (on_jax, back):
                    self.assertIs(type(other), cls)
                    assert_same(other.frame.supercores, p.frame.supercores, p.shape)
                    assert_same(pair_of(other), pair_of(p), p.shape)
                    self.assertEqual(other.shape, p.shape)
                self.assertNotIn(np.ndarray, [type(A) for A in on_jax.frame.supercores + pair_of(on_jax)])
                self.assertEqual([type(A) for A in back.frame.supercores + pair_of(back)], [np.ndarray] * 6)

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_contains_jax(self):
        """True if one of the arrays is on jax: one of the pair, or one of the frame."""
        for cls in AT_A_FRAME:
            p = random_at_a_frame(self.rng, cls)
            on_jax = p.to_jax()
            (D, U, L, R), (V, H) = p.frame.supercores, pair_of(p)
            for name, frame, pair, expected in [('none', p.frame, (V, H), False), ('all', on_jax.frame, pair_of(on_jax), True),
                                                ('V', p.frame, (pair_of(on_jax)[0], H), True), ('H', p.frame, (V, pair_of(on_jax)[1]), True),
                                                ('R', ut3.UT3FrameSupercores(D, U, L, on_jax.frame.right_tt_supercore, p.shape), (V, H), True)]:
                with self.subTest(name, cls=cls.__name__):
                    self.assertIs(cls(frame, pair).contains_jax, expected)

    def test_equality_is_refused(self):
        """``==`` could mean several things: the error names the function to call. An object is equal to itself, and has no hash."""
        for cls, function in [(POINT, 'base_point_allclose'), (VECTOR, 'tangent_allclose'), (COVECTOR, 'cotangent_allclose')]:
            p = random_at_a_frame(self.rng, cls)
            with self.subTest(cls=cls.__name__):
                self.assertTrue(p == p)
                with self.assertRaisesRegex(TypeError, r'ut3\.' + function):
                    p == p.copy()
                with self.assertRaises(TypeError):
                    hash(p)


class TestUT3FrameMasks(unittest.TestCase):
    NAMES = ('down_mask', 'up_mask', 'frame_left_mask', 'frame_right_mask')

    def setUp(self):
        self.rng = np.random.default_rng(2)

    def random_arrays(self, stack=()):
        """Four boolean arrays that fit together, for d = 3, nD = 4, nU = 5, rL = 6 and rR = 7."""
        return [ref.random_masks(self.rng, edges, stack, width) for edges, width in ((3, 4), (3, 5), (4, 6), (4, 7))]

    def test_parts_stack_and_ranks(self):
        """The four arrays as given, the stack, and the rank of every edge: the number of its real slots, wherever they are, from none to all."""
        for stack in [(), (2,), (2, 8)]:
            with self.subTest(stack=stack):
                ranks = [self.rng.integers(0, width + 1, (edges,) + stack) for edges, width in ((3, 4), (3, 5), (4, 6), (4, 7))]
                arrays = [ref.random_masks(self.rng, len(rank), stack, width, rank) for rank, width in zip(ranks, (4, 5, 6, 7))]
                masks = ut3.UT3FrameMasks(*arrays)
                for name, held, by_name, array in zip(self.NAMES, masks.data, (getattr(masks, name) for name in self.NAMES), arrays):
                    np.testing.assert_array_equal(held, array, name)
                    np.testing.assert_array_equal(by_name, array, name)
                for name, rank in zip(('down_ranks', 'up_ranks', 'left_ranks', 'right_ranks'), ranks):
                    np.testing.assert_array_equal(getattr(masks, name), rank, name)
                self.assertEqual(masks.stack_shape, stack)

    def test_repr(self):
        """It names the class, the widths and the stack, and gives for each edge its rank, or the smallest and the largest over the stack."""
        ranks = ([1, 4, 2], [5, 3, 1], [2, 6, 1, 3], [1, 2, 7, 4])
        one = ut3.UT3FrameMasks(*(ref.random_masks(self.rng, len(rank), (), width, rank) for rank, width in zip(ranks, (4, 5, 6, 7))))
        down = ref.random_masks(self.rng, 3, (2,), 4, np.array([[1, 3], [2, 2], [4, 0]]))
        two = ut3.UT3FrameMasks(down, *self.random_arrays((2,))[1:])
        for masks, parts in [(one, ('UT3FrameMasks', 'down_ranks=[1 4 2]', 'up_ranks=[5 3 1]', 'left_ranks=[2 6 1 3]', 'right_ranks=[1 2 7 4]',
                                    'nD=4', 'nU=5', 'rL=6', 'rR=7')),
                             (two, ('down_ranks=[1-3 2 0-4]', '(2,)'))]:
            for part in parts:
                with self.subTest(part):
                    self.assertIn(part, repr(masks))

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_repr_of_traced_masks(self):
        """In a compiled function that takes the masks: the class, the number of edges, the widths and the stack. The ranks have no values there."""
        import jax
        texts = []
        jax.jit(lambda masks: texts.append(repr(masks)))(ut3.UT3FrameMasks(*self.random_arrays((2, 8))))
        for part in ('UT3FrameMasks', 'down_ranks=[3 traced]', 'left_ranks=[4 traced]', 'nD=4', 'nU=5', 'rL=6', 'rR=7', '(2, 8)'):
            with self.subTest(part):
                self.assertIn(part, texts[0])

    def test_refuses_parts_that_do_not_fit(self):
        """One d, one stack, d + 1 rows of left and right masks, and booleans, each wrong in one of the four; also in unsafe mode."""
        arrays = self.random_arrays((2, 8))
        for k, name in enumerate(self.NAMES):
            for what, wrong, error in [('d', arrays[k][1:], ValueError), ('a stack axis of size one', arrays[k][:, 1:], ValueError),
                                       ('a stack axis too few', arrays[k][:, 0], ValueError), ('numbers', 1 * arrays[k], ValueError),
                                       ('None', None, (TypeError, ValueError))]:
                parts = arrays[:k] + [wrong] + arrays[k + 1:]
                with self.subTest(what, mask=name):
                    with self.assertRaisesRegex(error, 'UT3FrameMasks'):
                        ut3.UT3FrameMasks(*parts)
                    with safety.unsafe(), self.assertRaisesRegex(error, 'UT3FrameMasks'):
                        ut3.UT3FrameMasks(*parts)

    def test_smallest_sizes(self):
        """At least one mode: a limitation. A width may be 0."""
        with self.assertRaisesRegex(ValueError, 'UT3FrameMasks'):
            ut3.UT3FrameMasks(*(np.zeros(size, dtype=bool) for size in ((0, 2), (0, 2), (1, 3), (1, 3))))
        ut3.UT3FrameMasks(*(np.zeros((edges, 0), dtype=bool) for edges in (2, 2, 3, 3)))

    def test_never_changes(self):
        """Masks are the key of a compiled program: writing to the arrays they were made from does not reach them, and they cannot be written to."""
        arrays = self.random_arrays()
        masks, expected = ut3.UT3FrameMasks(*arrays), [m.copy() for m in arrays]
        for name, given, held, mask in zip(self.NAMES, arrays, masks.data, expected):
            with self.subTest(name):
                given[:] = ~given
                np.testing.assert_array_equal(held, mask)
                with self.assertRaises(ValueError):
                    held[0, 0] = True
                with self.assertRaises(dataclasses.FrozenInstanceError):
                    setattr(masks, name, held)

    def test_equality(self):
        """Masks made anew with the same entries are equal with one hash. With one real slot of one edge at another place, in any of the four, they are not
        equal, though the ranks are the same; nor are the bare arrays."""
        arrays = self.random_arrays((2, 8))
        masks, again = ut3.UT3FrameMasks(*arrays), ut3.UT3FrameMasks(*arrays)
        self.assertTrue(masks == again)
        self.assertEqual(hash(masks), hash(again))
        self.assertFalse(masks == tuple(arrays))
        for k, name in enumerate(self.NAMES):
            moved = [m.copy() for m in arrays]
            moved[k][-1, 1, 2] = np.roll(moved[k][-1, 1, 2], 1)                 # a rank that is not 0 and not the width
            with self.subTest(name):
                self.assertFalse(masks == ut3.UT3FrameMasks(*moved))
                self.assertTrue(masks != ut3.UT3FrameMasks(*moved))

    @unittest.skipUnless(HAS_JAX, 'needs jax')
    def test_to_jax_and_to_numpy(self):
        """The same entries on the other library."""
        for stack in [(), (2, 3)]:
            with self.subTest(stack=stack):
                masks = ut3.UT3FrameMasks(*self.random_arrays(stack))
                on_jax = masks.to_jax()
                back = on_jax.to_numpy()
                for other in (on_jax, back):
                    for m, expected in zip(other.data, masks.data):
                        np.testing.assert_array_equal(m, expected)
                self.assertNotIn(np.ndarray, [type(m) for m in on_jax.data])
                self.assertEqual([type(m) for m in back.data], [np.ndarray] * 4)


class TestFrameApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_definition(self):
        """The real entries as they are, and zero elsewhere: at the slots that are not real, and past the mode sizes. The frame given stays as it was."""
        for name, options in FRAMES.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                arrays = [A.copy() for A in frame.supercores]
                masked = ut3.frame_apply_masks(frame, masks)
                for A, given, before, real in zip(masked.supercores, frame.supercores, arrays, ref.frame_real_slots(frame.shape, frame.N, masks)):
                    assert_close(A, np.where(real, before, 0.0))
                    assert_close(given, before)
                self.assertEqual(masked.shape, frame.shape)

    def test_every_slot_real(self):
        """With ``None`` for the masks only what is past the mode sizes becomes zero."""
        for C in [(), (2, 3)]:
            with self.subTest(C=C):
                frame, _ = ref.random_frame(self.rng, stack=C, N=7)
                D, U, L, R = (A.copy() for A in frame.supercores)
                for i, N_i in enumerate(frame.shape):
                    D[i, ..., N_i:] = 0.0
                for A, expected in zip(ut3.frame_apply_masks(frame, None).supercores, (D, U, L, R)):
                    assert_close(A, expected)


class TestTangentApplyMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_definition(self):
        """The real entries of the coordinates and of the frame as they are, and zero elsewhere, for each of a stack K of vectors. The vector given stays
        as it was."""
        for name, (options, K) in VECTORS.items():
            with self.subTest(name):
                frame, masks = ref.random_frame(self.rng, **options)
                v = ref.random_tangent(self.rng, frame, masks, K)
                arrays = [A.copy() for A in frame.supercores + v.coordinates]
                over_K = tuple(range(1, 1 + len(K)))
                real = ref.frame_real_slots(v.shape, frame.N, masks) + tuple(np.expand_dims(m, over_K) for m in ref.coordinate_real_slots(v.shape, frame.N, masks))
                w = ut3.tangent_apply_masks(v, masks)
                for A, given, before, m in zip(w.frame.supercores + w.coordinates, frame.supercores + v.coordinates, arrays, real):
                    assert_close(A, np.where(m, before, 0.0))
                    assert_close(given, before)
                self.assertEqual(w.shape, v.shape)

    def test_every_slot_real(self):
        """With ``None`` for the masks only what is past the mode sizes becomes zero."""
        for C, K in [((), ()), ((2, 3), (4,))]:
            with self.subTest(C=C, K=K):
                frame, masks = ref.random_frame(self.rng, stack=C, N=7)
                v = ref.random_tangent(self.rng, frame, masks, K)
                D, U, L, R, V, H = (A.copy() for A in frame.supercores + v.coordinates)
                for i, N_i in enumerate(v.shape):
                    D[i, ..., N_i:] = 0.0
                    V[i, ..., N_i:] = 0.0
                w = ut3.tangent_apply_masks(v, None)
                for A, expected in zip(w.frame.supercores + w.coordinates, (D, U, L, R, V, H)):
                    assert_close(A, expected)


class TestWhatTheFunctionsRefuse(unittest.TestCase):
    """One table for the two functions that take masks."""

    def setUp(self):
        rng = np.random.default_rng(5)
        self.frame, self.masks = ref.random_frame(rng, stack=(2, 3))
        self.v = ref.random_tangent(rng, self.frame, self.masks, K=(4,))

    def test_masks_that_do_not_fit(self):
        """Masks that differ from those of the frame in one width, in d or in the stack, bare arrays, and none: that every slot is real is said with
        ``None``."""
        arrays = self.masks.data
        cases = [('the width of ' + name, (ut3.UT3FrameMasks(*arrays[:k], arrays[k][..., 1:], *arrays[k + 1:]),), ValueError)
                 for k, name in enumerate(('down', 'up', 'left', 'right'))]
        cases += [('d',                          (ut3.UT3FrameMasks(*(m[1:] for m in arrays)),), ValueError),
                  ('a stack axis of size one',   (ut3.UT3FrameMasks(*(m[:, 1:] for m in arrays)),), ValueError),
                  ('the last stack axis alone',  (ut3.UT3FrameMasks(*(m[:, 0] for m in arrays)),), ValueError),
                  ('bare masks',                 (arrays,), TypeError),
                  ('masks left out',             (), TypeError)]
        for function, x in [(ut3.frame_apply_masks, self.frame), (ut3.tangent_apply_masks, self.v)]:
            for name, given, error in cases:
                with self.subTest(name, function=function.__name__), self.assertRaisesRegex(error, function.__name__):
                    function(x, *given)

    def test_the_wrong_kind(self):
        """The one takes a frame and the other a vector, and not a covector or a point."""
        g, p = COVECTOR(self.frame, self.v.coordinates), POINT(self.frame, tuple(A[:, 0] for A in self.v.coordinates))
        for function, others in [(ut3.frame_apply_masks, (self.v, g, p, self.frame.supercores)), (ut3.tangent_apply_masks, (self.frame, g, p, self.v.coordinates))]:
            for x in others:
                with self.subTest(function=function.__name__, kind=type(x).__name__), self.assertRaisesRegex(TypeError, function.__name__):
                    function(x, self.masks)


if __name__ == '__main__':
    unittest.main()
