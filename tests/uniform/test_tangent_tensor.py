# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The tensor of a tangent vector at a uniform frame: dense, and as a uniform T3.

The tensor is the sum of the ``2 d`` chains that the reference module draws, each with one core replaced by a coordinate. ``tangent_to_dense`` contracts it.
``tangent_to_ut3`` gives it as one chain with two blocks on every edge: ``down`` and ``up`` on a Tucker edge, and on a bond ``left``, where the varied core
is still to come, and ``right``, where it is passed. So a vector ``a`` on the left leg of the frame is ``(a, 0)`` on the left leg of the chain, and ``b`` on
the right leg is ``(0, b)`` on the right one. ``tangent_to_ut3_boundaries`` gives these.

The tests of the chain close its legs with random vectors. Two sides linear in each vector that agree there agree for every slot of the two legs, with
probability one.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

INPUTS = {                                                                      # the stack K of the vectors, and the frame with its stack C
    'no stack':                      ((), dict()),
    'vectors at one frame':          ((3,), dict()),
    'one vector at each frame':      ((), dict(stack=(2, 3))),
    'two axes of each':              ((3, 2), dict(stack=(2, 4))),
    'one mode':                      ((3,), dict(shape=(4,), stack=(2,))),
    'two modes, a wide mode axis':   ((), dict(shape=(4, 5), N=10)),
    'a left leg of rank 0 at one':   ((3,), dict(stack=(2,), legs=(np.array([0, 3]), 2))),
}


def frame_with_an_edge_of_rank_zero(rng, edge):
    """Two frames with 3 modes. The first has no real slot at one inner edge, of the kind named."""
    ranks = {'down': rng.integers(1, 4, (3, 2)), 'up': rng.integers(1, 3, (3, 2)), 'left': rng.integers(1, 5, (4, 2)), 'right': rng.integers(1, 6, (4, 2))}
    ranks[edge][1, 0] = 0
    widths = {'down': 4, 'up': 3, 'left': 5, 'right': 6}
    return ref.random_frame(rng, stack=(2,), masks=ut3.UT3FrameMasks(*(ref.random_masks(rng, len(ranks[e]), (2,), widths[e], ranks[e]) for e in widths)))


def random_inputs(rng):
    """``(name, v, masks)`` for each of the ``INPUTS``, and for an edge of rank 0 of each kind."""
    for name, (K, options) in INPUTS.items():
        frame, masks = ref.random_frame(rng, **options)
        yield name, ref.random_tangent(rng, frame, masks, K), masks
    for edge in ('down', 'up', 'left', 'right'):
        frame, masks = frame_with_an_edge_of_rank_zero(rng, edge)
        yield 'rank 0 at an edge ' + edge, ref.random_tangent(rng, frame, masks, (3,)), masks


def misfits(rng):
    """``(name, v, masks, error)``: something else than a vector, and masks that are wrong in one respect, each of the four in turn."""
    frame, masks = ref.random_frame(rng, stack=(2,))
    v = ref.random_tangent(rng, frame, masks)
    yield 'a covector', ref.random_tangent(rng, frame, masks, cls=ut3.UT3CotangentSupercores), masks, TypeError
    yield 'a point', ref.random_tangent(rng, frame, masks, cls=ut3.UT3BasePointSupercores), masks, TypeError
    yield 'bare arrays', v.coordinates, masks, TypeError
    yield 'the masks of a T3', v, ut3.UT3Masks(masks.down_mask, masks.frame_left_mask), TypeError
    for k, name in enumerate(('down', 'up', 'left', 'right')):
        yield 'width of the mask ' + name, v, ut3.UT3FrameMasks(*(m[..., :-1] if j == k else m for j, m in enumerate(masks.data))), ValueError
    yield 'stack of the masks', v, ut3.UT3FrameMasks(*(m[:, 0] for m in masks.data)), ValueError
    yield 'modes of the masks', v, ut3.UT3FrameMasks(*(m[:-1] for m in masks.data)), ValueError


class TestTangentToDense(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The sum of the 2d chains of the real blocks, with the legs closed by ones."""
        for name, v, masks in random_inputs(self.rng):
            with self.subTest(name):
                assert_close(ut3.tangent_to_dense(v, masks), ref.dense_tangent(v, masks))

    def test_boundary_legs(self):
        """Each leg is closed with ones, or with a vector: one for all, or one for each frame, shared by the vectors there."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 3))
        v = ref.random_tangent(self.rng, frame, masks, (4,))
        a, a_C = self.rng.standard_normal(frame.rL), self.rng.standard_normal((2, 3, frame.rL))
        b, b_C = self.rng.standard_normal(frame.rR), self.rng.standard_normal((2, 3, frame.rR))
        for name, left, right in [('left vector', a, 'ones'), ('right vector', 'ones', b), ('a vector for each frame', a_C, b_C)]:
            with self.subTest(name):
                assert_close(ut3.tangent_to_dense(v, masks, left, right), ref.dense_tangent(v, masks, left, right))

    def test_open_legs(self):
        """An open leg is an axis over the leg's real slots, in the order of the slots: the left one before the modes, the right one after them. The stack
        of vectors stands before both. With one mode both legs belong to one core."""
        legs = np.array([0, 1, 0, 1, 0], dtype=bool), np.array([1, 0, 1, 1, 0, 0], dtype=bool)
        for K, shape in [((), (4, 5, 6)), ((4, 2), (4, 5, 6)), ((3,), (5,))]:
            frame, masks = ref.random_frame(self.rng, shape, legs=legs)
            a, b = self.rng.standard_normal(frame.rL), self.rng.standard_normal(frame.rR)
            v = ref.random_tangent(self.rng, frame, masks, K)
            for name, left, right in [('left open', 'open', b), ('right open', a, 'open'), ('both open', 'open', 'open')]:
                with self.subTest(name, K=K, shape=shape):
                    T = ut3.tangent_to_dense(v, masks, left, right)
                    for k in np.ndindex(*K):
                        assert_close(T[k], ref.dense_tangent_element(v, masks, k, left, right))

    def test_an_open_leg_of_rank_zero(self):
        """It is an axis of size 0."""
        for legs, left, right, shape in [((0, 2), 'open', 'ones', (0, 4, 5, 6)), ((2, 0), 'ones', 'open', (4, 5, 6, 0))]:
            with self.subTest(left=left, right=right):
                frame, masks = ref.random_frame(self.rng, legs=legs)
                self.assertEqual(ut3.tangent_to_dense(ref.random_tangent(self.rng, frame, masks), masks, left, right).shape, shape)

    def test_every_slot_real(self):
        """masks=None: the same, where every slot of the arrays is real."""
        frame, _ = ref.random_frame(self.rng, junk=1.0)
        full = ut3.UT3FrameMasks(*(np.ones((edges, width), dtype=bool) for edges, width in [(3, frame.nD), (3, frame.nU), (4, frame.rL), (4, frame.rR)]))
        v = ref.random_tangent(self.rng, frame, full, (2,))
        assert_close(ut3.tangent_to_dense(v, None), ref.dense_tangent(v, full))
        T = ut3.tangent_to_dense(v, None, 'open', 'open')
        for k in range(2):
            assert_close(T[k], ref.dense_tangent_element(v, full, (k,), 'open', 'open'))

    def test_vectors_of_any_size(self):
        """The tensor is linear in the vector: a zero vector has the tensor 0, beside vectors whose sizes are far apart."""
        frame, masks = ref.random_frame(self.rng)
        v = ref.random_tangent(self.rng, frame, masks, (3,), junk=1.0)
        s = np.array([0.0, 1e200, 1e-200])
        V, H = v.coordinates
        T = ut3.tangent_to_dense(ut3.UT3TangentSupercores(frame, (V * s[:, None, None], H * s[:, None, None, None])), masks)
        expected = ref.dense_tangent(v, masks)
        assert_close(T[0], 0 * expected[0], scale=np.abs(expected[0]).max())
        assert_close(T[1] / s[1], expected[1])
        assert_close(T[2] / s[2], expected[2])

    def test_refuses_a_stack_of_frames_with_an_open_leg(self):
        """The legs of the frames of a stack can differ in rank, so with an open leg there is no dense array."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        v = ref.random_tangent(self.rng, frame, masks)
        for left, right in [('open', 'ones'), ('ones', 'open')]:
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, 'tangent_to_dense'):
                ut3.tangent_to_dense(v, masks, left, right)

    def test_refuses_what_does_not_fit(self):
        """v is a tangent vector, and the masks are those of its frame."""
        for name, v, masks, error in misfits(self.rng):
            with self.subTest(name), self.assertRaisesRegex(error, 'tangent_to_dense'):
                ut3.tangent_to_dense(v, masks)

    def test_refuses_a_closing_vector_that_does_not_fit(self):
        """A closing vector has an entry for each slot of the leg, real or not, and is one for all or one for each frame: not one for each vector."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), rL=5, rR=5, legs=(2, 2))
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for name, vector, error in [('width of the rank', np.ones(2), ValueError), ('one for each vector', np.ones((3, 5)), ValueError),
                                    ('one for each vector at each frame', np.ones((3, 2, 5)), ValueError), ('another word', 'closed', TypeError)]:
            for side in ('left', 'right'):
                with self.subTest(name, side=side), self.assertRaisesRegex(error, side):
                    ut3.tangent_to_dense(v, masks, **{side + '_boundary': vector})


class TestTangentToUt3(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def assert_has_the_tensor_of(self, v, masks, given):
        """With a and b random at each place of the stack: the chain closed by (a, 0) and (0, b) is the tensor of v closed by a and b."""
        a, b = self.rng.standard_normal(v.stack_shape + (v.frame.rL,)), self.rng.standard_normal(v.stack_shape + (v.frame.rR,))
        y, y_masks = ut3.tangent_to_ut3(v, given)
        T = ref.dense(y, y_masks, np.concatenate([a, 0 * b], axis=-1), np.concatenate([0 * a, b], axis=-1))
        expected = np.zeros(v.stack_shape + v.shape)
        for s in np.ndindex(*v.stack_shape):
            expected[s] = ref.dense_tangent_element(v, masks, s, a[s], b[s])
        assert_close(T, expected)

    def test_definition(self):
        """Closed by (a, 0) and (0, b), the tensor of the vector closed by a and b."""
        for name, v, masks in random_inputs(self.rng):
            with self.subTest(name):
                self.assert_has_the_tensor_of(v, masks, masks)

    def test_every_slot_real(self):
        """masks=None: the same, where every slot of the arrays is real."""
        frame, _ = ref.random_frame(self.rng, junk=1.0)
        full = ut3.UT3FrameMasks(*(np.ones((edges, width), dtype=bool) for edges, width in [(3, frame.nD), (3, frame.nU), (4, frame.rL), (4, frame.rR)]))
        self.assert_has_the_tensor_of(ref.random_tangent(self.rng, frame, full, (2,)), full, None)

    def test_masks(self):
        """A Tucker edge has the real slots of down and up side by side, and an inner bond those of left and right. The left leg has those of the frame's
        left leg in its first block, and the right leg those of the frame's right leg in its second. They are the same for each of the vectors at a frame."""
        frame, masks = ref.random_frame(self.rng, stack=(2, 4))
        v = ref.random_tangent(self.rng, frame, masks, (3, 2))
        with_rank_zero = [m.copy() for m in masks.data]
        for m in with_rank_zero:                                                # no real slot at an inner edge of each kind, at one frame
            m[1, 0, 0] = False
        masks = ut3.UT3FrameMasks(*with_rank_zero)
        full = ut3.UT3FrameMasks(*(np.ones_like(m) for m in masks.data))
        for name, given, of_frame in [('masks', masks, masks), ('None', None, full)]:
            with self.subTest(name):
                down, up, left, right = of_frame.data
                _, y_masks = ut3.tangent_to_ut3(v, given)
                self.assertEqual(y_masks.stack_shape, (3, 2, 2, 4))
                for k in np.ndindex(3, 2):
                    tucker, bonds = y_masks.tucker_edge_mask[(slice(None),) + k], y_masks.tt_edge_mask[(slice(None),) + k]
                    np.testing.assert_array_equal(tucker, np.concatenate([down, up], axis=-1))
                    np.testing.assert_array_equal(bonds[1:-1], np.concatenate([left, right], axis=-1)[1:-1])
                    np.testing.assert_array_equal(bonds[0][..., :frame.rL], left[0])
                    np.testing.assert_array_equal(bonds[-1][..., frame.rL:], right[-1])

    @unittest.expectedFailure   # at each end only the leg's own block is marked: the left leg in the first block, the right leg in the second
    def test_the_legs_have_both_blocks(self):
        """A boundary leg is a bond like any other: it has the real slots of left and of right, so that a message with two parts fits it."""
        frame, masks = ref.random_frame(self.rng, stack=(2,))
        _, y_masks = ut3.tangent_to_ut3(ref.random_tangent(self.rng, frame, masks), masks)
        for leg in (0, -1):
            np.testing.assert_array_equal(y_masks.tt_edge_mask[leg], np.concatenate([masks.frame_left_mask[leg], masks.frame_right_mask[leg]], axis=-1))

    def test_refuses_what_does_not_fit(self):
        """v is a tangent vector, and the masks are those of its frame."""
        for name, v, masks, error in misfits(self.rng):
            with self.subTest(name), self.assertRaisesRegex(error, 'tangent_to_ut3'):
                ut3.tangent_to_ut3(v, masks)


class TestTangentToUt3Boundaries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def closings(self, r, C):
        """Each form of a closing vector, and what it stands for at frame ``c``: a vector, or for an open leg the identity, a row for each slot."""
        one, each = self.rng.standard_normal(r), self.rng.standard_normal(C + (r,))
        return {'ones': ('ones', lambda c: np.ones(r)), 'one vector': (one, lambda c: one), 'one for each frame': (each, lambda c: each[c]),
                'open': ('open', lambda c: np.eye(r))}

    def test_definition(self):
        """(a, 0) and (0, b), for each vector at each frame; for an open leg (I, 0) and (0, I). Each side has its own form."""
        for K, C in [((), ()), ((3,), ()), ((), (2, 3)), ((3, 2), (2, 4))]:
            frame, masks = ref.random_frame(self.rng, stack=C, rL=3, rR=4)
            v = ref.random_tangent(self.rng, frame, masks, K)
            for left_name, (left, a) in self.closings(3, C).items():
                for right_name, (right, b) in self.closings(4, C).items():
                    with self.subTest(K=K, C=C, left=left_name, right=right_name):
                        got_left, got_right = ut3.tangent_to_ut3_boundaries(v, left, right)
                        self.assertEqual((got_left.shape[:len(K + C)], got_right.shape[:len(K + C)]), (K + C, K + C))
                        for k in np.ndindex(*K):
                            for c in np.ndindex(*C):
                                assert_close(got_left[k + c], np.concatenate([a(c), np.zeros(a(c).shape[:-1] + (4,))], axis=-1))
                                assert_close(got_right[k + c], np.concatenate([np.zeros(b(c).shape[:-1] + (3,)), b(c)], axis=-1))

    def test_default(self):
        """By default ones in the slots for a message of order 1, the first block of the left leg and the second of the right leg, and zeros in the other
        block of each, which is for a message of order ε."""
        frame, masks = ref.random_frame(self.rng, rL=3, rR=4)
        left, right = ut3.tangent_to_ut3_boundaries(ref.random_tangent(self.rng, frame, masks))
        assert_close(left, np.array([1.0, 1, 1, 0, 0, 0, 0]))
        assert_close(right, np.array([0.0, 0, 0, 1, 1, 1, 1]))

    def test_refuses_what_does_not_fit(self):
        """A closing vector has the width of the frame's leg, not of the chain's, and is one for all or one for each frame: not one for each vector. v is a
        tangent vector."""
        frame, masks = ref.random_frame(self.rng, stack=(2,), rL=5, rR=5)
        v = ref.random_tangent(self.rng, frame, masks, (3,))
        for name, vector, error in [('width of the chain', np.ones(10), ValueError), ('one for each vector', np.ones((3, 5)), ValueError),
                                    ('one for each vector at each frame', np.ones((3, 2, 5)), ValueError), ('another word', 'closed', TypeError)]:
            for side in ('left', 'right'):
                with self.subTest(name, side=side), self.assertRaisesRegex(error, side):
                    ut3.tangent_to_ut3_boundaries(v, **{side + '_boundary': vector})
        for name, w in [('a covector', ut3.UT3CotangentSupercores(frame, v.coordinates)), ('bare arrays', v.coordinates)]:
            with self.subTest(name), self.assertRaisesRegex(TypeError, 'tangent_to_ut3_boundaries'):
                ut3.tangent_to_ut3_boundaries(w)


if __name__ == '__main__':
    unittest.main()
