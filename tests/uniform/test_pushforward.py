# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The tensor of a vector of the core space, and what closes its boundary legs.

The tensor ``T(x)`` is linear in each of the ``2 d`` cores of ``x``. So its derivative as the cores move along ``v = (dB, dG)`` is, by the product rule,
the sum of the ``2 d`` tensors that have one core of ``x`` replaced by its direction. ``pushforward`` gives it as a T3 with every edge twice, side by
side: the left leg of ``x`` is the first half of the left leg there, and its right leg the second half of the right one. ``pushforward_boundaries`` gives
the vectors ``(a, 0)`` and ``(0, b)`` that close those legs as ``a`` and ``b`` close the legs of ``x``.

These hold for every slot of the two legs. The tests close the legs with random vectors: two sides linear in each vector that agree there agree for
every slot, with probability one.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close

INPUTS = {                                                                      # the stack K of the vectors, and the T3 with its stack C
    'no stack':                      ((), dict()),
    'vectors at one point':          ((3,), dict()),
    'one vector at each point':      ((), dict(stack=(2, 3))),
    'two axes of each':              ((3, 2), dict(stack=(2, 4))),
    'one mode':                      ((3,), dict(shape=(4,), stack=(2,))),
    'two modes, a wide mode axis':   ((), dict(shape=(4, 5), N=10)),
    'a bond of rank 0 in element 0': ((3,), dict(stack=(2,), tt_ranks=np.array([[2, 2], [0, 3], [3, 2], [3, 1]]))),
    'a Tucker rank 0 in element 0':  ((3,), dict(stack=(2,), tucker_ranks=np.array([[2, 3], [0, 2], [3, 1]]))),
    'Tucker ranks above the modes':  ((3,), dict(shape=(2, 5, 6), tucker_ranks=(3, 2, 3))),
}


def random_vector(rng, x, masks, K=(), junk=1e3):
    """A stack ``K`` of vectors of the core space at ``x``: standard normal at the real slots of ``x``, and junk elsewhere."""
    drawn = [np.where(real, 1.0, junk) * rng.standard_normal(K + real.shape) for real in ref.real_slots(x.shape, x.N, masks)]
    return ut3.UT3CorewiseTangentSupercores([np.moveaxis(A, len(K), 0) for A in drawn], x.shape)       # K + (d,) + C + ... to (d,) + K + C + ...


def derivative(x, v, masks, left, right):
    """The derivative of the tensor of ``x`` along ``v``, ``K + C + shape``: the sum of the tensors with one core replaced. The legs are closed with
    ``left`` and ``right``, of shape ``K + C + (r,)``."""
    K = v.stack_shape[:len(v.stack_shape) - len(x.stack_shape)]
    out = np.zeros(v.stack_shape + x.shape)
    for k in np.ndindex(*K):
        for i in range(x.d):
            B, G = x.tucker_supercore.copy(), x.tt_supercore.copy()
            B[i], G[i] = v.tucker_coordinates[(i,) + k], v.tt_coordinates[(i,) + k]
            out[k] += ref.dense(ut3.UT3Supercores(B, x.tt_supercore, x.shape), masks, left[k], right[k])
            out[k] += ref.dense(ut3.UT3Supercores(x.tucker_supercore, G, x.shape), masks, left[k], right[k])
    return out


class TestPushforward(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The derivative of the tensor of x along v, closed with (a, 0) on the left and (0, b) on the right: the left leg of x is the first block of
        the left leg, and its right leg the second block of the right one. The other block of each leg is for a message of order ε, and gets none."""
        for name, (K, options) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                v = random_vector(self.rng, x, masks, K)
                left, right = self.rng.standard_normal((2,) + v.stack_shape + (2 * x.r,))
                left[..., x.r:], right[..., :x.r] = 0.0, 0.0
                z, z_masks = ut3.pushforward(x, v, masks)
                assert_close(ref.dense(z, z_masks, left, right), derivative(x, v, masks, left[..., :x.r], right[..., x.r:]))

    def test_messages_of_order_epsilon(self):
        """Closed by (a, a') and (b', b), the coefficient of ε in (a + ε a')(X + ε dX)(b + ε b'): a dX b + a' X b + a X b'."""
        for name, (K, options) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(self.rng, **options)
                v = random_vector(self.rng, x, masks, K)
                a, a_dot, b_dot, b = self.rng.standard_normal((4,) + v.stack_shape + (x.r,))
                expected = derivative(x, v, masks, a, b)
                for k in np.ndindex(*K):
                    expected[k] += ref.dense(x, masks, a_dot[k], b[k]) + ref.dense(x, masks, a[k], b_dot[k])
                z, z_masks = ut3.pushforward(x, v, masks)
                assert_close(ref.dense(z, z_masks, np.concatenate([a, a_dot], axis=-1), np.concatenate([b_dot, b], axis=-1)), expected)

    def test_every_slot_real(self):
        """masks=None: the same, where every slot of the arrays is real."""
        x, masks = ref.random_t3(self.rng, stack=(2,), junk=1.0)
        v = random_vector(self.rng, x, masks, (3,), junk=1.0)
        left, right = self.rng.standard_normal((2, 3, 2, 2 * x.r))
        left[..., x.r:], right[..., :x.r] = 0.0, 0.0
        z, z_masks = ut3.pushforward(x, v, None)
        assert_close(ref.dense(z, z_masks, left, right), derivative(x, v, None, left[..., :x.r], right[..., x.r:]))

    def test_masks(self):
        """Every Tucker edge and every inner bond has the real slots of x twice, once in each block. They are the same for each of the vectors at one
        point."""
        x, masks = ref.random_t3(self.rng, stack=(2, 4))
        v = random_vector(self.rng, x, masks, (3, 2))
        full = ut3.UT3Masks(np.ones((3, 2, 4, x.n), dtype=bool), np.ones((4, 2, 4, x.r), dtype=bool))
        for name, given, of_x in [('masks', masks, masks), ('None', None, full)]:
            with self.subTest(name):
                mn, mr = of_x.tucker_edge_mask, of_x.tt_edge_mask
                expected_n, expected_r = np.concatenate([mn, mn], axis=-1), np.concatenate([mr, mr], axis=-1)
                _, z_masks = ut3.pushforward(x, v, given)
                self.assertEqual(z_masks.stack_shape, (3, 2, 2, 4))
                for k in np.ndindex(3, 2):
                    np.testing.assert_array_equal(z_masks.tucker_edge_mask[(slice(None),) + k], expected_n)
                    np.testing.assert_array_equal(z_masks.tt_edge_mask[(slice(None),) + k][1:-1], expected_r[1:-1])

    def test_the_legs_have_both_blocks(self):
        """A boundary leg is a bond like any other: its real slots stand in both blocks, so that a message with two parts fits it."""
        x, masks = ref.random_t3(self.rng, stack=(2,))
        _, z_masks = ut3.pushforward(x, random_vector(self.rng, x, masks), masks)
        for leg in (0, -1):
            np.testing.assert_array_equal(z_masks.tt_edge_mask[leg], np.concatenate([masks.tt_edge_mask[leg]] * 2, axis=-1))

    def test_refuses_what_does_not_fit(self):
        """v is a vector, not a covector, of the layout of x, and its stack ends with that of x. The masks are those of x."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=6)                     # shape (4, 5, 6), n = 4, r = 5
        v = random_vector(self.rng, x, masks)
        dB, dG = v.coordinates
        vector, mn, mr = ut3.UT3CorewiseTangentSupercores, masks.tucker_edge_mask, masks.tt_edge_mask
        for name, w, w_masks, error in [
            ('a covector',             ut3.UT3CorewiseCotangentSupercores((dB, dG), x.shape),            masks, TypeError),
            ('bare arrays',            (dB, dG),                                                         masks, TypeError),
            ('mode sizes',             vector((dB, dG), (4, 5, 5)),                                      masks, ValueError),
            ('number of modes',        vector((dB[:2], dG[:2]), (4, 5)),                                 masks, ValueError),
            ('stored mode width',      vector((np.zeros((3, 2, 4, 7)), dG), x.shape),                    masks, ValueError),
            ('Tucker width',           vector((dB[:, :, :3], dG[:, :, :, :3]), x.shape),                 masks, ValueError),
            ('TT width',               vector((dB, dG[:, :, :4, :, :4]), x.shape),                       masks, ValueError),
            ('no stack',               vector((dB[:, 0], dG[:, 0]), x.shape),                            masks, ValueError),
            ('the stacks turned',      vector((np.zeros((3, 2, 3, 4, 6)), np.zeros((3, 2, 3, 5, 4, 5))), x.shape), masks, ValueError),
            ('width of a Tucker mask', v, ut3.UT3Masks(mn[..., :3], mr),                                 ValueError),
            ('width of a TT mask',     v, ut3.UT3Masks(mn, mr[..., :4]),                                 ValueError),
            ('modes of the masks',     v, ut3.UT3Masks(mn[:2], mr[:3]),                                  ValueError),
            ('stack of the masks',     v, ut3.UT3Masks(mn[:, 0], mr[:, 0]),                              ValueError),
        ]:
            with self.subTest(name), self.assertRaisesRegex(error, 'pushforward'):
                ut3.pushforward(x, w, w_masks)


class TestPushforwardFixedEnvironment(unittest.TestCase):
    def test_definition(self):
        """The derivative of the tensor of x along v on the legs of x: closed by a and b, the derivative closed by a and b. Slot k of each leg is slot k of
        the leg of x, and what is appended to a and b to fill the wider legs is junk."""
        rng = np.random.default_rng(2)
        for name, (K, options) in INPUTS.items():
            with self.subTest(name):
                x, masks = ref.random_t3(rng, **options)
                v = random_vector(rng, x, masks, K)
                a, b = rng.standard_normal((2,) + v.stack_shape + (2 * x.r,))
                z, z_masks = ut3.pushforward_fixed_environment(x, v, masks)
                assert_close(ref.dense(z, z_masks, a, b), derivative(x, v, masks, a[..., :x.r], b[..., :x.r]))
                for leg in (0, -1):
                    np.testing.assert_array_equal(z_masks.tt_edge_mask[leg][..., :x.r], np.broadcast_to(masks.tt_edge_mask[leg], v.stack_shape + (x.r,)))
                    self.assertFalse(z_masks.tt_edge_mask[leg][..., x.r:].any())


class TestPushforwardBoundaries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def closings(self, r, C):
        """Each form of a closing vector, and what it stands for at point ``c``: a vector, or for an open leg the identity, a row for each slot."""
        one, each = self.rng.standard_normal(r), self.rng.standard_normal(C + (r,))
        return {'ones': ('ones', lambda c: np.ones(r)), 'one vector': (one, lambda c: one), 'one for each point': (each, lambda c: each[c]),
                'open': ('open', lambda c: np.eye(r))}

    def test_definition(self):
        """(a, 0) and (0, b), for each vector at each point; for an open leg (I, 0) and (0, I). Each side has its own form."""
        for shape, K, C in [((4, 5, 6), (), ()), ((4, 5, 6), (3,), ()), ((4, 5, 6), (), (2, 3)), ((4, 5, 6), (3, 2), (2, 4)),
                            ((1, 2, 6), (), (2, 3))]:                                   # Tucker ranks above the modes
            x, masks = ref.random_t3(self.rng, shape, C)
            v = random_vector(self.rng, x, masks, K)
            for left_name, (left, a) in self.closings(x.r, C).items():
                for right_name, (right, b) in self.closings(x.r, C).items():
                    with self.subTest(shape=shape, K=K, C=C, left=left_name, right=right_name):
                        got_left, got_right = ut3.pushforward_boundaries(x, v, left, right)
                        self.assertEqual((got_left.shape[:len(K + C)], got_right.shape[:len(K + C)]), (K + C, K + C))
                        for k in np.ndindex(*K):
                            for c in np.ndindex(*C):
                                assert_close(got_left[k + c], np.concatenate([a(c), 0 * a(c)], axis=-1))
                                assert_close(got_right[k + c], np.concatenate([0 * b(c), b(c)], axis=-1))

    def test_default(self):
        """By default ones in the slots for a message of order 1, the first block of the left leg and the second of the right leg, and zeros in the
        other block of each, which is for a message of order ε."""
        x, masks = ref.random_t3(self.rng)
        left, right = ut3.pushforward_boundaries(x, random_vector(self.rng, x, masks))
        assert_close(left, np.repeat([1.0, 0.0], x.r))
        assert_close(right, np.repeat([0.0, 1.0], x.r))

    def test_refuses_what_does_not_fit(self):
        """A closing vector has the width of the leg of x, not of the result, and is one for all or one for each point: not one for each vector. v is
        a vector at x."""
        x, masks = ref.random_t3(self.rng, stack=(2,), N=6)
        v = random_vector(self.rng, x, masks, (3,))
        for name, vector, error in [('width of the result', np.ones(2 * x.r), ValueError), ('one for each vector', np.ones((3, x.r)), ValueError),
                                    ('one for each vector at each point', np.ones((3, 2, x.r)), ValueError), ('another word', 'closed', TypeError)]:
            for side in ('left', 'right'):
                with self.subTest(name, side=side), self.assertRaisesRegex(error, r'\bpushforward_boundaries: .*' + side):
                    ut3.pushforward_boundaries(x, v, **{side + '_boundary': vector})
        for name, w, error in [('a covector', ut3.UT3CorewiseCotangentSupercores(v.coordinates, x.shape), TypeError),
                               ('mode sizes', ut3.UT3CorewiseTangentSupercores(v.coordinates, (4, 5, 5)), ValueError),
                               ('no stack', ut3.UT3CorewiseTangentSupercores([A[:, 0, 0] for A in v.coordinates], x.shape), ValueError)]:
            with self.subTest(name), self.assertRaisesRegex(error, 'pushforward_boundaries'):
                ut3.pushforward_boundaries(x, w)


if __name__ == '__main__':
    unittest.main()
