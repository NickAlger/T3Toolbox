# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's derivative of the tensor of a uniform T3 in its cores: the supercores, what closes their legs, and the masks.

``ut3_pushforward`` takes no masks and no mode sizes, so every entry of the arrays is real, and the tensor has mode size ``N`` in every mode. It is linear
in each of the ``2 d`` cores, so its derivative as they move along ``(dB, dG)`` is, by the product rule, the sum of the ``2 d`` tensors that have one
core replaced by its direction. The result is a chain of twice the ranks. With its legs closed by ``(a, 0)`` and ``(0, b)`` it is that derivative, with
the legs of the T3 closed by ``a`` and ``b``. Here the zeros matter: without masks both halves of a leg are real. ``ut3_fixed_environment`` puts ``(a, 0)``
and ``(0, b)`` into the chain, for blocks of any two widths: closed by ``a`` and ``b`` it is what the chain closed by those was.

As in the frontend's tests, the legs are closed with random vectors, which shows the claim for every slot of the legs.
"""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ut3_masking import ut3_fixed_environment_masks, ut3_pushforward_masks
from t3toolbox.backend.algebra.ut3_operations import ut3_fixed_environment, ut3_pushforward, ut3_pushforward_boundaries

INPUTS = {                                                                      # d, the stack K of the directions, the stack C of the T3s
    'no stack':                    (3, (), ()),
    'directions at one point':     (3, (3,), ()),
    'one direction at each point': (3, (), (2, 3)),
    'two axes of each':            (3, (3, 2), (2, 4)),
    'one mode':                    (1, (3,), (2,)),
}


def random_cores(rng, d, stack, n=3, N=4, r=5):
    """``(tucker_supercore, tt_supercore)`` of shapes ``(d,) + stack + (n, N)`` and ``(d,) + stack + (r, n, r)``."""
    return rng.standard_normal((d,) + stack + (n, N)), rng.standard_normal((d,) + stack + (r, n, r))


def dense(cores, left, right, masks=None):
    """The tensors of the stack with the legs closed by ``left`` and ``right``: every entry of the cores is real, or the slots that ``masks`` select."""
    d, N = cores[0].shape[0], cores[0].shape[-1]
    return ref.dense(ut3.UT3Supercores(*cores, (N,) * d), None if masks is None else ut3.UT3Masks(*masks), left, right)


def derivative(cores, directions, K, left, right, masks=None):
    """The derivative of the tensor of ``cores`` along ``directions``, ``K + C + (N,) * d``: the sum of the tensors with one core replaced. The legs are
    closed with ``left`` and ``right``, of shape ``K + C + (r,)``."""
    (B, G), (dB, dG) = cores, directions
    out = np.zeros(left.shape[:-1] + B.shape[-1:] * len(B))
    for k in np.ndindex(*K):
        for i in range(len(B)):
            B_i, G_i = B.copy(), G.copy()
            B_i[i], G_i[i] = dB[(i,) + k], dG[(i,) + k]
            out[k] += dense((B_i, G), left[k], right[k], masks) + dense((B, G_i), left[k], right[k], masks)
    return out


class TestUt3Pushforward(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """Closed by (a, 0) and (0, b), the derivative of the tensor closed by a and b."""
        for name, (d, K, C) in INPUTS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C)
                a, b = self.rng.standard_normal((2,) + K + C + (5,))
                z = ut3_pushforward(cores, directions)
                assert_close(dense(z, np.concatenate([a, 0 * a], axis=-1), np.concatenate([0 * b, b], axis=-1)), derivative(cores, directions, K, a, b))

    def test_messages_of_order_epsilon(self):
        """Closed by (a, a') and (b', b), the coefficient of ε in (a + ε a')(X + ε dX)(b + ε b'): a dX b + a' X b + a X b'."""
        for name, (d, K, C) in INPUTS.items():
            with self.subTest(name):
                cores, directions = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C)
                a, a_dot, b_dot, b = self.rng.standard_normal((4,) + K + C + (5,))
                expected = derivative(cores, directions, K, a, b)
                for k in np.ndindex(*K):
                    expected[k] += dense(cores, a_dot[k], b[k]) + dense(cores, a[k], b_dot[k])
                z = ut3_pushforward(cores, directions)
                assert_close(dense(z, np.concatenate([a, a_dot], axis=-1), np.concatenate([b_dot, b], axis=-1)), expected)

    def test_read_through_its_masks(self):
        """With masks of the T3, and those of ut3_pushforward_masks for the result: the derivative of the tensor of the real slots."""
        cores, directions = random_cores(self.rng, 3, (2,)), random_cores(self.rng, 3, (3, 2))
        masks = ref.random_masks(self.rng, 3, (2,), 3), ref.random_masks(self.rng, 4, (2,), 5)
        a, b = self.rng.standard_normal((2, 3, 2, 5))
        z, z_masks = ut3_pushforward(cores, directions), ut3_pushforward_masks(masks, (3,))
        assert_close(dense(z, np.concatenate([a, 0 * a], axis=-1), np.concatenate([0 * b, b], axis=-1), z_masks),
                     derivative(cores, directions, (3,), a, b, masks))

    def test_refuses_what_does_not_fit(self):
        """The directions have the layout of the cores, and their stack ends with that of the cores."""
        cores = random_cores(self.rng, 3, (2,))
        for name, directions in [('number of modes', random_cores(self.rng, 2, (2,))), ('mode size', random_cores(self.rng, 3, (2,), N=5)),
                                 ('Tucker rank', random_cores(self.rng, 3, (2,), n=2)), ('TT rank', random_cores(self.rng, 3, (2,), r=4)),
                                 ('no stack', random_cores(self.rng, 3, ())), ('the stacks turned', random_cores(self.rng, 3, (2, 3)))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_pushforward'):
                ut3_pushforward(cores, directions)


class TestUt3PushforwardBoundaries(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def closings(self, r, C):
        """Each form of a closing vector, and what it stands for at point ``c``: a vector, or for an open leg the identity, a row for each slot."""
        one, each = self.rng.standard_normal(r), self.rng.standard_normal(C + (r,))
        return {'ones': ('ones', lambda c: np.ones(r)), 'one vector': (one, lambda c: one), 'one for each point': (each, lambda c: each[c]),
                'open': ('open', lambda c: np.eye(r))}

    def test_definition(self):
        """(a, 0) and (0, b), for each direction at each point; for an open leg (I, 0) and (0, I). Each side has its own form."""
        for name, (d, K, C) in INPUTS.items():
            cores, directions = random_cores(self.rng, d, C), random_cores(self.rng, d, K + C)
            for left_name, (left, a) in self.closings(5, C).items():
                for right_name, (right, b) in self.closings(5, C).items():
                    with self.subTest(name, left=left_name, right=right_name):
                        got_left, got_right = ut3_pushforward_boundaries(cores, directions, left, right)
                        self.assertEqual((got_left.shape[:len(K + C)], got_right.shape[:len(K + C)]), (K + C, K + C))
                        for k in np.ndindex(*K):
                            for c in np.ndindex(*C):
                                assert_close(got_left[k + c], np.concatenate([a(c), 0 * a(c)], axis=-1))
                                assert_close(got_right[k + c], np.concatenate([0 * b(c), b(c)], axis=-1))

    def test_default(self):
        """Closed with ones."""
        cores = random_cores(self.rng, 3, ())
        left, right = ut3_pushforward_boundaries(cores, cores)
        assert_close(left, np.repeat([1.0, 0.0], 5))
        assert_close(right, np.repeat([0.0, 1.0], 5))

    def test_refuses_what_does_not_fit(self):
        """A closing vector has the width of the leg of the T3, not of the result, and is one for all or one for each point: not one for each direction."""
        cores, directions = random_cores(self.rng, 3, (2,)), random_cores(self.rng, 3, (3, 2))
        for name, vector, error in [('width of the result', np.ones(10), ValueError), ('one for each direction', np.ones((3, 5)), ValueError),
                                    ('one for each direction at each point', np.ones((3, 2, 5)), ValueError), ('another word', 'closed', TypeError)]:
            for side in ('left', 'right'):
                with self.subTest(name, side=side), self.assertRaisesRegex(error, r'\but3_pushforward_boundaries: .*' + side):
                    ut3_pushforward_boundaries(cores, directions, **{side + '_boundary': vector})
        with self.subTest('no stack'), self.assertRaisesRegex(ValueError, 'ut3_pushforward_boundaries'):
            ut3_pushforward_boundaries(cores, random_cores(self.rng, 3, ()))


class TestUt3PushforwardMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_definition(self):
        """Every Tucker edge and every inner bond has its real slots twice, once in each block. They are the same for each of the K directions, and
        without K there is one."""
        for name, (d, K, C) in INPUTS.items():
            with self.subTest(name):
                mn, mr = ref.random_masks(self.rng, d, C, 4), ref.random_masks(self.rng, d + 1, C, 5)
                expected_n, expected_r = np.concatenate([mn, mn], axis=-1), np.concatenate([mr, mr], axis=-1)
                got_n, got_r = ut3_pushforward_masks((mn, mr), K) if K else ut3_pushforward_masks((mn, mr))
                self.assertEqual((got_n.shape, got_r.shape), ((d,) + K + C + (8,), (d + 1,) + K + C + (10,)))
                for k in np.ndindex(*K):
                    np.testing.assert_array_equal(got_n[(slice(None),) + k], expected_n)
                    np.testing.assert_array_equal(got_r[(slice(None),) + k][1:-1], expected_r[1:-1])

    def test_the_legs_have_both_blocks(self):
        """A boundary leg is a bond like any other: its real slots stand in both blocks, so that a message with two parts fits it."""
        mn, mr = ref.random_masks(self.rng, 3, (2,), 4), ref.random_masks(self.rng, 4, (2,), 5)
        _, got_r = ut3_pushforward_masks((mn, mr))
        for leg in (0, -1):
            np.testing.assert_array_equal(got_r[leg], np.concatenate([mr[leg]] * 2, axis=-1))

    def test_rank_zero(self):
        """An edge with no real slot has none in the result."""
        for mask in ut3_pushforward_masks((np.zeros((3, 4), dtype=bool), np.zeros((4, 5), dtype=bool))):
            self.assertFalse(mask.any())

    def test_leaves_the_masks_it_is_given(self):
        """The caller's arrays are as they were."""
        masks = np.ones((3, 4), dtype=bool), np.ones((4, 5), dtype=bool)
        ut3_pushforward_masks(masks)
        self.assertTrue(masks[0].all() and masks[1].all())

    def test_refuses_masks_that_do_not_fit(self):
        """There is one bond more than there are modes, the two masks have one stack, and they are boolean."""
        mn, mr = ref.random_masks(self.rng, 3, (2,), 4), ref.random_masks(self.rng, 4, (2,), 5)
        for name, masks in [('number of bonds', (mn, mr[:3])), ('stack', (mn, mr[:, 0])), ('numbers', (mn.astype(float), mr))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ut3_pushforward_masks'):
                ut3_pushforward_masks(masks)


FIXED = {                                                                       # d, the stack S, the width of the first block
    'no stack':       (3, (), 2),
    'two stack axes': (3, (2, 3), 2),
    'wide block':     (2, (2,), 4),
    'one mode':       (1, (), 2),
}


class TestUt3FixedEnvironment(unittest.TestCase):
    def test_definition(self):
        """Closed by a and b, the chain closed by (a, 0) and (0, b). What is appended to a and b to fill the leg is junk."""
        rng = np.random.default_rng(3)
        for name, (d, S, width) in FIXED.items():
            with self.subTest(name):
                cores = random_cores(rng, d, S)                                 # the legs have 5 slots
                a, b = rng.standard_normal((2,) + S + (5,))
                left, right = np.zeros(S + (5,)), np.zeros(S + (5,))
                left[..., :width], right[..., width:] = a[..., :width], b[..., :5 - width]
                new = ut3_fixed_environment(cores, width)
                self.assertEqual([A.shape for A in new], [A.shape for A in cores])
                assert_close(dense(new, a, b), dense(cores, left, right))


class TestUt3FixedEnvironmentMasks(unittest.TestCase):
    def test_definition(self):
        """The left leg has the real slots of its first block, and the right leg those of its second, from slot 0 on. No other is real there, and the other
        edges stay."""
        rng = np.random.default_rng(4)
        for name, (d, S, width) in FIXED.items():
            with self.subTest(name):
                mn, mr = ref.random_masks(rng, d, S, 3), ref.random_masks(rng, d + 1, S, 5)
                new_n, new_r = ut3_fixed_environment_masks((mn, mr), width)
                expected = mr.copy()
                expected[[0, -1]] = False
                expected[0][..., :width], expected[-1][..., :5 - width] = mr[0][..., :width], mr[-1][..., width:]
                np.testing.assert_array_equal(new_n, mn)
                np.testing.assert_array_equal(new_r, expected)


if __name__ == '__main__':
    unittest.main()
