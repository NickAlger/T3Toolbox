# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend's dot product of coordinates, and the masks with which it is taken in the core space.

Coordinates are two arrays: ``V``, a Tucker core for each mode, with legs ``up`` and the mode, and ``H``, a TT core for each mode, with legs ``left``,
``down`` and ``right``. ``utv_corewise_inner`` is the sum of the products of their real entries, given a mask for each of the four rank legs.

A vector ``(dB, dG)`` of the core space has the layout of the point's supercores, so its legs stand on the point's edges: ``down`` and ``up`` are both
Tucker edge ``i``, ``left`` is bond ``i`` and ``right`` is bond ``i + 1``. ``ufv_corewise_coordinate_masks`` gives those.
"""
import unittest

import numpy as np

import _uniform_reference as ref
from _uniform_reference import assert_close
from t3toolbox.backend.algebra.ufv_masking import ufv_corewise_coordinate_masks
from t3toolbox.backend.algebra.utv_operations import utv_corewise_inner


def random_coordinates(rng, stack=(), K=(), shape=(4, 5, 6), nU=3):
    """Two stacks of coordinates at one frame, whose rank legs differ in width, unless ``nU=4``, the width of the leg ``down``; the frame's masks; and the masks of the legs of the coordinates over
    the whole stack ``K + stack``, as the function takes them."""
    frame, frame_masks = ref.random_frame(rng, shape, stack, nD=4, nU=nU)
    a, b = (ref.random_tangent(rng, frame, frame_masks, K) for _ in range(2))
    down, up, left, right = frame_masks.data
    masks = tuple(np.broadcast_to(m.reshape(m.shape[:1] + (1,) * len(K) + m.shape[1:]), m.shape[:1] + K + m.shape[1:])
                  for m in (down, up, left[:-1], right[1:]))
    return a, b, frame_masks, masks


class TestUtvCorewiseInner(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The sum of the products of the real entries, for each index of the first ``n_stack`` axes of the stack, summed over the others."""
        for name, options in [('no stack', dict()), ('masks that vary over two axes', dict(stack=(2, 3))),
                              ('three axes', dict(stack=(2, 3), K=(4,))), ('one mode', dict(shape=(4,), stack=(2,))),
                              ('up as wide as down, with other real slots', dict(stack=(2, 3), nU=4))]:
            a, b, frame_masks, masks = random_coordinates(self.rng, **options)
            dots = np.zeros(a.stack_shape)
            for s in np.ndindex(*a.stack_shape):
                blocks_a, blocks_b = (ref.coordinate_blocks(v, frame_masks, s) for v in (a, b))
                dots[s] = sum(np.sum(A * B) for cores in zip(blocks_a, blocks_b) for A, B in zip(*cores))
            for n_stack in range(len(a.stack_shape) + 1):
                with self.subTest(name, n_stack=n_stack):
                    value = utv_corewise_inner(a.coordinates, b.coordinates, a.shape, masks, n_stack)
                    assert_close(value, dots.sum(axis=tuple(range(n_stack, dots.ndim))))

    def test_refuses_what_does_not_fit(self):
        """Each of the four masks in turn, with one slot, one mode or one stack element too few; two operands of different stacks; and no masks."""
        a, b, _, masks = random_coordinates(self.rng, stack=(2, 3))
        for k, leg in enumerate(('down', 'up', 'left', 'right')):
            for name, narrower in [('width', masks[k][..., 1:]), ('d', masks[k][1:]), ('stack', masks[k][:, 1:]), ('numbers', 1.0 * masks[k])]:
                with self.subTest(name, mask=leg), self.assertRaisesRegex(ValueError, 'utv_corewise_inner'):
                    utv_corewise_inner(a.coordinates, b.coordinates, a.shape, masks[:k] + (narrower,) + masks[k + 1:], 2)
        with self.assertRaisesRegex(ValueError, 'utv_corewise_inner'):
            utv_corewise_inner(a.coordinates, tuple(A[:, :1] for A in b.coordinates), a.shape, masks, 2)
        with self.assertRaisesRegex(TypeError, 'utv_corewise_inner'):
            utv_corewise_inner(a.coordinates, b.coordinates, a.shape, None, 2)

    @unittest.expectedFailure   # it sums one axis too few and returns an array with a core axis in it, here of shape (2, 4)
    def test_refuses_more_axes_than_the_stack_has(self):
        """``n_stack`` is at most the number of stack axes. Here the legs ``up`` and ``left`` have one width, so that numpy alone does not refuse."""
        frame, frame_masks = ref.random_frame(self.rng, stack=(2,), nU=4, rL=4)
        a, b = (ref.random_tangent(self.rng, frame, frame_masks) for _ in range(2))
        down, up, left, right = frame_masks.data
        with self.assertRaises(ValueError):
            utv_corewise_inner(a.coordinates, b.coordinates, a.shape, (down, up, left[:-1], right[1:]), 2)


class TestUfvCorewiseCoordinateMasks(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_definition(self):
        """For mode i: down and up are Tucker edge i, left is bond i, right is bond i + 1."""
        for shape, stack in [((4, 5, 6), ()), ((4, 5, 6), (2, 3)), ((4,), (2,))]:
            with self.subTest(shape=shape, stack=stack):
                _, masks = ref.random_t3(self.rng, shape, stack)
                mn, mr = masks.data
                down, up, left, right = ufv_corewise_coordinate_masks((mn, mr))
                self.assertEqual([len(m) for m in (down, up, left, right)], [len(shape)] * 4)
                for i in range(len(shape)):
                    np.testing.assert_array_equal(down[i], mn[i])
                    np.testing.assert_array_equal(up[i], mn[i])
                    np.testing.assert_array_equal(left[i], mr[i])
                    np.testing.assert_array_equal(right[i], mr[i + 1])

    def test_refuses_masks_that_do_not_fit(self):
        """One bond more than there are modes, and one stack."""
        _, masks = ref.random_t3(self.rng, stack=(2, 3))
        mn, mr = masks.data
        for name, given in [('as many bonds as modes', (mn, mr[1:])), ('two stacks', (mn, mr[:, 1:])), ('numbers', (1.0 * mn, mr))]:
            with self.subTest(name), self.assertRaisesRegex(ValueError, 'ufv_corewise_coordinate_masks'):
                ufv_corewise_coordinate_masks(given)


if __name__ == '__main__':
    unittest.main()
