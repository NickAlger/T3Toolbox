# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The augmented frames of ``t3toolbox.uniform``: the tensor stays, the frame is orthonormal and contains the old one, and what it captures of a hint is what the
frames of the old classes capture."""
import unittest

import numpy as np

import t3toolbox.manifold as t3m
import t3toolbox.uniform as ut3
import t3toolbox.uniform_tangent_vectors as ubv
import t3toolbox.uniform_tucker_tensor_train as old
from t3toolbox.backend.algebra.ufv_masking import ufv_frame_widths
from t3toolbox.backend.base import common

SHAPE = (5, 6, 5, 4)
FROM, TO = ((2, 2, 1, 2), (1, 2, 2, 2, 1)), ((3, 4, 3, 2), (1, 3, 4, 2, 1))


def project(frame, masks, hint):
    return ut3.MANIFOLD.project_ambient(frame, hint[0], masks, hint[1])


def bundled(x, masks):
    return old.UniformTuckerTensorTrain(*x.supercores, x.shape, masks)


class TestAugmentedFrames(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)
        x, x_masks = ut3.randn(SHAPE, *FROM)
        self.x, self.x_masks = x.widened(n=5, r=5), x_masks.widened(n=5, r=5)
        self.hint = ut3.randn(SHAPE, (5, 6, 5, 4), (1, 5, 20, 4, 1))

    def assert_same_point(self, p, masks, x, x_masks):
        self.assertTrue(np.all(ut3.frame_is_orthogonal(p.frame, masks)))
        self.assertTrue(np.all(ut3.base_point_is_consistent(p, masks)))
        np.testing.assert_allclose(ut3.to_dense(*ut3.base_point_to_ut3(p, masks)), ut3.to_dense(x, x_masks), atol=1e-10)

    def test_augmented_base_point(self):
        """Also of a stack with its own target ranks, a zero tensor, tied factors; as the old class makes it."""
        stacked = tuple(part.widened(n=5, r=5) for part in ut3.randn(SHAPE, *FROM, stack_shape=(2,)))
        tied = ut3.shared(ut3.MANIFOLD, (0, 1, 0, 2))
        tucker = np.stack([TO[0], FROM[0]], axis=-1)
        tt = np.stack([TO[1], FROM[1]], axis=-1)
        x_tied = ut3.shared(ut3.COREWISE, (0, 1, 0, 2)).base_point(*(part.widened(n=5, r=5) for part in ut3.randn(SHAPE, (2, 2, 2, 2), FROM[1])))
        for name, (x, x_masks), target, options in [
                ('plain', (self.x, self.x_masks), TO, {}), ('stacked', stacked, (tucker, tt), {}), ('tied', x_tied, TO, {'sharing': tied.sharing}),
                ('zero', tuple(part.widened(n=5, r=5) for part in ut3.zeros(SHAPE, (0, 0, 0, 0), (1, 0, 0, 0, 1))), TO, {'tucker_block': 5, 'tt_block': 5}),
                ('blocks', (self.x, self.x_masks), TO, {'tucker_block': 2, 'tt_block': 3})]:
            with self.subTest(name=name):
                p, masks, split = ut3.augmented_base_point(x, x_masks, *target, **options)
                self.assert_same_point(p, masks, x, x_masks)
                np.testing.assert_array_equal(masks.down_mask.sum(axis=-1), target[0])
                q, q_split = ubv.UT3BasePoint.augmented(bundled(x, x_masks), *target, **options)
                self.assertEqual(split, q_split)
                for a, b in zip(ut3.frame_apply_masks(p.frame, masks).supercores, q.frame.apply_masks().supercores):
                    np.testing.assert_allclose(a, b, atol=1e-12)
        with self.assertRaisesRegex(Exception, 'tied'):
            ut3.augmented_base_point(self.x, self.x_masks, *TO, sharing=(0, 1, 0, 2))
        with self.assertRaisesRegex(ValueError, 'gains'):
            ut3.augmented_base_point(self.x, self.x_masks, *TO, tucker_block=1)

    def test_an_alignment_step(self):
        p, masks, split = ut3.augmented_base_point(self.x, self.x_masks, *TO)
        v = project(p.frame, masks, self.hint)
        for options in ({}, {'update': ('D', 'L')}, {'tucker_ranks': (3, 3, 2, 2), 'tt_ranks': (1, 3, 3, 2, 1)}):
            with self.subTest(options=options):
                frame, new_masks, movement = ut3.tangent_align_augmented(v, masks, split, **options)
                self.assertTrue(ut3.frame_is_orthogonal(frame, new_masks))
                self.assert_same_point(ut3.base_point_at_augmented_frame(p, frame, masks, new_masks) if 'tucker_ranks' not in options else p,
                                       new_masks if 'tucker_ranks' not in options else masks, self.x, self.x_masks)
                want, want_movement = ubv.UT3Tangent(ubv.UT3Frame(*p.frame.supercores, SHAPE, masks), v.coordinates).align_augmented(split, **options)
                np.testing.assert_allclose(movement, want_movement, rtol=1e-10)
                np.testing.assert_allclose(ut3.tangent_to_dense(project(frame, new_masks, self.hint), new_masks),       # one space; the sign of a new
                                           t3m.MANIFOLD.project_ambient(want, bundled(*self.hint)).to_dense(), atol=1e-8)    # vector is free

    def test_the_aligned_frame(self):
        """Against the old class, eager and compiled; more of the hint than the start has."""
        p, masks = ut3.MANIFOLD.base_point(self.x, self.x_masks)
        level = ufv_frame_widths(self.x.N, 5, 5)
        q = t3m.MANIFOLD.base_point(bundled(self.x, self.x_masks))
        hint = bundled(*self.hint)
        want, moves = ubv.ufv_aligned_augmented_frame(q.frame, *TO, hint, t3m.MANIFOLD.project_ambient, level)
        captured = float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(want, hint)))
        start = ut3.aligned_augmented_frame(p.frame, masks, *TO, self.hint, project, level, max_passes=0)[:2]
        self.assertLess(ut3.MANIFOLD.norm(project(*start, self.hint), start[1]), 0.99 * captured)
        for use_jit in ((False, True) if common.jax_available else (False,)):
            with self.subTest(use_jit=use_jit):
                frame, new_masks, own_moves = ut3.aligned_augmented_frame(p.frame, masks, *TO, self.hint, project, level, use_jit=use_jit)
                self.assertEqual(len(own_moves), len(moves))
                np.testing.assert_allclose(ut3.MANIFOLD.norm(project(frame, new_masks, self.hint), new_masks), captured, rtol=1e-3 if use_jit else 1e-8)
                self.assertEqual(common.is_jax_ndarray(new_masks.down_mask), use_jit)
                if not use_jit:
                    self.assert_same_point(ut3.base_point_at_augmented_frame(p, frame, masks, new_masks), new_masks, self.x, self.x_masks)


if __name__ == '__main__':
    unittest.main()
