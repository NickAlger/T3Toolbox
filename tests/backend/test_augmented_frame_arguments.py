# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the augmented frames of ``backend/algebra/augmented_frames.py`` parse.

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned).
"""
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.ranks as ranks
import t3toolbox.backend.algebra.tv_operations as tvo


def _old(stack=(), seed=0):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 3, 1), stack_shape=stack)
    return fvc.t3_orthogonal_representations(x.data)


TARGET = ranks.compute_orthogonal_representation_ranks((5, 6, 7), (3, 4, 3), (1, 3, 4, 1))           # down, up, left, right


def _hint_values(frame, S):
    return tvo.tv_dense_to_cotangent(frame, S), (None, None)


class TestRefusals(unittest.TestCase):
    """Each public function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        old, centers = _old(stack=(2,))
        old1, _ = _old()
        start, _, _ = augmented_frames.fv_augment_frame(old, *TARGET)
        S = rng.standard_normal((2, 5, 6, 7))
        Vc, Hc = centers
        rows = [
            ('fv_empty_frame', 'shape', TypeError, lambda: augmented_frames.fv_empty_frame((5.0, 6, 7))),
            ('fv_empty_frame', 'stack_shape', TypeError, lambda: augmented_frames.fv_empty_frame((5, 6, 7), stack_shape=2)),
            ('fv_empty_frame', 'left_leg_size', TypeError, lambda: augmented_frames.fv_empty_frame((5, 6, 7), 1.0)),
            ('fv_augment_frame', 'old_frame', ValueError,                                   # a core of another stack
             lambda: augmented_frames.fv_augment_frame((old[0][:2] + (old[0][2][0],),) + old[1:], *TARGET)),
            ('fv_augment_frame', 'old_frame', TypeError, lambda: augmented_frames.fv_augment_frame(old[:3], *TARGET)),
            ('fv_augment_frame', 'down_ranks', ValueError, lambda: augmented_frames.fv_augment_frame(old, (3, 4), *TARGET[1:])),
            ('fv_augment_frame', 'left_ranks', TypeError, lambda: augmented_frames.fv_augment_frame(old, *TARGET[:2], (1, 3.0, 4, 1), TARGET[3])),
            ('fv_augment_frame', 'right_ranks', ValueError, lambda: augmented_frames.fv_augment_frame(old, *TARGET[:3], (0, 0, 0, 1))),         # below the old
            ('fv_augment_frame', 'sharing', ValueError,
             lambda: augmented_frames.fv_augment_frame(old, *TARGET, sharing=(0, 1))),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # no stack at a stacked frame
             lambda: augmented_frames.fv_augmented_centers(tuple(tuple(c[0] for c in cs) for cs in centers), start)),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # another mode size
             lambda: augmented_frames.fv_augmented_centers((Vc[:2] + (rng.standard_normal((2, 2, 8)),), Hc), start)),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # wider than the frame
             lambda: augmented_frames.fv_augmented_centers((Vc[:1] + (rng.standard_normal((2, 9, 6)),) + Vc[2:], Hc), start)),
            ('fv_augmented_centers', 'frame', TypeError, lambda: augmented_frames.fv_augmented_centers(centers, start[:2])),
            ('fv_aligned_augmented_frame', 'old_frame', ValueError,
             lambda: augmented_frames.fv_aligned_augmented_frame((old1[0], old1[1], old1[2][:2], old1[3]), *TARGET, S[0],
                                                           _hint_values)),
            ('fv_aligned_augmented_frame', 'target_down_ranks', TypeError,
             lambda: augmented_frames.fv_aligned_augmented_frame(old1, (3.0, 4, 3), *TARGET[1:], S[0], _hint_values)),
            ('fv_aligned_augmented_frame', 'target_left_ranks', ValueError,
             lambda: augmented_frames.fv_aligned_augmented_frame(old1, *TARGET[:2], (1, 3, 4), TARGET[3], S[0], _hint_values)),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: (.|\n)*%s' % (name, re.escape(argument))):
                    call()


class TestAccepted(unittest.TestCase):
    """Inputs the patterns accept beyond the comments' first reading."""

    def test_sizes_and_labels_as_any_sequence(self):
        """Ranks as lists or numpy integer arrays, sharing labels as a list: the same frame, bitwise."""
        np.random.seed(2)
        x = t3.TuckerTensorTrain.randn((6, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        x = x.share((0, 0, 1), max_tucker_ranks=(2, 2, 2), max_tt_ranks=(1, 2, 2, 1))
        old = fvc.t3_orthogonal_representations(x.data)[0]
        down, up, left, right = ranks.compute_orthogonal_representation_ranks((6, 6, 7), (4, 4, 3), (1, 4, 3, 1))
        a, _, _ = augmented_frames.fv_augment_frame(old, down, up, left, right, sharing=(0, 0, 1))
        b, _, _ = augmented_frames.fv_augment_frame(old, np.array(down), list(up), list(left), np.array(right), sharing=[0, 0, 1])
        self.assertTrue(all(np.array_equal(p, q) for f, g in zip(a, b) for p, q in zip(f, g)))

    def test_old_centers_at_their_own_frame(self):
        """The old frame is an augmented frame of itself: its centers come back unchanged."""
        old, centers = _old(stack=(2,))
        got = augmented_frames.fv_augmented_centers(centers, old)
        self.assertTrue(all(np.array_equal(p, q) for f, g in zip(got, centers) for p, q in zip(f, g)))


if __name__ == '__main__':
    unittest.main()
