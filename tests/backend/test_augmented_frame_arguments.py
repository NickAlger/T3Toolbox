# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the augmented frames of ``backend/algebra/augmented_frames.py`` parse (stage B4c of the matcher arc).

A wrong argument is refused by the function's name and the argument's name (the sentence is not pinned). Boundary
legs and boundary TT ranks other than 1 are refused as a limitation of the implementation, and the message says so.
"""
import re
import unittest

import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.augmented_frames as augmented_frames
import t3toolbox.backend.algebra.tv_operations as tvo


def _old(stack=(), seed=0):
    np.random.seed(seed)
    x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 3, 2), (1, 2, 3, 1), stack_shape=stack)
    return fvc.t3_orthogonal_representations(x.data)


TARGET = ((3, 4, 3), (1, 3, 4, 1))
OLD_RANKS = ((2, 3, 2), (1, 2, 3, 1))


def _project(frame, S):
    return tvo.tv_project_dense_onto_tangent_space(frame, S)


class TestRefusals(unittest.TestCase):
    """Each public function refuses a wrong argument by its own name and the argument's."""

    def test_refusals_name_the_function_and_the_argument(self):
        rng = np.random.default_rng(0)
        old, centers = _old(stack=(2,))
        old1, _ = _old()
        start = augmented_frames.fv_augmented_frame(old, *TARGET)
        S = rng.standard_normal((2, 5, 6, 7))
        coordinates = _project(start, S)
        Vc, Hc = centers
        rows = [
            ('fv_empty_frame', 'shape', TypeError, lambda: augmented_frames.fv_empty_frame((5.0, 6, 7))),
            ('fv_empty_frame', 'stack_shape', TypeError, lambda: augmented_frames.fv_empty_frame((5, 6, 7), 2)),
            ('fv_augmented_frame', 'old_frame', ValueError,                                   # a core of another stack
             lambda: augmented_frames.fv_augmented_frame((old[0][:2] + (old[0][2][0],),) + old[1:], *TARGET)),
            ('fv_augmented_frame', 'old_frame', TypeError, lambda: augmented_frames.fv_augmented_frame(old[:3], *TARGET)),
            ('fv_augmented_frame', 'tucker_ranks', ValueError,
             lambda: augmented_frames.fv_augmented_frame(old, (3, 4), TARGET[1])),
            ('fv_augmented_frame', 'tt_ranks', TypeError,
             lambda: augmented_frames.fv_augmented_frame(old, TARGET[0], (1, 3.0, 4, 1))),
            ('fv_augmented_frame', 'sharing', ValueError,
             lambda: augmented_frames.fv_augmented_frame(old, *TARGET, sharing=(0, 1))),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # no stack at a stacked frame
             lambda: augmented_frames.fv_augmented_centers(tuple(tuple(c[0] for c in cs) for cs in centers), start)),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # another mode size
             lambda: augmented_frames.fv_augmented_centers((Vc[:2] + (rng.standard_normal((2, 2, 8)),), Hc), start)),
            ('fv_augmented_centers', 'old_centers', ValueError,                                # wider than the frame
             lambda: augmented_frames.fv_augmented_centers((Vc[:1] + (rng.standard_normal((2, 9, 6)),) + Vc[2:], Hc), start)),
            ('fv_augmented_centers', 'frame', TypeError, lambda: augmented_frames.fv_augmented_centers(centers, start[:2])),
            ('tv_align_augmented_frame', 'coordinates', ValueError,                            # a stack K of tangents
             lambda: augmented_frames.tv_align_augmented_frame(start, tuple(tuple(c[None] for c in cs) for cs in coordinates),
                                                         *OLD_RANKS)),
            ('tv_align_augmented_frame', 'frame', TypeError,                                   # the other order
             lambda: augmented_frames.tv_align_augmented_frame(coordinates, start, *OLD_RANKS)),
            ('tv_align_augmented_frame', 'old_tucker_ranks', ValueError,
             lambda: augmented_frames.tv_align_augmented_frame(start, coordinates, (2, 3), OLD_RANKS[1])),
            ('tv_align_augmented_frame', 'tt_ranks', ValueError,
             lambda: augmented_frames.tv_align_augmented_frame(start, coordinates, *OLD_RANKS, TARGET[0], (1, 3, 1))),
            ('fv_aligned_augmented_frame', 'old_frame', ValueError,
             lambda: augmented_frames.fv_aligned_augmented_frame((old1[0], old1[1], old1[2][:2], old1[3]), *TARGET, S[0],
                                                           _project)),
            ('fv_aligned_augmented_frame', 'old_frame', ValueError,                            # a stack: no tolerance loop
             lambda: augmented_frames.fv_aligned_augmented_frame(old, *TARGET, S, _project)),
            ('fv_aligned_augmented_frame', 'tucker_ranks', TypeError,
             lambda: augmented_frames.fv_aligned_augmented_frame(old1, (3.0, 4, 3), TARGET[1], S[0], _project)),
            ('fv_aligned_augmented_frame', 'tt_ranks', ValueError,
             lambda: augmented_frames.fv_aligned_augmented_frame(old1, TARGET[0], (1, 3, 4), S[0], _project)),
        ]
        for name, argument, kind, call in rows:
            with self.subTest(function=name, argument=argument):
                with self.assertRaisesRegex(kind, r'^%s: (.|\n)*%s' % (name, re.escape(argument))):
                    call()

    def test_boundary_legs_other_than_one_are_a_limitation(self):
        """A frame with an open leg is a frame of the library; this implementation refuses it, saying so. So it does
        ranks with a boundary TT rank other than 1."""
        np.random.seed(1)
        x = t3.TuckerTensorTrain.randn((5, 6, 7), (2, 2, 2), (1, 2, 2, 3))
        open_right = fvc.t3_orthogonal_representations(x.data, right_boundary=None)[0]
        self.assertEqual(open_right[3][-1].shape[-1], 3)
        old, _ = _old()
        calls = {
            'fv_augmented_frame': lambda: augmented_frames.fv_augmented_frame(open_right, *TARGET),
            'fv_aligned_augmented_frame': lambda: augmented_frames.fv_aligned_augmented_frame(open_right, *TARGET, None,
                                                                                     _project),
            'target': lambda: augmented_frames.fv_augmented_frame(old, TARGET[0], (2, 3, 4, 1)),
        }
        for name, call in calls.items():
            with self.subTest(case=name), self.assertRaisesRegex(ValueError, 'limitation of this implementation'):
                call()


class TestAccepted(unittest.TestCase):
    """Inputs the patterns accept beyond the comments' first reading."""

    def test_sizes_and_labels_as_any_sequence(self):
        """Ranks as lists or numpy integer arrays, sharing labels as a list: the same frame, bitwise."""
        np.random.seed(2)
        x = t3.TuckerTensorTrain.randn((6, 6, 7), (2, 2, 2), (1, 2, 2, 1))
        x = x.share((0, 0, 1), max_tucker_ranks=(2, 2, 2), max_tt_ranks=(1, 2, 2, 1))
        old = fvc.t3_orthogonal_representations(x.data)[0]
        tucker, tt = (4, 4, 3), (1, 4, 3, 1)
        a = augmented_frames.fv_augmented_frame(old, tucker, tt, sharing=(0, 0, 1))
        b = augmented_frames.fv_augmented_frame(old, np.array(tucker), list(tt), sharing=[0, 0, 1])
        self.assertTrue(all(np.array_equal(p, q) for f, g in zip(a, b) for p, q in zip(f, g)))

    def test_old_centers_at_their_own_frame(self):
        """The old frame is an augmented frame of itself: its centers come back unchanged."""
        old, centers = _old(stack=(2,))
        got = augmented_frames.fv_augmented_centers(centers, old)
        self.assertTrue(all(np.array_equal(p, q) for f, g in zip(got, centers) for p, q in zip(f, g)))


if __name__ == '__main__':
    unittest.main()
