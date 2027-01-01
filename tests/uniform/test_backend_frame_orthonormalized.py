# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ufv_orthonormalized``: an orthonormal frame whose space of tangents contains that of the frame given, on raw supercores and masks, and the coordinates
of the same tensors there.

That the space is no larger than it need be, and the order of the vectors, are tested in ``test_frame_orthonormalized.py``."""
import unittest

import numpy as np

import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra.ufv_operations import ufv_orthonormalized
from _uniform_reference import assert_close, chain, dense_tangent_element, frame_blocks, frame_real_slots, random_frame, random_tangent

SHAPE = (4, 5, 6)


def assert_orthonormal(frame, masks):
    for c in np.ndindex(*frame.stack_shape):
        for cores, vectors in zip(frame_blocks(frame, masks, c), (0, 1, 2, 0)):
            for core in cores:
                others = [axis for axis in range(core.ndim) if axis != vectors]
                assert_close(np.tensordot(core, core, (others, others)), np.eye(core.shape[vectors]), scale=1.0)


class TestUfvOrthonormalized(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_definition(self):
        """The same tensors at an orthonormal frame, for a stack ``K`` of vectors at each frame of a stack ``C``."""
        for shape, C, K in [(SHAPE, (), ()), (SHAPE, (), (3, 2)), (SHAPE, (2, 3), ()), (SHAPE, (2, 3), (4,)),
                            ((1, 2, 6), (2, 3), (4,))]:                                 # down ranks above the modes
            with self.subTest(shape=shape, C=C, K=K):
                frame, masks = random_frame(self.rng, shape, C)
                v = random_tangent(self.rng, frame, masks, K)
                cores, new_masks, coordinates, _, _ = ufv_orthonormalized(frame.supercores, shape, masks.data, v.coordinates)
                w, new_masks = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, shape), coordinates), ut3.UT3FrameMasks(*new_masks)
                self.assertEqual((w.frame.stack_shape, w.tangent_stack_shape), (C, K))
                assert_orthonormal(w.frame, new_masks)
                for s in np.ndindex(*K + C):
                    assert_close(dense_tangent_element(w, new_masks, s, 'open', 'open'), dense_tangent_element(v, masks, s, 'open', 'open'))

    def test_the_messages(self):
        """A tangent in an environment that varies, (a, a') on the left and (b', b) on the right, is the same tensor at the new frame in the environment that the messages give."""
        def in_environment(v, masks, c, a, a1, b1, b):
            D, _, L, R = frame_blocks(v.frame, masks, c)
            left, right = (np.tensordot(np.tensordot(x, chain(D, cores), 1), y, 1) for x, cores, y in ((a, L, b1), (a1, R, b)))
            return left + right + np.tensordot(np.tensordot(a, dense_tangent_element(v, masks, c, 'open', 'open'), 1), b, 1)

        for shape, C in [(SHAPE, ()), (SHAPE, (2, 3)), ((1, 2, 6), (2,)), ((3,), (2,))]:                            # also ranks that do not fit
            with self.subTest(shape=shape, C=C):
                frame, masks = random_frame(self.rng, shape, C)
                v = random_tangent(self.rng, frame, masks)
                cores, new_masks, coordinates, left, right = ufv_orthonormalized(frame.supercores, shape, masks.data, v.coordinates)
                w, new_masks = ut3.UT3TangentSupercores(ut3.UT3FrameSupercores(*cores, shape), coordinates), ut3.UT3FrameMasks(*new_masks)
                for c in np.ndindex(*C):
                    at = lambda M, rows, cols: M[c][np.ix_(rows[c], cols[c])]
                    (old_L, old_R), (new_L, new_R) = masks.data[2:], new_masks.data[2:]
                    X_L, X_R = at(left[0], old_L[0], new_L[0]), at(left[1], old_R[0], new_R[0])
                    Y_L, Y_R = at(right[0], new_L[-1], old_L[-1]), at(right[1], new_R[-1], old_R[-1])
                    a, a1, b1, b = (self.rng.standard_normal(n) for n in (len(X_L), len(X_R), Y_L.shape[1], Y_R.shape[1]))
                    assert_close(in_environment(w, new_masks, c, a @ X_L, a1 @ X_R, Y_L @ b1, Y_R @ b), in_environment(v, masks, c, a, a1, b1, b))

    def test_without_coordinates(self):
        """The same frame and masks, and ``None``."""
        for C in ((), (2,)):
            with self.subTest(C=C):
                frame, masks = random_frame(self.rng, SHAPE, C)
                v = random_tangent(self.rng, frame, masks)
                cores, new_masks, nothing, _, _ = ufv_orthonormalized(frame.supercores, SHAPE, masks.data)
                expected, expected_masks, _, _, _ = ufv_orthonormalized(frame.supercores, SHAPE, masks.data, v.coordinates)
                self.assertIsNone(nothing)
                for mask, expected_mask in zip(new_masks, expected_masks):
                    np.testing.assert_array_equal(mask, expected_mask)
                for A, B, real in zip(cores, expected, frame_real_slots(SHAPE, frame.N, ut3.UT3FrameMasks(*new_masks))):
                    assert_close(A[real], B[real])


if __name__ == '__main__':
    unittest.main()
