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
from _uniform_reference import assert_close, chain, dense_tangent_element, frame_blocks, frame_real_slots, random_frame, random_masks, random_tangent

SHAPE = (4, 5, 6)


def assert_orthonormal(frame, masks):
    for c in np.ndindex(*frame.stack_shape):
        for cores, vectors in zip(frame_blocks(frame, masks, c), (0, 1, 2, 0)):
            for core in cores:
                others = [axis for axis in range(core.ndim) if axis != vectors]
                assert_close(np.tensordot(core, core, (others, others)), np.eye(core.shape[vectors]), scale=1.0)


def block_frame(rng, C, Na, Rb):
    """``frame, masks``: an old frame in the first ``Na`` slots of the Tucker edges and ``Rb`` of the bonds, whose vectors have no part in the new slots beside
    them. The old vectors of ``L_1`` are zero."""
    old, new = [(2, 2, 2), (2, 1, 2), (2, 3, 3, 2), (2, 3, 3, 2)], [(1, 1, 1), (1, 1, 1), (0, 1, 1, 0), (0, 1, 1, 0)]
    masks = ut3.UT3FrameMasks(*(np.concatenate([random_masks(rng, len(a), C, width, a), random_masks(rng, len(b), C, 2, b)], axis=-1)
                                for a, b, width in zip(old, new, (Na, Na, Rb, Rb))))
    frame, _ = random_frame(rng, SHAPE, masks=masks, junk=1.0)
    D, U, L, R = frame.supercores
    for part in parts_of_old_vectors_in_new_slots((D, U, L, R), Na, Rb):
        part[:] = 0.0
    L[1][..., :Rb] = 0.0
    return frame, masks


def parts_of_old_vectors_in_new_slots(frame, Na, Rb):
    _, U, L, R = frame
    return U[..., Rb:, :Na, :], U[..., :Na, Rb:], L[..., Rb:, :, :Rb], L[..., Na:, :Rb], R[..., :Rb, :, Rb:], R[..., :Rb, Na:, :]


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

    def test_split(self):
        """Where an old frame stands in the first slots, its vectors have no part in the new slots of the result either, also where they are zero and others take their place. Without
        ``split`` they do."""
        Na, Rb = 3, 4
        for C in ((), (2,)):
            with self.subTest(C=C):
                frame, masks = block_frame(self.rng, C, Na, Rb)
                largest = {}
                for split in ((Na, Rb), None):
                    cores, new_masks, _, _, _ = ufv_orthonormalized(frame.supercores, SHAPE, masks.data, split=split)
                    new_masks = ut3.UT3FrameMasks(*new_masks)
                    assert_orthonormal(ut3.UT3FrameSupercores(*cores, SHAPE), new_masks)
                    real = [np.where(r, A, 0.0) for r, A in zip(frame_real_slots(SHAPE, frame.N, new_masks), cores)]
                    largest[split] = max(np.abs(part).max() for part in parts_of_old_vectors_in_new_slots(real, Na, Rb))
                assert_close(largest[(Na, Rb)], 0.0, scale=1.0)
                self.assertGreater(largest[None], 1e-3)


if __name__ == '__main__':
    unittest.main()
