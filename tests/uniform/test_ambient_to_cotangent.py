# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ut3.ambient_to_cotangent``: the covector ``v -> <v, z>`` on the tangent vectors at a frame.

The dot of its coordinates with the coordinates of any ``v``, over the real slots, is the inner product of the dense tensors. The frames are not orthonormal and ``v`` is not
gauged, and there is junk in the padding of all three. One random ``v`` is enough: a wrong entry shows in it with probability one."""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from test_project_ambient_transport import closed, frame_with_legs, t3_with_legs, two_legs


class TestAmbientToCotangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def check(self, g, masks, K, tensor):
        """``tensor(s)``: the dense ``z``, its legs as axes, at the place ``s`` of the stack ``K + C``."""
        self.assertIsInstance(g, ut3.UT3CotangentSupercores)
        v = ref.random_tangent(self.rng, g.frame, masks, K=K)
        for s in np.ndindex(*K + g.frame.stack_shape):
            dot = sum(np.sum(a * b) for A, B in zip(ref.coordinate_blocks(g, masks, s), ref.coordinate_blocks(v, masks, s)) for a, b in zip(A, B))
            V, Z = ref.dense_tangent_element(v, masks, s, 'open', 'open'), tensor(s)
            self.assertEqual(V.shape, Z.shape)
            assert_close(dot, np.sum(V * Z), scale=np.linalg.norm(V) * np.linalg.norm(Z))

    def test_definition(self):
        for C, K, one_for_all in (((), (), False), ((2,), (), False), ((2,), (3,), False), ((2,), (3,), True)):
            with self.subTest(C=C, K=K, one_for_all=one_for_all):
                legs = two_legs(self.rng)
                spread = [np.broadcast_to(leg, C + leg.shape) for leg in legs]
                frame, masks = frame_with_legs(self.rng, spread, C, orthonormal=False)
                stack = K + ((1,) if one_for_all else C)
                z, z_masks = t3_with_legs(self.rng, legs, stack)
                at = lambda s: s[:len(K)] + (0,) * len(C) if one_for_all else s
                self.check(ut3.ambient_to_cotangent(frame, z, masks, z_masks), masks, K, lambda s: ref.dense_element(z, z_masks, at(s), 'open', 'open'))

    def test_joined_with_matrices(self):
        """Row ``k`` of a matrix closes the leg of ``z`` for slot ``k`` of the frame's leg."""
        frame_legs, z_legs = two_legs(self.rng), two_legs(self.rng)
        frame, masks = frame_with_legs(self.rng, frame_legs, orthonormal=False)
        z, z_masks = t3_with_legs(self.rng, z_legs)
        A, B = (self.rng.normal(size=(width, z.r)) for width in (frame.rL, frame.rR))
        real_A, real_B = A[masks.frame_left_mask[0]], B[masks.frame_right_mask[-1]]
        self.check(ut3.ambient_to_cotangent(frame, z, masks, z_masks, A, B), masks, (), lambda s: closed(z, z_masks, s, real_A, real_B))


if __name__ == '__main__':
    unittest.main()
