# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""``ambient_to_cotangent``: the covector ``v -> <v, z>`` on the tangent vectors at a frame.

The dot of its coordinates with the coordinates of any ``v`` is the inner product of the dense tensors. The frames have random cores, so nothing is orthonormal, and the
coordinates of ``v`` are random too, so they are not gauged. One random ``v`` is enough: a wrong entry of ``V`` or ``H`` shows in it with probability one."""
import unittest

import numpy as np

import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3

SHAPE, D, U, L, R = (4, 5, 6), (2, 6, 3), (3, 2, 4), (2, 3, 1, 2), (3, 2, 4, 3)          # ranks of no orthonormal frame; the legs left[0] and right[d] are 2 and 3 wide


def random_frame(rng, C):
    return bvf.T3Frame(tuple(rng.normal(size=C + (D[i], SHAPE[i])) for i in range(3)), tuple(rng.normal(size=C + (L[i], U[i], R[i+1])) for i in range(3)),
                       tuple(rng.normal(size=C + (L[i], D[i], L[i+1])) for i in range(3)), tuple(rng.normal(size=C + (R[i], D[i], R[i+1])) for i in range(3)))


def random_vector(rng, frame, K):
    C = frame.stack_shape
    return bvf.T3Tangent(frame, (tuple(rng.normal(size=K + C + (U[i], SHAPE[i])) for i in range(3)), tuple(rng.normal(size=K + C + (L[i], D[i], R[i+1])) for i in range(3))))


def random_t3(rng, stack):
    n, r = (3, 2, 4), (2, 4, 2, 3)
    return t3.TuckerTensorTrain(tuple(rng.normal(size=stack + (n[i], SHAPE[i])) for i in range(3)), tuple(rng.normal(size=stack + (r[i], n[i], r[i+1])) for i in range(3)))


class TestAmbientToCotangent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def check(self, g, v, V, Z):
        """``g . v = <V, Z>`` for each element of the stack, which are the leading axes of the dense ``V`` and ``Z``."""
        self.assertIsInstance(g, bvf.T3Cotangent)
        stack = v.coordinates[0][0].shape[:-2]
        dot = sum(np.sum(a * b, axis=tuple(range(len(stack), a.ndim))) for A, B in zip(g.coordinates, v.coordinates) for a, b in zip(A, B))
        np.testing.assert_allclose(dot, np.sum(V * Z, axis=tuple(range(len(stack), V.ndim))), rtol=1e-10)

    def test_a_t3(self):
        for C, K, stack in (((), (), ()), ((2,), (), (2,)), ((2,), (3,), (3, 2)), ((2,), (3,), (3, 1))):                                     # the last: one z for both frames
            with self.subTest(C=C, K=K, stack=stack):
                frame, z = random_frame(self.rng, C), random_t3(self.rng, stack)
                v = random_vector(self.rng, frame, K)
                self.check(bvf.ambient_to_cotangent(frame, z), v, v.to_dense('open', 'open'), z.to_dense('open', 'open'))

    def test_a_dense_tensor(self):
        a, b = self.rng.normal(size=2), self.rng.normal(size=3)
        for C, K in (((), ()), ((2,), (3,))):
            frame = random_frame(self.rng, C)
            v = random_vector(self.rng, frame, K)
            for name, left, right in (('ones', 'ones', 'ones'), ('open', 'open', 'open'), ('a vector, open', a, 'open'), ('two vectors', a, b)):
                with self.subTest(C=C, K=K, legs=name):
                    V = v.to_dense(left, right)
                    Z = self.rng.normal(size=V.shape)
                    self.check(bvf.ambient_to_cotangent(frame, Z, left, right), v, V, Z)

    def test_refusals(self):
        frame, z = random_frame(self.rng, ()), random_t3(self.rng, ())
        with self.assertRaises(ValueError):
            bvf.ambient_to_cotangent(frame, z.reverse())                                                                                      # other modes, other legs
        with self.assertRaises(ValueError):
            bvf.ambient_to_cotangent(frame, z, 'open', 'open')                                                                                # a T3 has legs of its own
        with self.assertRaises(ValueError):
            bvf.ambient_to_cotangent(frame, np.zeros(SHAPE), 'open', 'open')                                                                  # no axes for the legs


if __name__ == '__main__':
    unittest.main()
