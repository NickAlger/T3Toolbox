"""Two uniform objects may be padded differently wherever the function works that way: padding is storage, and a call that
works must not be refused for it. Each function here is called twice, its second object padded wider the second time, and
the results are the same tensor or number. (Parts of one object have one padding: ``test_type_patterns_uniform``.)"""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.manifold as manifold
from t3toolbox.backend.algebra import ut3_linalg

T3, UT3 = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain
SHAPE = (5, 6, 7)


class TestTwoPaddings(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        self.a = T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=(2,))
        self.b = T3.randn(SHAPE, (3, 2, 1), (1, 3, 1, 1), stack_shape=(2,))
        self.x = UT3.from_t3(self.a)

    def same(self, f, *paddings):
        """``f`` of the second T3 in its default padding, and in each wider one."""
        dense = lambda y: np.asarray(y.to_dense() if hasattr(y, 'to_dense') else y)
        expected = dense(f(UT3.from_t3(self.b)))
        self.assertGreater(np.linalg.norm(expected), 1e-3)
        for padding in paddings:
            with self.subTest(**padding):
                np.testing.assert_allclose(dense(f(UT3.from_t3(self.b, **padding))), expected, rtol=1e-10, atol=1e-10)

    def test_ranks_padded_wider(self):
        wider = dict(n=6, r=5), dict(n=4), dict(r=7)
        for name, f in {
            'direct sum': lambda y: self.x.direct_sum(y), 'allclose': lambda y: 1.0 * self.x.direct_sum(y).allclose(self.x.direct_sum(UT3.from_t3(self.b))),
            'inner': lambda y: self.x.inner(y),
            'corewise inner': lambda y: self.x.inner(y, use_orthogonalization=False),
        }.items():
            with self.subTest(name):
                self.same(f, *wider)

    def test_a_t3_projected_onto_a_tangent_space(self):
        frame = manifold.MANIFOLD.base_point(self.x).frame
        self.same(lambda y: manifold.MANIFOLD.project_ambient(frame, y), dict(n=6, r=5), dict(N=9), dict(N=8, n=4, r=6))

    def test_a_point_and_its_tangent_moved(self):
        """A retraction where the frame's stores are padded beyond every rank."""
        ragged = manifold.MANIFOLD.base_point(self.a)
        v = manifold.MANIFOLD.randn(ragged.frame)
        expected = manifold.MANIFOLD.retract(ragged, v).to_dense()
        x = UT3.from_t3(self.a, n=6, r=5, N=9)
        point = manifold.MANIFOLD.base_point(x)
        moved = manifold.MANIFOLD.retract(point, manifold.MANIFOLD.project_ambient(
            point.frame, UT3.from_t3(v.to_t3().squash_tails(*v.to_t3_boundaries()))))
        np.testing.assert_allclose(moved.to_dense(), expected, atol=1e-10)

    def test_packed_vectors(self):
        rows = [np.random.randn(4, N) for N in SHAPE]
        self.assertTrue(t3t.PackedVectors.pack(rows).allclose(t3t.PackedVectors.pack(rows, N=9)))


if __name__ == '__main__':
    unittest.main()
