"""Frames, base points and tangents on inputs that used to be answered wrongly without a word, or not at all: open boundary legs, stacks
of different shapes, an axis outside the tangents' stack, an array for a scalar, part of an index. Found by the signature audit
(2026-12-22)."""
import unittest

import numpy as np

import t3toolbox as t3t
import t3toolbox.manifold as t3m
import t3toolbox.tangent_vectors as bvf
import t3toolbox.uniform_tangent_vectors as ubv
from t3toolbox.backend.algebra import fv_operations as fvo, ufv_operations as ufvo

T3, UT3, M = t3t.TuckerTensorTrain, t3t.UniformTuckerTensorTrain, t3m.MANIFOLD
OPEN = dict(left_boundary=None, right_boundary=None)
SHAPE = (5, 6, 7)


class TestOpenLegs(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_centers_are_compared_with_the_legs_open(self):
        """A center changed by something that sums to zero over the leg: the closed tensors agree, the open ones do not. The residual
        is the largest difference of the open tensors, relative to the point."""
        x = T3.randn(SHAPE, (2, 3, 2), (2, 2, 2, 3))
        p = M.base_point(x, **OPEN)
        D, _, L, R = p.frame.data
        Vc, Hc = p.centers
        dense = x.to_dense(**OPEN)
        for site, axis in ((0, 0), (1, None)):       # at the left leg; and a middle center, which any closing shows
            change = 0.1 * np.random.randn(*Hc[site].shape)
            change = change if axis is None else change - change.mean(axis=axis, keepdims=True)
            wrong = Hc[:site] + (Hc[site] + change,) + Hc[site + 1:]
            cores = L[:site] + (wrong[site],) + R[site + 1:]
            tensor = np.einsum('anb,bmc,cke,ni,mj,kl->aijle', *cores, *D)
            expected = np.linalg.norm(tensor - dense) / max(1.0, np.linalg.norm(dense))
            self.assertGreater(expected, 1e-4)
            q = bvf.T3BasePoint(p.frame, (Vc, wrong))
            with self.subTest(site=site):
                np.testing.assert_allclose(q.consistency_residual, expected, rtol=1e-8)
                self.assertFalse(q.is_consistent())
                np.testing.assert_allclose(ubv.UT3BasePoint.from_t3basepoint(q).consistency_residual, expected, rtol=1e-8)
        self.assertLess(p.consistency_residual, 1e-12)
        self.assertLess(ubv.UT3BasePoint.from_t3basepoint(p).consistency_residual, 1e-12)

    def test_random_orthogonal_keeps_the_legs_it_was_asked_for(self):
        for cls in (bvf.T3Frame, ubv.UT3Frame):
            f = cls.random_orthogonal(SHAPE, (2, 3, 2), (2, 2, 2, 3))
            with self.subTest(cls=cls.__name__):
                self.assertEqual((int(f.left_ranks[0]), int(f.right_ranks[-1])), (2, 3))
                self.assertTrue(f.is_orthogonal())

    def test_a_padded_point_is_squashed_by_its_user(self):
        x = T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 3))
        for y, cls in ((x, bvf.T3BasePoint), (UT3.from_t3(x), ubv.UT3BasePoint)):
            with self.subTest(cls=cls.__name__):
                with self.assertRaisesRegex(ValueError, 'x_old must be squashed, a limitation'):
                    cls.padded(y, (3, 4, 3), (1, 3, 3, 1))
                cls.padded(y.squash_tails(), (3, 4, 3), (1, 3, 3, 1))


class TestStacksAndIndices(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)
        x = T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1), stack_shape=(3,))
        self.points = [M.base_point(x), M.base_point(UT3.from_t3(x, n=4, r=3))]

    def test_a_stack_has_one_shape(self):
        p, q = (M.base_point(UT3.from_t3(T3.randn(N, (2, 2), (1, 2, 1)), N=7)) for N in ((5, 7), (7, 5)))
        for call in (lambda: ubv.UT3Frame.stack([p.frame, q.frame]), lambda: ubv.UT3BasePoint.stack([p, q])):
            with self.assertRaisesRegex(ValueError, 'one shape'):
                call()
        self.assertEqual(ubv.UT3BasePoint.stack([p, p]).stack_shape, (2,))

    def test_base_points_are_stacked_and_nothing_else(self):
        for p in self.points:
            with self.subTest(p=type(p).__name__), self.assertRaisesRegex(TypeError, 'stacks U?T3BasePoint objects; got a U?T3Tangent'):
                type(p).stack([M.randn(p.frame)] * 2)

    def test_the_sum_over_the_tangents_stack(self):
        for p in self.points:
            v = M.randn(p.frame, (2, 4))
            dense = np.asarray(v.to_dense())         # (2, 4) + (3,) + SHAPE
            with self.subTest(p=type(p).__name__):
                for axis in (0, 1, -1, (0, 1), [1], None):
                    over = (0, 1) if axis is None else tuple(k % 2 for k in np.atleast_1d(axis))
                    np.testing.assert_allclose(v.sum_tangents(axis=axis).to_dense(), dense.sum(axis=over), atol=1e-12)
                for axis in (2, -3, (0, 2)):         # 2 is an axis of the base points
                    with self.assertRaisesRegex(ValueError, 'out of range'):
                        v.sum_tangents(axis=axis)

    def test_a_vector_is_scaled_by_a_scalar(self):
        for p in self.points:
            v = M.randn(p.frame)
            with self.subTest(p=type(p).__name__):
                np.testing.assert_allclose((np.float64(2.0) * v).to_dense(), 2.0 * np.asarray(v.to_dense()))
                for s in (np.arange(3.0).reshape(3, 1, 1), np.ones(3), np.ones(1)):
                    with self.assertRaisesRegex(TypeError, 'takes a scalar'):
                        v * s

    def test_a_unit_has_one_entry(self):
        for p in self.points:
            T = type(M.randn(p.frame))
            with self.subTest(p=type(p).__name__):
                np.testing.assert_allclose(T.unit(p.frame, (True, 1, (1, 2, 0))).coordinate_norm(), 1.0)
                for index in ((True, 1, (0, 0)), (False, 0, (0,))):
                    with self.assertRaisesRegex(ValueError, 'one for each axis'):
                        T.unit(p.frame, index)
        with self.assertRaisesRegex(ValueError, 'in the padding'):
            ubv.UT3Tangent.unit(self.points[1].frame, (True, 1, (2, 0, 0)))          # rL[1] = 2, padded to 3

    def test_weights_have_one_stack(self):
        weights = lambda C: tuple(tuple(np.random.rand(*C, 2) for _ in range(3)) for _ in range(4))
        uniform = lambda W, C: tuple(np.stack(f) for f in W) + (tuple(np.ones((3,) + C + (2,), bool) for _ in range(4)),)
        A, B = weights((3,)), weights((3,))
        expected = [np.stack([np.stack([np.kron(a[c], b[c]) for c in range(3)]) for a, b in zip(fa, fb)]) for fa, fb in zip(A, B)]
        for got in (fvo.fv_kronecker_weights(A, B), ufvo.ufv_kronecker_weights(uniform(A, (3,)), uniform(B, (3,)))[:4]):
            for g, e in zip(got, expected):
                np.testing.assert_allclose(np.stack(tuple(g)), e)
        for CA, CB in (((3,), ()), ((), (2,)), ((2,), (1,))):
            A, B = weights(CA), weights(CB)
            for call in (lambda: fvo.fv_kronecker_weights(A, B), lambda: ufvo.ufv_kronecker_weights(uniform(A, CA), uniform(B, CB))):
                with self.subTest(CA=CA, CB=CB), self.assertRaises(ValueError):
                    call()

    def test_the_pieces_of_a_uniform_frame_are_frames(self):
        f = M.base_point(UT3.from_t3(T3.randn(SHAPE, (2, 3, 2), (1, 2, 2, 1)))).frame.data
        self.assertEqual(ufvo.ufv_concatenate([f])[4], SHAPE)
        for piece in (f[:4] + (SHAPE + (4,), f[5]), (f[0], f[1][..., :-1, :, :]) + f[2:]):
            with self.assertRaisesRegex(ValueError, r'^ufv_concatenate: frames\[0\]'):
                ufvo.ufv_concatenate([piece])


if __name__ == '__main__':
    unittest.main()
