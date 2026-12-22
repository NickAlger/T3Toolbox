# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""What the backend geometries and the starts of a fit say their returns are, where a comment says it because the words have no
condition on the geometry's sharing, or because a bare supercore pair has no masks to read it through. The other stated
properties are asked of every return in test mode. The words are those of ``tests/_properties.py``."""
import unittest

import numpy as np

import _properties
import t3toolbox.tucker_tensor_train as t3
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.tv_operations import tv_gauge_residual
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3
from t3toolbox.backend.algebra.utv_operations import utv_gauge_residual
from t3toolbox.backend.optimization import geometry as bgeo
from t3toolbox.backend.optimization.fitting import ragged_minimal, uniform_minimal

SHAPE, SHARING = (6, 6, 7), (0, 0, 1)
STACKS = ((), (2,))


def tied_point(tt_ranks=(1, 3, 2, 1), tucker_ranks=(3, 3, 2), stack=()):
    (B0, _, B2), tt_cores = t3.TuckerTensorTrain.randn(SHAPE, tucker_ranks, tt_ranks, stack_shape=stack).data
    return (B0, B0, B2), tt_cores


def randn_like(pair):
    return tuple(tuple(np.random.randn(*c.shape) for c in part) if isinstance(part, tuple) else np.random.randn(*part.shape)
                 for part in pair)


class TestSharedManifoldGeometry(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_ragged(self):
        for stack in STACKS:
            with self.subTest(stack=stack):
                x = tied_point(stack=stack)
                geom = bgeo.ManifoldGeometryOps().with_sharing(SHARING, SHAPE)
                frame, centers = geom.base_point(x)
                self.assertTrue(np.allclose(frame[0][0], frame[0][1]))                              # tied if x is
                aux = geom.precompute(frame, centers)
                v = geom.riesz(frame, randn_like(centers), aux)
                self.assertLess(np.max(tv_gauge_residual(frame, v)), 1e-10)
                again = geom.riesz(frame, v, aux)                                                   # tied: a fixed point
                for a, b in zip(v[0] + v[1], again[0] + again[1]):
                    np.testing.assert_allclose(a, b, atol=1e-10)
                y = geom.retract(frame, centers, v, aux)
                for word in ('tied', 'orthogonal(tt[d-1])'):
                    self.assertTrue(_properties.holds(word, y, SHARING), word)

    def test_uniform(self):
        for stack in STACKS:
            with self.subTest(stack=stack):
                x = t3_to_ut3(tied_point(stack=stack))
                geom = bgeo.UniformManifoldGeometryOps.from_point(x, SHARING)
                frame, centers = geom.base_point(x[:2])
                aux = geom.precompute(frame, centers)
                v = geom.riesz(frame, randn_like(centers), aux)
                self.assertLess(np.max(utv_gauge_residual(frame, v)), 1e-10)
                y = geom.point_data(geom.retract(frame, centers, v, aux))
                for word in ('tied', 'orthogonal(tt[d-1])', 'minimal ranks'):
                    self.assertTrue(_properties.holds(word, y, SHARING), word)

    def test_the_zero_point_is_tied(self):
        x = tied_point()
        geom = bgeo.ManifoldGeometryOps().with_sharing(SHARING, SHAPE)
        frame0, _ = geom.zero_base_point(geom.base_point(x)[0])
        np.testing.assert_array_equal(frame0[0][0], frame0[0][1])


class TestWideLegs(unittest.TestCase):
    def test_riesz_and_the_curvature_data_refuse_them(self):
        from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
        np.random.seed(0)
        geom = bgeo.ManifoldGeometryOps()
        x = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2), (2, 3, 2, 3)).data
        frame, centers = t3_orthogonal_representations(x, left_boundary=None, right_boundary=None)
        with self.assertRaisesRegex(ValueError, 'squashed, a limitation.*sizes 2 and 3'):
            geom.riesz(frame, centers)
        with self.assertRaisesRegex(ValueError, 'curvature_precompute.*squashed, a limitation.*sizes 2 and 3'):
            geom.curvature_precompute(frame, centers, centers, None, None)


class TestTheStarts(unittest.TestCase):
    def test_minimal(self):
        np.random.seed(0)
        for stack in STACKS:
            for tucker_ranks, tt_ranks in (((3, 3, 2), (1, 3, 2, 1)), ((6, 6, 7), (1, 8, 9, 1)), ((5, 5, 3), (2, 7, 4, 3))):
                x = tied_point(tt_ranks, tucker_ranks, stack)
                for layer, y in (('ragged', ragged_minimal(x, SHARING)), ('uniform', uniform_minimal(t3_to_ut3(x), SHARING))):
                    for word in ('minimal ranks', 'squashed', 'tied', 'prefix masks'):
                        with self.subTest(layer=layer, stack=stack, tt_ranks=tt_ranks, word=word):
                            self.assertTrue(_properties.holds(word, y, SHARING))
                np.testing.assert_allclose(t3_to_dense(ragged_minimal(x, SHARING)), t3_to_dense(x), atol=1e-8)


if __name__ == '__main__':
    unittest.main()
