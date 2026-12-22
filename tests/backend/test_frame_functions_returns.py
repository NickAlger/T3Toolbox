# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that the signatures of ``fv_operations`` and ``ufv_operations`` state of what they return. These functions return raw
data, which test mode does not ask for its properties, so it is asked here: each stated word, by the plain contractions of
``tests/_properties.py``, on wide boundary legs, ranks that are not minimal, and a stack."""
import unittest

import numpy as np

import _properties
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ufv_conversions as ufvc
import t3toolbox.backend.algebra.ufv_operations as ufvo
import t3toolbox.tangent_vectors as bvf
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tangent_vectors as ubv
from t3toolbox.backend.base.type_patterns import signature_statements


def _stated(function):
    (_, statement), = signature_statements(function)['return']
    return [p.word for p in statement.properties]


def _gauge_residual(frame, coordinates) -> float:
    """The largest entry of ``<V[i], D[i]>`` over the mode leg and, for ``i < d-1``, of ``<H[i], L[i]>`` over the left and mode legs."""
    V, H = coordinates
    return max([np.abs(np.einsum('...xo,...io->...xi', v, D)).max() for v, D in zip(V, frame[0])]
               + [np.abs(np.einsum('...anb,...anc->...bc', h, L)).max() for h, L in zip(H[:-1], frame[2])])


class TestStatedPropertiesOfReturns(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)

    def _points(self, stacks=((), (2,))):
        for legs in ((1, 1), (2, 3)):
            for C in stacks:
                x = t3.TuckerTensorTrain.randn((5, 6, 7, 4), (4, 3, 5, 2), (legs[0], 3, 6, 2, legs[1]), stack_shape=C)
                with self.subTest(legs=legs, C=C):
                    yield fvc.t3_orthogonal_representations(x.data, left_boundary=None, right_boundary=None)

    def _check(self, function, x):
        for word in _stated(function):
            self.assertTrue(_properties.holds(word, x), '%s: %s' % (function.__name__, word))

    def test_ragged_frames(self):
        for frame, _ in self._points():
            self._check(fvo.fv_frame_reverse, bvf.T3Frame(*fvo.fv_frame_reverse(frame)))
            self._check(fvo.fv_segment, bvf.T3Frame(*fvo.fv_segment(frame, 1, 3)))

    def test_uniform_frames(self):
        for frame, centers in self._points():
            data = ufvc.t3frame_to_ut3frame(frame, N=8, nD=6, nU=6, rL=7, rR=8)              # prefix masks, padding on every edge
            for function, out in ((ufvo.ufv_frame_reverse, ufvo.ufv_frame_reverse(data)),
                                  (ufvo.ufv_segment, ufvo.ufv_segment(data, 1, 3)),
                                  (ufvo.ufv_squash_tails, ufvo.ufv_squash_tails(data))):
                self._check(function, ubv._frame_of(out))
            point = ufvo.ufv_point_cores(data, ufvc.t3coordinates_to_ut3coordinates(centers, N=8, nD=6, nU=6, rL=7, rR=8))
            self.assertEqual(['prefix masks'], _stated(ufvo.ufv_point_cores))
            self.assertFalse(any(np.any(m[..., 1:] & ~m[..., :-1]) for m in point[3]))

    def test_the_zero_point_frames(self):
        for frame, _ in self._points(stacks=((),)):
            self._check(fvo.fv_zero_point_frame, bvf.T3Frame(*fvo.fv_zero_point_frame(frame)))
            data = ufvc.t3frame_to_ut3frame(frame, N=8, nD=6, nU=6, rL=7, rR=8)
            self._check(ufvo.ufv_zero_point_frame, ubv._frame_of(ufvo.ufv_zero_point_frame(data)))

    def test_the_point_as_coordinates_is_gauged(self):
        self.assertEqual([['gauged']] * 2, [_stated(f) for f in (fvo.fv_point_coordinates, ufvo.ufv_point_coordinates)])
        for frame, centers in self._points():
            self.assertGreater(_gauge_residual(frame, centers), 1e-3)                        # the centers themselves are not
            self.assertLess(_gauge_residual(frame, fvo.fv_point_coordinates(centers)), 1e-12)
            pads = dict(N=8, nD=6, nU=6, rL=7, rR=8)
            data = ufvc.t3frame_to_ut3frame(frame, **pads)
            out = ufvo.ufv_point_coordinates(ufvc.t3coordinates_to_ut3coordinates(centers, **pads))
            self.assertLess(_gauge_residual(data[:4], out), 1e-12)


if __name__ == '__main__':
    unittest.main()
