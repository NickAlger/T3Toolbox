# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that the signatures of ``fv_operations`` and ``ufv_operations`` state of what they return. These functions return raw
data, which test mode does not ask for its properties, so it is asked here: each stated word, by the plain contractions of
``tests/_properties.py``, on wide boundary legs, ranks that are not minimal, and a stack."""
import unittest

import numpy as np

import _properties
from _masking_caller import uniform_frame
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.ufv_conversions as ufvc
import t3toolbox.backend.algebra.ufv_masking as ufvm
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
                    yield fvc.t3_orthogonal_representations(x.data)

    def _check(self, function, x):
        for word in _stated(function):
            self.assertTrue(_properties.holds(word, x), '%s: %s' % (function.__name__, word))

    def test_ragged_frames(self):
        for frame, _ in self._points():
            self._check(fvo.fv_frame_reverse, bvf.T3Frame(*fvo.fv_frame_reverse(frame)))
            self._check(fvo.fv_segment, bvf.T3Frame(*fvo.fv_segment(frame, 1, 3)))

    def test_uniform_frames(self):
        for frame, _ in self._points():
            data = uniform_frame(frame, N=8, nD=6, nU=6, rL=7, rR=8)              # prefix masks, padding on every edge
            supercores, shape, masks = data[:4], data[4], data[5]
            closed = ufvo.ufv_squash_tails(ufvm.ufv_apply_frame_masks(supercores, shape, masks))
            for (function, out), (masks_of, out_masks), sizes in (
                    ((ufvo.ufv_frame_reverse, ufvo.ufv_frame_reverse(supercores)),
                     (ufvm.ufv_frame_reverse_masks, ufvm.ufv_frame_reverse_masks(masks)), shape[::-1]),
                    ((ufvo.ufv_segment, ufvo.ufv_segment(supercores, 1, 3)), (ufvm.ufv_segment_masks, ufvm.ufv_segment_masks(masks, 1, 3)), shape[1:3]),
                    ((None, closed), (ufvm.ufv_squash_tails_masks, ufvm.ufv_squash_tails_masks(masks)), shape)):
                out = ubv._frame_of((*out, sizes, out_masks))
                if function is not None:
                    self.assertEqual(['orthonormal frame'], _stated(function))
                    self._check(function, out)
                self.assertIn('prefix masks', _stated(masks_of))
                for word in set(_stated(masks_of)) - {'squashed'}:                         # squashed if the frame is, and it is not
                    self.assertTrue(_properties.holds(word, out), '%s: %s' % (masks_of.__name__, word))
            self.assertEqual(['prefix masks'], _stated(ufvm.ufv_point_cores_masks))
            masks = ufvm.ufv_point_cores_masks(data[5])
            self.assertFalse(any(np.any(m[..., 1:] & ~m[..., :-1]) for m in masks))

    def test_the_zero_point_frames(self):
        for frame, _ in self._points(stacks=((),)):
            self._check(fvo.fv_zero_point_frame, bvf.T3Frame(*fvo.fv_zero_point_frame(frame)))
            data = uniform_frame(frame, N=8, nD=6, nU=6, rL=7, rR=8)
            self._check(ufvo.ufv_zero_point_frame, ubv._frame_of((*ufvo.ufv_zero_point_frame(data[4], data[0].shape[-1], data[5]), *data[4:])))

    def test_the_point_as_coordinates_is_gauged(self):
        self.assertEqual([['gauged']] * 2, [_stated(f) for f in (fvo.fv_point_coordinates, ufvo.ufv_point_coordinates)])
        for frame, centers in self._points():
            self.assertGreater(_gauge_residual(frame, centers), 1e-3)                        # the centers themselves are not
            self.assertLess(_gauge_residual(frame, fvo.fv_point_coordinates(centers)), 1e-12)
            pads = dict(N=8, nD=6, nU=6, rL=7, rR=8)
            data = uniform_frame(frame, **pads)
            out = ufvo.ufv_point_coordinates(ufvc.t3coordinates_to_ut3coordinates(centers, **pads))
            self.assertLess(_gauge_residual(data[:4], out), 1e-12)


if __name__ == '__main__':
    unittest.main()
