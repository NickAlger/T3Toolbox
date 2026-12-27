# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The properties that the signatures of ``tv_operations`` and ``utv_operations`` state of what they return, and those they ask of the
frame: each measured on wide boundary legs, ranks that are not minimal, stacks, and masks with gaps, by plain contractions."""
import unittest

import numpy as np

import _properties
from _masking_caller import retracted, tangent_chain, tangent_chain_on_point_legs
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.ufv_conversions as ufvc
import t3toolbox.backend.algebra.utv_operations as utvo
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox import safety
from t3toolbox.backend.base.type_patterns import signature_statements

SHARING = (0, 1, 0, 2)                               # modes 0 and 2 tied
SHAPE = (6, 7, 6, 5)
PAD = dict(N=8, nD=6, nU=5, rL=7, rR=8)


def _stated(function, target='return'):
    """The words stated of an argument, or of the return, its parts in order."""
    return [p.word for name, found in signature_statements(function).items() if name == target or target == 'return' and name.startswith('return[')
            for _, statement in found for p in statement.properties]


def _gauge_residual(frame, coordinates) -> float:
    """The largest entry of ``<V[i], D[i]>`` over the mode leg and, for ``i < d-1``, of ``<H[i], L[i]>`` over the left and mode legs."""
    V, H = coordinates
    return max([np.abs(np.einsum('...xo,...io->...xi', v, D)).max() for v, D in zip(V, frame[0])]
               + [np.abs(np.einsum('...anb,...anc->...bc', h, L)).max() for h, L in zip(H[:-1], frame[2])])


def _untied(frame, centers, V) -> float:
    """How far ``V[0]``, ``V[2]`` are from ``S_i^T Ddot`` with one ``Ddot``, where ``S_i^T = <U[i], Hc[i]>``."""
    _, U, _, _ = frame
    M = np.concatenate([np.einsum('...axb,...anb->...xn', U[i], centers[1][i]) for i in (0, 2)], axis=-2)      # C+(., nD)
    W = np.concatenate([V[0], V[2]], axis=-2)                                                                  # K+C+(., N)
    return float(np.abs(M @ (np.linalg.pinv(M, rcond=1e-10) @ W) - W).max())


def _coordinates(frame, K=()):
    D, U, L, R = frame
    C = D[0].shape[:-2]
    return (tuple(np.random.randn(*K, *C, u.shape[-2], a.shape[-1]) for a, u in zip(D, U)),
            tuple(np.random.randn(*K, *C, *left.shape[-3:-1], right.shape[-1]) for left, right in zip(L, R)))


def _real_slots(frame, coordinates):
    """Uniform coordinates, their real slots first, as ragged ones at the ragged ``frame``."""
    D, U, L, R = frame
    return (tuple(v[..., :u.shape[-2], :a.shape[-1]] for v, a, u in zip(coordinates[0], D, U)),
            tuple(h[..., :left.shape[-3], :left.shape[-2], :right.shape[-1]] for h, left, right in zip(coordinates[1], L, R)))


def _with_gaps(uframe, *pairs):
    """The uniform frame and coordinates with the slots of every edge in reverse order: the same tensors, the padding first."""
    D, U, L, R, shape, masks = uframe
    flip = lambda a: a[..., ::-1, ::-1, ::-1]
    return ((D[..., ::-1, :], flip(U), flip(L), flip(R), shape, tuple(m[..., ::-1] for m in masks)),
            *((V[..., ::-1, :], flip(H)) for V, H in pairs))


class TestStatedProperties(unittest.TestCase):

    def setUp(self):
        np.random.seed(0)

    def _tied_points(self):
        for legs in ((1, 1), (2, 3)):
            for C, K in (((), ()), ((2,), (3,))):
                B, G = t3.TuckerTensorTrain.randn(SHAPE, (3, 5, 3, 2), (legs[0], 3, 6, 2, legs[1]), stack_shape=C).data
                frame, centers = fvc.t3_orthogonal_representations(((B[0], B[1], B[0], B[3]), G))
                companion = sharing.fv_shared_frame_data(frame, centers, sharing.validate_sharing(SHARING, SHAPE))
                with self.subTest(legs=legs, C=C, K=K):
                    yield frame, centers, companion, _coordinates(frame, K), legs

    def test_projections_gauged_and_tied(self):
        for f in (tvo.tv_orthogonal_gauge_projection, tvo.tv_project_t3_onto_tangent_space, tvo.tv_project_dense_onto_tangent_space,
                  utvo.utv_orthogonal_gauge_projection, utvo.utv_project_ut3_onto_tangent_space):
            self.assertEqual(_stated(f), ['gauged', 'tied'])
        for f in (tvo.tv_oblique_gauge_projection, utvo.utv_oblique_gauge_projection):
            self.assertEqual(_stated(f), ['gauged'])
        for frame, centers, companion, v, legs in self._tied_points():
            z = t3.TuckerTensorTrain.randn(SHAPE, (2, 3, 2, 3), (legs[0], 2, 3, 2, legs[1]), stack_shape=v[0][0].shape[:-2]).data
            self.assertGreater(_gauge_residual(frame, v), 0.1)
            self.assertGreater(_untied(frame, centers, v[0]), 0.1)
            self.assertLess(_gauge_residual(frame, tvo.tv_oblique_gauge_projection(frame, v)), 1e-11)
            for function, x in ((tvo.tv_orthogonal_gauge_projection, v), (tvo.tv_project_t3_onto_tangent_space, z),
                                (tvo.tv_project_dense_onto_tangent_space, t3c.t3_to_dense(z, 'open', 'open'))):
                legs_of = dict(left_boundary='open', right_boundary='open') if function is tvo.tv_project_dense_onto_tangent_space else {}
                plain, tied = function(frame, x, **legs_of), function(frame, x, companion, **legs_of)
                self.assertLess(_gauge_residual(frame, plain), 1e-10)
                self.assertLess(_gauge_residual(frame, tied), 1e-10)
                self.assertLess(_untied(frame, centers, tied[0]), 1e-10)

            uframe = ufvc.t3frame_to_ut3frame(frame, **PAD)
            uc, uv = (ufvc.t3coordinates_to_ut3coordinates(c, **PAD) for c in (centers, v))
            uz = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain(*z), N=9, n=5, r=6).data
            ucompanion = sharing.ufv_shared_frame_data(uframe, uc, companion.groups)
            for function, x in ((utvo.utv_orthogonal_gauge_projection, uv), (utvo.utv_project_ut3_onto_tangent_space, uz)):
                tied = _real_slots(frame, function(uframe, x, ucompanion))
                self.assertLess(_gauge_residual(frame, tied), 1e-10)
                self.assertLess(_untied(frame, centers, tied[0]), 1e-10)

    def test_doubled_and_retracted(self):
        self.assertEqual(_stated(tvo.tv_to_t3), ['tied'])
        self.assertEqual(_stated(utvo.utv_to_ut3), ['tied'])
        self.assertEqual(_stated(utvo.utv_to_ut3_on_point_legs), ['tied'])
        self.assertEqual(_stated(tvo.tv_retract), ['orthogonal(tt[d-1])', 'tied'])
        self.assertEqual(_stated(utvo.utv_retract), ['orthogonal(tt[d-1])', 'tied', 'prefix masks'])
        for frame, centers, companion, v, _ in self._tied_points():
            tied = tvo.tv_orthogonal_gauge_projection(frame, v, companion)
            uframe, uc, uv = (ufvc.t3frame_to_ut3frame(frame, **PAD), *(ufvc.t3coordinates_to_ut3coordinates(c, **PAD) for c in (centers, tied)))
            for gaps in (False, True):
                if gaps:
                    uframe, uc, uv = _with_gaps(uframe, uc, uv)
                ucompanion = sharing.ufv_shared_frame_data(uframe, uc, companion.groups)
                for shared in (False, True):
                    with self.subTest(gaps=gaps, shared=shared):
                        y = tvo.tv_retract(frame, centers, tied, companion if shared else None)
                        uy = retracted(uframe, uc, uv, ucompanion if shared else None)
                        self.assertTrue(_properties.holds('orthogonal(tt[d-1])', y))
                        self.assertTrue(_properties.holds('orthogonal(tt[d-1])', uy))
                        self.assertTrue(_properties.holds('prefix masks', uy))
                        if shared:
                            for x in (y, uy, tvo.tv_to_t3(frame, tied, companion), tangent_chain(uframe, uv, ucompanion),
                                      tangent_chain_on_point_legs(uframe, uv, ucompanion)):
                                self.assertTrue(_properties.holds('tied', x, SHARING))

    def test_pieces(self):
        self.assertEqual(_stated(tvo.tv_segment, 'return[0]'), ['orthonormal frame'])
        self.assertEqual(_stated(utvo.utv_segment, 'return[0]'), ['orthonormal frame', 'prefix masks'])
        self.assertEqual(_stated(utvo.utv_squash_tails, 'return[0]'), ['prefix masks'])
        for frame, centers, _, v, _ in self._tied_points():
            v = tvo.tv_oblique_gauge_projection(frame, v)
            uframe, uv = ufvc.t3frame_to_ut3frame(frame, **PAD), ufvc.t3coordinates_to_ut3coordinates(v, **PAD)
            for sites in ((0, 2), (1, 3), (2, 4)):
                piece, w = tvo.tv_segment(frame, v, *sites)
                self.assertTrue(_properties.holds('orthonormal frame', piece))
                self.assertLess(_gauge_residual(piece, w), 1e-10)
                upiece, _ = utvo.utv_segment(uframe, uv, *sites)
                self.assertTrue(_properties.holds('orthonormal frame', upiece))
                self.assertTrue(_properties.holds('prefix masks', upiece))
            self.assertTrue(_properties.holds('prefix masks', utvo.utv_squash_tails(uframe, uv)[0]))

    def test_the_frame_must_be_orthonormal(self):
        """What the signatures ask of the frame: at a frame that is not orthonormal the projections do not gauge."""
        for f, argument in ((tvo.tv_orthogonal_gauge_projection, 'frame'), (tvo.tv_oblique_gauge_projection, 'frame'),
                            (utvo.utv_orthogonal_gauge_projection, 'frame_data'), (utvo.utv_oblique_gauge_projection, 'frame_data')):
            self.assertIn('orthonormal frame', _stated(f, argument))
        for frame, _, _, v, _ in self._tied_points():
            skewed = tuple(tuple(np.random.randn(*c.shape) for c in store) for store in frame)
            with safety.unsafe():                    # the argument breaks its own type: test mode does not ask the return
                self.assertGreater(_gauge_residual(skewed, tvo.tv_orthogonal_gauge_projection(skewed, v)), 0.1)
                self.assertGreater(_gauge_residual(skewed, tvo.tv_oblique_gauge_projection(skewed, v)), 0.1)


if __name__ == '__main__':
    unittest.main()
