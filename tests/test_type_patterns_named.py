# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The named type patterns (``backend/algebra/algebra_types.py``, ``backend/sampling/sampling_types.py``) on real
objects built by the library, and the ten worked examples of the matcher arc
(``dev/archive/matcher_arc_2026-12-20/WORKED_EXAMPLES.md``).

Each named pattern is matched against the ``.data`` of the object it describes, with a stack ``C``, a stack ``K``
for coordinates, and sizes that differ from each other where the object allows; what it deduces is compared with
the constants the object was built from and with the object's own properties. Each is also refused once on a
wrong object, with the first line of the message pinned to the function's and the argument's names. The language
itself is tested on plain arrays in ``tests/test_type_patterns.py``.
"""
import dataclasses
import unittest
from typing import Annotated, Literal, Union

import numpy as np

from _masking_caller import uniform_t3
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
import t3toolbox.tangent_vectors as bvf
import t3toolbox.manifold as t3m
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.algebra.tv_operations as tv_operations
import t3toolbox.backend.algebra.ut3_conversions as ut3_conversions
import t3toolbox.backend.sampling.packing as packing
import t3toolbox.backend.sampling.probing as probing
import t3toolbox.backend.algebra.algebra_types as A
import t3toolbox.backend.sampling.sampling_types as S
from t3toolbox.backend.base.type_patterns import Spec, class_pattern, match_types, signature_patterns, type_pattern, TypePattern

N, n, r, C, K = (10, 11, 12), (3, 4, 5), (2, 7, 6, 3), (8,), (9,)      # every size different
OPEN = dict(left_boundary='open', right_boundary='open')


def pads(s):
    return {argument: dict(widths) for argument, widths in s.pads.items()}


def raw(x, masks):
    """The data of a uniform T3 or frame in one tuple: its arrays, ``shape`` and its masks."""
    return (*x.supercores, x.shape, masks.data)


def is_open(boundary):
    return isinstance(boundary, str) and boundary == 'open'


METRIC_BOUNDARY = type_pattern("'open' | 'ones'")                      # an argument without a vector


class _Objects(unittest.TestCase):
    """One T3 with a stack and boundary legs wider than 1, its frame with both legs open, and their uniform twins."""

    @classmethod
    def setUpClass(cls):
        np.random.seed(0)
        cls.x = t3.TuckerTensorTrain.randn(N, n, r, stack_shape=C)
        cls.point = bvf.t3_orthogonal_representations(cls.x)
        cls.frame = cls.point.frame
        cls.tangent = t3m.MANIFOLD.randn(cls.frame, tangent_stack_shape=K)
        cls.ux, cls.masks = ut3.from_t3(cls.x)
        cls.upoint, cls.frame_masks = ut3.orthogonal_representations(cls.ux, cls.masks)
        cls.utangent = ut3.MANIFOLD.randn(cls.upoint.frame, cls.frame_masks, K)
        cls.ux_data, cls.uframe_data = raw(cls.ux, cls.masks), raw(cls.upoint.frame, cls.frame_masks)
        cls.frame_ranks = dict(nD=cls.frame.down_ranks, nU=cls.frame.up_ranks, rL=cls.frame.left_ranks,
                               rR=cls.frame.right_ranks)

    def refused(self, kind, first_line, **arguments):
        with self.assertRaisesRegex(kind, '^f: ' + first_line):
            match_types('f', **arguments)


class TestRaggedObjects(_Objects):

    def test_every_named_pattern_is_a_type_pattern(self):
        for module in (A, S):
            for name in module.__all__:
                with self.subTest(name=name):
                    self.assertIsInstance(getattr(module, name), TypePattern)

    def test_t3(self):
        s = match_types('f', x=(self.x.data, A.T3))
        self.assertEqual(dict(s.sizes), {'d': 3, 'C': C, 'n': n, 'N': N, 'r': r})
        self.assertEqual((s['N'], s['n'], s['r'], s['C']),
                         (self.x.shape, self.x.tucker_ranks, self.x.tt_ranks, self.x.stack_shape))
        B, G = self.x.data
        self.refused(TypeError, r'x must be a tuple \(tucker_cores, tt_cores\); got a TuckerTensorTrain',
                     x=(self.x, A.T3))
        self.refused(ValueError, r'x.tt_cores and x.tucker_cores disagree on d', x=((B, G[:2]), A.T3))
        self.refused(ValueError, r'x.tt_cores\[1\] and x.tt_cores\[0\] disagree on r\[1\]',
                     x=((B, (G[0], G[2], G[1])), A.T3))
        self.refused(ValueError, r'x.tt_cores\[0\] and x.tucker_cores\[0\] disagree on n\[0\]',
                     x=(((B[1], B[1], B[2]), G), A.T3))
        self.refused(ValueError, r'x.tucker_cores\[1\] and x.tucker_cores\[0\] disagree on the number of axes of C',
                     x=(((B[0], B[1][0], B[2]), G), A.T3))

    def test_two_t3s_with_their_own_ranks(self):
        y = t3.TuckerTensorTrain.randn(N, (2, 3, 4), (1, 5, 4, 1), stack_shape=C)
        s = match_types('f', x=(self.x.data, A.T3.renamed(n='nx', r='rx')), y=(y.data, A.T3.renamed(n='ny', r='ry')))
        self.assertEqual((s['nx'], s['rx'], s['ny'], s['ry'], s['N']), (n, r, (2, 3, 4), (1, 5, 4, 1), N))
        z = t3.TuckerTensorTrain.randn((10, 11, 13), (2, 3, 4), (1, 5, 4, 1), stack_shape=C)
        self.refused(ValueError, r'y.tucker_cores\[2\] and x.tucker_cores\[2\] disagree on N\[2\]',
                     x=(self.x.data, A.T3.renamed(n='nx', r='rx')), y=(z.data, A.T3.renamed(n='ny', r='ry')))

    def test_the_classes_state_the_named_patterns_on_their_fields(self):
        from t3toolbox.uniform_tucker_tensor_train import UniformTuckerTensorTrain          # its pattern is of its data in one tuple
        patterns = signature_patterns(t3.TuckerTensorTrain.inner)
        self.assertIs(patterns['self'], A.T3)
        self.assertIs(patterns['other'].body.members[0], A.T3.renamed(n='n_other', r='r_other'))
        self.assertIs(signature_patterns(t3w.T3Weights.allclose)['self'], t3w_backend.T3_WEIGHTS)
        for cls, named in ((t3.TuckerTensorTrain, A.T3), (t3w.T3Weights, t3w_backend.T3_WEIGHTS), (UniformTuckerTensorTrain, A.UNIFORM_T3),
                           (t3w.UT3Weights, t3w_backend.UNIFORM_T3_WEIGHTS)):
            with self.subTest(cls.__name__):
                self.assertIs(class_pattern(cls), named)
        for cls, named in ((bvf.T3Frame, A.FRAME), (t3w.T3FrameWeights, t3w_backend.FRAME_WEIGHTS)):      # their fields' names are longer
            self.assertEqual(class_pattern(cls).body.patterns, named.body.patterns)
        self.assertIs(signature_patterns(t3w.T3Weights.reciprocal)['self'], t3w_backend.T3_WEIGHTS)

    def test_tt_chain_in_both_forms(self):
        s = match_types('f', cores=(self.x.tt_cores, A.TT_CHAIN))
        self.assertEqual((s['d'], s['C'], s['n'], s['r'], s['form']), (3, C, n, r, 'ragged'))
        s = match_types('f', cores=(self.ux.tt_supercore, A.TT_CHAIN))
        self.assertEqual((s['d'], s['C'], s['form'], pads(s)),
                         (3, C, 'uniform', {'cores': {'r': self.ux.r, 'n': self.ux.n}}))
        self.refused(ValueError, r'cores\[1\] and cores\[0\] disagree on r\[1\]',
                     cores=(self.x.tucker_cores, A.TT_CHAIN))

    def test_frame_centers_coordinates(self):
        frame, centers, coordinates = self.frame.data, self.point.centers, self.tangent.coordinates
        s = match_types('f', frame=(frame, A.FRAME), centers=(centers, A.CENTERS),
                        coordinates=(coordinates, A.COORDINATES))
        self.assertEqual({name: s[name] for name in self.frame_ranks}, self.frame_ranks)
        self.assertEqual((s['d'], s['C'], s['K'], s['N']), (3, C, K, N))
        self.assertEqual((s['rL'][0], s['rR'][3]), (r[0], r[3]))             # the tensor's own legs, open here
        self.assertEqual(match_types('f', coordinates=(coordinates, A.COORDINATES))['K+C'], K + C)   # alone: one block
        point = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(N, n, (1, 2, 6, 1)))
        unstacked = t3m.MANIFOLD.randn(point.frame)
        s = match_types('f', coordinates=(unstacked.coordinates, A.COORDINATES))          # no stack: nothing to split
        self.assertEqual((s['K'], s['C']), ((), ()))
        D, U, L, R = frame
        self.refused(TypeError, r'frame must be a tuple \(down, up, left, right\)', frame=((D, U, L), A.FRAME))
        self.refused(ValueError, r'frame.left\[0\] and frame.up\[0\] disagree on rL\[0\]',
                     frame=((D, U, (L[1], L[1], L[2]), R), A.FRAME))
        self.refused(ValueError, r'centers.Vc\[0\] and frame.down\[0\] disagree on the number of axes of C',
                     frame=(frame, A.FRAME), centers=(coordinates, A.CENTERS))
        other = t3m.MANIFOLD.randn(bvf.t3_orthogonal_representations(
            t3.TuckerTensorTrain.randn(N, n, r, stack_shape=(7,))).frame, tangent_stack_shape=K)
        self.refused(ValueError, r'coordinates.V\[0\] and frame.down\[0\] disagree on C',
                     frame=(frame, A.FRAME), coordinates=(other.coordinates, A.COORDINATES))
        self.refused(ValueError, r'coordinates.H\[0\] has shape \(9, 8, 3, 10\)(.*\n)*.*order \(H, V\)',
                     frame=(frame, A.FRAME), coordinates=((coordinates[1], coordinates[0]), A.COORDINATES))

    def test_corewise_coordinates(self):
        v = t3m.COREWISE.randn(self.x, K)
        s = match_types('f', x=(self.x.data, A.T3), v=(v.coordinates, A.COREWISE_COORDINATES))
        self.assertEqual((s['K'], s['C'], s['n'], s['r']), (K, C, n, r))
        self.refused(ValueError, r'v.dG\[0\] and x.tt_cores\[0\] disagree on r\[1\]',
                     x=(self.x.data, A.T3), v=(self.tangent.coordinates, A.COREWISE_COORDINATES))

    def test_weights(self):
        x = t3.TuckerTensorTrain.randn(N, (2, 5, 3), (1, 2, 3, 1), stack_shape=C)      # minimal ranks: t3svd keeps them
        weights = t3w.T3Weights.from_t3svd(x)
        s = match_types('f', x=(x.data, A.T3), weights=(weights.data, t3w_backend.T3_WEIGHTS))
        self.assertEqual((s['n'], s['r'], s['C']), ((2, 5, 3), (1, 2, 3, 1), C))
        self.refused(ValueError, r'weights.tt_weights and x.tucker_cores disagree on d',
                     x=(x.data, A.T3), weights=((weights.data[0], weights.data[1][:3]), t3w_backend.T3_WEIGHTS))
        self.refused(ValueError, r'weights.tucker_weights\[0\] and x.tucker_cores\[0\] disagree on n\[0\]',
                     x=(self.x.data, A.T3), weights=(weights.data, t3w_backend.T3_WEIGHTS))
        frame = bvf.t3_orthogonal_representations(x).frame
        frame_weights = t3w.T3FrameWeights.from_t3weights(weights)
        s = match_types('f', frame=(frame.data, A.FRAME), weights=(frame_weights.data, t3w_backend.FRAME_WEIGHTS))
        self.assertEqual((s['nD'], s['nU'], s['rL'], s['rR']),
                         (frame.down_ranks, frame.up_ranks, frame.left_ranks, frame.right_ranks))
        self.refused(TypeError, r'weights must be a tuple \(down_weights, up_weights, left_weights, right_weights\)',
                     frame=(frame.data, A.FRAME), weights=(weights.data, t3w_backend.FRAME_WEIGHTS))
        self.refused(ValueError, r'weights.down_weights\[0\] and frame.down\[0\] disagree on nD\[0\]',
                     frame=(self.frame.data, A.FRAME), weights=(frame_weights.data, t3w_backend.FRAME_WEIGHTS))

    def test_integer_arguments(self):
        s = match_types('f', shape=(self.x.shape, A.MODE_SIZES),
                        tucker_ranks=(list(self.x.tucker_ranks), A.TUCKER_RANKS),
                        tt_ranks=(np.array(self.x.tt_ranks), A.TT_RANKS), x=(self.x.data, A.T3))
        self.assertEqual((s['N'], s['n'], s['r']), (N, n, r))
        self.refused(ValueError, r'tucker_ranks and shape disagree on d',
                     shape=(N, A.MODE_SIZES), tucker_ranks=((3, 4), A.TUCKER_RANKS))
        self.refused(ValueError, r'tt_ranks and shape disagree on d', shape=(N, A.MODE_SIZES),
                     tt_ranks=((2, 7, 6), A.TT_RANKS))
        self.refused(ValueError, r'x.tucker_cores\[1\] and shape disagree on N\[1\]',
                     shape=((10, 99, 12), A.MODE_SIZES), x=(self.x.data, A.T3))
        self.refused(TypeError, r'shape must be a sequence of integers', shape=(10, A.MODE_SIZES))

    def test_boundaries_of_the_algebra(self):
        x, frame = (self.x.data, A.T3), (self.frame.data, A.FRAME)
        coordinates = (self.tangent.coordinates, A.COORDINATES)
        for value, took in (('ones', "'ones'"), ('open', "'open'")):
            s = match_types('f', frame=frame, left_boundary=(value, METRIC_BOUNDARY),
                            right_boundary=(value, METRIC_BOUNDARY))
            self.assertEqual((dict(s.took), s['left_open'], s['right_open']),
                             ({'left_boundary': took, 'right_boundary': took}, value == 'open', value == 'open'))
        self.refused(TypeError, r'left_boundary must be one of', frame=frame,
                     left_boundary=(np.ones(2), METRIC_BOUNDARY))
        for left, right, took in (('ones', 'open', ("'ones'", "'open'")), (np.ones(2), np.ones(C + (3,)),
                                                                        ('shape=(r[0],)', 'shape=C+(r[d],)'))):
            s = match_types('f', x=x, left_boundary=(left, A.T3_LEFT_BOUNDARY),
                            right_boundary=(right, A.T3_RIGHT_BOUNDARY))
            self.assertEqual((s.took['left_boundary'], s.took['right_boundary']), took)
            dense = self.x.to_dense(left_boundary=left, right_boundary=right)     # the legs of the real result
            self.assertEqual(match_types('f', x=x, left_boundary=(left, A.T3_LEFT_BOUNDARY),
                                         right_boundary=(right, A.T3_RIGHT_BOUNDARY),
                                         dense=(dense, 'shape=C+[(r[0],)]+(N[0],...,N[d-1])+[(r[d],)]'))['N'], N)
        self.refused(ValueError, r'right_boundary and x.tt_cores\[2\] disagree on r\[3\]',
                     x=x, right_boundary=(np.ones(2), A.T3_RIGHT_BOUNDARY))
        self.refused(ValueError, r'left_boundary has shape \(9, 8, 2\): 3 axes',
                     x=x, left_boundary=(np.ones(K + C + (2,)), A.T3_LEFT_BOUNDARY))
        s = match_types('f', frame=frame, coordinates=coordinates,
                        left_boundary=(np.ones(2), A.TANGENT_LEFT_BOUNDARY),
                        right_boundary=(np.ones(C + (3,)), A.TANGENT_RIGHT_BOUNDARY))
        self.assertEqual(dict(s.took), {'left_boundary': 'shape=(rL[0],)', 'right_boundary': 'shape=C+(rR[d],)'})
        self.refused(ValueError, r'right_boundary and frame.up\[2\] disagree on rR\[3\]', frame=frame,
                     coordinates=coordinates,
                     right_boundary=(np.ones(2), A.TANGENT_RIGHT_BOUNDARY))
        self.refused(ValueError, r'left_boundary has shape \(9, 8, 2\): 3 axes', frame=frame, coordinates=coordinates,
                     left_boundary=(np.ones(K + C + (2,)), A.TANGENT_LEFT_BOUNDARY))  # not one per tangent


class TestUniformObjects(_Objects):
    """A uniform object: its ragged twin's pattern with the tag ``uniform``. The match returns the pads, the true mode
    sizes from the ``shape`` tuple, and no true ranks."""

    def test_uniform_t3(self):
        s = match_types('f', x=(self.ux_data, A.UNIFORM_T3))
        self.assertEqual(dict(s.sizes), {'d': 3, 'C': C, 'N': N})
        self.assertEqual(pads(s), {'x': {'n': self.ux.n, 'N': self.ux.N, 'r': self.ux.r}})
        self.assertEqual(pads(s), {'x': {'n': max(n), 'N': max(N), 'r': max(r)}})
        wide = uniform_t3(self.x.data, N=14, n=6, r=9)
        self.assertEqual(pads(match_types('f', x=(wide, A.UNIFORM_T3))), {'x': {'n': 6, 'N': 14, 'r': 9}})
        sc, tsc, shape, masks = self.ux_data
        self.refused(TypeError, r'x must be a tuple \(tucker_supercore, tt_supercore, shape, masks\)',
                     x=(self.x.data, A.UNIFORM_T3))
        self.refused(ValueError, r'x.tucker_supercore has shape .*an axis of width 12, where N\[1\] = 13',
                     x=((sc, tsc, (10, 13, 12), masks), A.UNIFORM_T3))
        self.refused(ValueError, r'x.masks.tt_edge_mask must have a bool dtype',
                     x=((sc, tsc, shape, (masks[0], masks[1].astype(int))), A.UNIFORM_T3))
        self.refused(ValueError, r'x.masks.tt_edge_mask and x.tucker_supercore disagree on d',
                     x=((sc, tsc, shape, (masks[0], masks[0])), A.UNIFORM_T3))
        self.refused(ValueError, r'x.tt_supercore and x.tucker_supercore disagree on the padded width n',
                     x=((sc, wide[1], shape, masks), A.UNIFORM_T3))
        self.refused(TypeError, r'x.tucker_supercore must be one array',
                     x=((self.x.data[0], tsc, shape, masks), A.UNIFORM_T3))

    def test_uniform_frame_centers_coordinates(self):
        uframe = self.upoint.frame
        s = match_types('f', frame=(self.uframe_data, A.UNIFORM_FRAME), centers=(self.upoint.centers, A.UNIFORM_CENTERS),
                        coordinates=(self.utangent.coordinates, A.UNIFORM_COORDINATES))
        self.assertEqual(dict(s.sizes), {'d': 3, 'C': C, 'N': N, 'K': K})
        expected = {'nD': uframe.nD, 'N': uframe.N, 'rL': uframe.rL, 'nU': uframe.nU, 'rR': uframe.rR}
        self.assertEqual(pads(s), {'frame': expected, 'centers': expected, 'coordinates': expected})
        D, U, L, R, shape, masks = self.uframe_data
        self.refused(TypeError, r'frame must be a tuple \(down_tucker_supercore, ',
                     frame=(self.frame.data, A.UNIFORM_FRAME))
        self.refused(ValueError, r'frame.masks.frame_left_mask and frame.down_tucker_supercore disagree on d',
                     frame=((D, U, L, R, shape, (masks[0], masks[1], masks[0], masks[3])), A.UNIFORM_FRAME))
        self.refused(TypeError, r'centers.Vc must be one array', frame=(self.uframe_data, A.UNIFORM_FRAME),
                     centers=(self.point.centers, A.UNIFORM_CENTERS))
        self.refused(ValueError, r'coordinates.V and frame.down_tucker_supercore disagree on C',
                     frame=(self.uframe_data, A.UNIFORM_FRAME),
                     coordinates=(tuple(V[:, :, :5] for V in self.utangent.coordinates), A.UNIFORM_COORDINATES))

    def test_uniform_corewise_coordinates(self):
        v = ut3.COREWISE.randn(self.ux, self.masks, K)
        s = match_types('f', x=(self.ux_data, A.UNIFORM_T3), v=(v.coordinates, A.UNIFORM_COREWISE_COORDINATES))
        self.assertEqual((s['K'], s['C'], pads(s)['v']), (K, C, {'n': self.ux.n, 'N': self.ux.N, 'r': self.ux.r}))
        self.refused(ValueError, r'v.dG has shape \(3, 9, 8, 5, 12\)', x=(self.ux_data, A.UNIFORM_T3),
                     v=((v.coordinates[0], v.coordinates[0]), A.UNIFORM_COREWISE_COORDINATES))

    def test_uniform_weights(self):
        x = t3.TuckerTensorTrain.randn(N, (2, 5, 3), (1, 2, 3, 1), stack_shape=C)
        ux, masks = ut3.from_t3(x)
        weights = t3w.UT3Weights.from_t3weights(t3w.T3Weights.from_t3svd(x))
        s = match_types('f', x=(raw(ux, masks), A.UNIFORM_T3), weights=(weights.data, t3w_backend.UNIFORM_T3_WEIGHTS))
        self.assertEqual(pads(s), {'x': {'n': 5, 'N': 12, 'r': 3}, 'weights': {'n': 5, 'r': 3}})
        self.refused(ValueError, r'weights.tt_weight_supercore and x.tucker_supercore disagree on d',
                     x=(raw(ux, masks), A.UNIFORM_T3),
                     weights=((weights.data[0], weights.data[0], weights.data[2]), t3w_backend.UNIFORM_T3_WEIGHTS))
        frame_weights = t3w.UT3FrameWeights.from_ut3weights(weights)
        p, frame_masks = ut3.orthogonal_representations(ux, masks)
        frame = raw(p.frame, frame_masks)
        s = match_types('f', frame=(frame, A.UNIFORM_FRAME), weights=(frame_weights.data, t3w_backend.UNIFORM_FRAME_WEIGHTS))
        self.assertEqual(pads(s)['weights'], {'nD': frame_weights.nD, 'nU': frame_weights.nU, 'rL': frame_weights.rL,
                                              'rR': frame_weights.rR})
        self.refused(TypeError, r'weights must be a tuple \(down_weight_supercore, ',
                     frame=(frame, A.UNIFORM_FRAME),
                     weights=(weights.data, t3w_backend.UNIFORM_FRAME_WEIGHTS))


class TestEitherForm(_Objects):
    """The objects in either form, for the functions both layers call: the ragged ``.data`` tuple, or the tuple of
    bare supercores (no masks, no shape). The form is one per call."""

    def test_t3_in_both_forms(self):
        s = match_types('f', x=(self.x.data, A.T3_RAGGED_OR_UNIFORM))
        self.assertEqual((s['form'], s['C'], s['n'], s['N'], s['r']), ('ragged', C, n, N, r))
        s = match_types('f', x=(self.ux.supercores, A.T3_RAGGED_OR_UNIFORM))
        self.assertEqual((s['form'], s['C'], pads(s)), ('uniform', C, {'x': {'n': self.ux.n, 'N': self.ux.N,
                                                                              'r': self.ux.r}}))
        self.refused(TypeError, r'x.tucker_cores is ragged and x.tt_cores is uniform',
                     x=((self.x.tucker_cores, self.ux.tt_supercore), A.T3_RAGGED_OR_UNIFORM))

    def test_frame_centers_coordinates_in_both_forms(self):
        s = match_types('f', frame=(self.frame.data, A.FRAME_RAGGED_OR_UNIFORM),
                        centers=(self.point.centers, A.CENTERS_RAGGED_OR_UNIFORM),
                        coordinates=(self.tangent.coordinates, A.COORDINATES_RAGGED_OR_UNIFORM))
        self.assertEqual({name: s[name] for name in self.frame_ranks}, self.frame_ranks)
        self.assertEqual((s['form'], s['C'], s['K']), ('ragged', C, K))
        uframe = self.upoint.frame
        s = match_types('f', frame=(uframe.supercores, A.FRAME_RAGGED_OR_UNIFORM),
                        centers=(self.upoint.centers, A.CENTERS_RAGGED_OR_UNIFORM),
                        coordinates=(self.utangent.coordinates, A.COORDINATES_RAGGED_OR_UNIFORM))
        expected = {'nD': uframe.nD, 'N': uframe.N, 'rL': uframe.rL, 'nU': uframe.nU, 'rR': uframe.rR}
        self.assertEqual((s['form'], s['C'], s['K']), ('uniform', C, K))
        self.assertEqual(pads(s), {'frame': expected, 'centers': expected, 'coordinates': expected})
        self.refused(TypeError, r'frame.down is uniform and centers.Vc is ragged',
                     frame=(uframe.supercores, A.FRAME_RAGGED_OR_UNIFORM),
                     centers=(self.point.centers, A.CENTERS_RAGGED_OR_UNIFORM))
        self.refused(TypeError, r'frame.down is ragged and coordinates.V is uniform',
                     frame=(self.frame.data, A.FRAME_RAGGED_OR_UNIFORM),
                     coordinates=(self.utangent.coordinates, A.COORDINATES_RAGGED_OR_UNIFORM))

    def test_corewise_coordinates_in_both_forms(self):
        for v in (t3m.COREWISE.randn(self.x, K), ut3.COREWISE.randn(self.ux, self.masks, K)):
            s = match_types('f', v=(v.coordinates, A.COREWISE_COORDINATES_RAGGED_OR_UNIFORM))
            self.assertEqual(s['K+C'], K + C)
        self.refused(ValueError, r'v.dG\[0\] has shape \(9, 8, 3, 10\)',
                     v=((self.tangent.coordinates[0], self.tangent.coordinates[0]),
                        A.COREWISE_COORDINATES_RAGGED_OR_UNIFORM))


class TestSamplingObjects(_Objects):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.order, cls.F, cls.W = (2, 1), (3, 2), (6,)
        cls.ww = [np.random.randn(*(cls.F + cls.W + (Ni,))) for Ni in N]
        cls.ww[2] = cls.ww[2][:, :1]                                  # a shorter jet on mode 2: F_in[2] = (3, 1)
        cls.index = [np.random.randint(0, Ni, size=cls.W) for Ni in N]
        cls.given = {'F': cls.F}

    def test_input_jets_and_index(self):
        s = match_types('f', x=(self.x.data, A.T3), ww=(self.ww, S.INPUT_JETS), given=self.given)
        self.assertEqual((s['W'], s['F_in'], s['form']), (self.W, ((3, 2), (3, 2), (3, 1)), 'ragged'))
        packed = ut3.PackedVectors.pack(self.ww, order=self.order)
        s = match_types('f', ww=(packed.array, S.INPUT_JETS), given={'F': self.F, 'N': packed.mode_sizes})
        self.assertEqual((s['W'], s['F_in'], s['N'], s['form'], pads(s)),
                         (self.W, ((3, 2),) * 3, N, 'uniform', {'ww': {'N': 12}}))
        self.refused(ValueError, r'ww\[1\] and x.tucker_cores\[1\] disagree on N\[1\]', x=(self.x.data, A.T3),
                     ww=([self.ww[0], self.ww[0], self.ww[2]], S.INPUT_JETS), given=self.given)
        self.refused(ValueError, r'ww\[1\] has shape \(11,\)',
                     ww=([self.ww[0], self.ww[1][0, 0, 0], self.ww[2]], S.INPUT_JETS),
                     given=self.given)
        s = match_types('f', x=(self.x.data, A.T3), index=(self.index, S.INDEX))
        self.assertEqual((s['W'], s['form']), (self.W, 'ragged'))
        s = match_types('f', index=(packing.pack_index(self.index), S.INDEX))
        self.assertEqual((s['d'], s['W'], s['form']), (3, self.W, 'uniform'))
        self.refused(ValueError, r'index\[0\] must have an int dtype',
                     index=([i.astype(float) for i in self.index], S.INDEX))
        self.refused(ValueError, r'index\[1\] and index\[0\] disagree on W',
                     index=([self.index[0], self.index[1][:4]], S.INDEX))

    def test_the_value_of_each_kind_with_each_boundary(self):
        x, W, F = self.x, self.W, self.F
        boundaries = ((('ones', 'ones'), ("'ones'", "'ones'")), (('open', 'open'), ("'open'", "'open'")),
                      ((np.ones(W + C + (2,)), np.ones(3)), ('shape=W+C+(r[0],)', 'shape=(r[d],)')),
                      ((np.ones(2), 'open'), ('shape=(r[0],)', "'open'")))
        for (left, right), took in boundaries:
            with self.subTest(took=took):
                sides = dict(left_boundary=(left, S.SAMPLING_INCOMING_LEFT),
                             right_boundary=(right, S.SAMPLING_INCOMING_RIGHT))
                z = x.probe(self.ww, order=self.order, incoming_left=left, incoming_right=right)
                a = x.apply(self.ww, order=self.order, incoming_left=left, incoming_right=right)
                e = x.entries(self.index, incoming_left=left, incoming_right=right)
                s = match_types('f', x=(x.data, A.T3), ww=(self.ww, S.INPUT_JETS), index=(self.index, S.INDEX),
                                z=(z, S.PROBE_VALUE), a=(a, S.APPLY_VALUE), e=(e, S.ENTRIES_VALUE), given=self.given,
                                **sides)
                self.assertEqual((s['F'], s['W'], s['C'], s['N'], s['r']), (F, W, C, N, r))
                self.assertEqual((s.took['left_boundary'], s.took['right_boundary']), took)
                self.assertEqual((s['left_open'], s['right_open']), (is_open(left), is_open(right)))
                legs = ((2,) if is_open(left) else ()) + ((3,) if is_open(right) else ())
                self.assertEqual((a.shape, e.shape), (F + W + C + legs, W + C + legs))
        z = x.probe(self.ww, order=self.order)
        closed = dict(left_boundary=('ones', S.SAMPLING_INCOMING_LEFT),
                      right_boundary=('ones', S.SAMPLING_INCOMING_RIGHT))
        self.refused(ValueError, r'z\[0\] and x.tucker_cores\[0\] disagree on C', x=(x.data, A.T3),
                     z=(z, S.PROBE_VALUE), given=self.given,
                     left_boundary=('open', S.SAMPLING_INCOMING_LEFT), right_boundary=('ones', S.SAMPLING_INCOMING_RIGHT))
        self.refused(ValueError, r'a and given disagree on F', x=(x.data, A.T3), ww=(self.ww, S.INPUT_JETS),
                     a=(x.apply(self.ww, order=self.order), S.APPLY_VALUE), given={'F': (3, 3)}, **closed)
        self.refused(ValueError, r'e and index\[0\] disagree on W', x=(x.data, A.T3), index=(self.index, S.INDEX),
                     e=(x.entries(self.index)[:4], S.ENTRIES_VALUE), **closed)
        self.refused(SyntaxError, r'.*left_boundary.*mistake in the function', z=(z, S.PROBE_VALUE), given=self.given)
        uz = ut3.probe(self.ux, ut3.PackedVectors.pack(self.ww, order=self.order), self.masks, self.order)
        s = match_types('f', x=(self.ux_data, A.UNIFORM_T3), z=(uz.array, S.PROBE_VALUE), given=self.given, **closed)
        self.assertEqual((s['W'], s['form'], pads(s)['z']), (W, 'uniform', {'N': self.ux.N}))

    def test_data_and_weights(self):
        x, W, F = self.x, self.W, self.F
        z = x.probe(self.ww, order=self.order)
        y = [zi[:, :, :, :1] for zi in z]                                 # data shared by the stack: C of size 1
        known = dict(x=(x.data, A.T3), ww=(self.ww, S.INPUT_JETS), given=self.given)
        s = match_types('f', y=(y, S.PROBE_DATA), ya=(np.ones(F + W + (1,)), S.APPLY_DATA),
                        ye=(np.ones(W + C), S.ENTRIES_DATA),
                        block=(np.ones((3,) + F), S.PROBE_BLOCK_WEIGHT), block_a=(np.ones(F), S.APPLY_BLOCK_WEIGHT),
                        full=([np.ones(F + (1, Ni)) for Ni in N], S.PROBE_FULL_WEIGHT),
                        full_a=(np.ones(F + (1,)), S.APPLY_FULL_WEIGHT),
                        full_e=(np.ones(8), S.ENTRIES_FULL_WEIGHT), **known)
        self.assertEqual((s['C'], s['W'], s['F'], s['d']), (C, W, F, 3))
        self.refused(ValueError, r'y\[0\] and ww\[0\] disagree on W', **known,
                     y=([zi[:, :, :1] for zi in z], S.PROBE_DATA))
        self.refused(ValueError, r'ya has shape \(3, 2, 6, 5\)', **known, ya=(np.ones(F + W + (5,)), S.APPLY_DATA))
        self.refused(ValueError, r'ye has shape \(6, 8, 1\)', **known, ye=(np.ones(W + C + (1,)), S.ENTRIES_DATA))
        self.refused(ValueError, r'block and x.tucker_cores disagree on d', **known,
                     block=(np.ones((4,) + F), S.PROBE_BLOCK_WEIGHT))
        self.refused(ValueError, r'block_a and given disagree on F', **known,
                     block_a=(np.ones((3, 3)), S.APPLY_BLOCK_WEIGHT))
        self.refused(ValueError, r'full\[0\] has shape \(3, 2, 6, 8, 10\)', **known,      # a full weight per sample
                     full=([np.ones(F + W + C + (Ni,)) for Ni in N], S.PROBE_FULL_WEIGHT))
        self.refused(ValueError, r'full_a has shape \(3, 2\)', **known, full_a=(np.ones(F), S.APPLY_FULL_WEIGHT))
        self.refused(ValueError, r'full_e and x.tucker_cores\[0\] disagree on the number of axes of C', **known,
                     full_e=(np.ones((2, 8)), S.ENTRIES_FULL_WEIGHT))


class TestWorkedExamples(_Objects):
    """The ten functions of ``dev/archive/matcher_arc_2026-12-20/WORKED_EXAMPLES.md``: the call each shows (or
    implies), what it deduces, and the refusals each lists. ``dev/archive/matcher_arc_2026-12-20/demo_worked_examples.py``
    prints the same."""

    def test_01_t3_zeros(self):
        def parse(shape, tucker_ranks, tt_ranks, stack_shape=()):
            return match_types('t3_zeros', shape=(shape, A.MODE_SIZES), tucker_ranks=(tucker_ranks, A.TUCKER_RANKS),
                               tt_ranks=(tt_ranks, A.TT_RANKS), stack_shape=(stack_shape, 'value=C'))
        s = parse(N, n, r, [8])
        self.assertEqual((s['d'], s['C'], s['N'], s['n'], s['r']), (3, C, N, n, r))
        for what, arguments, name in (('tucker_ranks one short', (N, n[:2], r), 'tucker_ranks'),
                                      ('shape one short', (N[:2], n, r), 'tucker_ranks'),
                                      ('tt_ranks one short', (N, n, r[:3]), 'tt_ranks'),
                                      ('tt_ranks one long', (N, n, r + (1,)), 'tt_ranks')):
            with self.subTest(what=what):
                with self.assertRaisesRegex(ValueError, '^t3_zeros: %s and shape disagree on d' % name):
                    parse(*arguments)

    def test_02_left_svd(self):
        G = np.random.randn(2, 3, 4, 5, 6)
        U, ss, Vt = linalg.left_svd(G)
        s = match_types('left_svd', G0_i_a_j=(G, 'shape=stack+(i, a, j)'), U=(U, 'U: shape=stack+(i, a, x)'),
                        ss=(ss, 'ss: shape=stack+(x,)'), Vt=(Vt, 'Vt: shape=stack+(x, j)'))
        self.assertEqual((s['stack'], s['i'], s['a'], s['j'], s['x']), ((2, 3), 4, 5, 6, 6))
        with self.assertRaisesRegex(ValueError, r'^left_svd: G0_i_a_j has shape \(5, 6\)'):
            match_types('left_svd', G0_i_a_j=(G[0, 0, 0], 'shape=stack+(i, a, j)'))

    def test_03_nu_step_has_no_call_and_its_values_come_from_its_callers_parse(self):
        s = match_types('t3_apply', x=(self.x.data, A.T3), ww=([np.random.randn(2, 6, Ni) for Ni in N], S.INPUT_JETS),
                        given={'F': (3,)})
        i = 1
        self.assertEqual((s['C'], (s['r'][i], s['n'][i], s['r'][i + 1]), s['W'], s['F'], s['F_in'][i]),
                         (C, (7, 4, 6), (6,), (3,), (2,)))
        carry, core, leaf = np.zeros((3, 6, 9, 8, 6)), self.x.tt_cores[i], np.zeros((2, 1, 8, 4))
        s = match_types('nu_step', nu_PWKCb=(carry, 'the carry: shape=F+W+K+C+(rb,)'),
                        G_Caib=(core, 'a TT core: shape=C+(ra, n, rb)'),
                        xi_PWCi=(leaf, 'the leaf of site i: shape=F_leaf+~W+C+(n,); F_leaf = min(F_in, F)'),
                        given={'F': (3,), 'F_leaf': (2,)})                # what the test mode of stage A2 would run
        self.assertEqual((s['W'], s['K'], s['C'], s['ra'], s['n'], s['rb']), ((6,), (9,), C, 7, 4, 6))

    ZIPPER = dict(A='ragged or uniform, len=d, elm_shape=K+C+(rA[i], n[i], rA[i+1])',
                  B='ragged or uniform, len=d, elm_shape=C+(rB[i], n[i], rB[i+1])',
                  left="'open' | 'ones' | (r,) | C+(r,)", start='None | shape=K+C+(rA[0], rB[0])')

    def parse_zipper(self, coresA, coresB, left_boundary='ones', start=None):
        return match_types('tt_zipper_left_to_right', coresA=(coresA, self.ZIPPER['A']),
                           coresB=(coresB, self.ZIPPER['B']),
                           left_boundary=(left_boundary, self.ZIPPER['left']), start=(start, self.ZIPPER['start']))

    def test_04_tt_zipper_left_to_right(self):
        a = t3.TuckerTensorTrain.randn(N, n, (2, 4, 9, 1), stack_shape=K + C)
        s = self.parse_zipper(a.tt_cores, self.x.tt_cores, left_boundary=np.ones(C + (2,)))
        self.assertEqual((s['d'], s['K'], s['C'], s['n'], s['rA'], s['rB'], s['r']), (3, K, C, n, (2, 4, 9, 1), r, 2))
        self.assertEqual((s['form'], s['left_open'], dict(s.took)),
                         ('ragged', False, {'start': 'None', 'left_boundary': 'shape=C+(r,)'}))
        s = self.parse_zipper(a.tt_cores, self.x.tt_cores, left_boundary='open', start=np.ones(K + C + (2, 2)))
        self.assertEqual((s['left_open'], s.took['start']), (True, 'shape=K+C+(rA[0], rB[0])'))
        ua, _ = ut3.from_t3(a)
        s = self.parse_zipper(ua.tt_supercore, self.ux.tt_supercore)
        self.assertEqual((s['form'], s['K'], s['C'], pads(s)),
                         ('uniform', K, C, {'coresA': {'rA': 9, 'n': 5}, 'coresB': {'rB': 7, 'n': 5}}))
        with self.assertRaisesRegex(TypeError, '^tt_zipper_left_to_right: coresA is ragged and coresB is uniform'):
            self.parse_zipper(a.tt_cores, self.ux.tt_supercore)             # the mixed call of ut3_linalg.py:465
        with self.assertRaisesRegex(ValueError, r'^tt_zipper_left_to_right: coresB\[0\] and coresA\[0\] disagree on C'):
            self.parse_zipper(a.tt_cores, t3.TuckerTensorTrain.randn(N, n, r, stack_shape=(7,)).tt_cores)
        with self.assertRaisesRegex(ValueError, r'^tt_zipper_left_to_right: start and coresB\[0\] disagree on rB\[0\]'):
            self.parse_zipper(a.tt_cores, self.x.tt_cores, start=np.ones(K + C + (2, 5)))

    def test_05_tv_retract(self):
        frame, centers, coordinates = self.frame.data, self.point.centers, self.tangent.coordinates
        s = match_types('tv_retract', frame=(frame, A.FRAME), centers=(centers, A.CENTERS),
                        coordinates=(coordinates, A.COORDINATES))
        d = s['d']
        self.assertEqual((s['K'], s['C'], s['nD']), (K, C, self.frame.down_ranks))
        point_ranks = s['rL'][:d] + (s['rR'][d],)                           # the point's TT ranks, written out
        self.assertEqual(point_ranks, tuple(G.shape[-3] for G in self.point.to_t3().tt_cores) + (r[3],))
        other = t3.TuckerTensorTrain.randn(N, n, r, stack_shape=(7,))
        wrong = t3m.MANIFOLD.randn(bvf.t3_orthogonal_representations(other).frame, tangent_stack_shape=K)
        with self.assertRaisesRegex(ValueError, r'^tv_retract: coordinates.V\[0\] and frame.down\[0\] disagree on C'):
            match_types('tv_retract', frame=(frame, A.FRAME), centers=(centers, A.CENTERS),
                        coordinates=(wrong.coordinates, A.COORDINATES))
        closed = bvf.t3_orthogonal_representations(t3.TuckerTensorTrain.randn(N, n, (1, 2, 6, 1), stack_shape=C))
        D, U, L, R = closed.frame.data                                      # here up and left differ in shape
        with self.assertRaisesRegex(ValueError, r'^tv_retract: frame.*(\n.*)*order \(down, left, up, right\)'):
            match_types('tv_retract', frame=((D, L, U, R), A.FRAME), centers=(closed.centers, A.CENTERS))

    def test_06_tv_to_dense(self):
        frame, coordinates = self.frame.data, self.tangent.coordinates
        RETURN = 'shape=K+C+[(rL[0],)]+(N[0],...,N[d-1])+[(rR[d],)]'
        cases = (('ones', 'ones', "'ones'", "'ones'"), ('open', 'open', "'open'", "'open'"),
                 (np.ones(2), np.ones(C + (3,)), 'shape=(rL[0],)', 'shape=C+(rR[d],)'),
                 (np.ones(C + (2,)), 'open', 'shape=C+(rL[0],)', "'open'"))
        for left, right, took_left, took_right in cases:
            with self.subTest(took=(took_left, took_right)):
                dense = tv_operations.tv_to_dense(frame, coordinates, left, right)
                s = match_types('tv_to_dense', frame=(frame, A.FRAME), coordinates=(coordinates, A.COORDINATES),
                                left_boundary=(left, A.TANGENT_LEFT_BOUNDARY),
                                right_boundary=(right, A.TANGENT_RIGHT_BOUNDARY), result=(dense, RETURN))
                self.assertEqual(dict(s.took), {'left_boundary': took_left, 'right_boundary': took_right})
                self.assertEqual((s['left_open'], s['right_open'], s['K'], s['C']), (is_open(left), is_open(right), K, C))
                self.assertEqual(dense.shape,
                                 K + C + ((2,) if is_open(left) else ()) + N + ((3,) if is_open(right) else ()))
        common = dict(frame=(frame, A.FRAME), coordinates=(coordinates, A.COORDINATES),
                      right_boundary=('ones', A.TANGENT_RIGHT_BOUNDARY))
        with self.assertRaisesRegex(ValueError, r'^tv_to_dense: left_boundary and frame.up\[0\] disagree on rL\[0\]'):
            match_types('tv_to_dense', **common, left_boundary=(np.ones(5), A.TANGENT_LEFT_BOUNDARY))
        with self.assertRaisesRegex(ValueError, r'^tv_to_dense: left_boundary has shape \(9, 8, 2\): 3 axes'):
            match_types('tv_to_dense', **common, left_boundary=(np.ones(K + C + (2,)), A.TANGENT_LEFT_BOUNDARY))
        with self.assertRaisesRegex(ValueError, r'^tv_to_dense: result '):    # a closed end, and a result with its leg
            match_types('tv_to_dense', **common, left_boundary=('ones', A.TANGENT_LEFT_BOUNDARY),
                        result=(tv_operations.tv_to_dense(frame, coordinates, 'open', 'ones'), RETURN))

    def parse_data_metric(self, order, r_, block_weight, full_weight, minibatch_scale):
        return match_types('probe_data_metric', r=(r_, 'r: Y*, ragged or uniform, len=d, elm_shape=F+W+K+C+(N[i],)'),
                           block_weight=(block_weight, 'None | shape=(d,)+F'),
                           full_weight=(full_weight, 'None | ragged or uniform, len=d, elm_shape=F+~W+~K+~C+(N[i],)'),
                           minibatch_scale=(minibatch_scale, 'None | shape=()'),
                           given={'F': tuple(m + 1 for m in order)})

    def test_07_probe_data_metric(self):
        order = (2,)
        r_ = [np.random.randn(3, 6, 9, 8, Ni) for Ni in N]                  # F, then W, K, C = (6,), (9,), (8,)
        full = [np.random.rand(3, 1, 1, 8, Ni) for Ni in N]
        s = self.parse_data_metric(order, r_, np.ones((3, 3)), full, 2.0)
        self.assertEqual((s['d'], s['F'], s['N'], s['W+K+C'], s['form']), (3, (3,), N, (6, 9, 8), 'ragged'))
        with self.assertRaisesRegex(ValueError, r'W is inside the block W\+K\+C'):     # an unpinned split (P1)
            s['W']
        s = self.parse_data_metric(order, ut3.PackedVectors.pack(r_).array, None, None, None)
        self.assertEqual((s['form'], s['W+K+C'], pads(s), set(s.took.values())),
                         ('uniform', (6, 9, 8), {'r': {'N': 12}}, {'None'}))
        refusals = (
            (ValueError, r'full_weight\[0\] has shape \(3, 6, 4, 8, 10\)',
             (r_, None, [np.ones((3, 6, 4, 8, Ni)) for Ni in N], None)),
            (ValueError, r'r\[2\] and r\[0\] disagree on W\+K\+C',
             (r_[:2] + [np.ones((3, 6, 9, 7, 12))], None, None, None)),
            (TypeError, 'r is ragged and full_weight is uniform', (r_, None, ut3.PackedVectors.pack(full).array, None)),
            (ValueError, 'block_weight and given disagree on F', (r_, np.ones((3, 2)), None, None)),
            (ValueError, r'block_weight and r disagree on d',
             (r_, np.ones((4, 3)), None, None)),
            (ValueError, r'minibatch_scale has shape \(2,\)', (r_, None, None, np.ones(2))),
            (TypeError, 'block_weight must be one of', (r_, [np.ones(3)] * 3, None, None)),
        )
        for kind, first_line, arguments in refusals:
            with self.subTest(first_line=first_line):
                with self.assertRaisesRegex(kind, '^probe_data_metric: ' + first_line):
                    self.parse_data_metric(order, *arguments)

    def test_08_tv_probe_transpose(self):
        x = t3.TuckerTensorTrain.randn(N, n, (2, 7, 6, 1), stack_shape=C)
        frame = bvf.t3_orthogonal_representations(x).frame
        order, F, W, K5 = (1,), (2,), (6,), (5,)
        ww = [np.random.randn(*(F + W + (Ni,))) for Ni in N]
        C_PATTERN = 'c: P*⊗V_i, len=d, elm_shape=F+W+K+C+[(rL[0],)]+(N[i],)+[(rR[d],)]'
        V_BLOCKS = 'V blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(nU[i], N[i])'
        H_BLOCKS = 'H blocks: X*, len=d, elm_shape=[W if not sum_over_samples]+K+C+(rL[i], nD[i], rR[i+1])'

        def parse(c, sum_over_samples, left, right, returns=True):
            blocks = {}
            if returns:
                V, H = probing.tv_probe_transpose(frame.data, ww, c, order, sum_over_samples, left, right)
                blocks = {'V': (V, V_BLOCKS), 'H': (H, H_BLOCKS)}
            return match_types('tv_probe_transpose', frame=(frame.data, A.FRAME), ww=(ww, S.INPUT_JETS),
                               c=(c, C_PATTERN),
                               left_boundary=(left, S.SAMPLING_INCOMING_LEFT.renamed(r='rL')),
                               right_boundary=(right, S.SAMPLING_INCOMING_RIGHT.renamed(r='rR')),
                               given={'F': F, 'sum_over_samples': sum_over_samples}, **blocks)
        open_c = [np.random.randn(*(F + W + K5 + C + (2, Ni))) for Ni in N]      # the left leg open: c carries it
        s = parse(open_c, True, 'open', 'ones')
        self.assertEqual((s['W'], s['K'], s['C'], s['rL'], s['rR']), (W, K5, C, frame.left_ranks, frame.right_ranks))
        self.assertEqual(dict(s.tags),
                         {'sum_over_samples': True, 'left_open': True, 'right_open': False, 'form': 'ragged'})
        closed_c = [np.random.randn(*(F + W + K5 + C + (Ni,))) for Ni in N]
        s = parse(closed_c, False, np.ones(W + C + (2,)), 'ones')                # W kept on the returned blocks
        self.assertEqual((s['K'], s.took['left_boundary'], s['sum_over_samples']), (K5, 'shape=W+C+(rL[0],)', False))
        with self.assertRaises(ValueError) as raised:                             # refused in the name of c
            parse(closed_c, True, 'open', 'ones', returns=False)
        self.assertRegex(str(raised.exception), r'^tv_probe_transpose: c\[0\] ')
        self.assertIn('\n    left_boundary is \'open\', so c carries the leg (rL[0],)', str(raised.exception))
        with self.assertRaisesRegex(ValueError, r'^tv_probe_transpose: c\[2\] and frame.down\[2\] disagree on N\[2\]'):
            parse(closed_c[:2] + [closed_c[2][..., :11]], True, 'ones', 'ones', returns=False)

    def test_09_t3_to_ut3(self):
        result = uniform_t3(self.x.data, N=14)
        s = match_types('t3_to_ut3', x=(self.x.data, A.T3), result=(result, A.UNIFORM_T3))
        self.assertEqual((s['N'], s['n'], s['r'], pads(s)), (N, n, r, {'result': {'n': 5, 'N': 14, 'r': 7}}))
        alone = match_types('ut3_norm', x=(result, A.UNIFORM_T3))
        self.assertEqual((dict(alone.sizes), pads(alone)), ({'d': 3, 'C': C, 'N': N}, {'x': {'n': 5, 'N': 14, 'r': 7}}))
        with self.assertRaisesRegex(KeyError, 'r was not bound'):                # true ranks stay with the masks
            alone['r']
        narrow = uniform_t3(t3.TuckerTensorTrain.randn(N, (3, 4, 4), r, stack_shape=C).data)
        with self.assertRaisesRegex(ValueError, r'^t3_to_ut3: result.masks.tucker_edge_mask and x.tucker_cores\[2\] disagree on n\[2\]: .*4 real slots, and n\[2\] = 5'):
            match_types('t3_to_ut3', x=(self.x.data, A.T3), result=(narrow, A.UNIFORM_T3))

    def test_10_the_helper_that_only_validates_is_its_callers_parse(self):
        x = t3.TuckerTensorTrain.randn(N, n, (2, 7, 6, 1))
        frame = bvf.t3_orthogonal_representations(x).frame

        def parse(left='ones', right='ones'):
            return match_types('MANIFOLD.inner', frame=(frame.data, A.FRAME), left_boundary=(left, METRIC_BOUNDARY),
                               right_boundary=(right, METRIC_BOUNDARY),
                               notes={'left_boundary': 'A vector closes the leg: squash it first.'})
        s = parse(left='open')
        self.assertEqual((s['left_open'], s['rL'][0], s['right_open'], s['rR'][s['d']]), (True, 2, False, 1))
        s = parse()                                                         # closed and wider than 1: a line of Python
        self.assertTrue(not s['left_open'] and s['rL'][0] != 1)
        with self.assertRaisesRegex(TypeError, r'^MANIFOLD.inner: left_boundary must be one of.*\n    A vector closes'):
            parse(left=np.ones(2))


@dataclasses.dataclass(frozen=True)
class _Opaque:
    """A class whose fields state no types."""
    a: object = None


class TestAnObjectOfAClassThatStatesNoTypes(unittest.TestCase):

    def test_it_passes_as_it_is_and_anything_else_is_matched(self):
        def f(core:  Annotated[np.ndarray, Spec(shape='C+(r,)')],
              x:     Union[Literal['ones'], Annotated[np.ndarray, Spec(shape='(r,)')], _Opaque] = 'ones'):
            return match_types(f, locals())
        core = np.ones((4, 3))
        for x, took in ((_Opaque('junk'), '_Opaque'), ('ones', "'ones'"), (np.ones(3), 'shape=(r,)')):
            with self.subTest(took=took):
                self.assertEqual(f(core, x).took['x'], took)
        for x in ('two', (1, 2), object()):
            with self.subTest(x=str(x)), self.assertRaisesRegex(TypeError, 'x must be one .*; got'):
                f(core, x)


if __name__ == '__main__':
    unittest.main()
