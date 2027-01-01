# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The backend optimization code reads the point from its centers, never from the frame's two end cores.

A frame's last left core ``L[d-1]`` and first right core ``R[0]`` appear in no slot's network, and their chains give
``x / ||x||``, not the point. Here a geometry whose ``base_point`` overwrites both with random junk, beside the true
centers, must give the same numbers as the clean geometry: the local model's value, gradient, Gauss-Newton and exact
Hessian products, the retraction, the regularizer's terms, and a few iterations of ``newton_cg`` (Gauss-Newton and
exact) and of ``gradient_descent``. Both layers, shared and unshared, probe and apply data, ``d = 2, 4``, with ``|x|``
far from 1. The augmented starts (``augmented_start``, hint-free and aligned) and Newton from them likewise, with the junk in
the old point's frame too.
"""
import dataclasses as dc
import os
import sys
import functools
import unittest
import unittest.mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.base.corewise as cw
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.optimization.optimizers as opt
from t3toolbox.backend.optimization.regularization import IdentityRegularizer

import _fits as F


def _junk_ragged(frame, seed):
    rng = np.random.default_rng(seed)
    D, U, L, R = frame
    L = tuple(L[:-1]) + (rng.standard_normal(np.shape(L[-1])),)
    R = (rng.standard_normal(np.shape(R[0])),) + tuple(R[1:])
    return D, U, L, R


def _junk_uniform(frame_data, seed):
    rng = np.random.default_rng(seed)
    D, U, L, R, shape, masks = frame_data
    L, R = np.array(L), np.array(R)
    L[-1] = rng.standard_normal(L[-1].shape)
    R[0] = rng.standard_normal(R[0].shape)
    return D, U, L, R, shape, masks


@dc.dataclass(frozen=True, eq=False)
class _JunkCarriers(bgeo.ManifoldGeometryOps):
    """The manifold geometry, its frames' two end cores overwritten with junk."""
    def base_point(self, x_cores):
        frame, centers = super().base_point(x_cores)
        return _junk_ragged(frame, 1), centers


@dc.dataclass(frozen=True, eq=False)
class _UniformJunkCarriers(bgeo.UniformManifoldGeometryOps):
    """The uniform manifold geometry, its frames' two end supercore slices overwritten with junk."""
    def base_point(self, x_sc):
        frame, centers = super().base_point(x_sc)
        return _junk_uniform(frame, 2), centers


CASES = [  # (shape, Tucker ranks, TT ranks, sharing labels or None)
    ((5, 6), (2, 2), (1, 2, 1), None),
    ((5, 5), (2, 2), (1, 2, 1), (0, 0)),
    ((4, 5, 6, 4), (2, 3, 2, 2), (1, 2, 3, 2, 1), None),
    ((5, 5, 4, 4), (2, 2, 2, 2), (1, 2, 3, 2, 1), (0, 0, 1, 1)),
]


def _problem(shape, tucker, tt, labels, kind, layer):
    '''(clean fit, junk fit, start, to_dense): the same data and start, the two geometries.'''
    np.random.seed(7)
    target = t3.TuckerTensorTrain.randn(shape, tucker, tt)
    x = t3.TuckerTensorTrain.randn(shape, tucker, tt)
    x = t3.TuckerTensorTrain(x.data[0], (30.0 * x.data[1][0],) + tuple(x.data[1][1:]))     # |x| far from 1
    if labels is not None:
        target, x = target.share(labels), x.share(labels)
    ww = [np.random.randn(12, n) for n in shape]
    y = target.probe(ww) if kind == 'probe' else target.apply(ww)
    geom = bgeo.ManifoldGeometryOps()
    if labels is not None:
        geom = geom.with_sharing(labels, shape)
    fit = F.fit(geom, kind, ww, y, regularizer=IdentityRegularizer(0.1))
    if layer == 'ragged':
        junk = fit.with_(geom=_JunkCarriers(groups=geom.groups))
        return fit, junk, x.data, lambda xc: np.asarray(t3.TuckerTensorTrain(*xc).to_dense())
    ux = ut3.UniformTuckerTensorTrain.from_t3(x, N=max(shape) + 1)
    ufit, start = F.uniform(fit, ux, labels)
    junk = ufit.with_(geom=_UniformJunkCarriers.from_point(ux.data, labels))

    def dense(xc):
        B, G, shape_, masks = ufit.geom.point_data(xc)
        return np.asarray(ut3.UniformTuckerTensorTrain(B, G, shape_, ut3.UT3Masks(*masks)).to_dense())
    return ufit, junk, start, dense


class TestJunkInTheEndCoresChangesNothing(unittest.TestCase):

    def assertSameTangent(self, geom, frame, a, b, what):
        d = cw.corewise_sub(a, b)
        err, ref = float(geom.inner(frame, d, d)) ** 0.5, float(geom.inner(frame, a, a)) ** 0.5
        self.assertLessEqual(err, 1e-12 * ref, what)

    def assertSamePoint(self, dense, a, b, what):
        A, B = dense(a), dense(b)
        self.assertLessEqual(float(np.linalg.norm(A - B)), 1e-12 * float(np.linalg.norm(A)), what)

    def test_local_model_and_optimizers(self):
        for layer in ('ragged', 'uniform'):
            for shape, tucker, tt, labels in CASES:
                for kind in ('probe', 'apply'):
                    with self.subTest(layer=layer, d=len(shape), shared=labels is not None, kind=kind):
                        clean, junk, x, dense = _problem(shape, tucker, tt, labels, kind, layer)
                        geom = clean.geom
                        for hessian in ('gauss_newton', 'exact'):
                            lm_c = clean.local_model(x, hessian=hessian)
                            lm_j = junk.local_model(x, hessian=hessian)
                            self.assertFalse(np.array_equal(np.asarray(lm_c.frame[2][-1]),
                                                            np.asarray(lm_j.frame[2][-1])))   # the junk is there
                            self.assertEqual(float(lm_c.f), float(lm_j.f))
                            self.assertEqual(float(lm_c.objective), float(lm_j.objective))
                            g = lm_c.gradient
                            self.assertSameTangent(geom, lm_c.frame, g, lm_j.gradient, 'gradient')
                            self.assertSameTangent(geom, lm_c.frame, lm_c.hvp(g), lm_j.hvp(g), hessian + ' hvp')
                            self.assertSamePoint(dense, lm_c.retract(g), lm_j.retract(g), 'retract')
                        reg = clean.regularizer
                        self.assertEqual(float(reg.value(geom, geom.point_cores(lm_c.frame, lm_c.centers))),
                                         float(reg.value(geom, junk.geom.point_cores(lm_j.frame, lm_j.centers))))
                        self.assertSameTangent(geom, lm_c.frame, reg.gradient(geom, lm_c.frame, lm_c.centers),
                                               reg.gradient(junk.geom, lm_j.frame, lm_j.centers), 'regularizer')
                        for name, run in (('newton_cg', dict(max_newton=3)),
                                          ('newton_cg exact', dict(max_newton=3, hessian='exact')),
                                          ('gradient_descent', dict(n_iter=3))):
                            method = 'gradient_descent' if name == 'gradient_descent' else 'newton_cg'
                            x_c, stats_c = getattr(clean, method)(x, **run)
                            x_j, stats_j = getattr(junk, method)(x, **run)
                            self.assertSamePoint(dense, x_c, x_j, name)
                            self.assertEqual(len(stats_c['losses']), len(stats_j['losses']))
                            np.testing.assert_allclose(stats_c['losses'], stats_j['losses'], rtol=1e-12)


PADDED_SHAPE, OLD, TARGET = (5, 6, 5, 6), ((2, 2, 2, 2), (1, 2, 2, 2, 1)), ((3, 3, 3, 3), (1, 3, 3, 3, 1))


def _padded_problem(labels, kind, layer):
    '''(clean fit, junk fit, x0, x_old, to_dense): x0 is x_old zero-padded to the target ranks.'''
    np.random.seed(3)
    target = t3.TuckerTensorTrain.randn(PADDED_SHAPE, *TARGET)
    x_old = t3.TuckerTensorTrain.randn(PADDED_SHAPE, *OLD)
    x_old = t3.TuckerTensorTrain(x_old.data[0], (25.0 * x_old.data[1][0],) + tuple(x_old.data[1][1:]))
    if labels is not None:
        target = target.share(labels, max_tucker_ranks=TARGET[0], max_tt_ranks=TARGET[1])
        x_old = x_old.share(labels, max_tucker_ranks=OLD[0], max_tt_ranks=OLD[1])
    x0 = x_old.resize(PADDED_SHAPE, *TARGET)
    ww = [np.random.randn(40, n) for n in PADDED_SHAPE]
    y = target.probe(ww) if kind == 'probe' else target.apply(ww)
    geom = bgeo.ManifoldGeometryOps()
    if labels is not None:
        geom = geom.with_sharing(labels, PADDED_SHAPE)
    fit = F.fit(geom, kind, ww, y)
    if layer == 'ragged':
        return (fit, fit.with_(geom=_JunkCarriers(groups=geom.groups)), x0.data, x_old.data,
                lambda xc: np.asarray(t3.TuckerTensorTrain(*xc).to_dense()))
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0)
    ufit, start = F.uniform(fit, ux0, labels)
    junk = ufit.with_(geom=_UniformJunkCarriers.from_point(ux0.data, labels))
    old = ut3.UniformTuckerTensorTrain.from_t3(x_old, N=ux0.N, n=ux0.n, r=ux0.r).data

    def dense(xc):
        B, G, shape_, masks = ufit.geom.point_data(xc)
        return np.asarray(ut3.UniformTuckerTensorTrain(B, G, shape_, ut3.UT3Masks(*masks)).to_dense())
    return ufit, junk, start, old, dense


def _junk_old_frames(layer):
    '''``augmented_start`` orthogonalizes the old point itself, not through ``base_point``: junk its frames there too.'''
    module, name, junk = ((bgeo, 't3_orthogonal_representations', _junk_ragged) if layer == 'ragged' else
                          (ufv_conversions, 'ut3_orthogonal_representations', _junk_uniform))
    real = getattr(module, name)

    @functools.wraps(real)   # the function reads its annotations through its own name, now this function's
    def junky(*args, **kwargs):
        if layer == 'uniform':
            (cores, shape, masks), (frame, frame_masks, centers) = args, real(*args, **kwargs)
            return tuple(junk((*frame, shape, frame_masks), 3)[:4]), frame_masks, centers
        frame, centers = real(*args, **kwargs)
        return junk(frame, 3), centers
    return unittest.mock.patch.object(module, name, junky)


class TestJunkInTheAugmentedStarts(unittest.TestCase):

    def test_augmented_start_and_newton_from_it(self):
        for layer in ('ragged', 'uniform'):
            for labels in (None, (0, 1, 0, 1)):
                for kind in ('probe', 'apply'):
                    clean, junk, x0, old, dense = _padded_problem(labels, kind, layer)
                    for name, passes in (('hint-free', 0), ('aligned', 3)):
                        with self.subTest(layer=layer, shared=labels is not None, kind=kind, run=name):
                            start_c, _, _ = clean.augmented_start(old, *TARGET, oversampled_passes=2, max_passes=passes)
                            with _junk_old_frames(layer):
                                start_j, _, _ = junk.augmented_start(old, *TARGET, oversampled_passes=2, max_passes=passes)
                            x_c, stats_c = clean.newton_cg(x0, max_newton=2, start_base_point=start_c)
                            x_j, stats_j = junk.newton_cg(x0, max_newton=2, start_base_point=start_j)
                            self.assertTrue(np.array_equal(dense(x_c), dense(x_j)), name)
                            self.assertEqual(stats_c['losses'], stats_j['losses'])


if __name__ == '__main__':
    unittest.main()
