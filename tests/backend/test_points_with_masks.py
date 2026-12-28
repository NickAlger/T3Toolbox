# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The uniform backend geometries whose points carry their masks, ``UT3ManifoldGeometryOps`` and ``UT3CorewiseGeometryOps``. They fit as the geometries that hold the
masks of one set of ranks do, step by step; with the masks on jax one set of compiled programs serves every set of ranks; and a rank may drop on the way."""
import os
import unittest

import numpy as np

import t3toolbox.backend.algebra.sharing as sharing
import t3toolbox.backend.algebra.ufv_conversions as ufv_conversions
import t3toolbox.backend.algebra.ut3_constructors as ut3_constructors
import t3toolbox.backend.algebra.ut3_masking as ut3_masking
import t3toolbox.backend.algebra.ut3_svd as ut3_svd
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.regularization as regularization
import t3toolbox.backend.sampling.ut3_sampling as ut3_sampling
from t3toolbox.backend.base import common

SHAPE, LABELS = (6, 6, 5), (0, 0, 1)
RANKS = (2, 2, 2), (1, 2, 2, 1)


def dense(cores, masks):
    """The tensor, from the real slots, contracted here."""
    B, G = (np.asarray(a) for a in cores)
    mn, mr = (np.asarray(m) for m in masks)
    G = [G[i][np.ix_(mr[i], mn[i], mr[i + 1])] for i in range(3)]
    B = [B[i][mn[i], :SHAPE[i]] for i in range(3)]
    return np.einsum('xai,ibj,jcy,al,bm,cn->lmn', *G, *B)


def problem(kind, seed=0, ranks=RANKS, n_samples=60, tied=False):
    np.random.seed(seed)
    points = [ut3_constructors.ut3_corewise_randn(SHAPE, *ranks) for _ in range(2)]
    if tied:
        points = [(sharing.ut3_tie_tucker_factors(cores, SHAPE, masks, LABELS), masks) for cores, masks in points]
    points = [((cores[0], cores[1] / np.linalg.norm(dense(cores, masks)) ** (1 / 3)), masks) for cores, masks in points]
    (target, tm), x0 = points
    masked = ut3_masking.ut3_apply_masks(target, SHAPE, tm)
    N = target[0].shape[-1]
    if kind == 'entries':
        index = np.stack([np.random.randint(M, size=n_samples) for M in SHAPE])
        batch = bfit.EntriesBatch(index, ut3_sampling.ut3_entries(masked, index))
    else:
        ww = np.random.randn(3, n_samples, N) * (np.arange(N) < np.array(SHAPE)[:, None, None])
        ww = ww / np.linalg.norm(ww, axis=-1, keepdims=True)
        batch = bfit.ApplyBatch((), ww, ut3_sampling.ut3_apply(masked, ww)) if kind == 'apply' else bfit.ProbeBatch((), ww, ut3_sampling.ut3_probe(masked, ww))
    return batch, x0, dense(target, tm)


def geometries(which, x0):
    cores, masks = x0
    held, own = {'manifold': (bgeo.UniformManifoldGeometryOps, bgeo.UT3ManifoldGeometryOps),
                 'corewise': (bgeo.UniformCorewiseGeometryOps, bgeo.UT3CorewiseGeometryOps)}[which.split()[-1]]
    labels = LABELS if which.startswith('shared') else None
    own = own(SHAPE) if labels is None else own(SHAPE).with_sharing(labels)
    return held.from_point((*cores, SHAPE, masks), labels), own


class TestTheSameFits(unittest.TestCase):

    def compare(self, which, kind, run, jits=(False, True)):
        batch, x0, _ = problem(kind, tied=which.startswith('shared'))
        held, own = geometries(which, x0)
        for use_jit in jits if common.jax_available else (False,):
            with self.subTest(which=which, kind=kind, use_jit=use_jit):
                cores, stats = run(held, batch, x0[0], use_jit)
                (new, masks), own_stats = run(own, batch, x0, use_jit)
                np.testing.assert_allclose(own_stats['losses'], stats['losses'], rtol=1e-4 if use_jit else 1e-10, atol=1e-6 if use_jit else 1e-12)
                self.assertEqual([tuple(np.asarray(m).sum(axis=-1)) for m in masks], [tuple(r) for r in RANKS])
                np.testing.assert_allclose(dense(new, masks), dense(cores, x0[1]), atol=1e-3 if use_jit else 1e-9)
                self.assertLess(own_stats['losses'][-1], own_stats['losses'][0])
                self.assertEqual(all(common.is_jax_ndarray(m) for m in masks), use_jit)

    def test_newton_cg(self):
        for which in ('manifold', 'corewise', 'shared manifold', 'shared corewise'):
            for hessian in ('gauss_newton', 'exact'):
                self.compare(which, 'apply', lambda g, b, x, jit: bopt.newton_cg(g, b, x, hessian=hessian, use_jit=jit, max_newton=4))

    def test_newton_cg_of_the_other_kinds_and_a_regularizer(self):
        for kind in ('entries', 'probe'):
            self.compare('manifold', kind, lambda g, b, x, jit: bopt.newton_cg(
                g, b, x, regularization.IdentityRegularizer(1e-3), hessian='switch', use_jit=jit, max_newton=4))

    def test_the_others(self):
        for which in ('manifold', 'shared corewise'):
            self.compare(which, 'apply', lambda g, b, x, jit: bopt.gradient_descent(g, b, x, n_iter=4), jits=(False,))
            self.compare(which, 'apply', lambda g, b, x, jit: bopt.mc_sgd(g, b, x, np.random.default_rng(0), 40, max_iter=6, check_every=3, use_jit=jit))
        self.compare('corewise', 'apply', lambda g, b, x, jit: bopt.adam(g, b, x, np.random.default_rng(0), 40, max_iter=100, use_jit=jit))


class TestRanks(unittest.TestCase):

    def test_a_start_whose_ranks_are_not_minimal(self):
        """It is an ordinary start: no reduction is needed first, and the ranks do not grow."""
        batch, _, target = problem('apply', n_samples=200)
        np.random.seed(5)
        x0 = ut3_constructors.ut3_corewise_randn(SHAPE, (2, 4, 2), (1, 2, 4, 1))                       # bond 2 is at most 2
        (cores, masks), stats = bopt.newton_cg(bgeo.UT3ManifoldGeometryOps(SHAPE), batch, x0, max_newton=30)
        np.testing.assert_allclose(dense(cores, masks), target, atol=1e-6 * np.linalg.norm(target))
        for new, old in zip(masks, x0[1]):
            self.assertTrue(np.all(new.sum(axis=-1) <= old.sum(axis=-1)))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    @unittest.skipIf(os.environ.get('T3TOOLBOX_TYPE_TEST_MODE'), 'that mode computes with every value it checks, and its operations compile')
    def test_ranks_that_grow_compile_nothing_new(self):
        """At widths that hold them. The point at the new ranks is the old one with zeros at the new slots."""
        import jax
        from jax import monitoring
        batch, _, target = problem('apply', ranks=((3, 3, 3), (1, 3, 3, 1)), n_samples=300)
        geom, widths = bgeo.UT3ManifoldGeometryOps(SHAPE), (4, 4)
        zero = ut3_constructors.ut3_zeros(SHAPE, (1, 1, 1), (1, 1, 1, 1))
        cores = tuple(np.zeros(s, dtype=np.float32) for s in ((3, 4, zero[0][0].shape[-1]), (3, 4, 4, 4)))
        masks = ut3_masking.ut3_make_masks((1, 1, 1), (1, 1, 1, 1), *widths)
        programs = []
        monitoring.register_event_duration_secs_listener(lambda event, seconds, **kwargs: programs.append(kwargs.get('fun_name', event)) if 'backend_compile' in event else None)
        errors = []
        for rank in (1, 2, 3):
            if rank > 1:
                cores = tuple(np.asarray(c) for c in ut3_masking.ut3_apply_masks(cores, SHAPE, masks))
                masks = ut3_masking.ut3_make_masks((rank,) * 3, (1, rank, rank, 1), *widths)
            del programs[:]
            (cores, masks), stats = bopt.newton_cg(geom, batch, (cores, masks), use_jit=True, max_newton=15, gtol_rel=1e-5)
            errors.append(np.linalg.norm(dense(cores, masks) - target) / np.linalg.norm(target))
            if rank > 1:
                self.assertEqual(programs, [], rank)
        self.assertLess(errors[-1], 1e-3)
        self.assertGreater(errors[0], 1e-1)
        jax.clear_caches()

    def test_wide_legs_and_a_foreign_frame_are_refused(self):
        batch, x0, _ = problem('apply')
        geom = bgeo.UT3ManifoldGeometryOps(SHAPE)
        wide = ut3_constructors.ut3_corewise_randn(SHAPE, (2, 2, 2), (2, 2, 2, 1))
        for run in (lambda: bopt.newton_cg(geom, batch, wide), lambda: bfit.point_objective(geom, batch, wide)):
            with self.assertRaisesRegex(ValueError, 'boundary legs of sizes 2 and 1'):
                run()
        frame, centers = geom.base_point(x0)
        bfit.local_model(geom, batch, x0, base_point=(frame, centers))
        cores, masks = wide
        wide_frame, wide_centers = ufv_conversions.ut3_orthogonal_representations(cores, SHAPE, masks)[::2]
        wide_masks = ufv_conversions.ut3_orthogonal_representations(cores, SHAPE, masks)[1]
        with self.assertRaisesRegex(ValueError, 'boundary legs of sizes 2 and 1'):
            bfit.local_model(geom, batch, wide, base_point=((*wide_frame, SHAPE, wide_masks), wide_centers))
        with self.assertRaisesRegex(ValueError, 'masks'):                                          # masks of another width than the cores
            bfit.local_model(geom, batch, (x0[0], ut3_masking.ut3_make_masks(*RANKS, 5, 5)), base_point=(frame, centers))
        with self.assertRaisesRegex(ValueError, 'start frame'):
            bfit.local_model(geom, batch, x0, base_point=(frame[:4] + ((6, 6, 4),) + frame[5:], centers))


if __name__ == '__main__':
    unittest.main()
