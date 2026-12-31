# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The optimizers of the backend from raw arrays: a point is ``((tucker_supercore, tt_supercore), (tucker_edge_mask, tt_edge_mask))``, the geometry one of
``UT3ManifoldGeometryOps`` and ``UT3CorewiseGeometryOps``, shared or not, and the vectors of the batch one array.

What is tested, and against what, is said in ``test_fits.py``, whose dense definitions are used here. This file has what one step of each method is, and the
options of the solvers. The methods of first order go along ``-g``, the gradient, by the Cauchy length ``|g|^2 / |A g|^2``, the best one for the Gauss-Newton
model; Adam goes by its recurrence (Kingma and Ba 2015).
"""
import unittest

import numpy as np

import _uniform_reference as ref
import t3toolbox.backend.optimization.fitting as fitting
import t3toolbox.backend.optimization.optimizers as optimizers
import t3toolbox.uniform as ut3
from _uniform_reference import assert_close
from t3toolbox.backend.optimization.geometry import UT3CorewiseGeometryOps, UT3ManifoldGeometryOps
from test_fits import GEOMETRIES, cauchy_step, cores_of, dense_model, fit_from_far, left_out, near_critical, norm_at_frame, random_start, step_taken, tensor, vec


def raw_batch(batch):
    if hasattr(batch.sample, 'mode_sizes'):
        y = batch.y.array if hasattr(batch.y, 'mode_sizes') else batch.y
        cls = fitting.ProbeBatch if y is not batch.y else fitting.ApplyBatch
        return cls(batch.order, batch.sample.array, y, block_weight=batch.block_weight)
    return fitting.EntriesBatch(batch.sample, batch.y)


class Fit:
    """A fit of ``test_fits.py`` with its start, as the backend takes them: ``geometry``, ``batch`` and ``x0``. And in dense arrays: ``A`` and ``y``."""
    def __init__(self, make, rng, name, *args, **kwargs):
        x, masks, batch, self.A, self.y = make(rng, name, *args, **kwargs)[:5]
        _, self.shape, self.sharing, self.manifold = GEOMETRIES[name]
        self.geometry = (UT3ManifoldGeometryOps if self.manifold else UT3CorewiseGeometryOps)(self.shape).with_sharing(self.sharing)
        self.batch, self.x0, self.cores = raw_batch(batch), (x.supercores, masks.data), cores_of(x, masks)

    def cores_of(self, x):
        return cores_of(ut3.UT3Supercores(*x[0], self.shape), ut3.UT3Masks(*x[1]))

    def model(self, x=None, strength=0.0, A=None, y=None, **options):
        """The dense gradient and Hessians at a point, by default the start."""
        return dense_model(self.cores if x is None else self.cores_of(x), self.A if A is None else A, self.y if y is None else y, self.sharing, self.manifold,
                           strength, **options)

    def step(self, model, x):
        """The movement from the start to ``x``, in the basis of the model there."""
        return step_taken(model, self.cores, self.cores_of(x), self.manifold)

    def objective(self, x, strength=0.0):
        cores = self.cores_of(x)
        return 0.5 * np.sum((self.A @ tensor(cores) - self.y) ** 2) + 0.5 * strength * np.sum((tensor(cores) if self.manifold else vec(cores)) ** 2)

    def close(self, actual, expected):
        """On the manifold a step is read off the tensors, to ``O(|p|^3)``, and it is short."""
        assert_close(actual, expected, rtol=1e-3 if self.manifold else 1e-6)


class TestPointNormSq(unittest.TestCase):
    def test_point_norm_sq(self):
        """``|X|^2``, or ``|c|^2`` over the real entries of the cores, at a point with no special property."""
        rng = np.random.default_rng(9)
        for geometry, entries in ((UT3ManifoldGeometryOps((3, 4, 5)), tensor), (UT3CorewiseGeometryOps((3, 4, 5)), vec)):
            for tucker_ranks in ((3, 2, 4), (4, 2, 4)):                              # the second: above the size of mode 0, which is 3
                x, masks = random_start(rng, 'manifold', tucker_ranks=tucker_ranks)
                assert_close(geometry.point_norm_sq((x.supercores, masks.data)), np.sum(entries(cores_of(x, masks)) ** 2))


class TestUniformMinimal(unittest.TestCase):
    def test_uniform_minimal(self):
        """The same tensor at the ranks it needs, with the boundary legs in their slots. A shared factor may need more than one of its modes could use, and
        the modes of a group are reduced together."""
        rng = np.random.default_rng(5)
        for name, sharing, tucker_ranks, tt_ranks, needed in (('manifold', None, (3, 2, 4), (1, 2, 2, 1), ((2, 2, 2), (1, 2, 2, 1))),
                                                              ('manifold', None, (2, 1, 4), (1, 3, 4, 1), ((2, 1, 2), (1, 2, 2, 1))),
                                                              ('manifold', None, (4, 2, 4), (1, 2, 2, 1), ((2, 2, 2), (1, 2, 2, 1))),      # 4 > 3, the size of mode 0
                                                              ('shared manifold', ('a', 'b', 'a'), (4, 3, 4), (1, 2, 2, 1), ((4, 3, 4), (1, 2, 2, 1))),
                                                              ('shared manifold', ('a', 'b', 'a'), (4, 3, 4), (1, 1, 2, 1), ((3, 2, 3), (1, 1, 2, 1)))):
            with self.subTest(sharing=sharing, tucker_ranks=tucker_ranks, tt_ranks=tt_ranks):
                x, masks = random_start(rng, name, tucker_ranks, tt_ranks)
                T = ref.dense_element(x, masks, left='open', right='open')
                self.assertEqual(tuple(map(tuple, ref.edge_ranks(T, ((0, 2),) if sharing else ()))), needed)
                B, G, shape, new_masks = fitting.uniform_minimal((*x.supercores, x.shape, masks.data), sharing)
                new, new_masks = ut3.UT3Supercores(B, G, shape), ut3.UT3Masks(*new_masks)
                self.assertEqual((tuple(new_masks.tucker_ranks), tuple(new_masks.tt_ranks)), needed)
                np.testing.assert_array_equal(new_masks.tt_edge_mask[[0, -1]], masks.tt_edge_mask[[0, -1]])
                assert_close(ref.dense_element(new, new_masks), ref.dense_element(x, masks))
                self.assertEqual(new.supercores[0].shape, x.supercores[0].shape)
                if sharing:
                    assert_close(cores_of(new, new_masks)[0], cores_of(new, new_masks)[2])


class TestNewtonCG(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(0)

    def test_one_step_is_the_dense_newton_step(self):
        """As in ``test_fits.py``, with the step control that is not the default, and on the corewise geometries with the samples in chunks."""
        cases = [('manifold', 'jet', 25), ('shared manifold', 'apply', 45), ('two modes', 'entries', 28), ('corewise', 'apply', 45), ('three alike', 'jet', 25)]
        for name, kind, count in cases:
            fit = Fit(near_critical, self.rng, name, kind, count, left_out_there=0.4 if GEOMETRIES[name][3] else 20.0, gradient=3e-3)
            strength = 0.0 if fit.manifold else 2.0 * np.linalg.norm(fit.model().exact, 2)
            model = fit.model(strength=strength)
            batch, plan = (fit.batch, None) if fit.manifold else (fit.batch.chunked(10), fitting.Plan(chunk_ndim=1))
            for hessian, control, H in (('exact', 'line_search', model.exact), ('gauss_newton', 'trust_region', model.gauss_newton)):
                with self.subTest(name, hessian=hessian):
                    options = dict(tr_radius0=1e6) if control == 'trust_region' else {}
                    x, _ = optimizers.newton_cg(fit.geometry, batch, fit.x0, optimizers.IdentityRegularizer(strength), hessian=hessian, step_control=control,
                                                max_newton=1, g0norm_cg=1e9 * np.linalg.norm(model.gradient), cg_forcing_power=1.0, plan=plan, **options)
                    fit.close(fit.step(model, x), -np.linalg.solve(H, model.gradient))

    def test_the_rate_near_a_minimizer_with_shared_factors(self):
        """As in ``test_fits.py``, which has the control with Gauss-Newton: order 2 with the exact Hessian at ``cg_forcing_power=1``."""
        fit = Fit(near_critical, self.rng, 'shared manifold', 'probe', 10, gradient=0.02)
        reference = np.linalg.norm(fit.A.T @ fit.y)
        (cores, masks), stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, hessian='exact', g0norm_newton=reference)
        self.assertEqual(stats['stop_reason'], 'gradient')
        minimizer = fit.model((cores, masks))
        self.assertGreater(np.linalg.eigvalsh(minimizer.exact)[0], 0.0)
        self.assertLess(np.linalg.cond(minimizer.exact), 1e3)
        self.assertTrue(0.2 < left_out(minimizer) < 0.6)

        B, G = (S + 5e-3 * np.linalg.norm(core) / np.sqrt(core.size) * self.rng.standard_normal(S.shape)
                for S, core in zip(cores, (fit.cores_of((cores, masks))[i] for i in (0, 4))))
        start = (B[[0, 1, 0]], G), masks

        points = []
        optimizers.newton_cg(fit.geometry, fit.batch, start, hessian='exact', cg_forcing_power=1.0, g0norm_newton=reference,
                             tr_radius0=np.linalg.norm(tensor(fit.cores)), callback=lambda info: points.append(info.x_cores))
        g = np.array([np.linalg.norm(fit.model(x, second_order=False).gradient) for x in points]) / reference
        self.assertLess(g[0], 0.1)
        self.assertGreaterEqual(len(g), 3)
        self.assertGreater(np.min(np.log(g[1:]) / np.log(g[:-1])), 1.6)                              # g_{k+1} <= g_k^1.6

    def test_linear_system(self):
        """The step solves ``H p = -g`` to ``|H p + g| <= eta |g|``, where ``eta = min(1/2, (|g| / g0)^power)``. One iteration of CG gives the Cauchy step."""
        fit = Fit(near_critical, self.rng, 'corewise', 'apply', 45)
        model = fit.model()
        g = model.gradient
        for power, references, eta in ((0.5, dict(g0norm_cg=1e4), 1e-2), (2.0, dict(g0norm_cg=1e3), 1e-6), (1.0, dict(g0norm_newton=1e5), 1e-5),
                                       (1.0, dict(g0norm_newton=1e5, g0norm_cg=1e2), 1e-2), (1.0, dict(), 0.5)):
            with self.subTest(power=power, **references):
                given = {key: value * np.linalg.norm(g) for key, value in references.items()}
                x, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, max_newton=1, cg_forcing_power=power, gtol_rel=1e-12, **given)
                residual = np.linalg.norm(model.gauss_newton @ fit.step(model, x) + g) / np.linalg.norm(g)
                self.assertLess(residual, 1.001 * eta)
                assert_close(stats['history'][0]['forcing_eta'], eta, rtol=1e-6)
        x, _ = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, max_newton=1, cg_maxiter=1)
        fit.close(fit.step(model, x), cauchy_step(model))

    def test_curvature_damping(self):
        """The damping fades out what the exact Hessian adds: where it is large, the step is that of Gauss-Newton."""
        fit = Fit(near_critical, self.rng, 'manifold', 'apply', 45)
        model = fit.model()
        x, _ = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, hessian='exact', curvature_damping=1e6, max_newton=1, tr_radius0=1e6,
                                    g0norm_cg=1e9 * np.linalg.norm(model.gradient), cg_forcing_power=1.0)
        fit.close(fit.step(model, x), -np.linalg.solve(model.gauss_newton, model.gradient))

    def test_reference_of_the_stop(self):
        """The run stops where ``|g| <= gtol_rel g0``. ``g0`` is a number that is given, or the norm of the gradient at the start, or on the manifold at the zero
        tensor, where the gradient in the entries of ``X`` is ``-A^T y`` and what is taken is the norm of a projection of it."""
        fit = Fit(near_critical, self.rng, 'manifold', 'apply', 45, gradient=0.05)
        g = np.linalg.norm(fit.model().gradient)

        def run(**options):
            x, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, **options)
            return np.linalg.norm(fit.model(x).gradient), stats
        for options, g0 in ((dict(g0norm_newton=3.0 * g), 3.0 * g), (dict(g0_reference='warm_start'), g)):
            with self.subTest(list(options)[0]):
                after, stats = run(gtol_rel=1e-3, **options)
                assert_close(stats['history'][0]['g0norm'], g0)
                self.assertEqual(stats['stop_reason'], 'gradient')
                self.assertLess(after, 1.001e-3 * g0)
                self.assertGreater(stats['history'][-2]['gnorm'], 1e-3 * g0)                     # and not before
        for options in (dict(), dict(g0_reference='zero')):
            with self.subTest(**options):
                _, stats = run(max_newton=1, **options)
                self.assertEqual(len(stats['history']), 1)
                self.assertLess(stats['history'][0]['g0norm'], np.linalg.norm(fit.A.T @ fit.y))
                self.assertGreater(stats['history'][0]['g0norm'], 0.0)
        corewise = Fit(near_critical, self.rng, 'corewise', 'apply', 45)                         # at zero cores every gradient is zero
        _, stats = optimizers.newton_cg(corewise.geometry, corewise.batch, corewise.x0, max_newton=1)
        assert_close(stats['history'][0]['g0norm'], np.linalg.norm(corewise.model().gradient))
        with self.assertRaisesRegex(ValueError, 'g0_reference'):
            optimizers.newton_cg(corewise.geometry, corewise.batch, corewise.x0, g0_reference='zero')

        nothing = fitting.ApplyBatch((), fit.batch.sample, np.zeros(45))                         # data zero: the gradient at the zero tensor is zero too
        with self.assertWarns(RuntimeWarning):
            _, stats = optimizers.newton_cg(fit.geometry, nothing, fit.x0, max_newton=1)
        assert_close(stats['history'][0]['g0norm'], np.linalg.norm(fit.model(y=np.zeros(45)).gradient))
        with self.assertRaisesRegex(ValueError, 'reference'):
            optimizers.newton_cg(fit.geometry, nothing, fit.x0, g0_reference='zero')

    def test_trust_region_keeps_or_descends(self):
        """From far with a radius that is much too large: a trial that is refused leaves the point as it is and is followed by one with a smaller radius, and one that
        is taken lowers the objective. The statistics count both kinds."""
        fit = Fit(fit_from_far, self.rng, 'corewise', 'apply', 45)
        points = []
        _, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, hessian='exact', tr_radius0=100.0, max_newton=12, callback=points.append)
        taken = [info.tr_accepted for info in points if not info.converged]
        self.assertEqual(set(taken), {True, False})
        self.assertEqual((stats['newton_steps'], stats['newton_accepted']), (len(taken), sum(taken)))
        for info, after in zip(points[:-1], points[1:]):
            f, f_after = (fit.objective(p.x_cores) for p in (info, after))
            if info.tr_accepted:
                self.assertLess(f_after, f)
            else:
                assert_close(tensor(fit.cores_of(after.x_cores)), tensor(fit.cores_of(info.x_cores)))
                self.assertLess(after.tr_radius, info.tr_radius)
            step = step_taken(fit.model(info.x_cores), fit.cores_of(info.x_cores), fit.cores_of(after.x_cores), manifold=False)
            self.assertLess(np.linalg.norm(step), info.tr_radius * (1 + 1e-9))

    def test_a_small_radius_grows(self):
        """From a radius a hundred times shorter than the Newton step, no step is longer than its radius, and the run still reaches the accuracy that rounding allows:
        with a radius that did not grow, 30 steps would not get there. It ends there on ``'objective_floor'``, as it is asked for a gradient of zero."""
        fit = Fit(near_critical, self.rng, 'manifold', 'apply', 45, gradient=0.02)
        model = fit.model()
        radius = 1e-2 * np.linalg.norm(np.linalg.solve(model.exact, model.gradient))
        points = []
        x, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, hessian='exact', tr_radius0=radius, gtol_rel=0.0, max_newton=30, callback=points.append)
        self.assertEqual(stats['stop_reason'], 'objective_floor')
        self.assertLess(np.linalg.norm(fit.model(x).gradient), 1e-5 * np.linalg.norm(model.gradient))
        for info, after in zip(points[:4], points[1:5]):                            # short steps, which can be read off the tensors
            step = tensor(fit.cores_of(after.x_cores)) - tensor(fit.cores_of(info.x_cores))
            self.assertLess(np.linalg.norm(step), 1.01 * info.tr_radius)

    def test_ranks_that_are_not_minimal(self):
        """The geometry takes a start of ranks that are not minimal: here the backend does not reduce it. The target is found, at no larger ranks."""
        for tucker_ranks in ((3, 2, 4), (4, 2, 4)):                                  # the second: above the size of mode 0, which is 3
            with self.subTest(tucker_ranks=tucker_ranks):
                x, masks, batch, A, y, X = fit_from_far(self.rng, 'manifold', 'apply', 50, tucker_ranks=tucker_ranks)
                (cores, new_masks), _ = optimizers.newton_cg(UT3ManifoldGeometryOps(x.shape), raw_batch(batch), (x.supercores, masks.data), max_newton=100, gtol_rel=1e-6)
                new_masks = ut3.UT3Masks(*new_masks)
                assert_close(tensor(cores_of(ut3.UT3Supercores(*cores, x.shape), new_masks)), X, rtol=1e-3)
                self.assertTrue(np.all(new_masks.tucker_ranks <= masks.tucker_ranks) and np.all(new_masks.tt_ranks <= masks.tt_ranks))

    def test_what_is_refused(self):
        """A wide leg at either end, a limitation; and options that are not one of their values, or that would do nothing beside the others."""
        fit = Fit(near_critical, self.rng, 'manifold', 'apply', 45)
        for legs in ((2, 1), (1, 2)):
            x, masks = ref.random_t3(self.rng, fit.shape, tucker_ranks=(2, 3, 2), tt_ranks=(legs[0], 2, 2, legs[1]), n=4, r=4, N=6)
            for geometry in (fit.geometry, UT3CorewiseGeometryOps(fit.shape)):
                with self.subTest(legs=legs, geometry=type(geometry).__name__), self.assertRaises(ValueError):
                    optimizers.newton_cg(geometry, fit.batch, (x.supercores, masks.data), max_newton=1)
        for options in (dict(hessian='newton'), dict(step_control='none'), dict(on_line_search_failure='none'), dict(g0_reference='none'), dict(g0norm_newton=0.0),
                        dict(g0norm_cg=-1.0), dict(step_control='trust_region', tr_radius0=0.0), dict(step_control='line_search', tr_radius0=1.0),
                        dict(step_control='trust_region', on_line_search_failure='accept'), dict(switch_k=1), dict(hessian='switch', switch_tau=1.0),
                        dict(hessian='switch', switch_k=0, switch_tau=0.1), dict(hessian='switch', switch_k=1, switch_tau=0.0)):
            with self.subTest(**options), self.assertRaisesRegex(ValueError, list(options)[-1]):
                optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, max_newton=1, **options)

    def test_line_search(self):
        """A step is taken where the objective falls by ``c_armijo`` times what the slope says. A quadratic falls by half of that at its Newton step, so more is
        asked for with 0.8, and more than can be had with 1e12: then the run stops where it is, or goes on by the last trial."""
        fit = Fit(near_critical, self.rng, 'corewise', 'apply', 45)
        model = fit.model()
        x, _ = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, c_armijo=0.8, max_newton=1)
        slope = model.gradient @ fit.step(model, x)
        self.assertLess(slope, 0.0)
        self.assertLess(fit.objective(x) - fit.objective(fit.x0), 0.8 * slope * (1 - 1e-6))
        for on_failure, reason, rows in (('stop', 'line_search', 1), ('accept', 'max_newton', 3)):
            with self.subTest(on_failure):
                x, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, c_armijo=1e12, on_line_search_failure=on_failure, max_newton=3)
                self.assertEqual((stats['stop_reason'], len(stats['history'])), (reason, rows))
                assert_close(tensor(fit.cores_of(x)), tensor(fit.cores))                         # the last trial is a tiny step

    def test_start_base_point(self):
        """At a point of lower ranks the frame is not determined by the point. The first gradient is the part of the gradient in the entries of ``X`` that lies
        in the tangent space of the frame given."""
        fit = Fit(near_critical, self.rng, 'manifold', 'apply', 45)
        old, old_masks = random_start(self.rng, 'manifold', (1, 1, 1), (1, 1, 1, 1))
        (frame, centers), _, _ = fitting.augmented_start(fit.batch, (*old.supercores, old.shape, old_masks.data), (2, 3, 2), (1, 2, 2, 1))
        x0 = ut3.base_point_to_ut3(ut3.UT3BasePointSupercores(ut3.UT3FrameSupercores(*frame[:5]), centers), ut3.UT3FrameMasks(*frame[5]))
        x0 = x0[0].supercores, x0[1].data
        w = fit.A.T @ (fit.A @ tensor(cores_of(old, old_masks)) - fit.y)
        norms = []
        for given in ((frame, centers), fit.geometry.base_point(x0)):
            _, stats = optimizers.newton_cg(fit.geometry, fit.batch, x0, start_base_point=given, max_newton=1, timing=True)
            norms.append(norm_at_frame(self.rng, w, ut3.UT3FrameSupercores(*given[0][:5]), ut3.UT3FrameMasks(*given[0][5])))
            assert_close(stats['history'][0]['gnorm'], norms[-1])
            self.assertEqual(len(stats['timing']['rows']), 1)
        self.assertGreater(abs(norms[1] - norms[0]), 1e-7 * norms[0])

    def test_switch_options(self):
        """``switch_k`` good predictions of the exact model in a row, good by the factor ``switch_tau``, make the switch; 0 of them make it at once, and a factor 0
        never does. ``switch_cg_forcing_power`` is the forcing after it."""
        fit = Fit(near_critical, self.rng, 'shared manifold', 'probe', 10, gradient=0.02)

        def run(max_newton, **options):
            _, stats = optimizers.newton_cg(fit.geometry, fit.batch, fit.x0, hessian='switch', max_newton=max_newton, **options)
            return stats, stats['history']
        stats, rows = run(2, switch_k=0)
        self.assertEqual((stats['switched_at'], {row['hessian'] for row in rows}), (0, {'exact'}))
        stats, rows = run(8, switch_tau=0.0, switch_track='all')
        self.assertEqual((stats['switched_at'], stats['switch_track'], {row['hessian'] for row in rows}), (None, 'all', {'gauss_newton'}))
        good = [row['switch_e_n'] < 0.25 * row['switch_e_gn'] for row in rows]
        first = {k: next(i for i in range(k, len(good) + 1) if all(good[i - k:i])) for k in (2, 3)}          # when the rule with the factor 1/4 switches
        for k, options in ((2, dict()), (3, dict(switch_k=3))):                      # up to its switch a run is the Gauss-Newton run above
            with self.subTest(**options):
                stats, rows = run(first[k] + 1, switch_cg_forcing_power=0.7, **options)
                self.assertEqual((stats['switched_at'], rows[-1]['hessian']), (first[k], 'exact'))
                assert_close(rows[-1]['forcing_eta'], min(0.5, (rows[-1]['gnorm'] / rows[-1]['g0norm']) ** 0.7))


class TestGradientDescent(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(1)

    def test_one_step(self):
        """The Cauchy step, where the objective is nearly quadratic along it. The losses are the objective at the points, the regularizer included."""
        cases = [('manifold', 'probe', 10, 0.1), ('shared manifold', 'jet', 25, 0.0), ('corewise', 'entries', 45, 0.0), ('shared corewise', 'apply', 45, 0.0)]
        for name, kind, count, strength in cases:
            with self.subTest(name):
                fit = Fit(near_critical, self.rng, name, kind, count, strength)
                model = fit.model(strength=strength)
                run = lambda n_iter: optimizers.gradient_descent(fit.geometry, fit.batch, fit.x0, optimizers.IdentityRegularizer(strength), n_iter=n_iter)
                x, _ = run(1)
                fit.close(fit.step(model, x), cauchy_step(model))
                assert_close(run(2)[1]['losses'], [fit.objective(fit.x0, strength), fit.objective(x, strength)])

    def test_stop(self):
        """The run stops where ``|g| <= gtol_rel g0``, with ``g0`` as for ``newton_cg``."""
        fit = Fit(near_critical, self.rng, 'shared manifold', 'probe', 10, gradient=0.05)
        g = np.linalg.norm(fit.model().gradient)
        for options, g0 in ((dict(g0norm=2.0 * g), 2.0 * g), (dict(g0_reference='warm_start'), g)):
            with self.subTest(list(options)[0]):
                x, stats = optimizers.gradient_descent(fit.geometry, fit.batch, fit.x0, gtol_rel=0.1, **options)
                self.assertTrue(1 < stats['n_iter'] < 100)
                self.assertLess(np.linalg.norm(fit.model(x).gradient), 0.1001 * g0)
                before, _ = optimizers.gradient_descent(fit.geometry, fit.batch, fit.x0, gtol_rel=0.0, n_iter=stats['n_iter'] - 2, **options)
                self.assertGreater(np.linalg.norm(fit.model(before).gradient), 0.1 * g0)                 # not one step earlier

    def test_line_search(self):
        """As for ``newton_cg``: the Cauchy step lowers the objective by half of what the slope says."""
        fit = Fit(near_critical, self.rng, 'corewise', 'apply', 45)
        model = fit.model()
        x, _ = optimizers.gradient_descent(fit.geometry, fit.batch, fit.x0, c_armijo=0.8, n_iter=1)
        self.assertLess(fit.objective(x) - fit.objective(fit.x0), 0.8 * (model.gradient @ fit.step(model, x)) * (1 - 1e-6))
        for on_failure, rows in (('stop', 1), ('accept', 3)):
            with self.subTest(on_failure):
                x, stats = optimizers.gradient_descent(fit.geometry, fit.batch, fit.x0, c_armijo=1e12, on_line_search_failure=on_failure, n_iter=3)
                self.assertEqual((stats['n_iter'], stats['line_search_failed']), (rows, True))
                assert_close(tensor(fit.cores_of(x)), tensor(fit.cores))


class TestMCSGD(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2)

    def test_one_step(self):
        """The Cauchy step of ``gamma`` times the misfit on the drawn samples, plus the regularizer, which is not scaled."""
        for name in ('manifold', 'shared manifold', 'corewise', 'shared corewise'):
            fit = Fit(near_critical, self.rng, name, 'apply', 45)
            samples, gamma, strength = (np.arange(45), 1.0, 0.0) if fit.manifold else (self.rng.permutation(45)[:20], 2.0, 3.0)      # a short step on the manifold
            for draw in (lambda rng: (fit.batch.take(samples), gamma), None):
                with self.subTest(name, draw='given' if draw else 'flat'):
                    if draw is None:                            # every sample, at the scale 1: 45 of 45
                        samples, gamma = np.arange(45), 1.0
                    model = fit.model(strength=strength, A=gamma ** 0.5 * fit.A[samples], y=gamma ** 0.5 * fit.y[samples])
                    x, _ = optimizers.mc_sgd(fit.geometry, fit.batch, fit.x0, self.rng, 45, optimizers.IdentityRegularizer(strength), draw=draw, max_iter=1)
                    fit.close(fit.step(model, x), cauchy_step(model))

    def test_flat_draw(self):
        """The default draw: ``batch_size`` samples without repetition, by ``rng.choice``, at the scale ``n / batch_size``."""
        fit = Fit(near_critical, self.rng, 'corewise', 'apply', 45)
        samples = np.random.default_rng(7).choice(45, size=9, replace=False)
        model = fit.model(strength=3.0, A=5 ** 0.5 * fit.A[samples], y=5 ** 0.5 * fit.y[samples])
        x, _ = optimizers.mc_sgd(fit.geometry, fit.batch, fit.x0, np.random.default_rng(7), 9, optimizers.IdentityRegularizer(3.0), max_iter=1)
        fit.close(fit.step(model, x), cauchy_step(model))

    def test_losses_and_stop(self):
        """Every ``check_every`` steps the objective on the whole batch is averaged with those before it, with the weight ``1 - exp(-1 / smooth_tau)``. The run
        stops when the average is above that of ``plateau_lag`` checks before."""
        fit = Fit(near_critical, self.rng, 'corewise', 'apply', 45, gradient=1e-2)
        wrong = fitting.ApplyBatch((), fit.batch.sample, fit.batch.y + 0.3 * np.linalg.norm(fit.y) / 45 ** 0.5)      # steps on other data: the objective rises
        draws = []

        def draw(rng):
            draws.append(rng)
            return wrong, 1.0
        run = lambda **options: optimizers.mc_sgd(fit.geometry, fit.batch, fit.x0, self.rng, 45, draw=draw, check_every=2, **options)
        a = 1.0 - np.exp(-1.0 / 3.0)
        averages = []
        for steps in (2, 4, 6):
            f = fit.objective(run(max_iter=steps)[0])
            averages.append(a * f + (1.0 - a) * averages[-1] if averages else f)
        self.assertGreater(averages[2], averages[0])
        draws.clear()
        _, stats = run(max_iter=20, smooth_tau=3.0, plateau_lag=2)
        self.assertEqual(len(draws), 6)                                              # a new draw for each step
        assert_close(stats['losses'], averages)
        self.assertEqual(stats['n_iter'], 6)


class TestAdam(unittest.TestCase):
    def test_steps(self):
        """Three steps are Adam's: averages of the gradient and of its squares, entry by entry, with weights ``betas``, each divided by ``1 - beta^t``; the step is
        ``lr`` times the first over the root of the second plus ``eps``. With ``cosine`` the rate falls as ``(1 + cos(pi t / max_iter)) / 2``."""
        rng = np.random.default_rng(3)
        for name, options in (('corewise', dict()), ('shared corewise', dict(lr=0.02, betas=(0.7, 0.9), eps=0.5, cosine=False))):
            for draw in ('flat', 'given'):                                  # both take 9 samples of 45
                with self.subTest(name, draw=draw):
                    fit = Fit(near_critical, rng, name, 'apply', 45, gradient=0.05)
                    given = dict(batch_size=9) if draw == 'flat' else dict(batch_size=45, draw=lambda rng: (fit.batch.take(rng.choice(45, size=9, replace=False)), 5.0))
                    x, _ = optimizers.adam(fit.geometry, fit.batch, fit.x0, np.random.default_rng(8), regularizer=optimizers.IdentityRegularizer(0.3), max_iter=3,
                                           **given, **options)
                    draws, c = np.random.default_rng(8), fit.cores
                    lr, (b1, b2), eps = options.get('lr', 1e-2), options.get('betas', (0.9, 0.999)), options.get('eps', 1e-8)
                    m = v = 0.0
                    for t in (1, 2, 3):
                        samples, gamma = draws.choice(45, size=9, replace=False), 5.0
                        model = dense_model(c, gamma ** 0.5 * fit.A[samples], gamma ** 0.5 * fit.y[samples], fit.sharing, False, 0.3)
                        g = model.basis @ model.gradient                                        # on shared factors: the mean over the group
                        m, v = b1 * m + (1 - b1) * g, b2 * v + (1 - b2) * g ** 2
                        rate = lr * (0.5 * (1 + np.cos(np.pi * (t - 1) / 3)) if options.get('cosine', True) else 1.0)
                        new = vec(c) - rate * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
                        c = [part.reshape(core.shape) for part, core in zip(np.split(new, np.cumsum([core.size for core in c])[:-1]), c)]
                    assert_close(vec(fit.cores_of(x)), vec(c))

    def test_losses(self):
        """The objective on the whole batch, every 50 steps."""
        fit = Fit(fit_from_far, np.random.default_rng(4), 'corewise', 'apply', 45)
        x, stats = optimizers.adam(fit.geometry, fit.batch, fit.x0, np.random.default_rng(0), 15, max_iter=50)
        assert_close(stats['losses'], [fit.objective(x)])


if __name__ == '__main__':
    unittest.main()
