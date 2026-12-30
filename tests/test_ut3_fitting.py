# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""Fitting uniform T3s whose masks stand apart: ``optimizers`` and ``fitting`` given a geometry of ``t3toolbox.uniform`` and the pair ``(x, masks)``.
The same fit on the ragged layer says what is right."""
import unittest

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.safety as safety
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
import t3toolbox.uniform_tucker_tensor_train as old
from t3toolbox.backend.base import common
from t3toolbox.backend.optimization.regularization import IdentityRegularizer

SHAPE, LABELS = (6, 6, 5), (0, 0, 1)
RANKS = (2, 2, 3), (1, 2, 2, 1)
GEOMETRIES = {'manifold': (t3m.MANIFOLD, ut3.MANIFOLD), 'corewise': (t3m.COREWISE, ut3.COREWISE),
              'shared manifold': (t3m.shared(t3m.MANIFOLD, LABELS), ut3.shared(ut3.MANIFOLD, LABELS)),
              'shared corewise': (t3m.shared(t3m.COREWISE, LABELS), ut3.shared(ut3.COREWISE, LABELS))}


def widths(x, masks, extra=2):
    """The same tensor in wider arrays, junk at the slots that are not real."""
    n, r = x.n + extra, x.r + extra
    x, masks = x.widened(n=n, r=r), masks.widened(n=n, r=r)
    rng = np.random.default_rng(1)
    real = ut3.apply_masks(ut3.UT3Supercores(*(np.ones_like(a) for a in x.supercores), x.shape), masks)
    return ut3.UT3Supercores(*(np.where(m == 1, a, rng.standard_normal(a.shape)) for a, m in zip(x.supercores, real.supercores)), x.shape), masks


def problem(kind, seed=0, ranks=RANKS, n_samples=60, noise=0.0):
    """A batch, a ragged start, and the tensor the data are of."""
    np.random.seed(seed)
    target, x0 = (t3.TuckerTensorTrain.randn(SHAPE, *ranks) for _ in range(2))
    target, x0 = target / float(target.norm()), x0 / float(x0.norm())
    if kind == 'entries':
        index = tuple(np.random.randint(N, size=n_samples) for N in SHAPE)
        return fitting.EntriesBatch(index, target.entries(index) + noise * np.random.randn(n_samples)), x0, target
    ww = [np.random.randn(n_samples, N) for N in SHAPE]
    ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]
    if kind == 'apply':
        return fitting.ApplyBatch((), ww, target.apply(ww) + noise * np.random.randn(n_samples)), x0, target
    return fitting.ProbeBatch((), ww, [y + noise * np.random.randn(*y.shape) for y in target.probe(ww)]), x0, target


class TestLocalModel(unittest.TestCase):

    def test_the_numbers(self):
        """The objective, and the quadratic model along the same steps, against the ragged model. The steps are made ragged and converted."""
        for which, (ragged, geom) in GEOMETRIES.items():
            for kind in ('apply', 'entries', 'probe'):
                for hessian in ('gauss_newton', 'exact'):
                    with self.subTest(which=which, kind=kind, hessian=hessian):
                        batch, x0, _ = problem(kind, noise=0.1)
                        x, masks = widths(*ut3.from_t3(x0))
                        model = fitting.local_model(ragged, batch, x0, hessian=hessian)
                        own = fitting.local_model(geom, batch.pack(), (x, masks), hessian=hessian)
                        np.testing.assert_allclose(own.objective_value, model.objective_value, rtol=1e-10)
                        # the gradient's length does not depend on the frame
                        at = (model.base_point,) if which == 'shared manifold' else ()
                        own_at = (own.base_point[0],) if which == 'shared manifold' else ()
                        g, h = ragged.riesz(*at, model.gradient), geom.riesz(*own_at, own.gradient, own.base_point[1])
                        np.testing.assert_allclose(geom.norm(h, own.base_point[1]), ragged.norm(g), rtol=1e-8)
                        np.testing.assert_allclose(own.quadratic(h), model.quadratic(g), rtol=1e-7)
                        np.testing.assert_allclose(own.gn_quadratic(h), model.gn_quadratic(g), rtol=1e-7)
                        np.testing.assert_allclose(own.evaluate(-0.1 * h), model.evaluate(-0.1 * g), rtol=1e-8)
                        y, y_masks = own.retract(-0.1 * h)
                        np.testing.assert_allclose(ut3.to_dense(y, y_masks), model.retract(-0.1 * g).to_dense(), atol=1e-8)

    def test_the_classes(self):
        batch, x0, _ = problem('probe')
        x, masks = ut3.from_t3(x0)
        model = fitting.local_model(ut3.MANIFOLD, batch.pack(), (x, masks), hessian='exact')
        p, frame_masks = model.base_point
        self.assertIsInstance(p, ut3.UT3BasePointSupercores)
        self.assertIsInstance(frame_masks, ut3.UT3FrameMasks)
        self.assertIsInstance(model.frame[0], ut3.UT3FrameSupercores)
        v = ut3.MANIFOLD.randn(p.frame, frame_masks)
        for covector in (model.gradient, model.hessian(v), model.gn_hessian(v), model.curvature_hessian(v)):
            self.assertIsInstance(covector, ut3.UT3CotangentSupercores)
        np.testing.assert_allclose(ut3.tangent_pair(model.hessian(v), v, frame_masks), model.quadratic(v), rtol=1e-9)
        self.assertIsInstance(model.jacobian(v), ut3.PackedVectors)
        self.assertIsInstance(model.residual, ut3.PackedVectors)
        model = fitting.local_model(ut3.COREWISE, batch.pack(), (x, masks))
        v = ut3.COREWISE.randn(x, masks)
        self.assertIsInstance(model.gradient, ut3.UT3CorewiseCotangentSupercores)
        np.testing.assert_allclose(ut3.pair(model.hessian(v), v, masks), model.quadratic(v), rtol=1e-9)
        self.assertIsInstance(model.base_point[0], ut3.UT3Supercores)

    def test_a_regularizer(self):
        """``evaluate(p)`` is the model of the misfit plus ``½ λ ‖X + p‖²``, in the norm of the tensors (corewise: of the cores), with a stack and without; at
        ``p = 0`` it is the objective."""
        rng, lam = np.random.default_rng(2), 0.3
        for C in ((), (2,)):
            np.random.seed(3)
            x0 = t3.TuckerTensorTrain.randn(SHAPE, *RANKS, stack_shape=C)
            x0 = t3.TuckerTensorTrain((x0.tucker_cores[0],) * 2 + x0.tucker_cores[2:], x0.tt_cores)          # tied for LABELS
            x, masks = widths(*ut3.from_t3(x0))
            batch = fitting.ApplyBatch((), [rng.standard_normal((40, N)) for N in SHAPE], rng.standard_normal((40,) + C)).pack()
            for which, (_, geom) in GEOMETRIES.items():
                with self.subTest(which=which, C=C):
                    plain = fitting.local_model(geom, batch, (x, masks))
                    model = fitting.local_model(geom, batch, (x, masks), regularizer=IdentityRegularizer(lam))
                    at = (plain.base_point[0],) if which == 'shared manifold' else ()
                    p = -0.01 * geom.riesz(*at, plain.gradient, plain.base_point[1])
                    if 'manifold' in which:
                        X = x0.to_dense()
                        norm_sq = lambda T: np.sum(T ** 2, axis=(-3, -2, -1))
                        before, after = norm_sq(X), norm_sq(X + ut3.tangent_to_dense(p, plain.base_point[1]))
                    else:                                                                                    # the retraction adds the cores
                        norm_sq = lambda tree: np.array([sum(np.sum(A ** 2) for A in y.tucker_cores + y.tt_cores) for y in (tree if C else [tree])]).reshape(C)
                        before, after = norm_sq(x0.unstack()), norm_sq(ut3.to_t3(*plain.retract(p)))
                    np.testing.assert_allclose(model.objective_value, plain.objective_value + 0.5 * lam * before, rtol=1e-10)
                    np.testing.assert_allclose(model.evaluate(p), plain.evaluate(p) + 0.5 * lam * after, rtol=1e-10)

    def test_a_sharing_that_groups_nothing(self):
        """With a label for each mode the model is the unshared one, on each layer."""
        batch, x0, _ = problem('apply', noise=0.1)
        x, masks = ut3.from_t3(x0)
        for layer, base, share, point, data in (('ragged', t3m.MANIFOLD, t3m.shared, x0, batch), ('uniform', ut3.MANIFOLD, ut3.shared, (x, masks), batch.pack()),
                                                ('old uniform', t3m.MANIFOLD, t3m.shared, old.UniformTuckerTensorTrain.from_t3(x0), batch.pack())):
            for hessian in ('gauss_newton', 'exact'):
                with self.subTest(layer=layer, hessian=hessian):
                    unshared, shared = (fitting.local_model(geometry, data, point, hessian=hessian) for geometry in (base, share(base, 'abc')))
                    p = base.riesz(unshared.gradient, *((unshared.base_point[1],) if layer == 'uniform' else ()))
                    pair = (lambda g: ut3.tangent_pair(g, p, unshared.base_point[1])) if layer == 'uniform' else (lambda g: g.pair(p))
                    for name in ('gn_quadratic', 'quadratic', 'evaluate'):
                        np.testing.assert_allclose(getattr(shared, name)(p), getattr(unshared, name)(p), rtol=1e-10)
                    for name in ('gn_hessian', 'hessian'):
                        np.testing.assert_allclose(pair(getattr(shared, name)(p)), pair(getattr(unshared, name)(p)), rtol=1e-10)

    def test_a_given_base_point(self):
        batch, x0, _ = problem('apply')
        x, masks = ut3.from_t3(x0)
        start = ut3.MANIFOLD.base_point(x, masks)
        model = fitting.local_model(ut3.MANIFOLD, batch.pack(), (x, masks), base_point=start)
        self.assertIs(model.base_point, start)
        np.testing.assert_allclose(model.objective_value, fitting.local_model(ut3.MANIFOLD, batch.pack(), (x, masks)).objective_value, rtol=1e-12)
        other = ut3.MANIFOLD.base_point(2.0 * x, masks)
        with self.assertRaisesRegex(Exception, 'does not represent the point'):
            fitting.local_model(ut3.MANIFOLD, batch.pack(), (x, masks), base_point=other)
        with self.assertRaisesRegex(TypeError, 'pair of a UT3BasePointSupercores'):
            fitting.local_model(ut3.MANIFOLD, batch.pack(), (x, masks), base_point=start[0])
        with self.assertRaisesRegex(ValueError, 'corewise geometry the base point is the point itself'):
            fitting.local_model(ut3.COREWISE, batch.pack(), (x, masks), base_point=start)

    def test_what_is_refused(self):
        batch, x0, _ = problem('apply')
        x, masks = ut3.from_t3(x0)
        packed, model = batch.pack(), lambda *args: fitting.local_model(*args)
        other_masks = ut3.randn(SHAPE, (3, 2, 2), (1, 4, 2, 1))[1]
        for error, words, call in [
            (TypeError, 'without its masks', lambda: model(ut3.MANIFOLD, packed, x)),
            (TypeError, 'the pair', lambda: model(t3m.MANIFOLD, packed, (x, masks))),
            (TypeError, 'takes a uniform point as the pair', lambda: model(ut3.MANIFOLD, batch, x0)),
            (TypeError, 'takes a uniform point as the pair', lambda: model(ut3.MANIFOLD, packed, old.UniformTuckerTensorTrain.from_t3(x0))),
            (ValueError, 'masks', lambda: model(ut3.MANIFOLD, packed, (x, other_masks))),
            (TypeError, 'packed batch', lambda: model(ut3.MANIFOLD, batch, (x, masks))),
            (ValueError, 'boundary legs', lambda: model(ut3.MANIFOLD, packed, ut3.randn(SHAPE, (2, 2, 2), (2, 2, 2, 1)))),
            (ValueError, 'stack', lambda: optimizers.newton_cg(ut3.MANIFOLD, packed, ut3.randn(SHAPE, *RANKS, stack_shape=(2,)))),
        ]:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                call()
        m = model(ut3.MANIFOLD, packed, (x, masks))
        foreign, foreign_masks = ut3.MANIFOLD.base_point(*ut3.randn(SHAPE, *RANKS))
        with self.assertRaisesRegex(ValueError, 'different frames'):
            m.gn_hessian(ut3.MANIFOLD.randn(foreign.frame, foreign_masks))
        with self.assertRaisesRegex(TypeError, 'UT3TangentSupercores'):
            m.gn_hessian(t3m.MANIFOLD.randn(t3m.MANIFOLD.base_point(x0).frame))
        shared = model(GEOMETRIES['shared manifold'][1], packed, (x, masks))
        with self.assertRaisesRegex(Exception, 'tied'):
            shared.gn_hessian(ut3.MANIFOLD.randn(*shared.frame))
        shared = model(GEOMETRIES['shared corewise'][1], packed, (x, masks))
        with self.assertRaisesRegex(Exception, 'tied'):
            shared.gn_hessian(ut3.COREWISE.randn(*shared.base_point))

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_jit(self):
        """A function of ``(x, masks)`` that builds a model, compiled once for every set of ranks."""
        import jax
        import jax.numpy as jnp
        batch, _, _ = problem('apply', ranks=((2, 2, 2), (1, 2, 2, 1)))
        packed, count = batch.pack(), []

        def gradient_norm(x, masks):
            count.append(1)
            model = fitting.local_model(ut3.MANIFOLD, packed, (x, masks))
            return ut3.MANIFOLD.norm(ut3.MANIFOLD.riesz(model.gradient, model.base_point[1]), model.base_point[1])

        compiled = jax.jit(gradient_norm)
        for ranks in (((2, 2, 2), (1, 2, 2, 1)), ((3, 2, 3), (1, 3, 2, 1))):
            a = t3.TuckerTensorTrain.randn(SHAPE, *ranks)
            x, masks = ut3.from_t3(a, n=4, r=4)
            model = fitting.local_model(t3m.MANIFOLD, batch, a)
            np.testing.assert_allclose(compiled(x, masks), t3m.MANIFOLD.norm(t3m.MANIFOLD.riesz(model.gradient)), rtol=1e-3)
        self.assertEqual(len(count), 1)

    @unittest.skipUnless(common.jax_available, 'jax not available')
    def test_back_to_numpy(self):
        """The result of a compiled fit is on jax with its masks, and both come back to float64 together."""
        batch, x0, _ = problem('apply')
        (x, masks), _ = optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), ut3.from_t3(x0), max_newton=2, use_jit=True)
        self.assertTrue(common.is_jax_ndarray(masks.tt_edge_mask) and common.is_jax_ndarray(masks.to_jax().tt_edge_mask))
        x, masks = x.to_numpy(), masks.to_numpy()
        x = ut3.UT3Supercores(*(a.astype(float) for a in x.supercores), x.shape)
        (y, y_masks), _ = optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), (x, masks), max_newton=2)
        self.assertEqual((type(y.tt_supercore), y.tt_supercore.dtype), (np.ndarray, np.float64))
        self.assertIsInstance(y_masks.tt_edge_mask, np.ndarray)
        frame_masks = ut3.MANIFOLD.base_point(x, masks)[1]
        self.assertEqual(frame_masks.to_jax().to_numpy(), frame_masks)


class TestOptimizers(unittest.TestCase):

    def test_newton_cg_finds_the_tensor(self):
        for which, (_, geom) in GEOMETRIES.items():
            if which.startswith('shared'):
                continue
            for kind in ('apply', 'entries', 'probe'):
                # not corewise in float32, which stalls in its redundant coordinates, on every layer
                for use_jit in ((False, True) if common.jax_available and which == 'manifold' else (False,)):
                    with self.subTest(which=which, kind=kind, use_jit=use_jit):
                        batch, x0, target = problem(kind, n_samples=400)
                        (x, masks), stats = optimizers.newton_cg(geom, batch.pack(), widths(*ut3.from_t3(x0)), use_jit=use_jit, max_newton=150,
                                                                 gtol_rel=1e-4 if use_jit else 1e-8, hessian='exact')
                        # in its redundant coordinates a corewise fit is slow, on a path that rounding decides
                        self.assertLess(stats['losses'][-1], (1e-6 if which == 'manifold' else 1e-4) * stats['losses'][0])
                        self.assertLess(np.linalg.norm(ut3.to_dense(x, masks) - target.to_dense()), 1e-2 if use_jit or which == 'corewise' else 1e-5)

    def test_the_others(self):
        """Gradient descent, stochastic gradient descent and Adam, step by step against the old uniform classes."""
        batch, x0, _ = problem('apply', noise=0.1)
        packed, start = batch.pack(), ut3.from_t3(x0)
        for which, (ragged, geom) in GEOMETRIES.items():
            runs = [lambda g, x: optimizers.gradient_descent(g, packed, x, n_iter=5),
                    lambda g, x: optimizers.mc_sgd(g, packed, x, np.random.default_rng(0), 30, max_iter=10, check_every=5)]
            if 'corewise' in which:
                runs.append(lambda g, x: optimizers.adam(g, packed, x, np.random.default_rng(0), 30, max_iter=100))
            for i, run in enumerate(runs):
                with self.subTest(which=which, run=i):
                    y, stats = run(ragged, old.UniformTuckerTensorTrain.from_t3(x0))
                    (x, masks), own = run(geom, start)
                    np.testing.assert_allclose(own['losses'], stats['losses'], rtol=1e-9)
                    np.testing.assert_allclose(ut3.to_dense(x, masks), y.to_dense(), atol=1e-9)

    def test_the_strength_of_a_regularizer(self):
        """One number, in any form, also where the fit is compiled; anything with an axis is refused by name."""
        batch, x0, _ = problem('apply')
        forms = [0.5, np.float64(0.5), np.array(0.5)] + ([common.to_jax(np.array(0.5))] if common.jax_available else [])
        for form in forms:
            self.assertEqual(IdentityRegularizer(form), IdentityRegularizer(0.5))
            self.assertEqual(hash(IdentityRegularizer(form)), hash(IdentityRegularizer(0.5)))
        optimizers.newton_cg(t3m.MANIFOLD, batch, x0, regularizer=IdentityRegularizer(np.array(0.5)), max_newton=1, use_jit=True)
        for bad in ([0.5], np.array([0.5]), np.array([0.5, 0.5])):
            with self.subTest(repr(bad)), self.assertRaisesRegex(TypeError, 'IdentityRegularizer: strength'):
                IdentityRegularizer(bad)

    def test_ranks_that_are_not_minimal(self):
        """Such a start is reduced, in arrays of the same widths."""
        batch, _, target = problem('apply', n_samples=400)
        np.random.seed(3)
        x0, masks0 = ut3.randn(SHAPE, (2, 4, 3), (1, 6, 3, 1))
        (x, masks), stats = optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), (x0, masks0), max_newton=100, hessian='exact')
        self.assertEqual((x.n, x.r), (x0.n, x0.r))
        self.assertTrue(ut3.has_minimal_ranks(x, masks))
        self.assertLess(np.linalg.norm(ut3.to_dense(x, masks) - target.to_dense()), 1e-5)

    def test_no_masks(self):
        batch, _, _ = problem('apply')
        x, masks = ut3.randn(SHAPE, (2, 2, 2), (1, 1, 1, 1))
        a, b = (optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), (x, m), max_newton=3) for m in (masks, None))
        np.testing.assert_allclose(a[1]['losses'], b[1]['losses'], rtol=1e-12)

    def test_the_options_that_take_a_point(self):
        """A start as a base point, a validation batch, a draw, a plan."""
        batch, x0, _ = problem('apply', noise=0.1)
        packed, start = batch.pack(), ut3.from_t3(x0)
        base = ut3.MANIFOLD.base_point(*start)
        for use_jit in ((False, True) if common.jax_available else (False,)):
            _, plain = optimizers.newton_cg(ut3.MANIFOLD, packed, start, max_newton=4, use_jit=use_jit)
            _, given = optimizers.newton_cg(ut3.MANIFOLD, packed, start, max_newton=4, start_base_point=base, use_jit=use_jit)
            np.testing.assert_allclose(given['losses'], plain['losses'], rtol=1e-3 if use_jit else 1e-9)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            optimizers.newton_cg(ut3.MANIFOLD, packed, start, max_newton=2, verbose=True, val_batch=problem('apply', seed=1)[0].pack())
        optimizers.mc_sgd(ut3.MANIFOLD, packed, start, np.random.default_rng(0), 30, max_iter=4, check_every=2,
                          draw=lambda rng: (packed.take(rng.choice(60, 30, replace=False)), 2.0))
        plan, size, _ = fitting.plan_within(ut3.MANIFOLD, packed, start, memory=1e8)
        optimizers.newton_cg(ut3.MANIFOLD, packed if size is None else packed.chunked(size), start, plan=plan, max_newton=2)


class TestAugmentedStart(unittest.TestCase):

    def captured(self, geom, batch, x, start):
        """The length of the gradient of the misfit at the start: how much of the derivative its frame captures."""
        model = fitting.local_model(geom, batch, x, base_point=start)
        if isinstance(x, tuple):
            return float(geom.norm(geom.riesz(*((start[0],) if hasattr(geom, 'sharing') else ()), model.gradient, start[1]), start[1]))
        return float(geom.norm(geom.riesz(*((start,) if hasattr(geom, 'sharing') else ()), model.gradient)))

    def test_against_the_ragged_layer(self):
        """The same tensor, at a frame that captures as much of the gradient. Without passes, the hint-free frame."""
        for which in ('manifold', 'shared manifold'):
            ragged, geom = GEOMETRIES[which]
            batch, x_old, _ = problem('apply', n_samples=200, ranks=((2, 2, 3), (1, 2, 2, 1)))
            x_old = ragged.base_point(x_old).to_t3()
            x, masks = widths(*ut3.from_t3(x_old))
            for options in ({}, {'max_passes': 0}):
                for use_jit in ((False, True) if common.jax_available else (False,)):
                    with self.subTest(which=which, options=options, use_jit=use_jit):
                        target = (3, 3, 4), (1, 3, 4, 1)
                        start, moves, _ = fitting.augmented_start(ragged, batch, x_old, *target, **options)
                        own, own_moves, _ = fitting.augmented_start(geom, batch.pack(), (x, masks), *target, use_jit=use_jit, **options)
                        p, frame_masks = own
                        self.assertEqual(len(own_moves), len(moves))
                        self.assertEqual(tuple(frame_masks.down_mask.sum(axis=-1)), target[0])
                        point = ut3.base_point_to_ut3(*own)
                        np.testing.assert_allclose(ut3.to_dense(*point), x_old.to_dense(), atol=1e-5 if use_jit else 1e-10)
                        if options:                           # the frame has a random part, which the layers draw alike
                            continue
                        want = self.captured(ragged, batch, x_old.resize(SHAPE, *target), start)
                        x64 = ut3.UT3BasePointSupercores(p.frame.to_numpy(), p.to_numpy().centers) if use_jit else p
                        np.testing.assert_allclose(self.captured(geom, batch.pack(), point, (x64, frame_masks)), want, rtol=0.05)

    def test_a_fit_from_it(self):
        batch, x_old, target = problem('apply', n_samples=300, ranks=((3, 3, 3), (1, 3, 3, 1)))
        x, masks = ut3.randn(SHAPE, (1, 1, 1), (1, 1, 1, 1))
        x, masks = x.widened(n=3, r=3), masks.widened(n=3, r=3)
        for rank in (2, 3):
            start, _, _ = fitting.augmented_start(ut3.MANIFOLD, batch.pack(), (x, masks), (rank,) * 3, (1, rank, rank, 1))
            (x, masks), stats = optimizers.newton_cg(ut3.MANIFOLD, batch.pack(), ut3.base_point_to_ut3(*start), start_base_point=start,
                                                     max_newton=40, hessian='exact')
        self.assertLess(np.linalg.norm(ut3.to_dense(x, masks) - target.to_dense()), 1e-5)

    def test_what_is_refused(self):
        batch, x_old, _ = problem('apply')
        x, masks = ut3.from_t3(x_old)
        with self.assertRaisesRegex(ValueError, 'do not fit the padded widths'):
            fitting.augmented_start(ut3.MANIFOLD, batch.pack(), (x, masks), (4, 4, 4), (1, 4, 4, 1))
        with self.assertRaisesRegex(ValueError, 'needs a manifold geometry'):
            fitting.augmented_start(ut3.COREWISE, batch.pack(), (x, masks), (3, 3, 3), (1, 3, 3, 1))
        with self.assertRaisesRegex(Exception, 'tied'):
            fitting.augmented_start(ut3.shared(ut3.MANIFOLD, LABELS), batch.pack(), (x, masks), (2, 2, 3), (1, 2, 2, 1))


if __name__ == '__main__':
    unittest.main()
