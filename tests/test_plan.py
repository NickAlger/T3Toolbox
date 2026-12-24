# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The plan of a fit (``Plan``), and a batch in chunks (``batch.chunked(size)``).

Two statements. Every query of a fit is run under the plan it was given: each call of ``fit_variables`` in the
optimization layer is reached, and what the engine receives is recorded. And a fit on the chunked batch is the fit on the
batch: the same objective, derivatives and Newton steps to rounding, whatever the plan, with the padding contributing
nothing. The flat batch under the default plan does not use the code under test. numpy; under jax, ``tests/test_dispatch.py``.
"""
import ast
import contextlib
import dataclasses as dc
import functools
import inspect
import io
import itertools
import sys
import unittest
from unittest import mock

import numpy as np

import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.optimizer_display as bdisp
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.uniform_fitting as ufit
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
from t3toolbox.fitting import ApplyBatch, EntriesBatch, Plan, ProbeBatch

SHAPE, RANKS = (4, 5, 6), ((2, 3, 2), (1, 2, 2, 1))
KINDS, LAYERS = ('probe', 'apply', 'entries'), ('ragged', 'uniform')


def point(shape=SHAPE, ranks=RANKS, stack=()):
    return t3.TuckerTensorTrain.randn(shape, *ranks, stack_shape=stack)


def batch_of(kind, n, x, noise=0.3, **weights):
    """``n`` measurements of ``x`` with noise, along lines for probe and apply; weights as the batch's."""
    noisy = lambda z: z + noise * np.random.randn(*z.shape)
    if kind == 'entries':
        index = tuple(np.random.randint(0, N, n) for N in x.shape)
        return EntriesBatch(index, noisy(x.entries(index)), **weights)
    line = fitting.affine_jet(*([np.random.randn(n, N) for N in x.shape] for _ in range(2)))
    if kind == 'apply':
        return ApplyBatch((1,), line, noisy(x.apply(line, (1,))), **weights)
    return ProbeBatch((1,), line, [noisy(z) for z in x.probe(line, (1,))], **weights)


def weights_of(kind, n):
    """A block weight and a full weight per sample, both generic."""
    d = len(SHAPE)
    if kind == 'probe':
        return dict(block_weight=np.random.rand(d, 2) + 0.5, full_weight=[np.random.rand(2, n, N) + 0.5 for N in SHAPE])
    if kind == 'apply':
        return dict(block_weight=np.random.rand(2) + 0.5, full_weight=np.random.rand(2, n) + 0.5)
    return dict(block_weight=np.array(0.7), full_weight=np.random.rand(n) + 0.5)


def on_layer(layer, batch, x):
    return (batch, x) if layer == 'ragged' else (batch.pack(), ut3.UniformTuckerTensorTrain.from_t3(x))


def leaves(tree):
    if isinstance(tree, (tuple, list)):
        return [a for item in tree for a in leaves(item)]
    return [np.asarray(getattr(tree, 'array', tree))]


class Case(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def assert_close(self, got, want, rtol=1e-11):
        got, want = leaves(got), leaves(want)
        self.assertEqual([a.shape for a in got], [a.shape for a in want])
        for a, b in zip(got, want):
            self.assertLessEqual(np.linalg.norm(a - b), rtol * max(np.linalg.norm(b), 1e-3))


# --------------------------------------------------------------------------------------------------
# Every query runs under the plan
# --------------------------------------------------------------------------------------------------
def sites():
    """Every call of ``fit_variables`` in the optimization layer, as (the function that holds it, its want)."""
    found = []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call) and getattr(child.func, 'attr', getattr(child.func, 'id', '')) == 'fit_variables':
                found.append((function, ast.literal_eval(child.args[2])))
            visit(child, child.name if isinstance(child, ast.FunctionDef) else function)
    for module in (bfit, bopt, bdisp):
        visit(ast.parse(inspect.getsource(module)), None)
    return found


@contextlib.contextmanager
def recorded():
    """The calls made inside: ``queries``, the sites that called ``fit_variables``; ``engine``, the ``at_once`` of each call
    of the engine."""
    queries, engine = [], []
    query, call = bfit.fit_variables, sv.sampling_variables

    @functools.wraps(query)
    def fit_variables(frame, batch, want, *args, **kwargs):
        queries.append((sys._getframe(1).f_code.co_name, tuple(want)))
        return query(frame, batch, want, *args, **kwargs)

    @functools.wraps(call)
    def sampling_variables(*args, **kwargs):
        engine.append(kwargs.get('at_once', 'not given'))
        return call(*args, **kwargs)
    with mock.patch.object(bfit, 'fit_variables', fit_variables), mock.patch.object(sv, 'sampling_variables', sampling_variables):
        yield queries, engine


class TestEveryQueryRunsUnderThePlan(Case):
    PLAN = Plan(at_once=7)       # more than any batch has: one call of the engine for each query

    def runs(self, layer, plan):
        """The fits and models that between them make every query, as (name, thunk)."""
        target, x = point(), point()
        batch, x = on_layer(layer, batch_of('probe', 40, target), x)
        val_batch = on_layer(layer, batch_of('probe', 15, target), target)[0]
        old = on_layer(layer, batch_of('probe', 40, target), point(ranks=((1, 1, 1), (1, 1, 1, 1))))[1]
        rng = np.random.default_rng(0)
        newton = lambda **options: optimizers.newton_cg(t3m.MANIFOLD, batch, x, max_newton=3, plan=plan, **options)

        def model():
            for hessian in ('gauss_newton', 'exact'):
                m = fitting.local_model(t3m.MANIFOLD, batch, x, hessian=hessian, plan=plan)
                p = t3m.MANIFOLD.randn(m.frame)
                m.residual, m.gradient, m.jacobian(p), m.gn_quadratic(p), m.gn_hessian(p), m.hessian(p), m.quadratic(p)
            m.curvature_hessian(p), m.curvature_quadratic(p)

        def display_of_another_batch():
            other = val_batch.data
            newton(callback=bdisp.make_newton_display(other, other, print_fn=None)[0])

        yield 'newton_cg', lambda: newton(verbose=True, val_batch=val_batch)
        yield 'newton_cg exact', lambda: newton(hessian='exact', verbose=True, val_batch=val_batch)
        yield 'newton_cg switch', lambda: newton(hessian='switch', switch_track='all')
        yield 'the display of another batch', display_of_another_batch
        yield 'gradient_descent', lambda: optimizers.gradient_descent(t3m.MANIFOLD, batch, x, n_iter=2, plan=plan)
        yield 'mc_sgd', lambda: optimizers.mc_sgd(t3m.MANIFOLD, batch, x, rng, 10, max_iter=2, check_every=1, plan=plan)
        yield 'adam', lambda: optimizers.adam(t3m.COREWISE, batch, x, rng, 10, max_iter=50, plan=plan)
        yield 'local_model', model
        yield 'augmented_start', lambda: fitting.augmented_start(t3m.MANIFOLD, batch, old, *RANKS, max_passes=2, plan=plan)
        yield 'point_objective', lambda: bfit.point_objective(
            fitting.backend_geometry(t3m.MANIFOLD, x), batch.data, x.data[:2], plan=plan)

    def test_every_query(self):
        for layer in LAYERS:
            reached = set()
            for name, run in self.runs(layer, self.PLAN):
                with self.subTest(layer=layer, run=name):
                    with recorded() as (queries, engine), contextlib.redirect_stdout(io.StringIO()):
                        run()
                    self.assertGreater(len(engine), 0)
                    self.assertEqual(set(engine), {self.PLAN.at_once})
                    reached.update(queries)
            with self.subTest(layer=layer):
                self.assertGreater(len(sites()), 15)
                self.assertEqual(set(sites()) - reached, set(), 'a call of fit_variables that no run here reaches')

    def test_no_plan_is_the_default_plan(self):
        for name, run in self.runs('ragged', None):
            with self.subTest(run=name):
                with recorded() as (_, engine), contextlib.redirect_stdout(io.StringIO()):
                    run()
                self.assertEqual(set(engine), {None})

    def test_the_plan_is_required_where_it_could_be_dropped(self):
        for function in (bfit.fit_variables, bfit.LocalModel, bfit._local_model_phases, bfit._point_objective_parts):
            with self.subTest(function=function.__name__):
                self.assertIs(inspect.signature(function).parameters['plan'].default, inspect.Parameter.empty)

    def test_a_plan_is_a_value(self):
        self.assertEqual((Plan(at_once=1), hash(Plan(at_once=1))), (Plan(at_once=1), hash(Plan(at_once=1))))
        self.assertNotEqual(Plan(at_once=1), Plan())
        with self.assertRaises(dc.FrozenInstanceError):
            Plan().at_once = 1


# --------------------------------------------------------------------------------------------------
# A batch in chunks
# --------------------------------------------------------------------------------------------------
class TestChunked(Case):

    def test_the_samples_and_the_weight(self):
        """Flattened, the first ``n`` samples are the batch's; the rest have a valid sample and full weight zero."""
        for kind, layer, weighted in itertools.product(KINDS, LAYERS, (False, True)):
            batch, _ = on_layer(layer, batch_of(kind, 11, point(), **(weights_of(kind, 11) if weighted else {})), point())
            for size, W in ((4, (3, 4)), (1, (11, 1)), (11, (1, 11)), (16, (1, 16))):
                with self.subTest(kind=kind, layer=layer, weighted=weighted, size=size):
                    chunks = batch.chunked(size)
                    self.assertIs(type(chunks), type(batch))
                    self.assertEqual((chunks.validate()['W'], chunks.n_measurements), (W, W[0] * W[1]))
                    self.assertIs(chunks.block_weight, batch.block_weight)
                    pad = W[0] * W[1] - 11
                    self.assertEqual(chunks.full_weight is None, not weighted and not pad)
                    back = chunks.take(np.arange(11))
                    self.assert_close((back.sample, back.y), (batch.sample, batch.y), 0.0)
                    if pad:
                        ones = [np.ones_like(a) for a in leaves(batch.y)]
                        self.assert_close(leaves(back.full_weight), leaves(batch.full_weight) if weighted else ones, 0.0)
                        tail = chunks.take(np.arange(11, 11 + pad))
                        self.assertTrue(all(np.all(a == 0) for a in leaves(tail.full_weight)))
                        self.assert_close(tail.sample, batch.take(np.full(pad, 10)).sample, 0.0)

    def test_a_weight_constant_over_the_samples(self):
        batch = batch_of('probe', 6, point(), full_weight=[np.random.rand(2, 1, N) for N in SHAPE])
        self.assertEqual([a.shape for a in batch.chunked(3).full_weight], [(2, 1, 1, N) for N in SHAPE])
        padded = batch.chunked(4)
        self.assert_close(padded.take(np.arange(6)).full_weight,
                          [np.broadcast_to(a, (2, 6, a.shape[-1])) for a in batch.full_weight], 0.0)

    def test_the_new_weight_is_a_view_on_numpy(self):
        """The memory the docstring claims: a number for each sample, however large ``y`` is."""
        for layer in LAYERS:
            chunks = on_layer(layer, batch_of('probe', 11, point()), point())[0].chunked(4)
            for weight in leaves(chunks.data.full_weight):
                with self.subTest(layer=layer):
                    self.assertEqual(sum(stride != 0 for stride in weight.strides), 2)     # only along W = (3, 4)

    def test_packing_and_chunking_commute(self):
        for kind in KINDS:
            batch = batch_of(kind, 11, point())
            one, two = batch.pack().chunked(4), batch.chunked(4).pack()
            with self.subTest(kind=kind):
                self.assert_close((one.sample, one.y), (two.sample, two.y), 0.0)
                x = ut3.UniformTuckerTensorTrain.from_t3(point())
                f = [fitting.local_model(t3m.MANIFOLD, b, x).objective_value for b in (one, two)]
                self.assertAlmostEqual(*map(float, f), delta=1e-12 * float(f[0]))

    def test_a_stack_of_several_axes_is_flattened(self):
        batch = batch_of('apply', 12, point())
        grid = ApplyBatch((1,), [w.reshape(2, 3, 4, -1) for w in batch.sample], batch.y.reshape(2, 3, 4),
                          full_weight=np.random.rand(2, 1, 4))
        flat = dc.replace(batch, full_weight=np.broadcast_to(grid.full_weight, (2, 3, 4)).reshape(2, 12))
        for size in (5, 6):
            got, want = grid.chunked(size), flat.chunked(size)
            self.assert_close((got.sample, got.y, got.full_weight), (want.sample, want.y, want.full_weight), 0.0)

    def test_a_batch_with_no_data(self):
        for kind, layer in itertools.product(KINDS, LAYERS):
            batch, _ = on_layer(layer, batch_of(kind, 11, point()), point())
            with self.subTest(kind=kind, layer=layer):
                got = leaves(dc.replace(batch, y=None).chunked(4).full_weight)
                self.assert_close(got, leaves(batch.chunked(4).full_weight), 0.0)

    def test_size_is_at_least_one(self):
        for size in (0, -2):
            with self.assertRaisesRegex(ValueError, 'at least 1'):
                batch_of('apply', 5, point()).chunked(size)


class TestTheFitOnTheChunkedBatch(Case):

    def test_the_model(self):
        """The objective, the gradient, both Hessian products and the quadratic forms; and what keeps the samples, whose
        first ``n`` are the flat batch's."""
        for kind, layer, geometry, weighted in itertools.product(KINDS, LAYERS, (t3m.MANIFOLD, t3m.COREWISE), (False, True)):
            batch, x = on_layer(layer, batch_of(kind, 11, point(), **(weights_of(kind, 11) if weighted else {})), point())
            flat = fitting.local_model(geometry, batch, x, hessian='exact')
            p = geometry.randn(flat.frame if geometry is t3m.MANIFOLD else x)
            for plan in (Plan(at_once=1), Plan(at_once=0), None):
                with self.subTest(kind=kind, layer=layer, geometry=type(geometry).__name__, weighted=weighted, plan=repr(plan)):
                    model = fitting.local_model(geometry, batch.chunked(4), x, hessian='exact', plan=plan)
                    values = lambda m: (m.objective_value, m.gn_quadratic(p), m.curvature_quadratic(p), m.quadratic(p))
                    covectors = lambda m: [c.coordinates for c in (m.gradient, m.gn_hessian(p), m.hessian(p))]
                    self.assert_close(values(model), values(flat))
                    self.assert_close(covectors(model), covectors(flat))
                    jets, packed = len(batch.order), layer == 'uniform' and kind == 'probe'
                    for name in ('residual', 'jacobian'):
                        got, want = ((m.residual if name == 'residual' else m.jacobian(p)) for m in (model, flat))
                        for a, b in zip(leaves(got), leaves(want)):
                            w = jets + packed                                   # where W = (3, 4) begins
                            self.assertEqual(a.shape[w:w + 2], (3, 4))
                            a = a.reshape(a.shape[:w] + (12,) + a.shape[w + 2:])
                            self.assert_close(np.take(a, range(11), axis=w), b)

    def test_newton_steps(self):
        for kind, layer, hessian in itertools.product(KINDS, LAYERS, ('gauss_newton', 'exact')):
            with self.subTest(kind=kind, layer=layer, hessian=hessian):
                batch, x = on_layer(layer, batch_of(kind, 90, point(), noise=0.05), point())
                run = lambda b, **kw: optimizers.newton_cg(t3m.MANIFOLD, b, x, hessian=hessian, max_newton=3, **kw)
                (x1, one), (x2, two) = run(batch), run(batch.chunked(16), plan=Plan(at_once=1))
                self.assert_close(np.array(two['losses']), np.array(one['losses']), 1e-8)
                self.assert_close(x2.to_dense(), x1.to_dense(), 1e-8)

    def test_a_stack_of_points(self):
        """The new weight has an axis of 1 for each stack axis of ``y``, whether ``y`` is one per point or shared."""
        for kind, shared in itertools.product(KINDS, (False, True)):
            with self.subTest(kind=kind, shared=shared):
                x, target = point(stack=(2,)), point(stack=(2,))
                batch = batch_of(kind, 7, target)
                if shared:
                    cut = lambda a: a[..., :1, :] if kind == 'probe' else a[..., :1]
                    batch = dc.replace(batch, y=[cut(a) for a in batch.y] if kind == 'probe' else cut(batch.y))
                f, g = ([m.objective_value, m.gradient.coordinates] for m in (
                    fitting.local_model(t3m.MANIFOLD, batch, x),
                    fitting.local_model(t3m.MANIFOLD, batch.chunked(3), x, plan=Plan(at_once=1))))
                self.assert_close(g, f)

    def test_the_padding_is_inert_with_one_mode(self):
        """At ``d = 1`` the probe is the tensor itself, whatever the sample, so a zero sample would still count."""
        x, target = (point((4,), ((1,), (1, 1))) for _ in range(2))
        for layer in LAYERS:
            batch, u = on_layer(layer, ProbeBatch((), [np.random.randn(5, 4)], [np.random.randn(5, 4)]), x)
            flat, chunked = (fitting.local_model(t3m.MANIFOLD, b, u) for b in (batch, batch.chunked(4)))
            self.assert_close((chunked.objective_value, chunked.gradient.coordinates),
                              (flat.objective_value, flat.gradient.coordinates))

    def test_a_draw_is_unbiased(self):
        """The mean of ``gamma f(drawn)`` over all the draws of one sample, padding included, is ``f`` of the batch."""
        for kind in KINDS:
            batch, x = batch_of(kind, 11, point()), point()
            chunks, geom = batch.chunked(4), fitting.backend_geometry(t3m.MANIFOLD, x)
            f = lambda b: float(bfit.point_objective(geom, b.data, x.data))
            n = chunks.n_measurements
            with self.subTest(kind=kind):
                mean = np.mean([n * f(chunks.take(np.array([i]))) for i in range(n)])
                self.assertAlmostEqual(mean, f(batch), delta=1e-12 * mean)
                _, gamma = bfit.flat_draw(chunks.data, 6)(np.random.default_rng(0))
                self.assertEqual(gamma, 12 / 6)

    def test_a_stochastic_fit_on_a_chunked_batch(self):
        batch, x = batch_of('probe', 50, point(), noise=0.0), point()
        _, stats = optimizers.mc_sgd(t3m.MANIFOLD, batch.chunked(16), x, np.random.default_rng(0), 20, max_iter=60,
                                     check_every=20, plan=Plan(at_once=1))
        self.assertLess(stats['losses'][-1], stats['losses'][0])


if __name__ == '__main__':
    unittest.main()
