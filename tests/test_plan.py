# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""The plan of a fit (``Plan``), what a model holds under it, and a batch in chunks (``batch.chunked(size)``).

Three statements. Every query of a fit is run under the plan it was given: each call of ``fit_variables`` in the
optimization layer is reached, and what the engine receives is recorded. What a model holds changes which rows the engine
runs, and no value. And a fit on the chunked batch is the fit on the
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
import t3toolbox.uniform as ut3
from t3toolbox.fitting import ApplyBatch, EntriesBatch, Plan, ProbeBatch

SHAPE, RANKS = (4, 5, 6), ((2, 3, 2), (1, 2, 2, 1))
KINDS, LAYERS = ('probe', 'apply', 'entries'), ('ragged', 'uniform')
SETTINGS = tuple(field.name for field in dc.fields(Plan) if field.name != 'hold')        # the engine's own
MU, NU = 'PWCa,Caib,P~WCi->PWCb', 'Caib,P~WCi,PWKCb->PWKCa'                              # two steps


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


def samples(kind, n, size):
    """``n``, or for entries, which cannot be padded, the next multiple of ``size``: a count that ``chunked(size)`` takes."""
    return -(-n // size) * size if kind == 'entries' else n


def weights_of(kind):
    """A block weight and a full weight, both generic."""
    d = len(SHAPE)
    if kind == 'probe':
        return dict(block_weight=np.random.rand(d, 2) + 0.5, full_weight=[np.random.rand(2, N) + 0.5 for N in SHAPE])
    if kind == 'apply':
        return dict(block_weight=np.random.rand(2) + 0.5, full_weight=np.random.rand(2) + 0.5)
    return dict(block_weight=np.array(0.7), full_weight=np.array(1.3))


MANIFOLD, COREWISE = ({'ragged': getattr(t3m, name), 'uniform': getattr(ut3, name)} for name in ('MANIFOLD', 'COREWISE'))


def on_layer(layer, batch, x):
    """The batch and the point of a fit; a uniform point is the pair ``(x, masks)``."""
    return (batch, x) if layer == 'ragged' else (batch.pack(), ut3.from_t3(x))


def randn_at(geometry, at):
    """A random vector at a frame or a point, which on the uniform layer comes with its masks."""
    return geometry.randn(*at) if isinstance(at, tuple) else geometry.randn(at)


def dense(x):
    return ut3.to_dense(*x) if isinstance(x, tuple) else x.to_dense()


def all_settings():
    """Every setting of a plan away from its default."""
    return Plan(chunk_ndim=1, first_pairs={MU: (1, 2), NU: (0, 1)}, over_orders='loop', sites_at_once=True, compiled=False,
                hold=Plan().hold + ('w_tilde', 'xi_tilde', 'mu_tilde', 'nu_L', 'nu_L_tilde'))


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
    """The calls made inside: ``queries``, the sites that called ``fit_variables``; ``engine``, the settings each call
    of the engine was given; ``wants``, the names each was asked for."""
    queries, engine, wants = [], [], []
    query, call = bfit.fit_variables, sv.sampling_variables

    @functools.wraps(query)
    def fit_variables(frame, batch, want, *args, **kwargs):
        queries.append((sys._getframe(1).f_code.co_name, tuple(want)))
        return query(frame, batch, want, *args, **kwargs)

    @functools.wraps(call)
    def sampling_variables(*args, **kwargs):
        engine.append(tuple(kwargs.get(name, 'not given') for name in SETTINGS))
        wants.append(tuple(inspect.signature(call).bind(*args, **kwargs).arguments['want']))
        return call(*args, **kwargs)
    with mock.patch.object(bfit, 'fit_variables', fit_variables), mock.patch.object(sv, 'sampling_variables', sampling_variables):
        yield queries, engine, wants


class TestEveryQueryRunsUnderThePlan(Case):
    PLAN = Plan(chunk_ndim=7,     # more than any batch has: one call of the engine for each query
                first_pairs={MU: (1, 2)}, over_orders='scan', sites_at_once=True, compiled=False,
                hold=sv.HeldVariables.slots())

    def runs(self, layer, plan):
        """The fits and models that between them make every query, as (name, thunk)."""
        target, x = point(), point()
        batch, x = on_layer(layer, batch_of('probe', 40, target), x)
        val_batch = on_layer(layer, batch_of('probe', 15, target), target)[0]
        old = on_layer(layer, batch_of('probe', 40, target), point(ranks=((1, 1, 1), (1, 1, 1, 1))))[1]
        old = old if layer == 'ragged' else tuple(part.widened(n=3, r=2) for part in old)               # room for RANKS
        rng = np.random.default_rng(0)
        manifold = MANIFOLD[layer]
        newton = lambda **options: optimizers.newton_cg(manifold, batch, x, max_newton=3, plan=plan, **options)

        def model():
            for hessian in ('gauss_newton', 'exact'):
                m = fitting.local_model(manifold, batch, x, hessian=hessian, plan=plan)
                p = randn_at(manifold, m.frame)
                m.residual, m.gradient, m.jacobian(p), m.gn_quadratic(p), m.gn_hessian(p), m.hessian(p), m.quadratic(p)
            m.curvature_hessian(p), m.curvature_quadratic(p)

        def display_of_another_batch():
            other = val_batch.data
            newton(callback=bdisp.make_newton_display(other, other, print_fn=None)[0])

        yield 'newton_cg', lambda: newton(verbose=True, val_batch=val_batch)
        yield 'newton_cg exact', lambda: newton(hessian='exact', verbose=True, val_batch=val_batch)
        yield 'newton_cg switch', lambda: newton(hessian='switch', switch_track='all')
        yield 'the display of another batch', display_of_another_batch
        yield 'gradient_descent', lambda: optimizers.gradient_descent(manifold, batch, x, n_iter=2, plan=plan)
        yield 'mc_sgd', lambda: optimizers.mc_sgd(manifold, batch, x, rng, 10, max_iter=2, check_every=1, plan=plan)
        yield 'adam', lambda: optimizers.adam(COREWISE[layer], batch, x, rng, 10, max_iter=50, plan=plan)
        yield 'local_model', model
        yield 'augmented_start', lambda: fitting.augmented_start(manifold, batch, old, *RANKS, oversampled_passes=1, max_passes=2, plan=plan)
        yield 'point_objective', lambda: bfit.point_objective(
            fitting.backend_geometry(manifold, x), batch.data, fitting.backend_point(x), plan=plan)

    def check_only_a_build_asks_for_more(self, queries, wants):
        """A query whose held variables nobody keeps asks the engine for its own names: nothing is made to be thrown away."""
        self.assertEqual(len(queries), len(wants))              # one call of the engine for each query, in order
        for (site, want), asked in zip(queries, wants):
            own = ('f', 'y_norm_sq') if want == ('f_resolution',) else want
            if site == '_local_model_phases':
                self.assertEqual(asked[:len(own)], own)
                self.assertGreater(len(asked), len(own))
            else:
                self.assertEqual(asked, own, site)

    def test_every_query(self):
        for layer in LAYERS:
            reached = set()
            for name, run in self.runs(layer, self.PLAN):
                with self.subTest(layer=layer, run=name):
                    with recorded() as (queries, engine, wants), contextlib.redirect_stdout(io.StringIO()):
                        run()
                    self.assertGreater(len(engine), 0)
                    self.check_only_a_build_asks_for_more(queries, wants)
                    self.assertEqual(set(engine), {tuple(getattr(self.PLAN, name) for name in SETTINGS)})
                    reached.update(queries)
            with self.subTest(layer=layer):
                self.assertGreater(len(sites()), 15)
                self.assertEqual(set(sites()) - reached, set(), 'a call of fit_variables that no run here reaches')

    def test_no_plan_is_the_default_plan(self):
        for name, run in self.runs('ragged', None):
            with self.subTest(run=name):
                with recorded() as (queries, engine, wants), contextlib.redirect_stdout(io.StringIO()):
                    run()
                self.check_only_a_build_asks_for_more(queries, wants)
                self.assertEqual(set(engine), {(None, (), None, False, True, None)})

    def test_the_plan_is_required_where_it_could_be_dropped(self):
        for function in (bfit.fit_variables, bfit.LocalModel, bfit._local_model_phases, bfit._point_objective_parts):
            with self.subTest(function=function.__name__):
                self.assertIs(inspect.signature(function).parameters['plan'].default, inspect.Parameter.empty)

    def test_a_plan_is_a_value(self):
        self.assertEqual((Plan(chunk_ndim=1), hash(Plan(chunk_ndim=1))), (Plan(chunk_ndim=1), hash(Plan(chunk_ndim=1))))
        self.assertNotEqual(Plan(chunk_ndim=1), Plan())
        one, two = Plan(first_pairs={MU: (1, 2), NU: (0, 1)}), Plan(first_pairs={NU: (0, 1), MU: (1, 2)})
        self.assertEqual((one, hash(one), one.first_pairs), (two, hash(two), two.first_pairs))
        self.assertEqual(Plan(hold=['mu', 'xi']), Plan(hold=('mu', 'xi')))
        for name, value in dict(first_pairs={MU: (0, 1)}, over_orders='loop', sites_at_once=True, compiled=False, hold=()).items():
            self.assertNotEqual(Plan(**{name: value}), Plan())
        with self.assertRaises(dc.FrozenInstanceError):
            Plan().chunk_ndim = 1

    def test_what_is_refused(self):
        for wrong, message in ((dict(hold=('mu', 'mu_tidle')), "hold names 'mu_tidle'"), (dict(hold=('w',)), "hold names 'w'"),
                               (dict(first_pairs={'ab,bc->ac': (0, 1)}), "'ab,bc->ac'")):
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, message):
                Plan(**wrong)


# --------------------------------------------------------------------------------------------------
# What a model holds
# --------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def rows_run():
    """The rows the engine runs inside."""
    rows, run = [], sv._run

    def recording(rule, *args, **kwargs):
        rows.append(rule)
        return run(rule, *args, **kwargs)
    with mock.patch.object(sv, '_run', recording):
        yield rows


class TestWhatAModelHolds(Case):

    def cases(self):
        for kind, layer, geometries in itertools.product(KINDS, LAYERS, (MANIFOLD, COREWISE)):
            geometry = geometries[layer]
            with self.subTest(kind=kind, layer=layer, geometry=type(geometry).__name__):
                batch, x = on_layer(layer, batch_of(kind, 6, point(), **weights_of(kind)), point())
                yield kind, geometries is MANIFOLD, geometry, lambda hessian, **plan: fitting.local_model(geometry, batch, x, hessian=hessian,
                                                                                 plan=Plan(**plan))

    def test_the_values(self):
        """With nothing held, with what an exact product recomputes, and with every name there is."""
        for kind, manifold, geometry, model in self.cases():
            more = Plan().hold + tuple(fitting.recomputed_names(model('exact')))
            for hessian in ('gauss_newton', 'exact'):
                plain = model(hessian)
                p = randn_at(geometry, plain.frame if manifold else plain.base_point)

                def values(m):
                    exact = [m.curvature_quadratic(p), m.curvature_hessian(p).coordinates] if m.is_exact else []
                    return [m.objective_value, m.residual, m.gradient.coordinates, m.jacobian(p), m.gn_hessian(p).coordinates,
                            m.hessian(p).coordinates, m.gn_quadratic(p), m.quadratic(p)] + exact
                expected = values(plain)
                for hold in ((), more, sv.HeldVariables.slots()):
                    for chunk_ndim in (None, 0):
                        with self.subTest(hessian=hessian, hold=len(hold), chunk_ndim=chunk_ndim):
                            self.assert_close(values(model(hessian, hold=hold, chunk_ndim=chunk_ndim)), expected)

    def test_the_default(self):
        """Of the five names, those the build computes anyway: none is computed that nothing reads."""
        for kind, manifold, geometry, model in self.cases():
            for hessian in ('gauss_newton', 'exact'):
                with rows_run() as rows:
                    held = model(hessian).held.keys()
                self.assertEqual(held, ('xi', 'mu', 'nu', 'eta', 'r') if kind == 'probe' else ('xi', 'mu', 'r'))
                with rows_run() as fewest:
                    model(hessian, hold=())
                self.assertEqual({rule.name for rule in rows}, {rule.name for rule in fewest})

    def test_an_exact_product_runs_only_what_depends_on_the_direction(self):
        sweeps = lambda rows: sum(rule.step[0] in ('left', 'right') for rule in rows)
        for kind, manifold, geometry, model in self.cases():
            nu = 'nu_L' if manifold else 'nu'
            expected = {'w_tilde', nu + '_tilde'} | ({'xi_tilde', 'mu_tilde'} if kind == 'probe' else set())
            expected |= {'nu_L'} if kind == 'probe' and manifold else set()
            first = model('exact')
            p = randn_at(geometry, first.frame if manifold else first.base_point)
            for hold in (Plan().hold, ()):
                before = model('exact', hold=hold)
                names = fitting.recomputed_names(before)
                after = model('exact', hold=hold + tuple(names))
                with rows_run() as rows:
                    before.hessian(p)
                with rows_run() as fewer:
                    after.hessian(p)
                with self.subTest(hold=hold):
                    self.assertTrue(all(rule.carries_K for rule in fewer))
                    self.assertEqual({rule.name for rule in fewer}, {rule.name for rule in rows if rule.carries_K})
                    self.assertEqual(fitting.recomputed_names(after), {})
                    if hold:
                        self.assertEqual(set(names), expected)
                        self.assertEqual({rule.name for rule in rows if not rule.carries_K}, expected)
                        dropped = {('probe', True): 3, ('probe', False): 2}.get((kind, manifold), 1)
                        self.assertEqual(sweeps(rows) - sweeps(fewer), dropped)
                    for name, numbers in names.items():
                        self.assertEqual(sum(a.size for a in leaves(after.held[name])), 6 * numbers, name)     # 6 samples

    def test_a_gauss_newton_product_recomputes_nothing(self):
        for kind, manifold, geometry, model in self.cases():
            self.assertEqual(fitting.recomputed_names(model('gauss_newton')), {})
            names = fitting.recomputed_names(model('gauss_newton', hold=()))
            self.assertEqual(set(names), {'xi', 'mu', 'nu', 'eta'} if kind == 'probe' else {'xi', 'mu'})

    def test_with_one_mode(self):
        """On the manifold at ``d = 1`` the curvature term vanishes, and an exact product is a Gauss-Newton one."""
        x = point((4,), ((1,), (1, 1)))
        batch = ProbeBatch((), [np.random.randn(5, 4)], [np.random.randn(5, 4)])
        self.assertEqual(fitting.recomputed_names(fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact')), {})


class TestAllSettingsTogether(Case):

    def test_newton(self):
        for kind, layer, hessian in itertools.product(KINDS, LAYERS, ('exact', 'switch')):
            with self.subTest(kind=kind, layer=layer, hessian=hessian):
                batch, x = on_layer(layer, batch_of(kind, samples(kind, 90, 16), point(), noise=0.05), point())
                run = lambda b, plan: optimizers.newton_cg(MANIFOLD[layer], b, x, hessian=hessian, max_newton=3, plan=plan)
                (x1, one), (x2, two) = run(batch, None), run(batch.chunked(16), all_settings())
                self.assert_close(np.array(two['losses']), np.array(one['losses']), 1e-8)
                self.assert_close(dense(x2), dense(x1), 1e-8)


# --------------------------------------------------------------------------------------------------
# A batch in chunks
# --------------------------------------------------------------------------------------------------
class TestChunked(Case):

    def test_the_samples_and_the_weights(self):
        """Flattened, the first ``n`` samples are the batch's; the rest are zero, sample and data. The weights are the batch's."""
        for kind, layer in itertools.product(KINDS, LAYERS):
            batch, _ = on_layer(layer, batch_of(kind, 11, point(), **weights_of(kind)), point())
            for size, W in ((4, (3, 4)), (1, (11, 1)), (11, (1, 11)), (16, (1, 16))):
                pad = W[0] * W[1] - 11
                if pad and kind == 'entries':
                    continue
                with self.subTest(kind=kind, layer=layer, size=size):
                    chunks = batch.chunked(size)
                    self.assertIs(type(chunks), type(batch))
                    self.assertEqual((chunks.validate()['W'], chunks.n_measurements), (W, W[0] * W[1]))
                    self.assert_close((chunks.block_weight, chunks.full_weight), (batch.block_weight, batch.full_weight), 0.0)
                    back = chunks.take(np.arange(11))
                    self.assert_close((back.sample, back.y), (batch.sample, batch.y), 0.0)
                    if pad:
                        tail = chunks.take(np.arange(11, 11 + pad))
                        self.assertTrue(all(np.all(a == 0) for a in leaves((tail.sample, tail.y))))

    def test_a_batch_with_no_zero_sample(self):
        """Entries, and probes of a tensor with one mode: a size that does not divide the number of samples is refused, with the
        reason; one that does gives the plain fit."""
        x = point((4,), ((1,), (1, 1)))
        one_mode = ProbeBatch((), [np.random.randn(6, 4)], [np.random.randn(6, 4)])
        for batch, x, why in ((batch_of('entries', 6, point()), point(), 'an entries index cannot be zero'),
                              (one_mode, x, 'one mode does not depend on the sample')):
            for layer in LAYERS:
                b, u = on_layer(layer, batch, x)
                with self.subTest(kind=batch.kind, layer=layer):
                    with self.assertRaisesRegex(ValueError, 'chunked: 6 samples do not divide into chunks of 4.*' + why):
                        b.chunked(4)
                    flat, chunked = (fitting.local_model(MANIFOLD[layer], c, u, plan=Plan(chunk_ndim=1)) for c in (b, b.chunked(3)))
                    self.assert_close((chunked.objective_value, chunked.gradient.coordinates),
                                      (flat.objective_value, flat.gradient.coordinates))

    def test_packing_and_chunking_commute(self):
        for kind in KINDS:
            batch = batch_of(kind, samples(kind, 11, 4), point())
            one, two = batch.pack().chunked(4), batch.chunked(4).pack()
            with self.subTest(kind=kind):
                self.assert_close((one.sample, one.y), (two.sample, two.y), 0.0)
                x = ut3.from_t3(point())
                f = [fitting.local_model(ut3.MANIFOLD, b, x).objective_value for b in (one, two)]
                self.assertAlmostEqual(*map(float, f), delta=1e-12 * float(f[0]))

    def test_a_stack_of_several_axes_is_flattened(self):
        batch = batch_of('apply', 12, point())
        grid = ApplyBatch((1,), [w.reshape(2, 3, 4, -1) for w in batch.sample], batch.y.reshape(2, 3, 4))
        for size in (5, 6):
            got, want = grid.chunked(size), batch.chunked(size)
            self.assert_close((got.sample, got.y), (want.sample, want.y), 0.0)

    def test_a_batch_with_no_data(self):
        for kind, layer in itertools.product(('probe', 'apply'), LAYERS):
            batch, _ = on_layer(layer, batch_of(kind, 11, point()), point())
            with self.subTest(kind=kind, layer=layer):
                got = dc.replace(batch, y=None).chunked(4)
                self.assertIsNone(got.y)
                self.assert_close(got.sample, batch.chunked(4).sample, 0.0)

    def test_size_is_at_least_one(self):
        for size in (0, -2):
            with self.assertRaisesRegex(ValueError, 'at least 1'):
                batch_of('apply', 5, point()).chunked(size)


class TestTheFitOnTheChunkedBatch(Case):

    def test_the_model(self):
        """The objective, the gradient, both Hessian products and the quadratic forms; and what keeps the samples, whose
        first ``n`` are the flat batch's."""
        for kind, layer, geometries, weighted in itertools.product(KINDS, LAYERS, (MANIFOLD, COREWISE), (False, True)):
            geometry = geometries[layer]
            batch, x = on_layer(layer, batch_of(kind, samples(kind, 11, 4), point(), **(weights_of(kind) if weighted else {})), point())
            flat = fitting.local_model(geometry, batch, x, hessian='exact')
            p = randn_at(geometry, flat.frame if geometries is MANIFOLD else x)
            for plan in (Plan(chunk_ndim=1), Plan(chunk_ndim=0), None):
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
                            self.assert_close(np.take(a, range(batch.n_measurements), axis=w), b)

    def test_newton_steps(self):
        for kind, layer, hessian in itertools.product(KINDS, LAYERS, ('gauss_newton', 'exact')):
            with self.subTest(kind=kind, layer=layer, hessian=hessian):
                batch, x = on_layer(layer, batch_of(kind, samples(kind, 90, 16), point(), noise=0.05), point())
                run = lambda b, **kw: optimizers.newton_cg(MANIFOLD[layer], b, x, hessian=hessian, max_newton=3, **kw)
                (x1, one), (x2, two) = run(batch), run(batch.chunked(16), plan=Plan(chunk_ndim=1))
                self.assert_close(np.array(two['losses']), np.array(one['losses']), 1e-8)
                self.assert_close(dense(x2), dense(x1), 1e-8)

    def test_a_stack_of_points(self):
        """The padding of ``y`` has its stack axes, whether ``y`` is one per point or shared."""
        for kind, shared in itertools.product(KINDS, (False, True)):
            with self.subTest(kind=kind, shared=shared):
                x, target = point(stack=(2,)), point(stack=(2,))
                batch = batch_of(kind, samples(kind, 7, 3), target)
                if shared:
                    cut = lambda a: a[..., :1, :] if kind == 'probe' else a[..., :1]
                    batch = dc.replace(batch, y=[cut(a) for a in batch.y] if kind == 'probe' else cut(batch.y))
                f, g = ([m.objective_value, m.gradient.coordinates] for m in (
                    fitting.local_model(t3m.MANIFOLD, batch, x),
                    fitting.local_model(t3m.MANIFOLD, batch.chunked(3), x, plan=Plan(chunk_ndim=1))))
                self.assert_close(g, f)

    def test_a_draw_is_unbiased(self):
        """The mean of ``gamma f(drawn)`` over all the draws of one sample, padding included, is ``f`` of the batch."""
        for kind in KINDS:
            batch, x = batch_of(kind, samples(kind, 11, 4), point()), point()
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
                                     check_every=20, plan=Plan(chunk_ndim=1))
        self.assertLess(stats['losses'][-1], stats['losses'][0])


if __name__ == '__main__':
    unittest.main()
