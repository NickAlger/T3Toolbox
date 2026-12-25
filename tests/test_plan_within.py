# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""A plan within a memory budget (``fitting.plan_within``).

Three parts. What it predicts, against the memory a fit takes: numpy's own count of its allocations (``tracemalloc``)
while the optimizer runs, and the sizes of the arrays a model holds. And what it chooses, given what the queries take: the
measurement is replaced by simple lines, so that the choice is arithmetic, and is compared with a search over all choices. And what the prediction
rests on: a fit has one model in memory at a time.
numpy; on jax, against XLA's figures, ``tests/test_dispatch.py``.
"""
import contextlib
import gc
import io
import math
import os
import re
import tracemalloc
import unittest
import weakref
from unittest import mock

import numpy as np

import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
from t3toolbox.backend.base.common import jax_available
from t3toolbox.backend.optimization.regularization import IdentityRegularizer
from t3toolbox.fitting import Plan

import test_plan as tp

INF = float('inf')


def bytes_of(*trees):
    """The bytes of the arrays, one by one."""
    return sum(a.nbytes for a in tp.leaves(trees) if a.dtype != object)


def bytes_of_batch(batch):
    return bytes_of(*(getattr(batch, name) for name in ('sample', 'y', 'block_weight', 'full_weight')
                      if getattr(batch, name) is not None))


def bytes_held(model):
    return bytes_of(*(model.held[name] for name in model.held.keys()))


def peak_of(run):
    """The most memory allocated at once while ``run()`` runs."""
    gc.collect()
    tracemalloc.start()
    try:
        run()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


class TestThePrediction(tp.Case):
    """On numpy, for the plan and the chunk size returned."""

    def check(self, kind, layer, hessian, times_the_batch=None):
        n = tp.samples(kind, 20000, 16384)
        batch, x = tp.on_layer(layer, tp.batch_of(kind, n, tp.point(), **tp.weights_of(kind)), tp.point())
        holds = times_the_batch is None                              # the memory binds, or only the cap on the working memory
        memory, enough = (1e9, 5e6) if holds else (times_the_batch * bytes_of_batch(batch), None)
        plan, B, account = fitting.plan_within(t3m.MANIFOLD, batch, x, memory, hessian=hessian, enough=enough)
        self.assertLessEqual(account['total'], memory)
        self.assertIsNotNone(B)
        self.assertEqual((plan.chunk_ndim, plan.hold), (1, Plan().hold if holds else ()))
        chunks = batch.chunked(B)
        self.assertEqual(account['batch'], bytes_of_batch(chunks))
        self.assertEqual(account['held'], bytes_held(fitting.local_model(t3m.MANIFOLD, chunks, x, hessian=hessian, plan=plan)))
        peak = account['batch'] + peak_of(lambda: optimizers.newton_cg(t3m.MANIFOLD, chunks, x, max_newton=3, cg_maxiter=2,
                                                                       hessian=hessian, plan=plan))
        self.assertLess(abs(account['total'] - peak), 0.15 * peak, (account, peak))

    @unittest.skipIf(os.environ.get('T3TOOLBOX_TYPE_TEST_MODE'),
                     "the type-test mode records every call's types, and that takes memory of its own")
    def test_against_the_peak_of_a_fit(self):
        """A model is freed before the next is built: where the hold list is kept, counting it twice would be outside the
        tolerance."""
        for kind, layer, *case in (('probe', 'ragged', 'gauss_newton', 3), ('apply', 'uniform', 'exact'),
                                   ('entries', 'ragged', 'exact'), ('entries', 'uniform', 'gauss_newton', 9)):
            with self.subTest(kind=kind, layer=layer):
                self.check(kind, layer, *case)

    def test_the_fit_is_the_plain_fit(self):
        batch, x = tp.batch_of('apply', 500, tp.point()), tp.point()
        start = Plan(first_pairs={tp.MU: (1, 2)}, sites_at_once=True)
        regularizer = IdentityRegularizer(1e-3)
        plan, B, _ = fitting.plan_within(t3m.MANIFOLD, batch, x, 1e9, regularizer, 'switch', start, enough=4e5)
        self.assertEqual((plan.first_pairs, plan.sites_at_once), (start.first_pairs, True))
        self.assertLess(B, 500)
        fit = lambda batch, **kw: optimizers.newton_cg(t3m.MANIFOLD, batch, x, regularizer=regularizer, max_newton=2, **kw)[0].to_dense()
        self.assert_close(fit(batch.chunked(B), plan=plan), fit(batch), rtol=1e-9)


def models_alive(run):
    """How many of the models built before are still in memory, by the arrays they hold, at the start of each build of ``run()``;
    and its value. Nothing is garbage collected here: a model must go when the last name for it does."""
    build, held, counts = bfit._local_model_phases, [], []

    def counted(*args, **kwargs):
        counts.append(sum(any(ref() is not None for ref in refs) for refs in held))
        model = build(*args, **kwargs)
        held.append([weakref.ref(a) for a in tp.leaves([model.held[name] for name in model.held.keys()])])
        return model
    with mock.patch.object(bfit, '_local_model_phases', counted):
        value = run()
    return counts, value


class TestOneModelAtATime(tp.Case):

    def check(self, batch, x, optimizer=optimizers.newton_cg, **options):
        fit = lambda **more: optimizer(t3m.MANIFOLD, batch, x, **options, **more)
        counts, (got, stats) = models_alive(fit)
        self.assertGreater(len(counts), 2)
        self.assertEqual(counts, [0] * len(counts))
        return counts, got, stats

    def test_newton_cg(self):
        """The three Hessian modes, with the display and the clock. A callback that keeps its models does keep them, so the count
        sees a model that is alive; and the fit is the same."""
        for kind, layer, options in (('probe', 'ragged', dict(hessian='gauss_newton', verbose=True)),
                                     ('apply', 'uniform', dict(hessian='exact', timing=True)),
                                     ('entries', 'ragged', dict(hessian='exact', tr_radius0=1e3, verbose=True)),
                                     ('probe', 'uniform', dict(hessian='switch', switch_k=1))):
            with self.subTest(kind=kind, layer=layer, **options), contextlib.redirect_stdout(io.StringIO()):
                batch, x = tp.on_layer(layer, tp.batch_of(kind, 200, tp.point()), tp.point())
                counts, got, stats = self.check(batch, x, max_newton=8, **options)
                infos = []
                options.pop('verbose', None)
                kept, (again, stats_again) = models_alive(
                    lambda: optimizers.newton_cg(t3m.MANIFOLD, batch, x, max_newton=8, callback=infos.append, **options))
                self.assertEqual(kept, list(range(len(counts))))
                self.assertEqual(stats['losses'], stats_again['losses'])
                np.testing.assert_array_equal(got.to_dense(), again.to_dense())
                if 'tr_radius0' in options:                           # a rejected step keeps its model for the next row
                    self.assertGreater(stats['newton_steps'], stats['newton_accepted'])

    def test_gradient_descent(self):
        self.check(tp.batch_of('apply', 200, tp.point()), tp.point(), optimizers.gradient_descent, n_iter=4)


class TestTheChoice(tp.Case):
    """With the working memory given as lines in ``B``: (fixed, per sample) for each query."""
    N = 1000
    HELD = 50.0                                                       # bytes per sample
    LINES = {True: {'build': (100, 40.0), 'gradient': (90, 50.0), 'product': (500, 60.0)},     # with the hold list
             False: {'build': (100, 40.0), 'gradient': (90, 55.0), 'product': (700, 80.0)}}    # without

    def setUp(self):
        super().setUp()
        self.batch, self.x = tp.batch_of('apply', self.N, tp.point()), tp.point()
        self.plans = []

        def lines(geom, batch, x_cores, regularizer, hessian, plan, use_jax):
            self.plans.append(plan)
            line = lambda fixed, slope: lambda B: math.ceil(fixed + slope * B)
            return self.HELD * bool(plan.hold), {k: line(*v) for k, v in self.LINES[bool(plan.hold)].items()}
        patch = mock.patch.object(bfit, '_memory_lines', lines)
        patch.start()
        self.addCleanup(patch.stop)

    def choose(self, memory, **options):
        return fitting.plan_within(t3m.MANIFOLD, self.batch, self.x, memory, **options)

    def total(self, B, hold):
        """The memory of a fit, written out."""
        batch = self.batch if B is None else self.batch.chunked(B)
        samples, chunk_size = batch.n_measurements, self.N if B is None else B
        query = {k: fixed + slope * chunk_size for k, (fixed, slope) in self.LINES[hold].items()}
        held = self.HELD * samples * hold
        return bytes_of(batch.sample, batch.y) + held + max(query.values())

    def test_against_a_search(self):
        """The largest chunk that fits with either list, with the hold list where it fits; so more memory, no smaller a chunk."""
        choices = [(B, hold) for B in [None] + [2 ** k for k in range(9, 3, -1)] for hold in (True, False)]
        last, seen = 0, set()
        for memory in np.linspace(min(self.total(*c) for c in choices) + 1, 1.05 * self.total(None, True), 60):
            want = next(c for c in choices if self.total(*c) <= memory)
            plan, B, account = self.choose(memory)
            self.assertEqual((B, bool(plan.hold)), want)
            self.assertLessEqual(abs(account['total'] - self.total(*want)), 2)
            self.assertEqual(account['hold_given_up'], not plan.hold)
            self.assertEqual(plan, Plan(chunk_ndim=None if B is None else 1, hold=plan.hold))
            self.assertGreaterEqual(self.N if B is None else B, last)
            last = self.N if B is None else B
            seen.add(want)
        self.assertGreater(len(seen), 5)

    def test_all_the_memory(self):
        start = Plan(chunk_ndim=1, over_orders='loop', hold=('xi', 'mu'))
        plan, B, account = self.choose(INF, plan=start)
        self.assertEqual((plan, B, account['hold_given_up']), (Plan(over_orders='loop', hold=('xi', 'mu')), None, 0))
        self.assertEqual(self.plans, [Plan(chunk_ndim=1, over_orders='loop', hold=('xi', 'mu'))])     # measured under its settings, once

    def test_enough(self):
        self.assertEqual(self.choose(INF, enough=500 + 60 * 256)[1], 256)
        self.assertEqual(self.choose(INF, enough=500 + 60 * 256 - 1)[1], 128)
        self.assertEqual(self.choose(INF, enough=0)[1], 16)                  # the smallest it returns, on numpy
        self.assertEqual(self.choose(INF, enough=None)[1], None)

    def test_too_little_memory(self):
        batch, least = bytes_of(self.batch.sample, self.batch.y), self.total(16, False)
        with self.assertRaises(ValueError) as caught:
            self.choose(1000)
        numbers = [int(a.replace(',', '')) for a in re.findall(r'\d[\d,]*\d|\d', str(caught.exception))]
        padding = least - (700 + 80 * 16) - batch                    # 1000 samples in chunks of 16: 8 more
        self.assertEqual(numbers, [1000, batch, 16, least, 16, padding, 16])
        with self.assertRaisesRegex(ValueError, 'plan_within: hessian must be'):
            self.choose(INF, hessian='newton')

    def test_only_the_padding_does_not_fit(self):
        """An odd number of samples, and a budget with room for the smallest plan but for the padded samples: refused, with no chunk of
        one sample; and with no padding it fits."""
        def alone():
            return bytes_of(self.batch.sample, self.batch.y)
        self.batch = tp.batch_of('apply', 1001, self.x)
        query = 700 + 80 * 16
        padding = self.total(16, False) - query - alone()             # 7 samples
        self.assertEqual(padding, 7 * alone() / 1001)
        memory = int(alone() + query + padding // 2)
        self.assertLess(self.total(1, False), memory)                 # B = 1 would fit
        with self.assertRaises(ValueError) as caught:
            self.choose(memory)
        for part in ('no plan fits in {:,} bytes'.format(memory), 'batch alone takes {:,}'.format(alone()),
                     'in chunks of 16, would take {:,}'.format(int(self.total(16, False))), 'chunks of 16 adds {:,}'.format(int(padding))):
            self.assertIn(part, str(caught.exception))
        self.batch = self.batch.take(np.arange(992))                  # 62 chunks of 16
        self.assertIsNotNone(self.choose(memory)[1])

    def test_a_batch_that_cannot_be_padded(self):
        """Entries: of the chunk sizes only those that divide the number of samples, and a refusal that says so."""
        self.batch = tp.batch_of('entries', 992, self.x)              # 992 = 31 * 32
        seen = {self.choose(memory)[1] for memory in np.linspace(self.total(16, False), self.total(None, True), 60)}
        self.assertEqual(seen, {16, 32, None})
        self.batch = self.batch.take(np.arange(991))
        with self.assertRaisesRegex(ValueError, 'on the whole batch at once.*powers of 2 that divide its 991 samples'):
            self.choose(1000)

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_a_mesh_is_refused(self):
        import jax
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('w',))
        with self.assertRaisesRegex(ValueError, "plans for one device.*without the mesh.*multiple of the number of devices"):
            self.choose(INF, plan=Plan(mesh=mesh))
        self.assertEqual(self.plans, [])                              # before anything is measured


if __name__ == '__main__':
    unittest.main()
