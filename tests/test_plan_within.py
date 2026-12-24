# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""A plan within a memory budget (``fitting.plan_within``).

Two halves. What it predicts, against the memory a fit takes: numpy's own count of its allocations (``tracemalloc``)
while the optimizer runs, and the sizes of the arrays a model holds. And what it chooses, given what the queries take: the
measurement is replaced by simple lines, so that the choice is arithmetic, and is compared with a search over all choices.
numpy; on jax, against XLA's figures, ``tests/test_dispatch.py``.
"""
import gc
import math
import re
import tracemalloc
import unittest
from unittest import mock

import numpy as np

import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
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
        weights = tp.weights_of(kind, 20000)                         # with a full weight of its own, chunking adds no view
        batch, x = tp.on_layer(layer, tp.batch_of(kind, 20000, tp.point(), **weights), tp.point())
        holds = times_the_batch is None                              # the memory binds, or only the cap on the working memory
        memory, enough = (1e9, 5e6) if holds else (times_the_batch * bytes_of_batch(batch), None)
        plan, B, account = fitting.plan_within(t3m.MANIFOLD, batch, x, memory, hessian=hessian, enough=enough)
        self.assertLessEqual(account['total'], memory)
        self.assertIsNotNone(B)
        self.assertEqual((plan.at_once, plan.hold), (1, Plan().hold if holds else ()))
        chunks = batch.chunked(B)
        self.assertEqual(account['batch'], bytes_of_batch(chunks))
        self.assertEqual(account['held'], bytes_held(fitting.local_model(t3m.MANIFOLD, chunks, x, hessian=hessian, plan=plan)))
        peak = account['batch'] + peak_of(lambda: optimizers.newton_cg(t3m.MANIFOLD, chunks, x, max_newton=3, cg_maxiter=2,
                                                                       hessian=hessian, plan=plan))
        self.assertLess(abs(account['total'] - peak), 0.15 * peak, (account, peak))

    def test_against_the_peak_of_a_fit(self):
        """The last model is alive while the next is built and used: where the hold list is kept, counting it once would be
        outside the tolerance."""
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
        weight = 0 if batch.full_weight is None or self.batch.full_weight is not None else \
            bytes_of(batch.full_weight) // batch.full_weight.shape[0]      # the padding's weight: a view, the same for each jet order
        samples, at_once = batch.n_measurements, self.N if B is None else B
        query = {k: fixed + slope * at_once for k, (fixed, slope) in self.LINES[hold].items()}
        held = self.HELD * samples * hold
        return bytes_of(batch.sample, batch.y) + weight + 2 * held + max(query.values())

    def test_against_a_search(self):
        """The largest chunk that fits with either list, with the hold list where it fits; so more memory, no smaller a chunk."""
        choices = [(B, hold) for B in [None] + [2 ** k for k in range(9, -1, -1)] for hold in (True, False)]
        last, seen = 0, set()
        for memory in np.linspace(min(self.total(*c) for c in choices) + 1, 1.05 * self.total(None, True), 60):
            want = next(c for c in choices if self.total(*c) <= memory)
            plan, B, account = self.choose(memory)
            self.assertEqual((B, bool(plan.hold)), want)
            self.assertLessEqual(abs(account['total'] - self.total(*want)), 2)
            self.assertEqual(account['hold_given_up'], not plan.hold)
            self.assertEqual(plan, Plan(at_once=None if B is None else 1, hold=plan.hold))
            self.assertGreaterEqual(self.N if B is None else B, last)
            last = self.N if B is None else B
            seen.add(want)
        self.assertGreater(len(seen), 5)

    def test_all_the_memory(self):
        start = Plan(at_once=1, over_orders='loop', hold=('xi', 'mu'))
        plan, B, account = self.choose(INF, plan=start)
        self.assertEqual((plan, B, account['hold_given_up']), (Plan(over_orders='loop', hold=('xi', 'mu')), None, 0))
        self.assertEqual(self.plans, [Plan(at_once=1, over_orders='loop', hold=('xi', 'mu'))])     # measured under its settings, once

    def test_enough(self):
        self.assertEqual(self.choose(INF, enough=500 + 60 * 256)[1], 256)
        self.assertEqual(self.choose(INF, enough=500 + 60 * 256 - 1)[1], 128)
        self.assertEqual(self.choose(INF, enough=0)[1], 1)
        self.assertEqual(self.choose(INF, enough=None)[1], None)

    def test_too_little_memory(self):
        batch, least = bytes_of(self.batch.sample, self.batch.y), self.total(1, False)
        with self.assertRaises(ValueError) as caught:
            self.choose(1000)
        numbers = [int(a.replace(',', '')) for a in re.findall(r'\d[\d,]*\d|\d', str(caught.exception))]
        self.assertEqual(numbers, [1000, batch, 1, least])
        with self.assertRaisesRegex(ValueError, 'plan_within: hessian must be'):
            self.choose(INF, hessian='newton')


if __name__ == '__main__':
    unittest.main()
