# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# Github: https://github.com/NickAlger/T3Toolbox
# Documentation: https://nickalger.github.io/T3Toolbox/index.html
"""A plan chosen by timing (``fitting.measured_plan``).

What it tries, that it fits the memory, and that the choice follows from the table. Where the choice itself is asserted the
times are made up, a function of the plan and the chunk. No test reads a real time to say which plan is best.
"""
import dataclasses as dc
import unittest
from unittest import mock

import numpy as np

import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.sampling.sampling_steps as sampling_steps
import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
from t3toolbox.backend.base.common import jax_available
from t3toolbox.fitting import Plan

import test_plan as tp

INF = float('inf')
KEYS = ['setting', 'value', 'seconds', 'memory', 'kept']


def replay(table, start, margin):
    """The plan and the chunk that the table's times lead to, by the rule written out: of the rows of a step the fastest, if it takes less
    than ``1 - margin`` of the time before."""
    plan, B, before = start, table[0]['value'], table[0]['seconds']
    steps = {}
    for row in table[1:]:                                             # one step a setting (but for the pairs, which are not replayed)
        steps.setdefault(row['setting'], []).append(row)
    kept = [table[0]]
    for setting, rows in steps.items():
        row = sorted(rows, key=lambda row: row['seconds'])[0]
        if row['seconds'] < (1 - margin) * before:
            kept.append(row)
            before = row['seconds']
            if setting == 'chunk':
                B = row['value']
                plan = dc.replace(plan, chunk_ndim=None if B is None else 1)
            else:
                plan = dc.replace(plan, **{setting: row['value']})
    return plan, B, kept


class TestOnRealProblems(tp.Case):

    def check(self, kind, layer, hessian, memory=1e9, on_jax=False, n=600):
        batch, x = tp.on_layer(layer, tp.batch_of(kind, tp.samples(kind, n, 512), tp.point(), **tp.weights_of(kind)), tp.point())
        if on_jax:
            x = x.to_jax()                                            # the batch stays in numpy
        start, B0, account = fitting.plan_within(t3m.MANIFOLD, batch, x, memory, hessian=hessian)
        plan, B, table = fitting.measured_plan(t3m.MANIFOLD, batch, x, memory, hessian=hessian, repeats=2, pairs=False)
        self.assertEqual([list(row) for row in table], [KEYS] * len(table))
        self.assertEqual((table[0]['setting'], table[0]['value'], table[0]['kept']), ('start', B0, True))
        if on_jax:
            self.assertEqual(table[0]['memory'], account['total'])
        else:                                                         # the working memory is measured: not the same twice
            self.assertGreater(table[0]['memory'], account['batch'] + account['held'])
        self.assertTrue(all(0 < row['seconds'] and row['memory'] <= memory for row in table))
        want_plan, want_B, kept = replay(table, start, 0.03)
        self.assertEqual((plan, B), (want_plan, want_B))
        self.assertEqual([row for row in table if row['kept']], kept)

        def product(batch, plan):                                     # on the same direction, whatever the chunks
            mode = 'exact' if hessian == 'switch' else hessian
            model = fitting.local_model(t3m.MANIFOLD, batch, x, hessian=mode, plan=plan).backend
            return model.hvp(model.riesz(model.gradient))
        self.assert_close(product(batch if B is None else batch.chunked(B), plan), product(batch, None), rtol=1e-4 if on_jax else 1e-10)
        return [row['setting'] for row in table], start, table

    def test_numpy(self):
        for kind, layer, hessian, last in (('probe', 'ragged', 'gauss_newton', 'over_orders'), ('apply', 'uniform', 'gauss_newton', 'over_orders'),
                                           ('entries', 'uniform', 'switch', 'hold')):
            with self.subTest(kind=kind, layer=layer):
                settings, _, _ = self.check(kind, layer, hessian)
                self.assertEqual(settings, ['start', 'chunk', 'chunk'] + ['over_orders'] * (kind != 'entries') + ['hold'] * (last == 'hold'))

    @unittest.skipUnless(jax_available, 'needs jax')
    def test_jax(self):
        settings, _, _ = self.check('apply', 'uniform', 'exact', on_jax=True)
        self.assertEqual(settings, ['start', 'chunk', 'chunk', 'over_orders', 'sites_at_once', 'hold'])

    def test_the_first_pairs(self):
        batch, x = tp.batch_of('probe', 40, tp.point()), tp.point()
        plain = contractions.jet_contract
        with mock.patch.object(bfit, '_memory_lines', lambda *problem, use_jax: (0.0, {'product': lambda B: B})):     # slow on numpy
            plan, _, table = fitting.measured_plan(t3m.MANIFOLD, batch, x, 1e9, hessian='exact', margin=-INF, repeats=1)
        self.assertIs(contractions.jet_contract, plain)               # the recording is taken off
        rows = [row for row in table if row['setting'] == 'first_pairs']
        used = {string for string, _ in plan.first_pairs}             # with this margin every step keeps a pair
        self.assertEqual(len(rows), 3 * len(used))
        self.assertLessEqual({'PWKCa,Caib,P~WCi->PWKCb', 'PWCa,KCaib,P~WCi->PWKCb'}, used)     # the direction, in each factor
        self.assertLessEqual(used, sampling_steps.THREE_OPERAND_STEPS)


class TestTheSearch(tp.Case):
    """With the times and the memory given as functions of the plan and the chunk."""
    N = 1024

    def choose(self, batch, x, seconds, start, B, memory=INF, needs=lambda plan, B: 1, pairs=False, **options):
        """``seconds(plan, B)`` and ``needs(plan, B)``; ``start`` and ``B`` stand for the answer of ``plan_within``."""
        def timed(model, p, repeats):
            return seconds(model.plan, None if model.plan.chunk_ndim is None else np.shape(model.batch.sample[0])[-1 - (model.batch.kind != 'entries')])

        def account(geom, batch, x_cores, regularizer, hessian, plan, size, lines):
            return dict(total=needs(plan, size))
        with mock.patch.multiple(bfit, _product_seconds=timed, _account=account, _memory_lines=mock.Mock(),
                                 plan_within=lambda *args: (start, B, dict(total=needs(start, B)))):
            plan, B, table = fitting.measured_plan(t3m.MANIFOLD, batch, x, memory, pairs=pairs, **options)
        return plan, B, [(row['setting'], row['value'], row['kept']) for row in table]

    def test_each_setting_in_turn(self):
        """Four times the chunk is faster and twice is not; then the scan is slower and the longer list faster."""
        batch, x = tp.batch_of('probe', self.N, tp.point()), tp.point()
        start = Plan(chunk_ndim=1, compiled=False)
        longer = start.hold + tuple(fitting.recomputed_names(fitting.local_model(t3m.MANIFOLD, batch, x, hessian='exact')))
        seconds = lambda plan, B: ({32: 4.0, 64: 3.0, 128: 2.0, 256: 1.99, 512: 1.0}[B] * (1.5 if plan.over_orders == 'scan' else 1)
                                   * (0.9 if plan.hold == longer else 1))
        got = self.choose(batch, x, seconds, start, 128, hessian='exact')
        self.assertEqual(got, (Plan(chunk_ndim=1, compiled=False, hold=longer), 512, [
            ('start', 128, True), ('chunk', 32, False), ('chunk', 64, False), ('chunk', 256, False), ('chunk', 512, True),
            ('over_orders', 'scan', False), ('hold', longer, True)]))
        plan, B, rows = self.choose(batch, x, seconds, start, 128, hessian='exact', margin=0.2)        # 0.9 is not worth it
        self.assertEqual((plan, B, rows[-1]), (start, 512, ('hold', longer, False)))

    def test_the_pairs_step_after_step(self):
        """By default the pairs are tried: at one step one pair is faster, and it stays while the later steps are tried."""
        step = 'PWKCa,Caib,P~WCi->PWKCb'
        batch, x = tp.batch_of('probe', self.N, tp.point()), tp.point()
        seconds = lambda plan, B: 0.5 if dict(plan.first_pairs).get(step) == (1, 2) else 1.0
        plan, B, rows = self.choose(batch, x, seconds, Plan(), None, pairs=True)
        self.assertEqual((plan, B), (Plan(first_pairs={step: (1, 2)}), None))
        tables = [value for setting, value, _ in rows if setting == 'first_pairs']
        first = [table for table in tables if step in table][0]
        self.assertEqual(len(first), 1)
        after = tables[tables.index(first) + 3:]
        self.assertTrue(after and all(table[step] == (1, 2) and len(table) == 2 for table in after))

    def test_the_margin(self):
        batch, x = tp.batch_of('entries', self.N, tp.point()), tp.point()
        for time_at_64, want in ((0.98, 128), (0.96, 64)):
            seconds = lambda plan, B: time_at_64 if B == 64 else 1.0
            self.assertEqual(self.choose(batch, x, seconds, Plan(chunk_ndim=1), 128)[1], want)

    def test_only_what_fits_is_timed(self):
        batch, x = tp.batch_of('probe', self.N, tp.point()), tp.point()
        start = Plan(chunk_ndim=1)
        room = lambda plan, B: B if plan == start else 10 * B         # any other setting takes more
        self.assertEqual(self.choose(batch, x, lambda plan, B: 1 / B, start, 128, 128, room, hessian='exact'),
                         (start, 128, [('start', 128, True), ('chunk', 32, False), ('chunk', 64, False)]))

    def test_the_whole_batch_and_the_largest_chunks(self):
        batch, x = tp.batch_of('apply', self.N, tp.point()), tp.point()
        slow_chunks = lambda plan, B: 1.0 if B is None else 2.0
        chunks = lambda *start: [value for setting, value, _ in self.choose(batch, x, slow_chunks, *start)[2] if setting == 'chunk']
        self.assertEqual(chunks(Plan(), None), [256, 512])
        self.assertEqual(chunks(Plan(chunk_ndim=1), 512), [128, 256, None])
        self.assertEqual(chunks(Plan(chunk_ndim=1), 16), [32, 64])                 # the smallest that plan_within returns, on numpy
        plan, B, _ = self.choose(batch, x, slow_chunks, Plan(chunk_ndim=1), 256)
        self.assertEqual((plan, B), (Plan(), None))

    def test_entries_get_chunks_that_divide_their_count(self):
        batch, x = tp.batch_of('entries', 992, tp.point()), tp.point()             # 31 * 32
        _, _, rows = self.choose(batch, x, lambda plan, B: 1.0, Plan(chunk_ndim=1), 16)
        self.assertEqual(rows, [('start', 16, True), ('chunk', 32, False), ('chunk', None, False)])     # and no jets, no sites

    def test_a_hold_list_that_was_given_up(self):
        """The list of the plan given is tried again, and the longer one."""
        batch, x = tp.batch_of('entries', self.N, tp.point()), tp.point()
        _, _, rows = self.choose(batch, x, lambda plan, B: 1.0, Plan(hold=()), None, plan=Plan(hold=('xi', 'mu')),
                                 hessian='exact')
        holds = [value for setting, value, _ in rows if setting == 'hold']
        self.assertEqual((holds[0], len(holds)), (('xi', 'mu'), 2))
        self.assertEqual((holds[1][:2], set(holds[1])), (('xi', 'mu'), {'xi', 'mu', 'w_tilde', 'nu_L_tilde'}))

    def test_refusals(self):
        batch, x = tp.batch_of('apply', 100, tp.point()), tp.point()
        with self.assertRaisesRegex(ValueError, 'no plan fits'):
            fitting.measured_plan(t3m.MANIFOLD, batch, x, 1000)
        with self.assertRaisesRegex(ValueError, 'repeats'):
            fitting.measured_plan(t3m.MANIFOLD, batch, x, INF, repeats=0)
        if jax_available:
            import jax
            mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ('w',))
            with self.assertRaisesRegex(ValueError, 'plans for one device.*without the mesh'):
                fitting.measured_plan(t3m.MANIFOLD, batch, x, INF, plan=Plan(mesh=mesh))


if __name__ == '__main__':
    unittest.main()
