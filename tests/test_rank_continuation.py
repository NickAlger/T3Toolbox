# Authors: Nick Alger and Blake Christierson
# Copyright: MIT License (2026)
# https://github.com/NickAlger/T3Toolbox
"""The rank continuation driver of ``t3toolbox.experimental``: it finds a tensor whose ranks differ from edge to edge, stops for the stated reasons, and while the
ranks fit the widths compiles nothing after its second level."""
import os
import unittest

import numpy as np

import t3toolbox.fitting as fitting
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform as ut3
from t3toolbox.backend.base import common
from t3toolbox.experimental.rank_continuation import fit_with_rank_continuation
from t3toolbox.fitting import ApplyBatch, EntriesBatch, ProbeBatch

SHAPE = (7, 6, 7, 5)


def tensor(ranks=((3, 1, 3, 2), (1, 3, 3, 2, 1)), seed=0, sharing=None):
    """A tensor of norm 1 and of the ranks given: each level has something to find until they are reached, and then nothing."""
    np.random.seed(seed)
    a = t3.TuckerTensorTrain.randn(SHAPE, *ranks)
    a = a if sharing is None else t3m.shared(t3m.MANIFOLD, sharing).base_point(a).to_t3()
    return a / float(a.norm())


def data(a, n, kind='apply', noise=0.0):
    if kind == 'entries':
        index = tuple(np.random.randint(N, size=n) for N in SHAPE)
        return EntriesBatch(index, a.entries(index)).pack()
    ww = [np.random.randn(n, N) for N in SHAPE]
    ww = [w / np.linalg.norm(w, axis=1, keepdims=True) for w in ww]
    if kind == 'probe':
        return ProbeBatch((), ww, a.probe(ww)).pack()
    y = a.apply(ww)
    return ApplyBatch((), ww, y + noise * np.sqrt(np.mean(y ** 2)) * np.random.randn(n)).pack()


def zero():
    return ut3.zeros(SHAPE, (1,) * 4, (1,) * 5)


class TestTheDriver(unittest.TestCase):

    def test_it_finds_the_tensor(self):
        for kind, n, options in (('apply', 1200, {}), ('apply', 1200, {'max_passes': 0}), ('entries', 1000, {}), ('probe', 100, {'max_passes': 4})):
            with self.subTest(kind=kind, options=options):
                a = tensor(seed=1 if options == {'max_passes': 0} else 0)               # seed 0 is stuck at its start: dev/units/augmented_frames/README.md
                (x, masks), records, why = fit_with_rank_continuation(ut3.MANIFOLD, data(a, n, kind), zero(), data(a, n // 5, kind), use_jit=False, width_step=4,
                                                                      max_levels=6, gtol_rel=1e-6, newton={'hessian': 'exact'}, **options)
                self.assertLess(np.linalg.norm(ut3.to_dense(x, masks) - a.to_dense()), 1e-3)
                self.assertLess(min(r['val'] for r in records), 1e-3)
                dimensions = [r['dimension'] for r in records]
                self.assertEqual(dimensions, sorted(set(dimensions)))
                for r in records:
                    self.assertTrue(max(r['tucker_ranks']) <= r['widths'][0] and max(r['tt_ranks']) <= r['widths'][1])

    def test_shared_factors(self):
        sharing = (0, 1, 0, 2)
        geom = ut3.shared(ut3.MANIFOLD, sharing)
        a = tensor(((3, 2, 3, 2), (1, 3, 3, 2, 1)), sharing=sharing)
        (x, masks), records, _ = fit_with_rank_continuation(geom, data(a, 1200), zero(), data(a, 200), use_jit=False, max_levels=6, gtol_rel=1e-6, newton={'hessian': 'exact'})
        self.assertTrue(ut3.has_shared_tucker_factors(x, masks, sharing))
        self.assertLess(np.linalg.norm(ut3.to_dense(x, masks) - a.to_dense()), 1e-3)
        self.assertTrue(all(r['tucker_ranks'][0] == r['tucker_ranks'][2] for r in records))

    def test_why_it_stops(self):
        a = tensor()
        batch, val = data(a, 400, noise=0.05), data(a, 100, noise=0.05)
        run = lambda **options: fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), val, use_jit=False, newton={'max_newton': 6}, **options)
        for options, reason in (({'max_levels': 2}, 'max_levels'), ({'max_rank': 2}, 'max_rank'), ({'data_per_parameter': 8.0}, 'data_per_parameter'),
                                ({'kappa_guard': 1.0}, 'the ranks no longer grow')):
            with self.subTest(reason=reason):
                (x, masks), records, why = run(**options)
                self.assertEqual(why, reason)
                best = min(records, key=lambda r: r['val'])                                  # the fit returned is that of the best level
                self.assertEqual((tuple(masks.tucker_ranks), tuple(masks.tt_ranks)), (best['tucker_ranks'], best['tt_ranks']))
                self.assertTrue(all(r['dimension'] * options.get('data_per_parameter', 2.0) <= 400 for r in records))

    def test_the_settings(self):
        """The widths from a function, Newton's options from a function, the aligned reference, a callback."""
        a, seen = tensor(), []
        batch = data(a, 600)
        common_options = dict(use_jit=False, max_levels=3)
        _, records, _ = fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), width_step=lambda n, r, records: (n, r + len(records)),
                                                   newton=lambda record: {'max_newton': 2 + record['level']}, callback=lambda *args: seen.append(args), **common_options)
        self.assertEqual([r['widths'] for r in records], [(max(r['tucker_ranks']), max(r['tt_ranks']) + k) for k, r in enumerate(records)])
        self.assertEqual(len(seen), 3)
        self.assertIsInstance(seen[0][2], ut3.UT3Masks)
        self.assertTrue(all(r['val'] is None and r['newton_steps'] <= 2 + k for k, r in enumerate(records)))
        _, aligned, _ = fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), g0_reference='aligned', **common_options)
        for one, other in zip(aligned, records):
            self.assertGreater(one['g0norm'], other['g0norm'])

    def test_the_reference_is_that_of_the_ragged_layer(self):
        """At each level: the gradient at the zero tensor of its ranks, on the Haar frame."""
        a = tensor()
        batch = data(a, 600)
        _, records, _ = fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), use_jit=False, max_levels=3)
        for r in records:
            _, stats = optimizers.newton_cg(t3m.MANIFOLD, batch.unpack(), t3.TuckerTensorTrain.zeros(SHAPE, r['tucker_ranks'], r['tt_ranks']), max_newton=1)
            np.testing.assert_allclose(r['g0norm'], stats['history'][0]['g0norm'], rtol=1e-8)

    def test_refusals(self):
        batch = data(tensor(), 100)
        for error, words, call in [
            (TypeError, 'ut3.MANIFOLD or', lambda: fit_with_rank_continuation(ut3.COREWISE, batch, zero())),
            (TypeError, 'packed', lambda: fit_with_rank_continuation(ut3.MANIFOLD, batch.unpack(), zero())),
            (ValueError, 'g0_reference', lambda: fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), g0_reference='warm')),
            (ValueError, 'width_step', lambda: fit_with_rank_continuation(ut3.MANIFOLD, batch, zero(), width_step=lambda n, r, records: (n - 1, r), use_jit=False)),
            (ValueError, r'^fit_with_rank_continuation: x0.*a limitation of x0(.|\n)*Fit the elements separately',
             lambda: fit_with_rank_continuation(ut3.MANIFOLD, batch, ut3.zeros(SHAPE, (1,) * 4, (1,) * 5, stack_shape=(2,)))),
        ]:
            with self.subTest(words=words), self.assertRaisesRegex(error, words):
                call()

    @unittest.skipUnless(common.jax_available, 'jax not available')
    @unittest.skipIf(os.environ.get('T3TOOLBOX_TYPE_TEST_MODE'), 'that mode computes with every value it checks, and its operations compile')
    def test_levels_of_one_width_compile_nothing(self):
        from jax import monitoring
        programs, counts = [], []
        monitoring.register_event_duration_secs_listener(lambda event, seconds, **kwargs: programs.append(kwargs.get('fun_name', event)) if 'backend_compile' in event else None)

        def callback(record, x, masks):
            counts.append(list(programs))
            del programs[:]
        a = tensor()
        (x, masks), records, _ = fit_with_rank_continuation(ut3.MANIFOLD, data(a, 900), zero(), data(a, 200), width_step=4, max_levels=4, callback=callback,
                                                            newton={'max_newton': 8})
        self.assertEqual({r['widths'] for r in records}, {(4, 4)})
        self.assertEqual(counts[2:], [[], []])
        self.assertLess(records[-1]['val'], 0.5 * records[0]['val'])


class TestALoopOnTheRaggedLayer(unittest.TestCase):
    """The loop of ``docs/rank_continuation.md``, written out: fit, let the ranks grow, align the new directions with the gradient, and fit again."""

    def check(self, geometry, a, kind, n, sharing=None, **options):
        batch = data(a, n, kind).unpack()
        x = t3.TuckerTensorTrain.zeros(SHAPE, (1,) * 4, (1,) * 5)
        start, levels = None, []
        for level in range(8):
            x, stats = optimizers.newton_cg(geometry, batch, x, start_base_point=start, max_newton=40, gtol_rel=1e-8, hessian='exact')
            levels.append(stats['losses'][-1])
            if levels[-1] < 1e-16:
                break
            start, movements, _ = fitting.augmented_start(geometry, batch, x, *x.continuation_ranks(sharing=sharing), **options)
            self.assertGreater(len(movements), 0)                                         # it was aligned
            x = start.to_t3()
        self.assertGreater(len(levels), 2)                                                # the ranks grew more than once on the way
        self.assertLess(np.linalg.norm(x.to_dense() - a.to_dense()), 1e-5)

    def test_it_finds_the_tensor(self):
        for kind, n in (('apply', 1200), ('entries', 1000), ('probe', 100)):
            with self.subTest(kind=kind):
                self.check(t3m.MANIFOLD, tensor(), kind, n)

    def test_shared_factors(self):
        labels = (0, 1, 0, 2)
        self.check(t3m.shared(t3m.MANIFOLD, labels), tensor(((3, 2, 3, 2), (1, 3, 3, 2, 1)), sharing=labels), 'apply', 1200, sharing=labels)


if __name__ == '__main__':
    unittest.main()
