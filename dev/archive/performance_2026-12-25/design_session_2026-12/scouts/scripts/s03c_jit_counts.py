"""Scout 03c: compile structure of the optimizers under use_jit. Counts only (no timings).

For each run: the cache size of the one jitted CG program (_jitted(_cg_core, (4,))), the number of jax trace events and
backend (XLA) compile events in the run (jax.monitoring), and the engine calls split into traced (inside a jit trace)
and eager (host-driven, op by op).

usage: s03c_jit_counts.py ragged|uniform|sgd
"""
import sys
import collections
import numpy as np
import jax
import jax.monitoring as monitoring

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.manifold as t3m
import t3toolbox.optimizers as optimizers
import t3toolbox.fitting as fitting
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
from t3toolbox.backend.sampling.probing import t3_probe

EVENTS = collections.Counter()


def listener(event, duration, **kw):
    EVENTS[event.rsplit('/', 1)[-1]] += 1


monitoring.register_event_duration_secs_listener(listener)

CALLS = collections.Counter()


def logged(kind, frame, sample, want, **kw):
    leaves = jax.tree_util.tree_leaves((frame, sample))
    traced = any(isinstance(a, jax.core.Tracer) for a in leaves)
    CALLS['traced' if traced else 'eager'] += 1
    return sv.sampling_variables(kind, frame, sample, want, **kw)


class _Proxy:
    def __getattr__(self, name):
        return getattr(sv, name)
    sampling_variables = staticmethod(logged)


bfit.sampling_variables = _Proxy()


def problem(seed=0, W=30, shape=(5, 6, 5), true_rank=3, noise=0.01):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    ww = [rng.standard_normal((W, n)) for n in shape]
    d = len(shape)
    target = t3.TuckerTensorTrain.randn(shape, (true_rank,) * d, (1,) + (true_rank,) * (d - 1) + (1,))
    y = [z + noise * rng.standard_normal(z.shape) for z in target.probe(ww)]
    return fitting.ProbeBatch((), ww, y)


def start(shape, rank, uniform):
    d = len(shape)
    np.random.seed(1)
    x = t3.TuckerTensorTrain.randn(shape, (rank,) * d, (1,) + (rank,) * (d - 1) + (1,))
    return ut3.UniformTuckerTensorTrain.from_t3(x) if uniform else x


def cg_cache():
    return bopt._jitted(bopt._cg_core, (4,))._cache_size()


def report(title, stats=None):
    rows = '' if stats is None else ' rows=%d cg_iters=%s' % (len(stats['history']), [r['cg_iters'] for r in stats['history']])
    print('%-78s | cg programs %d | traces %3d | xla compiles %4d | engine calls traced %2d eager %3d |%s'
          % (title, cg_cache(), EVENTS['jaxpr_trace_duration'], EVENTS['backend_compile_duration'],
             CALLS['traced'], CALLS['eager'], rows))
    EVENTS.clear()
    CALLS.clear()


mode = sys.argv[1]
shape = (5, 6, 5)
if mode in ('ragged', 'uniform'):
    uniform = mode == 'uniform'
    batch = problem()
    b = batch.pack() if uniform else batch
    opts = dict(max_newton=3, cg_maxiter=4, use_jit=True)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 2, uniform), **opts)
    report('%s GN+LS rank 2, first run' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 2, uniform), **opts)
    report('%s GN+LS rank 2, second run (same structure, new objects)' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 2, uniform), **dict(opts, max_newton=5, cg_maxiter=7,
                                                                                    gtol_rel=1e-3, cg_forcing_power=1.0))
    report('%s GN+LS rank 2, other tolerances / caps (traced scalars)' % mode, stats)
    if uniform:                                     # rank 3 at the SAME padded widths as rank 2? pad rank-2 to width 3
        x2 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
        ux_wide = ut3.UniformTuckerTensorTrain.from_t3(x2.resize(shape, (3, 3, 3), (1, 3, 3, 1)))
        print('   (padded shapes of the wide rank-2 start: %s %s)' % (ux_wide.data[0].shape, ux_wide.data[1].shape))
        x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, ux_wide, **opts)
        print('   (result supercore shapes: %s %s, ranks %s %s)' % (x.data[0].shape, x.data[1].shape, x.tucker_ranks, x.tt_ranks))
        report('%s GN+LS rank 2 given at padded widths of rank 3' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), **opts)
    report('%s GN+LS rank 3 (a continuation level)' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), **opts)
    report('%s GN+LS rank 3 again' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), hessian='exact', **opts)
    report('%s exact+TR rank 3' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), hessian='switch', switch_k=1, **opts)
    report("%s switch rank 3 (GN view, then exact)" % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), regularizer=optimizers.IdentityRegularizer(1e-3), **opts)
    report('%s GN+LS rank 3 + IdentityRegularizer(1e-3)' % mode, stats)
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b, start(shape, 3, uniform), regularizer=optimizers.IdentityRegularizer(2e-3), **opts)
    report('%s GN+LS rank 3 + IdentityRegularizer(2e-3) (a new strength)' % mode, stats)
    batch2 = problem(W=31)
    b2 = batch2.pack() if uniform else batch2
    x, stats = optimizers.newton_cg(t3m.MANIFOLD, b2, start(shape, 3, uniform), **opts)
    report('%s GN+LS rank 3, W = 31 instead of 30' % mode, stats)
elif mode == 'sgd':
    batch = problem()
    step = bopt._jitted(bopt._mc_sgd_step, (0, 1))
    for uniform in (False, True):
        b = batch.pack() if uniform else batch
        name = 'uniform' if uniform else 'ragged'
        x, stats = optimizers.mc_sgd(t3m.MANIFOLD, b, start(shape, 2, uniform), np.random.default_rng(0), 10,
                                     max_iter=4, check_every=2, use_jit=True)
        print('step programs', step._cache_size())
        report('%s mc_sgd rank 2, batch_size 10, 4 steps, 2 checks' % name)
        x, stats = optimizers.mc_sgd(t3m.MANIFOLD, b, start(shape, 2, uniform), np.random.default_rng(0), 10,
                                     max_iter=4, check_every=2, use_jit=True)
        print('step programs', step._cache_size())
        report('%s mc_sgd the same again' % name)
        x, stats = optimizers.mc_sgd(t3m.MANIFOLD, b, start(shape, 2, uniform), np.random.default_rng(0), 12,
                                     max_iter=4, check_every=2, use_jit=True)
        print('step programs', step._cache_size())
        report('%s mc_sgd batch_size 12' % name)
