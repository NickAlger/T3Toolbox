"""Scout 03: which engine calls each event of the optimizers makes (numpy, eager). Structural counts only.

Patches sampling_variables.sampling_variables to log (caller chain label, want, held keys, coordinates/core_directions
given), then runs the backend newton_cg / gradient_descent / mc_sgd / adam on a tiny probe problem.
"""
import sys
import collections
import numpy as np

import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
import t3toolbox.backend.optimization.optimizer_display as bdisp
from t3toolbox.backend.sampling.probing import t3_probe

LOG = []
_orig = sv.sampling_variables
_LABELS = ('_zero_reference_gnorm', '_local_model_phases', '_objective_resolution', '_initial_radius',
           '_cg_body', '_scored', 'point_objective', 'errors', 'curvature_quadratic', 'gn_quadratic', 'quadratic',
           'hvp', 'gradient', 'residual', 'jacobian', '_mc_sgd_step', '_adam_step', 'project')


def _label():
    f = sys._getframe(2)
    names = []
    while f is not None:
        names.append(f.f_code.co_name)
        f = f.f_back
    hits = [n for n in names if n in _LABELS]
    return '<'.join(hits[:3]) if hits else names[1]


def logged(kind, frame, sample, want, **kw):
    held = kw.get('held')
    LOG.append((_label(), tuple(want), tuple(held.keys()) if held is not None else None,
                kw.get('coordinates') is not None, kw.get('core_directions') is not None, len(frame)))
    return _orig(kind, frame, sample, want, **kw)


class _Proxy:                      # fitting.py calls sampling_variables.sampling_variables(...): log there only
    def __getattr__(self, name):
        return getattr(sv, name)
    sampling_variables = staticmethod(logged)


bfit.sampling_variables = _Proxy()


def problem(seed=0, W=30, shape=(5, 6, 5), rank=2, true_rank=3, noise=0.01):
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    ww = [rng.standard_normal((W, n)) for n in shape]
    d = len(shape)
    target = t3.TuckerTensorTrain.randn(shape, (true_rank,) * d, (1,) + (true_rank,) * (d - 1) + (1,)).data
    y = [z + noise * rng.standard_normal(z.shape) for z in t3_probe(target, ww)]
    x0 = t3.TuckerTensorTrain.randn(shape, (rank,) * d, (1,) + (rank,) * (d - 1) + (1,)).data
    return bfit.ProbeBatch((), ww, y), x0


def show(title, stats=None):
    print('=' * 100)
    print(title)
    if stats is not None:
        h = stats.get('history')
        if h is not None:
            print('  rows:', len(h), ' cg_iters per row:', [r['cg_iters'] for r in h],
                  ' ls_steps:', [r['ls_steps'] for r in h], ' tr_accepted:', [r['tr_accepted'] for r in h])
    counts = collections.Counter(LOG)
    order = []
    for e in LOG:
        if e not in order:
            order.append(e)
    for e in order:
        label, want, held, coords, cdirs, nframe = e
        print('  %4d x  %-55s want=%-32s held=%-34s coords=%d core_dirs=%d frame_len=%d'
              % (counts[e], label, want, held, coords, cdirs, nframe))
    print('  total engine calls:', len(LOG))
    LOG.clear()


batch, x0 = problem()
geom = bgeo.ManifoldGeometryOps()

x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5)
show('newton_cg  GN + line search (default), manifold, ragged numpy, no callback', stats)

x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5, hessian='exact')
show('newton_cg  exact + trust region (default for exact)', stats)

x, stats = bopt.newton_cg(geom, batch, x0, max_newton=4, cg_maxiter=5, hessian='switch', switch_track='all')
show("newton_cg  hessian='switch', switch_track='all'", stats)

x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5, step_control='trust_region', tr_radius0=1e-9)
show('newton_cg  GN + trust region, tiny radius (to see rows; rejections if any)', stats)

cb, records = bdisp.make_newton_display(batch, None, error_table=True)
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5, callback=cb)
show('newton_cg  GN + line search WITH the display callback (verbose), no val batch', stats)

vbatch, _ = problem(seed=1)
cb, records = bdisp.make_newton_display(batch, vbatch, error_table=True)
with contextlib.redirect_stdout(io.StringIO()):
    x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5, callback=cb)
show('newton_cg  GN + line search WITH the display callback and a validation batch', stats)

x, stats = bopt.newton_cg(geom, batch, x0, max_newton=3, cg_maxiter=5, regularizer=bopt.IdentityRegularizer(1e-3))
show('newton_cg  GN + line search + IdentityRegularizer', stats)

x, stats = bopt.gradient_descent(geom, batch, x0, n_iter=3)
show('gradient_descent  n_iter=3')

x, stats = bopt.mc_sgd(geom, batch, x0, np.random.default_rng(0), 10, max_iter=4, check_every=2)
show('mc_sgd  max_iter=4, check_every=2, batch_size=10')

cgeom = bgeo.CorewiseGeometryOps()
x, stats = bopt.adam(cgeom, batch, x0, np.random.default_rng(0), 10, max_iter=3)
show('adam (corewise)  max_iter=3')

x, stats = bopt.newton_cg(cgeom, batch, x0, max_newton=2, cg_maxiter=5)
show('newton_cg  GN + line search, COREWISE geometry', stats)

start, movements, seconds = bfit.augmented_start(batch, x0, (3, 3, 3), (1, 3, 3, 1))
print('movements (passes):', len(movements))
show('augmented_start  rank 2 -> 3')
