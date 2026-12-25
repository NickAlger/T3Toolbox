"""Scout 03f: Python-side work per CG iteration on the eager (numpy) path: call counts by function (cProfile), as the
difference between a run with K2 and a run with K1 CG iterations, one Newton row each. Counts only, no timings."""
import cProfile, pstats, sys
import numpy as np
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.geometry as bgeo
from t3toolbox.backend.sampling.probing import t3_probe

rng = np.random.default_rng(0); np.random.seed(0)
shape = (5, 6, 5, 6)
ww = [rng.standard_normal((40, n)) for n in shape]
target = t3.TuckerTensorTrain.randn(shape, (3,) * 4, (1, 3, 3, 3, 1)).data
batch = bfit.ProbeBatch((), ww, [z + 0.1 * rng.standard_normal(z.shape) for z in t3_probe(target, ww)])
x0 = t3.TuckerTensorTrain.randn(shape, (2,) * 4, (1, 2, 2, 2, 1)).data
geom = bgeo.ManifoldGeometryOps()
WATCH = ('match_types', 'sampling_variables', 'computed_names', 'fit_variables', 'contract', 'jet_contract', 'einsum',
         'tv_orthogonal_gauge_projection', 'corewise_stack_dot', 'riesz', 'inner', 'hvp', '_cg_body')


def counts(hessian, k):
    pr = cProfile.Profile()
    pr.enable()
    _, stats = bopt.newton_cg(geom, batch, x0, max_newton=1, cg_maxiter=k, hessian=hessian, g0norm_cg=1e30,
                              cg_forcing_power=1.0, gtol_rel=0.0, step_control='line_search')
    pr.disable()
    assert stats['history'][0]['cg_iters'] == k, stats['history'][0]['cg_iters']
    st = pstats.Stats(pr)
    out, total = {}, 0
    for (fn, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        total += nc
        if name in WATCH:
            out[name] = out.get(name, 0) + nc
    out['ALL python+builtin calls'] = total
    return out


for hessian in ('gauss_newton', 'exact'):
    a, b = counts(hessian, 2), counts(hessian, 6)
    print(hessian, '(d = 4, probe kind): calls per CG iteration')
    for name in sorted(b):
        print('   %-34s %8.1f' % (name, (b[name] - a.get(name, 0)) / 4.0))
