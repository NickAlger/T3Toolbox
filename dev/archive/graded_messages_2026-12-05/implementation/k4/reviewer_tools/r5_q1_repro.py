"""K4, fifth reviewer: Q1 of REVIEWER5_PLAN.md. The old call form on a uniform start given a sample of other widths:
run on part T's tree, part R's and v2026.5.0 (PYTHONPATH=<tree> python -B r5_q1_repro.py), the words compared."""
import warnings; warnings.simplefilter('ignore')
import numpy as np, sys
import t3toolbox as t
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.optimizers as opt
HAS = hasattr(ut3, 'PackedVectors')
def run(label, f):
    try:
        r = f(); print('OK   ', label, type(r).__name__ if not isinstance(r, tuple) else 'tuple')
    except Exception as e:
        print('RAISE', label, type(e).__name__ + ':', str(e)[:230])
np.random.seed(0)
SHAPE = (4, 5, 6)
x = t3.TuckerTensorTrain.randn(SHAPE, (2, 2, 2), (1, 2, 2, 1))
ux = ut3.UniformTuckerTensorTrain.from_t3(x)
ux8 = ut3.UniformTuckerTensorTrain.from_t3(x, N=8)
W = 10
ww = [np.random.randn(W, n) for n in SHAPE]
y = list(x.probe(ww))
x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.zeros(SHAPE, (2, 2, 2), (1, 2, 2, 1)))
# old form, ragged sample with wrong widths on a uniform start
bad = [np.random.randn(W, n) for n in (4, 5, 5)]
ybad = [np.random.randn(W, n) for n in (4, 5, 5)]
wide = [np.random.randn(W, n) for n in (4, 5, 7)]
ywide = [np.random.randn(W, n) for n in (4, 5, 7)]
run('old probe, ragged widths (4,5,5) on uniform', lambda: opt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', bad, ybad, x0, max_newton=2))
run('old probe, ragged widths (4,5,7)>N on uniform', lambda: opt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', wide, ywide, x0, max_newton=2))
run('old probe, ragged widths (4,5,5) on ragged', lambda: opt.newton_cg(t.MANIFOLD if hasattr(t,'MANIFOLD') else None, 'probe', bad, ybad, x0.to_t3(), max_newton=2))
run('old probe, y widths differ from sample', lambda: opt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', ww, ybad, x0, max_newton=2))
run('old probe, d=2 sample on uniform', lambda: opt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', ww[:2], y[:2], x0, max_newton=2))
run('old probe, W mismatch y', lambda: opt.newton_cg(ut3m.UNIFORM_MANIFOLD, 'probe', ww, [a[:9] for a in y], x0, max_newton=2))
