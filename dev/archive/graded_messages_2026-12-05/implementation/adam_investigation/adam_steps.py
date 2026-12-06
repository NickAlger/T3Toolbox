"""Run adam (old call form; translated on the refactor's trees) for 1..6 steps on MANIFOLD / UNIFORM_MANIFOLD /
COREWISE / UNIFORM_COREWISE and save the dense iterates and their full-batch losses. Usage:
    PYTHONPATH=<tree> python -B adam_steps.py <out.npz>
Same problem as k4/reviewer_tools/r2_adam_check.py (seed 7, shape (4,5,6), ranks (2,2,2)/(1,2,2,1), 40 apply rows)."""
import sys, warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m, t3toolbox.manifold as man, t3toolbox.optimizers as opt
np.random.seed(7); shape = (4, 5, 6)
A = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)); Ad = A.to_dense()
x0 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
n = 40; ww = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
geoms = (('ragged_manifold', man.MANIFOLD, x0),
         ('uniform_manifold', ut3m.UNIFORM_MANIFOLD, ut3.UniformTuckerTensorTrain.from_t3(x0)),
         ('ragged_corewise', man.COREWISE, x0),
         ('uniform_corewise', ut3m.UNIFORM_COREWISE, ut3.UniformTuckerTensorTrain.from_t3(x0)))
out = {}
for it in (1, 2, 3, 4, 6):
    for lab, G, x in geoms:
        x, _ = opt.adam(G, 'apply', ww, ya, x, np.random.default_rng(0), 16, max_iter=it)
        X = (x.to_t3() if hasattr(x, 'to_t3') else x).to_dense()
        out['%s_%d' % (lab, it)] = X
        out['loss_%s_%d' % (lab, it)] = 0.5 * np.sum((np.einsum('ijk,wi,wj,wk->w', X, *ww) - ya) ** 2)
np.savez(sys.argv[1], **out)
