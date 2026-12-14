"""Sensitivity of adam (and mc_sgd) to a rounding-sized perturbation of the data, on ONE tree. Usage:
    PYTHONPATH=<tree> python -B perturb.py
Same problem as adam_steps.py; y is perturbed by a relative 1e-14 (a random direction, fixed seed)."""
import warnings; warnings.simplefilter('ignore')
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m, t3toolbox.manifold as man, t3toolbox.optimizers as opt
np.random.seed(7); shape = (4, 5, 6)
A = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)); Ad = A.to_dense()
x0 = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
n = 40; ww = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
dy = np.random.default_rng(1).standard_normal(n); yb = ya + 1e-14 * np.linalg.norm(ya) * dy / np.linalg.norm(dy)
def dense(x): return (x.to_t3() if hasattr(x, 'to_t3') else x).to_dense()
for name, f in (('adam', opt.adam), ('mc_sgd', opt.mc_sgd)):
    for lab, G, x in (('ragged_manifold', man.MANIFOLD, x0),
                      ('uniform_manifold', ut3m.UNIFORM_MANIFOLD, ut3.UniformTuckerTensorTrain.from_t3(x0)),
                      ('ragged_corewise', man.COREWISE, x0)):
        row = []
        for it in (1, 2, 3, 4):
            Xa = dense(f(G, 'apply', ww, ya, x, np.random.default_rng(0), 16, max_iter=it)[0])
            Xb = dense(f(G, 'apply', ww, yb, x, np.random.default_rng(0), 16, max_iter=it)[0])
            row.append('%.1e' % (np.linalg.norm(Xa - Xb) / np.linalg.norm(Xa)))
        print('%-7s %-17s steps 1..4: %s' % (name, lab, '  '.join(row)))
