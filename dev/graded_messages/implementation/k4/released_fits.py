#!/usr/bin/env python3
"""The optimizers' 2026.5.0 call form on a uniform start (the translation), run on a tree: each row prints the fitted
tensor's relative error against the target and its norm, or the exception.

    PYTHONPATH=<tree> python -B released_fits.py

Rows: newton_cg on 'probe' (ragged data; data given as one packed array, as the 2026.5.0 uniform layer took it),
'apply', 'entries' (the index one (d,)+W array), 'probe_derivatives' (order 1), with val_sample/val_data; mc_sgd and
adam with an old custom draw; gradient_descent. Seeded; a few iterations each.

Reading the records (decision 123): every row is compared across the trees to 10 digits but `adam` on a manifold
geometry, whose iterates depend on the frame's gauge (chosen by rounding at repeated singular values) and are compared
for running, type and descent only; the `adam` row here is corewise (`UNIFORM_COREWISE`), reproducible: 2026.5.0 and the
later trees agree to a relative 4e-10 after its 10 steps.
"""
import warnings

import numpy as np

warnings.simplefilter('ignore')
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.uniform_manifold as ut3m
import t3toolbox.optimizers as opt

np.random.seed(1)
shape = (4, 5, 6)
A = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
Ad = A.to_dense()
x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)) * 0.0 +
                                          t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)))
x0 = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1)))
n = 60
ww = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
pp = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
yp = [np.einsum('wijk,wj,wk->wi', np.broadcast_to(Ad, (n,) + Ad.shape), ww[1], ww[2]),
      np.einsum('wijk,wi,wk->wj', np.broadcast_to(Ad, (n,) + Ad.shape), ww[0], ww[2]),
      np.einsum('wijk,wi,wj->wk', np.broadcast_to(Ad, (n,) + Ad.shape), ww[0], ww[1])]
yp_packed = np.zeros((3, n, 6))
for i, y in enumerate(yp):
    yp_packed[i, :, :y.shape[-1]] = y
ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
index = np.stack([np.random.randint(0, N, size=n) for N in shape])
ye = Ad[tuple(index)]


def jets_probe(w, p):     # probe derivatives at order 1: d/ds probe(w + s p) at s = 0 and the value
    W = w[0].shape[0]
    D = np.broadcast_to(Ad, (W,) + Ad.shape)
    z0 = [np.einsum('wijk,wj,wk->wi', D, w[1], w[2]), np.einsum('wijk,wi,wk->wj', D, w[0], w[2]),
          np.einsum('wijk,wi,wj->wk', D, w[0], w[1])]
    z1 = [np.einsum('wijk,wj,wk->wi', D, p[1], w[2]) + np.einsum('wijk,wj,wk->wi', D, w[1], p[2]),
          np.einsum('wijk,wi,wk->wj', D, p[0], w[2]) + np.einsum('wijk,wi,wk->wj', D, w[0], p[2]),
          np.einsum('wijk,wi,wj->wk', D, p[0], w[1]) + np.einsum('wijk,wi,wj->wk', D, w[0], p[1])]
    return [np.stack([a, b]) for a, b in zip(z0, z1)]


yd = jets_probe(ww, pp)


def report(name, f):
    try:
        x, stats = f()
        X = (x.to_t3() if hasattr(x, 'to_t3') else x).to_dense()
        print('%-52s OK %s rel.err %.6e norm %.10f' % (name, type(x).__name__,
                                                       np.linalg.norm(X - Ad) / np.linalg.norm(Ad), np.linalg.norm(X)))
    except Exception as e:
        print('%-52s %s: %s' % (name, type(e).__name__, str(e)[:150]))


G = ut3m.UNIFORM_MANIFOLD
report("newton_cg(G, 'probe', ww, y list, ux0)", lambda: opt.newton_cg(G, 'probe', ww, yp, x0, max_newton=4))
report("newton_cg(G, 'probe', ww, y packed array, ux0)", lambda: opt.newton_cg(G, 'probe', ww, yp_packed, x0,
                                                                                max_newton=4))
report("newton_cg(G, 'apply', ww, y, ux0, val_sample=...)",
       lambda: opt.newton_cg(G, 'apply', ww, ya, x0, max_newton=4, val_sample=ww, val_data=ya))
report("newton_cg(G, 'entries', (d,)+W array, y, ux0)", lambda: opt.newton_cg(G, 'entries', index, ye, x0,
                                                                               max_newton=4))
report("newton_cg(G, 'probe_derivatives', (ww, pp), y, order=1)",
       lambda: opt.newton_cg(G, 'probe_derivatives', (ww, pp), yd, x0, order=1, max_newton=4))
report("gradient_descent(G, 'apply', ww, y, ux0)", lambda: opt.gradient_descent(G, 'apply', ww, ya, x0, n_iter=5))


def old_draw(rng):
    i = rng.choice(n, 20, replace=False)
    return [w[i] for w in ww], ya[i]


report("mc_sgd(G, 'apply', ww, y, ux0, rng, 20, draw=old)",
       lambda: opt.mc_sgd(G, 'apply', ww, ya, x0, np.random.default_rng(0), 20, draw=old_draw, max_iter=10))
report("adam(UNIFORM_COREWISE, 'apply', ww, y, ux0, rng, 20)",
       lambda: opt.adam(ut3m.UNIFORM_COREWISE, 'apply', ww, ya, x0, np.random.default_rng(0), 20, max_iter=10))


# F1 (review r1): the old form with a PACKED sample on a uniform x0 (2026.5.0's uniform layer took it)
def packed(vs, N=6):
    out = np.zeros((len(vs),) + vs[0].shape[:-1] + (N,))
    for i, v in enumerate(vs):
        out[i, ..., :v.shape[-1]] = v
    return out


report("newton_cg(G, 'probe', packed ww, y list, ux0)", lambda: opt.newton_cg(G, 'probe', packed(ww), yp, x0,
                                                                              max_newton=4))
report("newton_cg(G, 'probe', packed ww, packed y, ux0)", lambda: opt.newton_cg(G, 'probe', packed(ww), yp_packed, x0,
                                                                                max_newton=4))
report("newton_cg(G, 'apply', packed ww, y, ux0, packed val_sample)",
       lambda: opt.newton_cg(G, 'apply', packed(ww), ya, x0, max_newton=4, val_sample=packed(ww), val_data=ya))
report("newton_cg(G, 'probe_derivatives', packed (ww, pp), order=1)",
       lambda: opt.newton_cg(G, 'probe_derivatives', (packed(ww), packed(pp)), yd, x0, order=1, max_newton=4))


def old_draw_packed(rng):
    i = rng.choice(n, 20, replace=False)
    return packed([w[i] for w in ww]), ya[i]


report("mc_sgd(G, 'apply', packed ww, y, ux0, draw=old packed)",
       lambda: opt.mc_sgd(G, 'apply', packed(ww), ya, x0, np.random.default_rng(0), 20, draw=old_draw_packed,
                          max_iter=10))
report("newton_cg(G, 'apply', ww packed to N + 2 = 8, y, ux0)", lambda: opt.newton_cg(G, 'apply', packed(ww, 8), ya,
                                                                                      x0, max_newton=4))
