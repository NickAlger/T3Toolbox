#!/usr/bin/env python3
"""K4 second reviewer: the 2026.5.0 call form of the optimizers, every sample form, recorded on a tree and diffed.

    PYTHONPATH=<tree> python -B r2_old_pins.py record OUT.npz      # run every row, save the fitted dense tensors
    python3 r2_old_pins.py diff A.npz B.npz [--rtol 1e-10]         # row by row: SAME / DIFF / both raise / one raises

Written independently of the implementer's `k4/released_fits.py` (round 1's F1). Each row is one call in the old form
(`newton_cg(geometry, kind, sample, data, x0, ...)` and its siblings), which `v2026.5.0` takes natively and the branch
takes through the translation. The record is the fitted tensor's dense array (the whole fit, not a loss: a wrong
unpacking that still converges would change it) or the exception's type and first words. `diff` of the `v2026.5.0`
record against a K4 tree is the pin: every row that ran in 2026.5.0 must give the same tensor; every row refused there
must be refused (with the reason in the text).

Rows (all on uniform starts unless named): probe / apply / entries / the three derivative kinds; the sample ragged
(tuple, list), packed at the point's N, packed wider (N + 2), packed narrower (max(Ni) on a point padded to N = 8);
probe data ragged or packed; `(ww, pp)` both packed, mixed; a packed `val_sample` with packed / ragged `val_data`;
a residual weight; a stacked start (C = (2,)); gradient_descent, mc_sgd and adam with an old draw returning packed
arrays and ragged arrays; a ragged start given a packed sample (2026.5.0's answer kept?).
"""
import sys
import warnings

import numpy as np

warnings.simplefilter('ignore')


def rows():
    import t3toolbox.tucker_tensor_train as t3
    import t3toolbox.uniform_tucker_tensor_train as ut3
    import t3toolbox.uniform_manifold as ut3m
    import t3toolbox.manifold as man
    import t3toolbox.optimizers as opt

    np.random.seed(7)
    shape = (4, 5, 6)
    d = len(shape)
    A = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    Ad = A.to_dense()
    x0r = t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1))
    ux0 = ut3.UniformTuckerTensorTrain.from_t3(x0r)
    ux8 = ut3.UniformTuckerTensorTrain.from_t3(x0r, N=8)
    n = 40
    ww = [np.random.randn(n, N) / np.sqrt(N) for N in shape]
    pp = [np.random.randn(n, N) / np.sqrt(N) for N in shape]

    def pk(vs, N=6, lead=None):
        lead = vs[0].shape[:-1] if lead is None else lead
        out = np.zeros((d,) + lead + (N,))
        for i, v in enumerate(vs):
            out[(i,) + (slice(None),) * len(lead) + (slice(0, v.shape[-1]),)] = v
        return out

    def probe_dense(w):
        return [np.einsum('ijk,wj,wk->wi', Ad, w[1], w[2]), np.einsum('ijk,wi,wk->wj', Ad, w[0], w[2]),
                np.einsum('ijk,wi,wj->wk', Ad, w[0], w[1])]

    yp = probe_dense(ww)
    ya = np.einsum('ijk,wi,wj,wk->w', Ad, *ww)
    index = np.stack([np.random.randint(0, N, size=n) for N in shape])
    ye = Ad[tuple(index)]
    z1 = [np.einsum('ijk,wj,wk->wi', Ad, pp[1], ww[2]) + np.einsum('ijk,wj,wk->wi', Ad, ww[1], pp[2]),
          np.einsum('ijk,wi,wk->wj', Ad, pp[0], ww[2]) + np.einsum('ijk,wi,wk->wj', Ad, ww[0], pp[2]),
          np.einsum('ijk,wi,wj->wk', Ad, pp[0], ww[1]) + np.einsum('ijk,wi,wj->wk', Ad, ww[0], pp[1])]
    ypd = [np.stack([a, b]) for a, b in zip(yp, z1)]                         # (2, n, Ni): value, first derivative
    yad = np.stack([ya, sum(np.einsum('ijk,wi,wj,wk->w', Ad, *[pp[m] if m == k else ww[m] for m in range(3)])
                            for k in range(3))])
    G, GR = ut3m.UNIFORM_MANIFOLD, man.MANIFOLD
    nc = dict(max_newton=3)
    R = []

    def add(name, f):
        R.append((name, f))

    # newton_cg, plain kinds
    add('probe tuple / y list', lambda: opt.newton_cg(G, 'probe', tuple(ww), yp, ux0, **nc))
    add('probe list / y packed', lambda: opt.newton_cg(G, 'probe', ww, pk(yp), ux0, **nc))
    add('probe packed / y list', lambda: opt.newton_cg(G, 'probe', pk(ww), yp, ux0, **nc))
    add('probe packed / y packed', lambda: opt.newton_cg(G, 'probe', pk(ww), pk(yp), ux0, **nc))
    add('probe packed N+2 / y packed N+2', lambda: opt.newton_cg(G, 'probe', pk(ww, 8), pk(yp, 8), ux0, **nc))
    add('probe x0 N=8: packed 8 / y packed 8', lambda: opt.newton_cg(G, 'probe', pk(ww, 8), pk(yp, 8), ux8, **nc))
    add('probe x0 N=8: packed 6 / y list', lambda: opt.newton_cg(G, 'probe', pk(ww, 6), yp, ux8, **nc))
    add('probe x0 N=8: list / y list', lambda: opt.newton_cg(G, 'probe', ww, yp, ux8, **nc))
    add('probe packed / y list, weight per mode',
        lambda: opt.newton_cg(G, 'probe', pk(ww), yp, ux0, weight=np.array([1.0, 2.0, 0.5]), **nc))
    add('probe packed, val packed / val_data packed',
        lambda: opt.newton_cg(G, 'probe', pk(ww), yp, ux0, val_sample=pk(ww), val_data=pk(yp), **nc))
    add('probe list, val packed / val_data list',
        lambda: opt.newton_cg(G, 'probe', ww, yp, ux0, val_sample=pk(ww), val_data=yp, **nc))
    add('apply list', lambda: opt.newton_cg(G, 'apply', ww, ya, ux0, **nc))
    add('apply packed', lambda: opt.newton_cg(G, 'apply', pk(ww), ya, ux0, **nc))
    add('apply packed, val packed', lambda: opt.newton_cg(G, 'apply', pk(ww), ya, ux0, val_sample=pk(ww),
                                                          val_data=ya, **nc))
    add('apply packed N+2', lambda: opt.newton_cg(G, 'apply', pk(ww, 8), ya, ux0, **nc))
    add('entries array', lambda: opt.newton_cg(G, 'entries', index, ye, ux0, **nc))
    add('entries tuple of arrays', lambda: opt.newton_cg(G, 'entries', tuple(index), ye, ux0, **nc))
    # derivative kinds
    add('probe_derivatives (packed, packed) / y list',
        lambda: opt.newton_cg(G, 'probe_derivatives', (pk(ww), pk(pp)), ypd, ux0, order=1, **nc))
    add('probe_derivatives (list, list) / y list',
        lambda: opt.newton_cg(G, 'probe_derivatives', (ww, pp), ypd, ux0, order=1, **nc))
    add('probe_derivatives (packed, packed) / y packed',
        lambda: opt.newton_cg(G, 'probe_derivatives', (pk(ww), pk(pp)), pk(ypd, 6, (2, n)), ux0, order=1, **nc))
    add('probe_derivatives (packed, list) mixed',
        lambda: opt.newton_cg(G, 'probe_derivatives', (pk(ww), pp), ypd, ux0, order=1, **nc))
    add('apply_derivatives (packed, packed)',
        lambda: opt.newton_cg(G, 'apply_derivatives', (pk(ww), pk(pp)), yad, ux0, order=1, **nc))
    add('apply_derivatives (list, list)',
        lambda: opt.newton_cg(G, 'apply_derivatives', (ww, pp), yad, ux0, order=1, **nc))
    # stacked start
    uxs = ut3.UniformTuckerTensorTrain.from_t3(t3.TuckerTensorTrain.randn(shape, (2, 2, 2), (1, 2, 2, 1), (2,)))
    add('stacked C=(2,) probe packed (expected refused: stacked optimization)',
        lambda: opt.newton_cg(G, 'probe', pk(ww), yp, uxs, **nc))
    # ragged start given a packed sample
    add('RAGGED x0, probe packed', lambda: opt.newton_cg(GR, 'probe', pk(ww), yp, x0r, **nc))
    add('RAGGED x0, probe list', lambda: opt.newton_cg(GR, 'probe', ww, yp, x0r, **nc))
    # first-order optimizers
    add('gradient_descent apply packed', lambda: opt.gradient_descent(G, 'apply', pk(ww), ya, ux0, n_iter=4))
    add('gradient_descent probe packed / y packed',
        lambda: opt.gradient_descent(G, 'probe', pk(ww), pk(yp), ux0, n_iter=4))

    def draw_packed(rng):
        i = rng.choice(n, 16, replace=False)
        return pk([w[i] for w in ww]), pk([y[i] for y in yp])

    def draw_ragged(rng):
        i = rng.choice(n, 16, replace=False)
        return [w[i] for w in ww], [y[i] for y in yp]

    for name in ('mc_sgd', 'adam'):
        f = getattr(opt, name)
        add('%s probe packed, old draw packed' % name,
            lambda f=f: f(G, 'probe', pk(ww), pk(yp), ux0, np.random.default_rng(0), 16, draw=draw_packed,
                          max_iter=4))
        add('%s probe list, old draw ragged' % name,
            lambda f=f: f(G, 'probe', ww, yp, ux0, np.random.default_rng(0), 16, draw=draw_ragged, max_iter=4))
        add('%s probe packed, default draw' % name,
            lambda f=f: f(G, 'probe', pk(ww), pk(yp), ux0, np.random.default_rng(0), 16, max_iter=4))
    return R


def record(out):
    res = {}
    for name, f in rows():
        try:
            x, _ = f()
            X = x.to_t3() if hasattr(x, 'to_t3') else x
            X = X.to_dense() if hasattr(X, 'to_dense') else np.stack([t.to_dense() for t in X])
            res['OK|' + name] = np.asarray(X)
            print('%-62s OK    norm %.12f' % (name, np.linalg.norm(X)))
        except Exception as e:
            msg = '%s: %s' % (type(e).__name__, str(e).splitlines()[0][:160] if str(e) else '')
            res['RAISE|' + name] = np.array(msg)
            print('%-62s RAISE %s' % (name, msg))
    np.savez(out, **res)


def diff(a, b, rtol):
    A, B = dict(np.load(a)), dict(np.load(b))
    na = {k.split('|', 1)[1]: (k.split('|')[0], A[k]) for k in A}
    nb = {k.split('|', 1)[1]: (k.split('|')[0], B[k]) for k in B}
    bad = 0
    for name in sorted(set(na) | set(nb), key=lambda s: (s not in na, s)):
        if name not in na or name not in nb:
            print('%-62s MISSING in %s' % (name, 'A' if name not in na else 'B'))
            bad += 1
            continue
        (ka, va), (kb, vb) = na[name], nb[name]
        if ka == kb == 'OK':
            e = np.linalg.norm(vb - va) / max(np.linalg.norm(va), 1e-300) if va.shape == vb.shape else np.inf
            tag = 'SAME' if e <= rtol else 'DIFF'
            bad += tag == 'DIFF'
            print('%-62s %s  rel %.1e' % (name, tag, e))
        elif ka == kb == 'RAISE':
            print('%-62s both raise\n    A: %s\n    B: %s' % (name, str(va)[:110], str(vb)[:110]))
        else:
            bad += 1
            print('%-62s A %s, B %s: %s' % (name, ka, kb, str(vb if kb == 'RAISE' else va)[:110]))
    print('rows needing a look: %d' % bad)


if __name__ == '__main__':
    if sys.argv[1] == 'record':
        record(sys.argv[2])
    else:
        rt = float(sys.argv[sys.argv.index('--rtol') + 1]) if '--rtol' in sys.argv else 1e-10
        diff(sys.argv[2], sys.argv[3], rt)
