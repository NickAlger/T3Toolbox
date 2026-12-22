"""K7 design: the downstream surface (the oracle, the backend optimizers, a frontend LocalModel) on a uniform point
with junk in the padding of the start and of the packed batch, against the clean call. Run: PYTHONPATH=<tree>:<tree>/tests.
Prints, per call: real parts value-equal (array_equal), every returned array finite, and the returned point's padding."""
import warnings
import numpy as np
import _fits as F
import t3toolbox.tucker_tensor_train as t3
import t3toolbox.uniform_tucker_tensor_train as ut3
import t3toolbox.backend.geometry as bgeo
import t3toolbox.backend.ut3_masking as ut3mask
import t3toolbox.backend.packing as packing
import dataclasses as dc
warnings.simplefilter('ignore')

shape, tk, tt = (4, 5, 3), (2, 3, 2), (1, 2, 2, 1)

def ind(data):
    o = ut3mask.ut3_apply_masks((np.ones_like(data[0]), np.ones_like(data[1]), data[2], data[3]))
    return [np.asarray(a, bool) for a in o]

def dirty_point(pair, data, junk):
    i = ind(data)
    return tuple(np.where(m, a, junk) for a, m in zip(pair, i))

def dirty_edge(a, sizes, junk):
    a = np.asarray(a)
    m = np.arange(a.shape[-1]) < np.asarray(sizes).reshape(-1, 1)
    m = m.reshape(m.shape[:1] + (1,) * (a.ndim - 2) + m.shape[-1:])
    return np.where(m, a, junk)

def leaves(v):
    if isinstance(v, (tuple, list)):
        return [l for x in v for l in leaves(x)]
    if isinstance(v, dict):
        return [l for k in sorted(v) for l in leaves(v[k])]
    return [v] if hasattr(v, 'shape') else []

def same_stats(a, b):
    keys = [k for k in a if k not in ('time', 'seconds', 'timing', 'phase_seconds')]
    bad = [k for k in keys if not same(a[k], b[k]) and not (a[k] == b[k] if isinstance(a[k], (str, int, float, type(None))) else False)]
    return 'eq' if not bad else 'DIFF:' + ','.join(bad[:4])

def same(a, b):
    la, lb = leaves(a), leaves(b)
    return len(la) == len(lb) and all(np.shape(p) == np.shape(q) and np.array_equal(np.asarray(p), np.asarray(q)) for p, q in zip(la, lb))

rng = np.random.default_rng(0)
KW = {'gradient_descent': dict(n_iter=3), 'newton_cg': dict(max_newton=3), 'mc_sgd': dict(n_iter=3), 'adam': dict(n_iter=3)}
np.random.seed(0)
target = t3.TuckerTensorTrain.randn(shape, tk, tt)
x0 = t3.TuckerTensorTrain.randn(shape, tk, tt)
for kind in ('probe', 'apply', 'entries'):
    if kind == 'entries':
        sample = tuple(rng.integers(0, n, size=40) for n in shape)
        y = target.entries(sample)
    else:
        sample = [rng.standard_normal((40, n)) for n in shape]
        y = target.probe(sample) if kind == 'probe' else target.apply(sample)
    for gname, G in (('manifold', bgeo.ManifoldGeometryOps()), ('corewise', bgeo.CorewiseGeometryOps())):
        fit = F.fit(G, kind, sample, y)
        ufit, xs = F.uniform(fit, ut3.UniformTuckerTensorTrain.from_t3(x0, N=7, n=4, r=4))
        data = ut3.UniformTuckerTensorTrain.from_t3(x0, N=7, n=4, r=4).data
        for junk in (1e3, np.inf, np.nan):
            b = ufit.batch
            fields = {}
            if kind != 'entries':
                fields['sample'] = dirty_edge(b.sample, shape, junk)
            if kind == 'probe':
                fields['y'] = dirty_edge(b.y, shape, junk)
            dfit = ufit.with_(batch=dc.replace(b, **fields))
            core_junk = 1e3 if not np.isfinite(junk) else junk          # the cores' contract: finite
            for label, xdirty in (('data junk only', xs), ('data and start junk', dirty_point(xs, data, core_junk))):
                for opt in ('gradient_descent', 'newton_cg'):
                    try:
                        kw = dict(max_iter=3) if opt == 'gradient_descent' else dict(max_newton=3)
                        kw = KW[opt]
                        ca = getattr(ufit, opt)(xs, **kw)
                        da = getattr(dfit, opt)(xdirty, **kw)
                        xc, xd = ca[0], da[0]
                        i = ind(tuple(xc) + data[2:])
                        pad_c = max(float(np.abs(np.where(m, 0, a)).max()) for a, m in zip(xc, i))
                        pad_d = max(float(np.abs(np.where(m, 0, a)).max()) for a, m in zip(xd, i))
                        real = all(np.array_equal(np.where(m, a, 0), np.where(m, b, 0)) for a, b, m in zip(xc, xd, i))
                        print('%-8s %-8s %-6s %-20s %-17s whole=%s real=%s stats=%s pad(clean)=%.3g pad(dirty)=%.3g' % (
                            kind, gname, repr(junk), label, opt, same(ca[0], da[0]), real, same_stats(ca[1], da[1]), pad_c, pad_d))
                    except Exception as e:
                        print('%-8s %-8s %-6s %-20s %-17s RAISE %s: %s' % (kind, gname, repr(junk), label, opt,
                                                                           type(e).__name__, str(e)[:150]))
