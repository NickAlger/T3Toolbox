"""Who reads the outgoing end of a sweep (mu[d] and its variants, nu[0] and its variants), and who the incoming one (mu[0], nu[d])?
That entry is set to nan as soon as the sweep has run (the sweep itself is not disturbed); a result that is nan has read it."""
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
import t3toolbox.backend.sampling.sampling_variables as sv
rng = np.random.default_rng(0); np.random.seed(0)
N, W, K = (5, 6, 4), (6,), (2,)
x = t3.TuckerTensorTrain.randn(N, (3, 4, 3), (2, 3, 3, 2)); fr, cen = t3m.MANIFOLD.base_point(x).data
co = (tuple(rng.standard_normal(K + (u.shape[1], m)) for u, m in zip(fr[1], N)), tuple(rng.standard_normal(K + (l.shape[0], l.shape[1], q.shape[2])) for l, q in zip(fr[2], fr[3])))
cd = tuple(tuple(rng.standard_normal(K + g.shape) for g in s) for s in x.data)
ww, index = [rng.standard_normal(W + (m,)) for m in N], tuple(rng.integers(0, m, W) for m in N)
isnan = lambda v: any(isnan(u) for u in v) if isinstance(v, (tuple, list)) else bool(np.isnan(v).any())
def poisoned(value, at):
    value = [np.array(v, dtype=float) for v in value]; value[at][...] = np.nan; return tuple(value)
def readers(kind, frame, wants, which, **kw):
    """{result: the sweeps whose outgoing (or incoming) end it reads}"""
    out = {}
    sample = index if kind == 'entries' else ww
    for want in wants:
        names, old = [], sv._run
        def run(rule, *a, **k):
            v = old(rule, *a, **k)
            if rule.step[0] in ('left', 'right'):
                if target is None: names.append(rule.name)
                elif rule.name == target: v = poisoned(v, (-1 if which == 'out' else 0) if rule.step[0] == 'left' else (0 if which == 'out' else -1))
            return v
        sv._run = run
        try:
            target = None; sv.sampling_variables(kind, frame, sample, (want,), **kw)
            hit = []
            for target in list(names):
                if isnan(sv.sampling_variables(kind, frame, sample, (want,), **kw)): hit.append(target)
        finally: sv._run = old
        out[want] = hit
    return out
for which in ('out', 'in'):
    print('--- the %s end' % ('OUTGOING' if which == 'out' else 'INCOMING'))
    for kind in ('probe', 'apply', 'entries'):
        y = tuple(rng.standard_normal(W + (m,)) for m in N) if kind == 'probe' else rng.standard_normal(W)
        for title, frame, wants, kw in (('frame', fr, ('z', 'g', 'Jp', 'JtJp'), dict(coordinates=co, centers=cen, y=y)), ('corewise', x.data, ('z', 'g', 'Jp', 'JtJp', 'Kp'), dict(core_directions=cd, y=y))):
            r = readers(kind, frame, wants, which, **kw)
            print('%-8s %-9s %s' % (kind, title, '; '.join('%s: %s' % (w, ', '.join(q) or 'none') for w, q in r.items())))
