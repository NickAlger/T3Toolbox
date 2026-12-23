"""Which coefficients of the boundary polynomial does each quantity read? Asked of the engine: record the sweeps that a
call runs. A sweep is one coefficient: plain (1), dot (e1), tilde (e2), tilde-dot (e1 e2); mu at the left end, nu at the right."""
import numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
import t3toolbox.backend.sampling.sampling_variables as sv
rng = np.random.default_rng(0); np.random.seed(0)
N, W, K = (5, 6, 4), (6,), (2,)
x = t3.TuckerTensorTrain.randn(N, (3, 4, 3), (2, 3, 3, 2)); p = t3m.MANIFOLD.base_point(x); fr, cen = p.data
co = (tuple(rng.standard_normal(K + (u.shape[1], m)) for u, m in zip(fr[1], N)), tuple(rng.standard_normal(K + (l.shape[0], l.shape[1], q.shape[2])) for l, q in zip(fr[2], fr[3])))
cd = tuple(tuple(rng.standard_normal(K + g.shape) for g in s) for s in x.data)
ww = [rng.standard_normal(W + (m,)) for m in N]
index = tuple(rng.integers(0, m, W) for m in N)
def sweeps(kind, frame, want, **kw):
    made, old = {}, sv._run
    def run(rule, *a, **k):
        made[rule.name] = rule; return old(rule, *a, **k)
    sv._run = run
    try: sv.sampling_variables(kind, frame, index if kind == 'entries' else ww, want, **kw)
    finally: sv._run = old
    out = {'left': [], 'right': []}
    for name, rule in made.items():
        if rule.step[0] in out: out[rule.step[0]].append('%s <- %s' % (name, rule.start if rule.start == 'zeros' else ' * '.join(rule.start)))
    return out
for kind in ('probe', 'apply', 'entries'):
    y = [rng.standard_normal(W + (m,)) for m in N] if kind == 'probe' else rng.standard_normal(W)
    H = lambda q: sv.HeldVariables(**{q: tuple(y) if kind == 'probe' else y})
    for title, frame, want, kw in (('z, corewise', x.data, 'z', {}), ('J p, frame', fr, 'Jp', dict(coordinates=co)), ('J^T c, frame', fr, 'JtJp', dict(held=H('JtJp_seed'))),
                                   ('J^T J p, frame', fr, 'JtJp', dict(coordinates=co)), ('g and J^T J p, frame', fr, ('g', 'JtJp'), dict(coordinates=co, centers=cen, y=y)),
                                   ('curvature, corewise', x.data, 'Kp', dict(core_directions=cd, held=H('w_tilde')))):
        s = sweeps(kind, frame, (want,) if isinstance(want, str) else want, **kw)
        print('%-8s %-22s left: %-75s right: %s' % (kind, title, ', '.join(s['left']), ', '.join(s['right'])))
