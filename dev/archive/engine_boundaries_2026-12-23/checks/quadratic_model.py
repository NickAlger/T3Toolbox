"""The local quadratic model f + g.p + 0.5 |Jp|^2 (block weights included) in one engine call, on a whole chain and on
two pieces with a moving tilde at the cut; the sweeps it runs; and g, then J^T M J p, in two calls with variables held."""
import contextlib, numpy as np, t3toolbox.tucker_tensor_train as t3, t3toolbox.manifold as t3m
import t3toolbox.backend.sampling.sampling_variables as sv, t3toolbox.backend.sampling.sampling_steps as ss
rng = np.random.default_rng(0); np.random.seed(0)
N, W, d, k = (5, 6, 4, 7), (6,), 4, 2
x = t3.TuckerTensorTrain.randn(N, (3, 4, 3, 4), (2, 3, 4, 3, 2)); fr, cen = t3m.MANIFOLD.base_point(x).data
p = (tuple(rng.standard_normal((u.shape[1], m)) for u, m in zip(fr[1], N)), tuple(rng.standard_normal((l.shape[0], l.shape[1], q.shape[2])) for l, q in zip(fr[2], fr[3])))
ww, y = [rng.standard_normal(W + (m,)) for m in N], [rng.standard_normal(W + (m,)) for m in N]; bw = np.array([1., 2., .5, 3.])
ran = {}
@contextlib.contextmanager
def starts(given):
    old, keep = sv._run, (ss.start_zeros, ss.start_vector); ran.clear()
    def run(rule, *a, **kw):
        if rule.step[0] in ('left', 'right') and rule.name in given: ss.start_zeros = ss.start_vector = lambda *_, **__: given[rule.name]
        try: ran[rule.name] = old(rule, *a, **kw)
        finally: ss.start_zeros, ss.start_vector = keep
        return ran[rule.name]
    sv._run = run
    try: yield
    finally: sv._run = old
cut = lambda t, s: tuple(q[s] for q in t)
def model(s, given={}, want=('f', 'g', 'Jp_norm_sq')):
    with starts(given): return sv.sampling_variables('probe', cut(fr, s), ww[s], want, coordinates=cut(p, s), centers=cut(cen, s), y=y[s], block_weight=bw[s])
dot = lambda a, b: sum(float(np.sum(u * v)) for s, t in zip(a, b) for u, v in zip(s, t))
val = lambda out, s: float(np.sum(out[0])) + dot(out[1], cut(p, s)) + 0.5 * float(np.sum(out[2]))
S, A, B = slice(0, d), slice(0, k), slice(k, d)
out = model(S); whole = val(out, S); names = [q for q in ran if 'mu' in q or 'nu' in q]
(JtJp,) = model(S, want=('JtJp',)); print('0.5 |Jp|^2 = 0.5 p.J^T M J p    %.0e' % abs(np.sum(out[2]) / dot(JtJp, p) - 1))
print('sweeps of one call for f, g, |Jp|^2 :', names)
def send(q, s, given): model(s, given); return dict(ran)
a, b = send(0, A, {}), send(0, B, {})                                     # plain and dot: right after one exchange
L = {q: a[q][-1] for q in names if 'mu' in q and 'tilde' not in q}; R = {q: b[q][0] for q in names if 'nu' in q and 'tilde' not in q}
a, b = send(0, A, R), send(0, B, L)                                       # then the residual is right, and so are the tildes
L['mu_tilde'] = a['mu_tilde'][-1]; R['nu_tilde'] = b['nu_tilde'][0]
print('two pieces, their models added     %.0e' % abs((val(model(A, R), A) + val(model(B, L), B)) / whole - 1))
hv = sv.sampling_variables('probe', fr, ww, ('xi', 'mu', 'nu', 'eta', 'g'), centers=cen, y=y, block_weight=bw)
with starts({}):
    (h,) = sv.sampling_variables('probe', fr, ww, ('JtJp',), coordinates=p, block_weight=bw, held=sv.HeldVariables(**dict(zip(('xi', 'mu', 'nu', 'eta'), hv))))
print('J^T M J p with xi, mu, nu, eta held: %.0e; its sweeps: %s' % (abs(dot(h, p) / dot(JtJp, p) - 1), [q for q in ran if 'mu' in q or 'nu' in q]))
