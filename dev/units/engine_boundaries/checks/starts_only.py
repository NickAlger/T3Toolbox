"""Do graded boundary messages need any change of the engine's STEPS, or only of its starts and one closing line?
The engine is run as it is, on two pieces of a chain, with the start of every sweep replaced from outside by what the
other piece sends (the end value of the same variable there). Compared with one call on the whole chain. Jets included."""
import contextlib, numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m, t3toolbox.tucker_tensor_train as t3
import t3toolbox.backend.sampling.sampling_variables as sv, t3toolbox.backend.sampling.sampling_steps as ss
rng = np.random.default_rng(0); np.random.seed(0)
N, n, r = (5, 6, 4, 7, 5), (3, 4, 3, 4, 3), (2, 3, 4, 3, 4, 3); k = 2; d = 5; order = (2,); F = (3,); W = (6,); K = (2,)
SWEEPS = []
@contextlib.contextmanager
def run(starts):
    """starts: {variable: its value at the end its sweep starts from}. Records every variable made."""
    made, old = {}, sv._run
    keep = ss.start_zeros, ss.start_vector, ss.start_seeded
    def _run(rule, *a, **kw):
        if rule.step[0] in ('left', 'right') and rule.name in starts:
            f = lambda *_, **__: starts[rule.name]
            ss.start_zeros = ss.start_vector = ss.start_seeded = f
        try: made[rule.name] = old(rule, *a, **kw)
        finally: ss.start_zeros, ss.start_vector, ss.start_seeded = keep
        return made[rule.name]
    sv._run = _run
    try: yield made
    finally: sv._run = old
def call(kind, frame, ww, want, starts={}, **kw):
    with run(starts) as made:
        out = sv.sampling_variables(kind, frame, ww, want, order=order, **kw)
    return out, made
err = lambda a, b: float(np.linalg.norm(flat(a) - flat(b)) / np.linalg.norm(flat(b)))
def flat(x): return np.concatenate([flat(y) for y in x]) if isinstance(x, (tuple, list)) else np.ravel(x)
def say(name, e): print('%-92s %.0e' % (name, e))
x = t3.TuckerTensorTrain.randn(N, n, r)
frame = t3m.MANIFOLD.base_point(x).frame
v = None
ww = [rng.standard_normal(F + W + (m,)) for m in N]
X, p = frame.data, (tuple(rng.standard_normal(K + (u.shape[1], m)) for u, m in zip(frame.data[1], N)), tuple(rng.standard_normal(K + (l.shape[0], l.shape[1], q.shape[2])) for l, q in zip(frame.data[2], frame.data[3])))
A, B = slice(0, k), slice(k, d)
Xa, Xb = (tuple(s[A] for s in X), tuple(s[B] for s in X))
pa, pb = (tuple(s[A] for s in p), tuple(s[B] for s in p))
end = {'left': 0, 'right': -1}
LEFT, RIGHT = ('mu', 'mu_R_dot', 'mu_tilde'), ('nu', '_frame.nu_L_dot', 'nu_tilde')

# 1. a tangent varying on both sides, on the manifold frame: probe
(whole,), _ = call('probe', X, ww, ('Jp',), coordinates=p)
_, ma = call('probe', Xa, ww[A], ('Jp',), coordinates=pa)                          # a's right messages wrong here; its left ones right
_, mb = call('probe', Xb, ww[B], ('Jp',), coordinates=pb)
toB = {q: ma[q][-1] for q in ('mu', 'mu_R_dot')}; toA = {q: mb[q][0] for q in ('nu', '_frame.nu_L_dot')}
(Ja,), _ = call('probe', Xa, ww[A], ('Jp',), toA, coordinates=pa)
(Jb,), _ = call('probe', Xb, ww[B], ('Jp',), toB, coordinates=pb)
say('probe, J p of a tangent varying in both pieces (plain and dot messages)', err((Ja, Jb), whole))

# 2. the same, apply: the value is closed with two terms
(whole,), mw = call('apply', X, ww, ('Jp',), coordinates=p)
mul = lambda f, a, b: np.stack([sum(f(a[i], b[t - i]) for i in range(t + 1)) for t in range(F[0])])    # truncated product
dotKK = lambda a, b: np.einsum('w...i,w...i->w...', a, b)
plain = lambda a: a[:, None]                                                         # an axis for K, on one coefficient
left = {q: ma[q][-1] for q in ('mu', 'mu_R_dot')}
val = mul(lambda a, b: np.einsum('wki,wi->wk', a, b), left['mu_R_dot'], toA['nu']) + mul(lambda a, b: np.einsum('wi,wki->wk', a, b), left['mu'], toA['_frame.nu_L_dot'])
say('apply, J p = mu_dot . nu + mu . nu_dot at ANY bond (the engine has the first term only)', err(val, whole))

# 3. the transpose of the probe at the frame, seeds on both sides
c = [rng.standard_normal(F + W + (m,)) for m in N]
H = lambda s: sv.HeldVariables(JtJp_seed=tuple(q[::-1] for q in c[s]))
whole, _ = call('probe', X, ww, ('JtJp',), held=H(slice(0, d)))
T = ('_Jp.mu_tilde', '_Jp.nu_tilde')
_, ma = call('probe', Xa, ww[A], ('JtJp',), held=H(A)); _, mb = call('probe', Xb, ww[B], ('JtJp',), held=H(B))
ga, _ = call('probe', Xa, ww[A], ('JtJp',), {'nu': mb['nu'][0], T[1]: mb[T[1]][0]}, held=H(A))
gb, _ = call('probe', Xb, ww[B], ('JtJp',), {'mu': ma['mu'][-1], T[0]: ma[T[0]][-1]}, held=H(B))
join = lambda a, b: tuple(tuple(a[0][i]) + tuple(b[0][i]) for i in (0, 1))
say('probe, transpose with seeds in both pieces (plain and tilde messages)', err(join(ga, gb), whole[0]))

# 4. the curvature of the probe misfit, at a corewise point, a direction in both pieces
pt = x.data; dx = tuple(tuple(rng.standard_normal(K + g.shape) for g in s) for s in pt)
cut = lambda t, s: tuple(q[s] for q in t)
H = lambda s: sv.HeldVariables(w_tilde=tuple(q[::-1] for q in c[s]))
whole, mw = call('probe', pt, ww, ('Kp',), core_directions=dx, held=H(slice(0, d)))
sweeps = [q for q in mw if q.lstrip('_raw.').startswith(('mu', 'nu'))]
_, ma = call('probe', cut(pt, A), ww[A], ('Kp',), core_directions=cut(dx, A), held=H(A))
_, mb = call('probe', cut(pt, B), ww[B], ('Kp',), core_directions=cut(dx, B), held=H(B))
isleft = lambda q: q.startswith('mu')
ka, _ = call('probe', cut(pt, A), ww[A], ('Kp',), {q: mb[q][0] for q in sweeps if not isleft(q)}, core_directions=cut(dx, A), held=H(A))
kb, _ = call('probe', cut(pt, B), ww[B], ('Kp',), {q: ma[q][-1] for q in sweeps if isleft(q)}, core_directions=cut(dx, B), held=H(B))
say('probe, exact curvature, direction and seeds in both pieces (all four grades: %s)' % ', '.join(sweeps), err(join(ka, kb), whole[0]))

# 5. the same for apply: one seed at the far end
c1 = rng.standard_normal(F + W); H1 = sv.HeldVariables(w_tilde=c1[::-1])
whole, mw = call('apply', pt, ww, ('Kp',), core_directions=dx, held=H1)
_, ma = call('apply', cut(pt, A), ww[A], ('Kp',), core_directions=cut(dx, A), held=H1)
_, mb = call('apply', cut(pt, B), ww[B], ('Kp',), core_directions=cut(dx, B), held=H1)
sweeps = [q for q in mw if q.lstrip('_raw.').startswith(('mu', 'nu'))]
ka, _ = call('apply', cut(pt, A), ww[A], ('Kp',), {q: mb[q][0] for q in sweeps if not isleft(q)}, core_directions=cut(dx, A), held=H1)
kb, _ = call('apply', cut(pt, B), ww[B], ('Kp',), {q: ma[q][-1] for q in sweeps if isleft(q)}, core_directions=cut(dx, B), held=H1)
say('apply, exact curvature in both pieces (%s)' % ', '.join(sweeps), err(join(ka, kb), whole[0]))

# 6. the point is a tangent: its L-basis right message is the dot message of the direction (0, .., 0, Hc[d-1])
point = t3m.MANIFOLD.base_point(x); cen = point.data[1]
(_, nuL), m = call('probe', X, ww, ('z', 'nu_L'), centers=cen)
zero = (tuple(0 * V for V in cen[0]), tuple(0 * h for h in cen[1][:-1]) + (cen[1][-1],))
(jp,), m2 = call('probe', X, ww, ('Jp',), coordinates=zero)
say('the point is a tangent: nu_L = the dot message nu_L_dot of the direction (0,..,0,Hc[d-1]), bonds 0..d-1', err(m2['_frame.nu_L_dot'][:-1], nuL[:-1]))
