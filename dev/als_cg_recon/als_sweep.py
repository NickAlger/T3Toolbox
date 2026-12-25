"""ALS-CG from one-site engine calls, against newton_cg from the same start. A feasibility check on one small problem per
seed, not a comparison of algorithms. No jets, no stacks, numpy.   python als_sweep.py KIND SEED

State: D orthonormal, the chain orthonormal on both sides of the center Hc. A half sweep goes left to right and solves, at each
site, the Tucker core and then the TT core; the next half sweep is the same function on the reversed chain, where the left
messages just made are the right messages it needs."""
import sys, time, numpy as np
import one_core as oc
from count_ops import count                         # wraps numpy.einsum to count multiply-adds
import t3toolbox.backend.algebra.t3_constructors as tc
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.sampling.sampling_variables as sv
import t3toolbox.backend.optimization.fitting as bfit
import t3toolbox.backend.optimization.optimizers as bopt
import t3toolbox.backend.optimization.geometry as bgeo
from t3toolbox.backend.sampling.sampling_variables import BoundaryMessage, HeldVariables

kind, seed = sys.argv[1], int(sys.argv[2])
rng = np.random.default_rng(seed); np.random.seed(seed)
d, N, n, r = 5, 12, 3, 4
W = {'apply': 3000, 'entries': 5000, 'probe': 80}[kind]
shape, ranks = (N,) * d, ((n,) * d, (1,) + (r,) * (d - 1) + (1,))
def unit(x):                                             # scaled to norm 1, by its centers
    (D, U, L, R), (Vc, Hc) = fvc.t3_orthogonal_representations(x)
    return D, (Hc[0] / np.linalg.norm(Hc[0]),) + tuple(R[1:])
target, start = unit(tc.t3_corewise_randn(shape, *ranks)), unit(tc.t3_corewise_randn(shape, *ranks))
if kind == 'entries':                                    # from a random start both methods stall: start near the target
    start = unit(tuple(tuple(a + .3 * np.linalg.norm(a) / np.sqrt(a.size) * rng.standard_normal(a.shape) for a in c) for c in target))
def draw(W): return [rng.integers(0, N, W) for _ in shape] if kind == 'entries' else [rng.standard_normal((W, N)) for _ in shape]
def noisy(z, s): return [a + s * np.std(a) * rng.standard_normal(a.shape) for a in z] if kind == 'probe' else z + s * np.std(z) * rng.standard_normal(z.shape)
def value(x, ww): return sv.sampling_variables(kind, x, ww, ('z',))[0]
norm = lambda z: np.sqrt(sum(np.sum(a ** 2) for a in z)) if kind == 'probe' else np.linalg.norm(z)
minus = lambda a, b: [p - q for p, q in zip(a, b)] if kind == 'probe' else a - b
ww = draw(W); y = noisy(value(target, ww), 1e-4); vv = draw(W); yv = value(target, vv)
errors = lambda x: (norm(minus(value(x, ww), y)) / norm(y), norm(minus(value(x, vv), yv)) / norm(yv))

def leaf(D, w): return D.T[w] if kind == 'entries' else np.einsum('po,wo->wp', D, w)

def cg(A, x, g, tol, cap):                               # A x = b, from x with gradient g = A x - b
    r_ = -g; p = r_; rr = rr0 = np.sum(r_ * r_); its = 0
    while its < cap and rr > tol ** 2 * rr0:
        Ap = A(p); a = rr / np.sum(p * Ap); x = x + a * p; r_ = r_ - a * Ap
        new = np.sum(r_ * r_); p = r_ + (new / rr) * p; rr = new; its += 1
    return x, its

def half_sweep(D, G, xi, nus, y, ww, tol, cap):
    """nus[i]: the message at bond i+1 from the right: nu, and for probe also (S_R, q_R), the Gram and the data's adjoint."""
    D, G, xi = list(D), list(G), list(xi); mus = [first_message()]; its = []
    for i in range(d):
        nu, S_R, q_R = nus[i]; mu, S_L, q_L = mus[i]
        a, m, b = G[i].shape
        Q, C = np.linalg.qr(G[i].transpose(0, 2, 1).reshape(a * b, m)); U = Q.reshape(a, b, -1).transpose(0, 2, 1)
        V = C @ D[i]; eta = np.einsum('wa,aib->wib', mu, U); eta = np.einsum('wib,wb->wi', eta, nu)
        if kind == 'probe':
            S_T = oc.gram_at_tucker_edge(S_L, S_R, U, mu, nu)
            A = lambda P: oc.tucker_operator_probe(P, eta, ww[i], S_T, (1.,))
            q = np.einsum('wa,aib,wb->wi', q_L, U, nu) + np.einsum('wa,aib,wb->wi', mu, U, q_R)
            b_ = np.einsum('wi,wo->io', q, ww[i]) + np.einsum('wi,wo->io', eta, y[i])
        else:
            A = lambda P: oc.tucker_operator(P, eta, ww[i], kind=kind)[1]
            (b_,) = oc.site(kind, 0 * V, np.eye(len(V))[:, :, None], ww[i], ('V_tilde',), eta, np.ones((W, 1)), y=-y)[0]
        V, k1 = cg(A, V, A(V) - b_, tol, cap)
        Q, C = np.linalg.qr(V.T); D[i] = Q.T; G[i] = np.einsum('aib,ij->ajb', U, C.T); xi[i] = leaf(D[i], ww[i])
        if kind == 'probe':
            A = lambda P: oc.tt_operator_probe(P, D[i], mu, xi[i], nu, S_L, S_R, (1.,))
            Dy = np.einsum('io,wo->wi', D[i], y[i])
            b_ = sum(np.einsum('wa,wi,wb->aib', *t) for t in ((q_L, xi[i], nu), (mu, Dy, nu), (mu, xi[i], q_R)))
        else:
            A = lambda P: oc.tt_operator(P, mu, xi[i], nu)[1]
            (b_,) = oc.site('apply', np.eye(G[i].shape[1]), 0 * G[i], xi[i], ('H_tilde',), mu, nu, y=-y)[0]
        G[i], k2 = cg(A, G[i], A(G[i]) - b_, tol, cap); its += [k1, k2]
        if i < d - 1:
            a, m, b = G[i].shape; Q, C = np.linalg.qr(G[i].reshape(a * m, b)); G[i] = Q.reshape(a, m, -1)
            G[i + 1] = np.einsum('ab,bic->aic', C, G[i + 1])
            mus.append(pass_on(mus[i], G[i].transpose(2, 1, 0), D[i], xi[i], y, i))
    return D, G, xi, mus, its

def first_message(): return (np.ones((W, 1)),) + ((np.zeros((1, 1, W, 1, 1)), np.zeros((W, 1))) if kind == 'probe' else (None, None))
def pass_on(msg, G_apb, D, xi, y, i):                    # a message one site further; G_apb: (near bond, edge, far bond)
    v, S, q = msg
    new = np.einsum('apb,wp,wb->wa', G_apb, xi, v)
    if kind != 'probe': return new, None, None
    Dy = np.einsum('io,wo->wi', D, y[i])
    return new, oc.gram_step(S, G_apb, D, xi, v, (1.,)), np.einsum('apb,wp,wb->wa', G_apb, xi, q) + np.einsum('apb,wp,wb->wa', G_apb, Dy, v)

if __name__ == '__main__':
    dof = sum(n * (N - n) for _ in shape) + sum(ranks[1][i] * n * ranks[1][i + 1] for i in range(d)) - sum(k * k for k in ranks[1][1:-1])
    print('%s seed %d: d=%d N=%d n=%d r=%d W=%d, dof %d, numbers measured %d' % (kind, seed, d, N, n, r, W, dof, W * (d * N if kind == 'probe' else 1)))
    # ALS-CG
    count[0] = 0; t0 = time.perf_counter(); D, G = map(list, start); xi = [leaf(D[i], ww[i]) for i in range(d)]
    nus = [first_message()]
    for i in range(d - 1, 0, -1): nus.insert(0, pass_on(nus[0], G[i], D[i], xi[i], y, i))
    data, spent, rows, back, wall = (ww, y), 0, [], False, 0.
    for h in range(30 if kind != 'entries' else 12):
        D, G, xi, mus, its = half_sweep(D, G, xi, nus, data[1], data[0], .1, 10)
        spent, wall = count[0], time.perf_counter() - t0
        rows.append((spent, wall) + errors((D, G) if not back else (D[::-1], [g.transpose(2, 1, 0) for g in G[::-1]])) + (np.mean(its),))
        count[0] = spent; t0 = time.perf_counter() - wall
        if len(rows) > 1 and abs(rows[-1][2] / rows[-2][2] - 1) < 1e-3: break
        D, G, xi, nus = D[::-1], [g.transpose(2, 1, 0) for g in G[::-1]], xi[::-1], mus[::-1]; back = not back
        data = (data[0][::-1], data[1][::-1] if kind == 'probe' else data[1])
    print('ALS-CG     half sweeps %2d | ops %.2e | %5.1f s | CG per core %.1f | train %.1e | validation %.1e' % (len(rows), rows[-1][0], rows[-1][1], np.mean([q[4] for q in rows]), rows[-1][2], rows[-1][3]))
    print('   train error by half sweep: ' + ' '.join('%.0e' % q[2] for q in rows))
    # newton_cg
    batch = bfit.EntriesBatch(ww, y) if kind == 'entries' else (bfit.ApplyBatch if kind == 'apply' else bfit.ProbeBatch)((), ww, y)
    hist = []; count[0] = 0; t0 = time.perf_counter()
    x, stats = bopt.newton_cg(bgeo.ManifoldGeometryOps(), batch, tuple(map(tuple, start)), max_newton=30 if kind != 'entries' else 12, gtol_rel=1e-6,
                              callback=lambda info: hist.append((info, count[0])))
    spent, wall = count[0], time.perf_counter() - t0
    assert all(b[2] <= a[2] * (1 + 1e-9) for a, b in zip(rows, rows[1:]))     # each solve can only lower the misfit
    print('newton_cg  iterations %8d | ops %.2e | %5.1f s |                 | train %.1e | validation %.1e' % ((len(hist), spent, wall) + errors(x)))
