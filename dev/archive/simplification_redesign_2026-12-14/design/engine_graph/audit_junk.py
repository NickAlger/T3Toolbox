"""Audit of unused entries ("junk indices") in the restated graph, and the same audit of today's graph as a cross-check.

Method (restated graph, plain numpy, Q1 option (A): ordinary zero starts, a term omitted only where its store has
no core): every entry (variable, i) of every chain and site variable is tapped right after it is computed; for one
entry at a time the tap adds random noise, everything downstream is recomputed (inside a sweep the noise propagates to
the later entries), and the exterior outputs are compared with the unperturbed run. The exterior outputs: z (so r, f,
w_tilde's source, r_block_sumsq), g's blocks, Jp (so Jp_norm_sq), JtJp's blocks, Kp's blocks. An entry that changes
none of them is unused. Whether the engine's closure computes the variable at all in that call is read off today's
closure (the restated graph has the same rows and routes).

Cross-check (today's graph, today's engine): every public chain and site variable the closure computes is held through
HeldVariables with one entry perturbed; the outputs are recomputed by the engine. A held variable is a leaf, so its own
sweep is not rerun: an entry is unused only if it and every later entry of its chain (left chains: higher indices;
right chains: lower) change no output. The route names nu_L_dot and eta_D_dot are skipped (their rows read private
nodes, so holding the public name tests nothing).

Run:  PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python audit_junk.py
"""
import os
import sys
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_graph import mu_t, nu_t, eta_t, xi_t, z_t, H_t, V_t, add          # noqa: E402
import t3toolbox.backend.sampling.sampling_variables as sv                   # noqa: E402

TARGET = None
SEEN = []


def T(name, i, v):
    '''The tap: record the entry; perturb it if it is the target.'''
    if (name, i) not in SEEN:
        SEEN.append((name, i))
    if v is None or TARGET != (name, i):
        return v
    r = np.random.default_rng(zlib.crc32(('%s/%d' % (name, i)).encode()))
    return v + r.standard_normal(np.shape(v))


def left(name, d, start, step):
    out = [T(name, 0, start)]
    for i in range(d - 1):
        out.append(T(name, i + 1, step(i, out[i])))
    return out


def right(name, d, start, step):
    out = [None] * d
    out[d - 1] = T(name, d - 1, start)
    for i in range(d - 1, 0, -1):
        out[i - 1] = T(name, i - 1, step(i, out[i]))
    return out


def site(name, d, f):
    return [T(name, i, f(i)) for i in range(d)]


FRAME_NAMES = dict(nu='nu_L', eta='eta_D', nu_tilde='nu_L_tilde', eta_tilde='eta_D_tilde', nu_dot='_raw.nu_L_dot',
                   eta_dot='_raw.eta_D_dot', nu_tilde_dot='nu_L_tilde_dot', eta_tilde_dot='eta_D_tilde_dot')
T3_NAMES = dict(nu='nu', eta='eta', nu_tilde='nu_tilde', eta_tilde='eta_tilde', nu_dot='_raw.nu_dot',
                eta_dot='_raw.eta_dot', nu_tilde_dot='nu_tilde_dot', eta_tilde_dot='eta_tilde_dot')


def base(kind, n, B, G, Lc, mu, mut, xi, xit, w, wt, Bd, Gd, ones_r):
    '''The rows of the base point as a T3 (frame call: names n = FRAME_NAMES; T3 call: T3_NAMES). Lc: the left
    sweeps' store (the frame's L, or G). mu, mut, xi, xit, wt: given.'''
    d = len(G)
    zr = np.zeros_like(ones_r)
    zl = np.zeros_like(mu[0])
    o = {}
    nu = right(n['nu'], d, ones_r, lambda i, c: nu_t(G[i], xi[i], c))
    eta = site(n['eta'], d, lambda i: eta_t(mu[i], G[i], nu[i]))
    o['z_D'] = [z_t(eta[i], B[i]) for i in range(d)]
    if kind == 'probe':
        nut = right(n['nu_tilde'], d, zr, lambda i, c: add(nu_t(G[i], xi[i], c), nu_t(G[i], xit[i], nu[i])))
        etat = site(n['eta_tilde'], d, lambda i: add(eta_t(mut[i], G[i], nu[i]), eta_t(mu[i], G[i], nut[i])))
        o['Vc'] = [add(V_t(etat[i], w[i]), V_t(eta[i], wt[i])) for i in range(d)]
        o['Hc'] = [add(H_t(mut[i], xi[i], nu[i]), H_t(mu[i], xit[i], nu[i]), H_t(mu[i], xi[i], nut[i]))
                   for i in range(d)]
    else:
        nut = right(n['nu_tilde'], d, wt[..., None] * ones_r, lambda i, c: nu_t(G[i], xi[i], c))
        etat = site(n['eta_tilde'], d, lambda i: eta_t(mu[i], G[i], nut[i]))
        o['Vc'] = [V_t(etat[i], w[i]) for i in range(d)]
        o['Hc'] = [H_t(mu[i], xi[i], nut[i]) for i in range(d)]
    o['nu'], o['eta'] = nu, eta
    if Bd is None:
        return o
    Lc_ = lambda i: Lc[i] if i < len(Lc) else None
    xid = site('xi_dot', d, lambda i: xi_t(Bd[i], w[i]))
    a = lambda i: add(mu_t(mu[i], Gd[i], xi[i]), mu_t(mu[i], G[i], xid[i]))
    b = lambda i: add(nu_t(Gd[i], xi[i], nu[i]), nu_t(G[i], xid[i], nu[i]))
    mud = left('mu_dot', d, zl, lambda i, c: add(mu_t(c, Lc_(i), xi[i]), a(i)))
    nud = right(n['nu_dot'], d, zr, lambda i, c: add(nu_t(G[i], xi[i], c), b(i)))
    etad = site(n['eta_dot'], d, lambda i: add(eta_t(mud[i], G[i], nu[i]), eta_t(mu[i], Gd[i], nu[i]),
                                               eta_t(mu[i], G[i], nud[i])))
    if kind == 'probe':
        o['Jp_raw'] = [add(z_t(etad[i], B[i]), z_t(eta[i], Bd[i])) for i in range(d)]
        xitd = site('xi_tilde_dot', d, lambda i: xi_t(Bd[i], wt[i]))
        mutd = left('mu_tilde_dot', d, zl, lambda i, c: add(
            mu_t(c, Lc_(i), xi[i]), mu_t(mud[i], G[i], xit[i]), mu_t(mut[i], G[i], xid[i]),
            mu_t(mu[i], G[i], xitd[i]), mu_t(mut[i], Gd[i], xi[i]), mu_t(mu[i], Gd[i], xit[i])))
        nutd = right(n['nu_tilde_dot'], d, zr, lambda i, c: add(
            nu_t(G[i], xi[i], c), nu_t(G[i], xit[i], nud[i]), nu_t(G[i], xid[i], nut[i]),
            nu_t(G[i], xitd[i], nu[i]), nu_t(Gd[i], xi[i], nut[i]), nu_t(Gd[i], xit[i], nu[i])))
        etatd = site(n['eta_tilde_dot'], d, lambda i: add(
            eta_t(mutd[i], G[i], nu[i]), eta_t(mud[i], G[i], nut[i]), eta_t(mut[i], G[i], nud[i]),
            eta_t(mu[i], G[i], nutd[i]), eta_t(mut[i], Gd[i], nu[i]), eta_t(mu[i], Gd[i], nut[i])))
        Vtd = [add(V_t(etatd[i], w[i]), V_t(etad[i], wt[i])) for i in range(d)]
        fam = {'m': (mu, mut, mud, mutd), 'x': (xi, xit, xid, xitd), 'n': (nu, nut, nud, nutd)}
        Htd = []
        for i in range(d):
            terms = []
            for p in 'mxn':
                for q in 'mxn':
                    pick = lambda r: fam[r][(r == p) + 2 * (r == q)][i]
                    terms.append(H_t(pick('m'), pick('x'), pick('n')))
            Htd.append(add(*terms))
    else:
        o['Jp_raw'] = add(mu_t(mud[d - 1], G[d - 1], xi[d - 1]), a(d - 1)).sum(-1)
        nutd = right(n['nu_tilde_dot'], d, zr, lambda i, c: add(nu_t(G[i], xi[i], c), nu_t(Gd[i], xi[i], nut[i]),
                                                                nu_t(G[i], xid[i], nut[i])))
        etatd = site(n['eta_tilde_dot'], d, lambda i: add(eta_t(mud[i], G[i], nut[i]), eta_t(mu[i], Gd[i], nut[i]),
                                                          eta_t(mu[i], G[i], nutd[i])))
        Vtd = [V_t(etatd[i], w[i]) for i in range(d)]
        Htd = [add(H_t(mud[i], xi[i], nut[i]), H_t(mu[i], xid[i], nut[i]), H_t(mu[i], xi[i], nutd[i]))
               for i in range(d)]
    o['Kp'] = (Vtd, Htd)
    return o


def twins(kind, d, seed, xi, mu, nu, w, Cl, Cr, Cmid):
    '''The adjoint seeded by Jp: Cl(i), Cr(i) the left and right sweeps' cores at site i, Cmid the cores the trunk and
    blocks use (U on a frame, G on a T3); nu the plain right chain of that graph.'''
    zl, zr = np.zeros_like(mu[0]), None
    if kind == 'probe':
        sd = site('JtJp_seed', d, lambda i: seed[i])
        xJ = site('_Jp.xi_tilde', d, lambda i: xi_t(B_[0][i], sd[i]))
        zr = np.zeros_like(nu[d - 1])
        mJ = left('_Jp.mu_tilde', d, zl, lambda i, c: add(mu_t(c, Cl(i), xi[i]), mu_t(mu[i], Cl(i), xJ[i])))
        nJ = right('_Jp.nu_tilde', d, zr, lambda i, c: add(nu_t(Cr(i), xi[i], c), nu_t(Cr(i), xJ[i], nu[i])))
        eJ = site('_Jp.eta_tilde', d, lambda i: add(eta_t(mJ[i], Cmid[i], nu[i]), eta_t(mu[i], Cmid[i], nJ[i])))
        eta = [eta_t(mu[i], Cmid[i], nu[i]) for i in range(d)]
        V = [add(V_t(eJ[i], w[i]), V_t(eta[i], sd[i])) for i in range(d)]
        H = [add(H_t(mJ[i], xi[i], nu[i]), H_t(mu[i], xJ[i], nu[i]), H_t(mu[i], xi[i], nJ[i])) for i in range(d)]
    else:
        sd = T('JtJp_seed', 0, seed)
        nJ = right('_Jp.nu_tilde', d, sd[..., None] * ONES_R[0], lambda i, c: nu_t(Cr(i), xi[i], c))
        eJ = site('_Jp.eta_tilde', d, lambda i: eta_t(mu[i], Cmid[i], nJ[i]))
        V = [V_t(eJ[i], w[i]) for i in range(d)]
        H = [H_t(mu[i], xi[i], nJ[i]) for i in range(d)]
    return (V, H)


B_ = [None]
ONES_R = [None]


def frame_call(kind, X, var, cor):
    D, U, L, R = X['frame']
    Vc, Hc = X['centers']
    d = len(D)
    w, y = X['w'], X['y'][kind]
    Ls = lambda i: L[i] if i <= d - 2 else None
    Rs = lambda i: R[i - 1] if i >= 1 else None
    ol, orr = X['one_l'], X['one_r']
    B_[0], ONES_R[0] = D, orr
    zl, zr = np.zeros_like(ol), np.zeros_like(orr)
    out = {}
    xi = site('xi', d, lambda i: xi_t(D[i], w[i]))
    mu = left('mu', d, ol, lambda i, c: mu_t(c, Ls(i), xi[i]))
    nu = right('nu', d, orr, lambda i, c: nu_t(Rs(i), xi[i], c))
    eta = site('eta', d, lambda i: eta_t(mu[i], U[i], nu[i]))
    G = tuple(L) + (Hc[d - 1],)
    if kind == 'probe':
        z = [z_t(eta[i], Vc[i]) for i in range(d)]
        wt = site('w_tilde', d, lambda i: z[i] - y[i])
        xit = site('xi_tilde', d, lambda i: xi_t(D[i], wt[i]))
        mut = left('mu_tilde', d, zl, lambda i, c: add(mu_t(c, Ls(i), xi[i]), mu_t(mu[i], Ls(i), xit[i])))
        nut = right('nu_tilde', d, zr, lambda i, c: add(nu_t(Rs(i), xi[i], c), nu_t(Rs(i), xit[i], nu[i])))
        etat = site('eta_tilde', d, lambda i: add(eta_t(mut[i], U[i], nu[i]), eta_t(mu[i], U[i], nut[i])))
        Vt = [add(V_t(etat[i], w[i]), V_t(eta[i], wt[i])) for i in range(d)]
        Ht = [add(H_t(mut[i], xi[i], nu[i]), H_t(mu[i], xit[i], nu[i]), H_t(mu[i], xi[i], nut[i])) for i in range(d)]
    else:
        z = mu_t(mu[d - 1], G[d - 1], xi[d - 1]).sum(-1)
        wt = T('w_tilde', 0, z - y)
        xit = mut = None
        nut = right('nu_tilde', d, wt[..., None] * orr, lambda i, c: nu_t(Rs(i), xi[i], c))
        etat = site('eta_tilde', d, lambda i: eta_t(mu[i], U[i], nut[i]))
        Vt = [V_t(etat[i], w[i]) for i in range(d)]
        Ht = [H_t(mu[i], xi[i], nut[i]) for i in range(d)]
    out['z'], out['g'] = z, (Vt, Ht)
    bo = base(kind, FRAME_NAMES, D, G, L, mu, mut, xi, xit, w, wt,
              *(X['cdirs'] if cor else (None, None)), orr)
    if cor:
        out['Kp'] = bo['Kp']
        if not var:
            out['Jp'] = bo['Jp_raw']
    if var:
        V, H = X['vars']
        xiU = site('xi_U_dot', d, lambda i: xi_t(V[i], w[i]))
        s = [add(mu_t(mu[i], H[i], xi[i]), mu_t(mu[i], U[i], xiU[i])) for i in range(d)]
        mRd = left('mu_R_dot', d, zl, lambda i, c: add(mu_t(c, Rs(i), xi[i]), s[i]))
        if kind == 'probe':
            t = [add(nu_t(H[i], xi[i], nu[i]), nu_t(U[i], xiU[i], nu[i])) for i in range(d)]
            nLd = right('_frame.nu_L_dot', d, zr, lambda i, c: add(nu_t(Ls(i), xi[i], c), t[i]))
            eDd = site('_frame.eta_D_dot', d, lambda i: add(eta_t(mRd[i], Rs(i), nu[i]), eta_t(mu[i], H[i], nu[i]),
                                                             eta_t(mu[i], Ls(i), nLd[i])))
            Jp = [add(z_t(eDd[i], D[i]), z_t(eta[i], V[i])) for i in range(d)]
        else:
            Jp = add(mu_t(mRd[d - 1], Rs(d - 1), xi[d - 1]), s[d - 1]).sum(-1)
        out['Jp'] = Jp
        out['JtJp'] = twins(kind, d, Jp, xi, mu, nu, w, Ls, Rs, U)
    return out


def t3_call(kind, X, cor=True):
    Bt, Gt = X['t3']
    d = len(Gt)
    w, y = X['w'], X['y'][kind]
    ol, orr = X['one_l'], X['one_r']
    B_[0], ONES_R[0] = Bt, orr
    zl = np.zeros_like(ol)
    out = {}
    xi = site('xi', d, lambda i: xi_t(Bt[i], w[i]))
    mu = left('mu', d, ol, lambda i, c: mu_t(c, Gt[i], xi[i]))
    if kind == 'probe':
        # z through the T3's own nu, eta: computed twice so that the residual's chain is tapped where it is made
        nu0 = right('nu', d, orr, lambda i, c: nu_t(Gt[i], xi[i], c))
        eta0 = site('eta', d, lambda i: eta_t(mu[i], Gt[i], nu0[i]))
        z = [z_t(eta0[i], Bt[i]) for i in range(d)]
        wt = site('w_tilde', d, lambda i: z[i] - y[i])
        xit = site('xi_tilde', d, lambda i: xi_t(Bt[i], wt[i]))
        mut = left('mu_tilde', d, zl, lambda i, c: add(mu_t(c, Gt[i], xi[i]), mu_t(mu[i], Gt[i], xit[i])))
    else:
        z = mu_t(mu[d - 1], Gt[d - 1], xi[d - 1]).sum(-1)
        wt, xit, mut = T('w_tilde', 0, z - y), None, None
    bo = base(kind, T3_NAMES, Bt, Gt, Gt[:d - 1], mu, mut, xi, xit, w, wt, *(X['cdirs'] if cor else (None, None)),
              orr)
    out['z'] = z
    out['g'] = (bo['Vc'], bo['Hc'])
    if cor:
        out['Jp'] = bo['Jp_raw']
        out['Kp'] = bo['Kp']
        out['JtJp'] = twins(kind, d, bo['Jp_raw'], xi, mu, bo['nu'], w, lambda i: Gt[i], lambda i: Gt[i], Gt)
    return out


def flat(x):
    if x is None:
        return []
    if isinstance(x, (list, tuple)):
        return [a for e in x for a in flat(e)]
    return [np.asarray(x).ravel()]


def changed(a, b):
    fa, fb = flat(a), flat(b)
    return any(np.max(np.abs(p - q)) > 1e-9 * (1 + np.max(np.abs(q))) for p, q in zip(fa, fb))


def make(d, seed=0):
    rng = np.random.default_rng(seed)
    W, K, C = (3,), (2,), (2,)
    N, nD, nU = (5, 6, 7, 8)[:d], (2, 3, 4, 3)[:d], (3, 4, 2, 5)[:d]
    lr = (2, 3, 4, 5)[:d]
    rr = (6, 4, 7)[:d - 1] + (3,)
    g = lambda *s: rng.standard_normal(s)
    D = tuple(g(*C, nD[i], N[i]) for i in range(d))
    U = tuple(g(*C, lr[i], nU[i], rr[i]) for i in range(d))
    L = tuple(g(*C, lr[e], nD[e], lr[e + 1]) for e in range(d - 1))
    R = tuple(g(*C, rr[e], nD[e + 1], rr[e + 1]) for e in range(d - 1))
    Vc = tuple(g(*C, nU[i], N[i]) for i in range(d))
    Hc = tuple(g(*C, lr[i], nD[i], rr[i]) for i in range(d))
    Gs = [(lr[i], nD[i], lr[i + 1]) for i in range(d - 1)] + [(lr[d - 1], nD[d - 1], rr[d - 1])]
    X = dict(frame=(D, U, L, R), centers=(Vc, Hc),
             vars=(tuple(g(*K, *C, nU[i], N[i]) for i in range(d)), tuple(g(*K, *C, lr[i], nD[i], rr[i]) for i in range(d))),
             cdirs=(tuple(g(*K, *C, nD[i], N[i]) for i in range(d)), tuple(g(*K, *C, *Gs[i]) for i in range(d))),
             t3=(D, tuple(g(*C, *Gs[i]) for i in range(d))))
    ww = tuple(g(*W, N[i]) for i in range(d))
    index = tuple(rng.integers(0, N[i], size=W) for i in range(d))
    yp = tuple(g(*W, *C, N[i]) for i in range(d))
    ya = g(*W, *C)
    lead = W + (1,) + C
    X.update(one_l=np.ones(lead + (lr[0],)), one_r=np.ones(lead + (rr[d - 1],)), ww=ww, index=index, yp=yp, ya=ya,
             N=N)
    X['y'] = {'probe': tuple(v.reshape(W + (1,) + C + (v.shape[-1],)) for v in yp),
              'apply': ya.reshape(W + (1,) + C), 'entries': ya.reshape(W + (1,) + C)}
    return X


CALLS = (('frame', 'variations', True, False), ('frame', 'core_directions', False, True),
         ('frame', 'both', True, True), ('T3', 'core_directions', False, True))
WANT = {('frame', 'variations'): ('z', 'g', 'Jp', 'JtJp'), ('frame', 'core_directions'): ('z', 'g', 'Jp', 'Kp'),
        ('frame', 'both'): ('z', 'g', 'Jp', 'JtJp', 'Kp'), ('T3', 'core_directions'): ('z', 'g', 'Jp', 'Kp', 'JtJp')}


def closure_names(kind, call, X):
    D, U, L, R = X['frame']
    Vc, Hc = X['centers']
    d = len(D)
    old = (D, U, tuple(L) + (Hc[d - 1],), (Hc[0],) + tuple(R))
    frm = X['t3'] if call[0] == 'T3' else old
    y = X['yp'] if kind == 'probe' else X['ya']
    var = X['vars'] if call[1] in ('variations', 'both') else None
    cor = X['cdirs'] if call[1] in ('core_directions', 'both') else None
    rules = sv._closure_facts(kind, frm, WANT[call], (), y, var, cor, Vc if call[0] == 'frame' else None, None)[-1]
    return {r.name for r in rules}


def computed(name, C):
    alts = {name, '_' + name + '_top', name + '_top'}
    return bool(alts & C)


def run_restated(kind, call, X):
    global TARGET
    fr, dirs = call
    var, cor = dirs in ('variations', 'both'), dirs in ('core_directions', 'both')
    Xk = dict(X)
    if kind == 'entries':
        Xk['w'] = tuple(np.eye(n)[ix].reshape((3, 1, 1, n)) for n, ix in zip(X['N'], X['index']))
    else:
        Xk['w'] = tuple(v.reshape((3, 1, 1, v.shape[-1])) for v in X['ww'])
    fn = (lambda: frame_call(kind, Xk, var, cor)) if fr == 'frame' else (lambda: t3_call(kind, Xk))
    TARGET = None
    SEEN.clear()
    ref = fn()
    entries = list(SEEN)
    C = closure_names(kind, call, X)
    res = {}
    for e in entries:
        TARGET = e
        new = fn()
        TARGET = None
        used = [k for k in ref if changed(new[k], ref[k])]
        res[e] = (computed(e[0], C), used)
    return res


# ---------------------------------------------------------------- today's graph, today's engine, through held

CHAINS_LEFT = {'mu', 'mu_tilde', 'mu_R_dot', 'mu_dot', 'mu_tilde_dot'}


def run_today(kind, call, X):
    D, U, L, R = X['frame']
    Vc, Hc = X['centers']
    d = len(D)
    old = (D, U, tuple(L) + (Hc[d - 1],), (Hc[0],) + tuple(R))
    frm = X['t3'] if call[0] == 'T3' else old
    sample = X['index'] if kind == 'entries' else X['ww']
    y = X['yp'] if kind == 'probe' else X['ya']
    kw = dict(y=y, Vc=Vc if call[0] == 'frame' else None,
              variations=X['vars'] if call[1] in ('variations', 'both') else None,
              core_directions=X['cdirs'] if call[1] in ('core_directions', 'both') else None)
    want = WANT[call]
    ref = sv.sampling_variables(kind, frm, sample, want, **kw)
    names = sorted(sv.computed_names(kind, frm, sample, want, **kw) - set(want)
                   - {'r', 'f', 'Jp_norm_sq', 'V_tilde', 'H_tilde', 'V_tilde_dot', 'H_tilde_dot', 'nu_L_dot',
                      'eta_D_dot', 'nu_dot', 'eta_dot', 'w'})
    res = {}
    for nm in names:
        (val,) = sv.sampling_variables(kind, frm, sample, (nm,), **kw)
        if not isinstance(val, (tuple, list)):
            val = (val,)
            single = True
        else:
            single = False
        flags = []
        for k in range(len(val)):
            r = np.random.default_rng(k + 7)
            pert = list(val)
            pert[k] = pert[k] + r.standard_normal(np.shape(pert[k]))
            held = sv.HeldVariables(**{nm: pert[0] if single else tuple(pert)})
            new = sv.sampling_variables(kind, frm, sample, want, held=held, **kw)
            flags.append(any(changed(a, b) for a, b in zip(new, ref)))
        n = len(flags)
        for k in range(n):        # the chain rule: an entry feeds its own sweep's later entries
            later = range(k, n) if nm in CHAINS_LEFT else range(0, k + 1)
            is_chain = len(val) == d + 1
            used = flags[k] or (is_chain and any(flags[j] for j in later))
            res[(nm, k)] = (n, used)
    return res


if __name__ == '__main__':
    kinds = ('probe', 'apply', 'entries')
    print('RESTATED GRAPH (option A): entries the closure computes that change no exterior output')
    summary = {}
    for d in (4, 1, 2):
        X = make(d)
        for kind in kinds:
            for call in CALLS:
                res = run_restated(kind, (call[0], call[1]), X)
                junk = [e for e, (comp, used) in res.items() if comp and not used]
                notcomp = [e for e, (comp, used) in res.items() if not comp]
                summary[d, kind, call[:2]] = (junk, notcomp, res)
                print('  d=%d %-7s %-5s %-15s unused: %s' % (d, kind, call[0], call[1],
                                                             ', '.join('%s[%d]' % e for e in junk) or 'none'))
    print()
    print('TODAY\'S GRAPH (today\'s engine, held): entries no exterior output depends on')
    for d in (4, 1, 2):
        X = make(d)
        for kind in kinds:
            for call in CALLS:
                res = run_today(kind, (call[0], call[1]), X)
                junk = [e for e, (n, used) in res.items() if not used]
                print('  d=%d %-7s %-5s %-15s unused: %s' % (d, kind, call[0], call[1],
                                                             ', '.join('%s[%d]' % e for e in junk) or 'none'))
