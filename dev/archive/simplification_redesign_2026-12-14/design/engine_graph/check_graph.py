"""Check the restated graph of GRAPH.md: every chain variable and output, by its site-indexed recurrence, in plain numpy.

Compared with
  (1) today's engine (sampling_variables) on the same data, on the overlapping range: today's frame is the new frame
      with the carriers put back, L_old = L + (Hc[d-1],), R_old = (Hc[0],) + R; new mu[i] is old mu[i], new nu[i]
      is old nu[i+1], and so on (the mapping is printed for every variable);
  (2) dense contractions, for z and Jp of the probe and apply kinds on a frame call and on a T3 call.

The new recurrences are written as GRAPH.md states them:
  - a sweep reads its store by site (L: sites 0..d-2, R: sites 1..d-1, G and every other store: 0..d-1);
  - a sweep that starts from zero has no start value: its entry is ABSENT (None here), and every term that reads an
    absent entry, or a core a store does not have, is dropped (no core is multiplied by zero);
  - every sweep starts from the ones vector of the boundary leg it starts on (any size);
  - apply's z and Jp are the closing step at site d-1 summed over the right boundary leg.
No library code is used for the new computation; the library builds a genuine frame for the dense anchors only.

Run:  PYTHONPATH=/home/nick/repos/T3Toolbox /home/nick/miniconda3/envs/t3toolbox/bin/python check_graph.py
"""
import itertools
import numpy as np

from t3toolbox.backend.sampling.sampling_variables import sampling_variables as SV
from t3toolbox.backend.algebra import fv_conversions as fvc

E = lambda s, *ops: np.einsum(s, *ops, optimize=True)


# ---------------------------------------------------------------- the terms, with absence
# Layout: a plain variable W + (1,) + C + (size,); a variable with the stack of directions W + K + C + (size,);
# a core C + its axes; a direction K + C + its axes; an input W + (1,)*(1+len(C)) + (N,). Ellipsis broadcasting.

def _ok(*xs):
    return all(x is not None for x in xs)


def mu_t(m, G, x):  return E('...a,...aib,...i->...b', m, G, x) if _ok(m, G, x) else None
def nu_t(G, x, n):  return E('...aib,...i,...b->...a', G, x, n) if _ok(G, x, n) else None
def eta_t(m, G, n): return E('...a,...aib,...b->...i', m, G, n) if _ok(m, G, n) else None
def xi_t(B, w):     return E('...io,...o->...i', B, w)
def z_t(e, B):      return E('...i,...io->...o', e, B) if _ok(e, B) else None
def H_t(m, x, n):   return E('...a,...i,...b->...aib', m, x, n).sum(0) if _ok(m, x, n) else None
def V_t(e, w):      return E('...i,...o->...io', e, w).sum(0) if _ok(e, w) else None


# ORDINARY = True: the tilde, tilde-dot and raw-dot sweeps start from an ordinary zero vector, multiplied through
# the cores that exist (GRAPH.md option A). Only a core a store does not cover makes a term absent (None): that is
# the frame's mu_R_dot at site 0, its nu_L_dot at site d-1, its eta_D_dot at sites 0 and d-1, and apply's closing
# step of mu_R_dot at d = 1. ORDINARY = False is the broad rule (every zero start absent). Both must agree.
ORDINARY = False
ZL = lambda first: np.zeros_like(first) if ORDINARY else None
ZR = lambda ones: np.zeros_like(ones) if ORDINARY else None


def add(*terms):
    terms = [t for t in terms if t is not None]
    if not terms:
        return None
    out = terms[0]
    for t in terms[1:]:
        out = out + t
    return out


def left(d, start, step):
    '''Entries 0..d-1, the left environments of the sites; step(i, carry) makes entry i+1 from site i.'''
    out = [start]
    for i in range(d - 1):
        out.append(step(i, out[i]))
    return out


def right(d, start, step):
    '''Entries 0..d-1, the right environments; step(i, carry) makes entry i-1 from site i.'''
    out = [None] * d
    out[d - 1] = start
    for i in range(d - 1, 0, -1):
        out[i - 1] = step(i, out[i])
    return out


# ---------------------------------------------------------------- the base point as a T3 (the T3 graph)

def t3_rows(kind, B, G, mu, mu_t_, xi, w, wt, B_dot=None, G_dot=None, ones_right=None):
    '''The rows with an L or D basis in their name, on a T3 with TT cores G (d entries). mu and mu_tilde (the left
    sweeps, over G[0..d-2]) are passed in: on a frame call they are the frame's own (over L). Returns a dict in the
    T3 graph's names (nu, eta, ...).'''
    d = len(G)
    out = {}
    nu = right(d, ones_right, lambda i, c: nu_t(G[i], xi[i], c))
    eta = [eta_t(mu[i], G[i], nu[i]) for i in range(d)]
    out.update(nu=nu, eta=eta)
    if kind == 'probe':
        out['z_D'] = [z_t(eta[i], B[i]) for i in range(d)]
    else:
        out['z_close'] = mu_t(mu[d - 1], G[d - 1], xi[d - 1]).sum(-1)
    if wt is not None:
        xit = [xi_t(B[i], wt[i]) for i in range(d)] if kind == 'probe' else None
        if kind == 'probe':
            nut = right(d, ZR(ones_right), lambda i, c: add(nu_t(G[i], xi[i], c), nu_t(G[i], xit[i], nu[i])))
            etat = [add(eta_t(mu_t_[i], G[i], nu[i]), eta_t(mu[i], G[i], nut[i])) for i in range(d)]
            Vt = [add(V_t(etat[i], w[i]), V_t(eta[i], wt[i])) for i in range(d)]
            Ht = [add(H_t(mu_t_[i], xi[i], nu[i]), H_t(mu[i], xit[i], nu[i]), H_t(mu[i], xi[i], nut[i]))
                  for i in range(d)]
        else:
            nut = right(d, wt[..., None] * ones_right, lambda i, c: nu_t(G[i], xi[i], c))
            etat = [eta_t(mu[i], G[i], nut[i]) for i in range(d)]
            Vt = [V_t(etat[i], w[i]) for i in range(d)]
            Ht = [H_t(mu[i], xi[i], nut[i]) for i in range(d)]
        out.update(nu_tilde=nut, eta_tilde=etat, V_tilde_corewise=Vt, H_tilde_corewise=Ht, xi_tilde=xit)
    if B_dot is None:
        return out
    # the raw dot: the direction (B_dot, G_dot) in the T3's own cores
    xid = [xi_t(B_dot[i], w[i]) for i in range(d)]
    src_mu = lambda i: add(mu_t(mu[i], G_dot[i], xi[i]), mu_t(mu[i], G[i], xid[i]))
    mud = left(d, ZL(mu[0]), lambda i, c: add(mu_t(c, G[i], xi[i]), src_mu(i)))
    src_nu = lambda i: add(nu_t(G_dot[i], xi[i], nu[i]), nu_t(G[i], xid[i], nu[i]))
    nud = right(d, ZR(ones_right), lambda i, c: add(nu_t(G[i], xi[i], c), src_nu(i)))
    etad = [add(eta_t(mud[i], G[i], nu[i]), eta_t(mu[i], G_dot[i], nu[i]), eta_t(mu[i], G[i], nud[i]))
            for i in range(d)]
    out.update(xi_dot=xid, mu_dot=mud, nu_dot=nud, eta_dot=etad)
    if kind == 'probe':
        out['Jp_raw'] = [add(z_t(etad[i], B[i]), z_t(eta[i], B_dot[i])) for i in range(d)]
    else:
        out['Jp_raw'] = add(mu_t(mud[d - 1], G[d - 1], xi[d - 1]), src_mu(d - 1)).sum(-1)
    if wt is None:
        return out
    nut, etat = out['nu_tilde'], out['eta_tilde']
    if kind == 'probe':
        xit = out['xi_tilde']
        mut = mu_t_
        xitd = [xi_t(B_dot[i], wt[i]) for i in range(d)]
        mutd = left(d, ZL(mu[0]), lambda i, c: add(
            mu_t(c, G[i], xi[i]), mu_t(mud[i], G[i], xit[i]), mu_t(mut[i], G[i], xid[i]),
            mu_t(mu[i], G[i], xitd[i]), mu_t(mut[i], G_dot[i], xi[i]), mu_t(mu[i], G_dot[i], xit[i])))
        nutd = right(d, ZR(ones_right), lambda i, c: add(
            nu_t(G[i], xi[i], c), nu_t(G[i], xit[i], nud[i]), nu_t(G[i], xid[i], nut[i]),
            nu_t(G[i], xitd[i], nu[i]), nu_t(G_dot[i], xi[i], nut[i]), nu_t(G_dot[i], xit[i], nu[i])))
        etatd = [add(eta_t(mutd[i], G[i], nu[i]), eta_t(mud[i], G[i], nut[i]), eta_t(mut[i], G[i], nud[i]),
                     eta_t(mu[i], G[i], nutd[i]), eta_t(mut[i], G_dot[i], nu[i]), eta_t(mu[i], G_dot[i], nut[i]))
                 for i in range(d)]
        Vtd = [add(V_t(etatd[i], w[i]), V_t(etad[i], wt[i])) for i in range(d)]
        fam = {'m': (mu, mut, mud, mutd), 'x': (xi, xit, xid, xitd), 'n': (nu, nut, nud, nutd)}
        Htd = []
        for i in range(d):
            terms = []
            for a, b in itertools.product('mxn', repeat=2):         # tilde on a, dot on b
                pick = lambda p: fam[p][(p == a) + 2 * (p == b)][i]
                terms.append(H_t(pick('m'), pick('x'), pick('n')))
            Htd.append(add(*terms))
        out.update(xi_tilde_dot=xitd, mu_tilde_dot=mutd, nu_tilde_dot=nutd, eta_tilde_dot=etatd)
    else:
        nutd = right(d, ZR(ones_right), lambda i, c: add(nu_t(G[i], xi[i], c), nu_t(G_dot[i], xi[i], nut[i]),
                                               nu_t(G[i], xid[i], nut[i])))
        etatd = [add(eta_t(mud[i], G[i], nut[i]), eta_t(mu[i], G_dot[i], nut[i]), eta_t(mu[i], G[i], nutd[i]))
                 for i in range(d)]
        Vtd = [V_t(etatd[i], w[i]) for i in range(d)]
        Htd = [add(H_t(mud[i], xi[i], nut[i]), H_t(mu[i], xid[i], nut[i]), H_t(mu[i], xi[i], nutd[i]))
               for i in range(d)]
        out.update(nu_tilde_dot=nutd, eta_tilde_dot=etatd)
    out.update(V_tilde_dot=Vtd, H_tilde_dot=Htd)
    return out


# ---------------------------------------------------------------- a frame call

def frame_rows(kind, frame, centers, w, y, variations=None, core_directions=None, ones_left=None, ones_right=None):
    D, U, L, R = frame
    Vc, Hc = centers
    d = len(D)
    Ls = lambda i: L[i] if i <= d - 2 else None          # the left core at site i
    Rs = lambda i: R[i - 1] if i >= 1 else None          # the right core at site i
    out = {}
    xi = [xi_t(D[i], w[i]) for i in range(d)]
    mu = left(d, ones_left, lambda i, c: mu_t(c, Ls(i), xi[i]))
    nu = right(d, ones_right, lambda i, c: nu_t(Rs(i), xi[i], c))
    eta = [eta_t(mu[i], U[i], nu[i]) for i in range(d)]
    out.update(xi=xi, mu=mu, nu=nu, eta=eta)
    if kind == 'probe':
        z = [z_t(eta[i], Vc[i]) for i in range(d)]
        r = [z[i] - y[i] for i in range(d)]
    else:
        z = mu_t(mu[d - 1], Hc[d - 1], xi[d - 1]).sum(-1)    # the closing step at site d-1
        r = z - y
    wt = r
    out.update(z=z, r=r, w_tilde=wt)
    if kind == 'probe':
        xit = [xi_t(D[i], wt[i]) for i in range(d)]
        mut = left(d, ZL(mu[0]), lambda i, c: add(mu_t(c, Ls(i), xi[i]), mu_t(mu[i], Ls(i), xit[i])))
        nut = right(d, ZR(ones_right), lambda i, c: add(nu_t(Rs(i), xi[i], c), nu_t(Rs(i), xit[i], nu[i])))
        etat = [add(eta_t(mut[i], U[i], nu[i]), eta_t(mu[i], U[i], nut[i])) for i in range(d)]
        Vt = [add(V_t(etat[i], w[i]), V_t(eta[i], wt[i])) for i in range(d)]
        Ht = [add(H_t(mut[i], xi[i], nu[i]), H_t(mu[i], xit[i], nu[i]), H_t(mu[i], xi[i], nut[i]))
              for i in range(d)]
        out.update(xi_tilde=xit, mu_tilde=mut)
    else:
        mut = None
        nut = right(d, wt[..., None] * ones_right, lambda i, c: nu_t(Rs(i), xi[i], c))
        etat = [eta_t(mu[i], U[i], nut[i]) for i in range(d)]
        Vt = [V_t(etat[i], w[i]) for i in range(d)]
        Ht = [H_t(mu[i], xi[i], nut[i]) for i in range(d)]
    out.update(nu_tilde=nut, eta_tilde=etat, V_tilde=Vt, H_tilde=Ht)
    # the base point as a T3: G = L + (Hc[d-1],), its left sweeps the frame's own
    G = tuple(L) + (Hc[d - 1],)
    B_dot, G_dot = core_directions if core_directions is not None else (None, None)
    base = t3_rows(kind, D, G, mu, mut, xi, w, wt, B_dot, G_dot, ones_right)
    rename = {'nu': 'nu_L', 'eta': 'eta_D', 'nu_tilde': 'nu_L_tilde', 'eta_tilde': 'eta_D_tilde',
              'nu_dot': 'nu_L_dot', 'eta_dot': 'eta_D_dot', 'nu_tilde_dot': 'nu_L_tilde_dot',
              'eta_tilde_dot': 'eta_D_tilde_dot', 'Jp_raw': 'Jp_raw'}
    for k, v in base.items():
        if k in rename:
            out[rename[k]] = v
        elif k in ('xi_dot', 'mu_dot', 'xi_tilde_dot', 'mu_tilde_dot', 'V_tilde_dot', 'H_tilde_dot', 'z_D',
                   'z_close'):
            out[k] = v
    if variations is None:
        return out
    V, H = variations
    xiU = [xi_t(V[i], w[i]) for i in range(d)]
    s = [add(mu_t(mu[i], H[i], xi[i]), mu_t(mu[i], U[i], xiU[i])) for i in range(d)]
    mRd = left(d, None, lambda i, c: add(mu_t(c, Rs(i), xi[i]), s[i]))
    t = [add(nu_t(H[i], xi[i], nu[i]), nu_t(U[i], xiU[i], nu[i])) for i in range(d)]
    nLd = right(d, None, lambda i, c: add(nu_t(Ls(i), xi[i], c), t[i]))
    eDd = [add(eta_t(mRd[i], Rs(i), nu[i]), eta_t(mu[i], H[i], nu[i]), eta_t(mu[i], Ls(i), nLd[i]))
           for i in range(d)]
    out.update(xi_U_dot=xiU, mu_R_dot=mRd, frame_nu_L_dot=nLd, frame_eta_D_dot=eDd)
    if kind == 'probe':
        Jp = [add(z_t(eDd[i], D[i]), z_t(eta[i], V[i])) for i in range(d)]
        xJ = [xi_t(D[i], Jp[i]) for i in range(d)]
        mJ = left(d, ZL(mu[0]), lambda i, c: add(mu_t(c, Ls(i), xi[i]), mu_t(mu[i], Ls(i), xJ[i])))
        nJ = right(d, ZR(ones_right), lambda i, c: add(nu_t(Rs(i), xi[i], c), nu_t(Rs(i), xJ[i], nu[i])))
        eJ = [add(eta_t(mJ[i], U[i], nu[i]), eta_t(mu[i], U[i], nJ[i])) for i in range(d)]
        VJ = [add(V_t(eJ[i], w[i]), V_t(eta[i], Jp[i])) for i in range(d)]
        HJ = [add(H_t(mJ[i], xi[i], nu[i]), H_t(mu[i], xJ[i], nu[i]), H_t(mu[i], xi[i], nJ[i])) for i in range(d)]
    else:
        Jp = add(mu_t(mRd[d - 1], Rs(d - 1), xi[d - 1]), s[d - 1]).sum(-1)    # the closing step at site d-1
        nJ = right(d, Jp[..., None] * ones_right, lambda i, c: nu_t(Rs(i), xi[i], c))
        eJ = [eta_t(mu[i], U[i], nJ[i]) for i in range(d)]
        VJ = [V_t(eJ[i], w[i]) for i in range(d)]
        HJ = [H_t(mu[i], xi[i], nJ[i]) for i in range(d)]
    out.update(Jp=Jp, JtJp=(VJ, HJ))
    return out


# ---------------------------------------------------------------- the comparison

rows = []


def cmp(label, new, old, shift=0, what='engine'):
    '''new: d entries (None = absent = zero); old: today's (d+1 for a chain). new[i] against old[i + shift].'''
    if not isinstance(new, (list, tuple)):
        new, old, shift = [new], [old], 0
    worst, scale = 0.0, 0.0
    for i, a in enumerate(new):
        b = np.asarray(old[i + shift])
        if a is None:
            a = np.zeros_like(b)
        a = np.asarray(a)
        if a.shape != b.shape:
            try:                                         # a size-1 K axis on an ordinary zero start broadcasts
                a = a.reshape(b.shape) if a.size == b.size else np.broadcast_to(a, b.shape)
            except ValueError:
                a = None
            if a is None:
                raise AssertionError('%s[%d]: shapes %s vs %s' % (label, i, np.shape(new[i]), b.shape))
        worst = max(worst, float(np.max(np.abs(a - b))) if a.size else 0.0)
        scale = max(scale, float(np.max(np.abs(b))) if b.size else 0.0)
    rel = worst / scale if scale else worst
    rows.append((label, len(new), 'new[i] = old[i+%d]' % shift if shift else 'new[i] = old[i]', rel, what))
    return rel


def ones_of(shape_lead, size):
    return np.ones(shape_lead + (size,))


def run(d, seed=0):
    rng = np.random.default_rng(seed)
    W, K, C = (3,), (2,), (2,)
    N = (5, 6, 7, 8, 9)[:d]
    nD = (2, 3, 4, 3, 2)[:d]
    nU = (3, 4, 2, 5, 3)[:d]
    lr = (2, 3, 4, 5, 3)[:d]        # left_ranks, by site: lr[0] = 2 is a left tail
    rr = (6, 4, 7, 3, 2)[:d]        # right_ranks, by site
    rr = rr[:d - 1] + (3,)          # rr[d-1] = 3 is a right tail
    g = lambda *s: rng.standard_normal(s)
    D = tuple(g(*C, nD[i], N[i]) for i in range(d))
    U = tuple(g(*C, lr[i], nU[i], rr[i]) for i in range(d))
    L = tuple(g(*C, lr[e], nD[e], lr[e + 1]) for e in range(d - 1))           # L[e] at site e
    R = tuple(g(*C, rr[e], nD[e + 1], rr[e + 1]) for e in range(d - 1))       # R[e] at site e + 1
    Vc = tuple(g(*C, nU[i], N[i]) for i in range(d))
    Hc = tuple(g(*C, lr[i], nD[i], rr[i]) for i in range(d))
    V = tuple(g(*K, *C, nU[i], N[i]) for i in range(d))
    H = tuple(g(*K, *C, lr[i], nD[i], rr[i]) for i in range(d))
    G_shape = [(lr[i], nD[i], lr[i + 1]) for i in range(d - 1)] + [(lr[d - 1], nD[d - 1], rr[d - 1])]
    D_dot = tuple(g(*K, *C, nD[i], N[i]) for i in range(d))
    G_dot = tuple(g(*K, *C, *G_shape[i]) for i in range(d))
    ww = tuple(g(*W, N[i]) for i in range(d))
    w = tuple(x.reshape(W + (1,) * (1 + len(C)) + (x.shape[-1],)) for x in ww)
    y_probe = tuple(g(*W, *C, N[i]) for i in range(d))
    y = tuple(x.reshape(W + (1,) + C + (x.shape[-1],)) for x in y_probe)
    lead = W + (1,) + C
    one_l, one_r = ones_of(lead, lr[0]), ones_of(lead, rr[d - 1])
    frame, centers = (D, U, L, R), (Vc, Hc)
    old_frame = (D, U, tuple(L) + (Hc[d - 1],), (Hc[0],) + tuple(R))

    # ---- probe, frame call
    new = frame_rows('probe', frame, centers, w, y, (V, H), (D_dot, G_dot), one_l, one_r)
    names = ['xi', 'mu', 'nu', 'nu_L', 'eta', 'eta_D', 'z', 'r', 'f', 'w_tilde', 'xi_tilde', 'mu_tilde', 'nu_tilde',
             'eta_tilde', 'nu_L_tilde', 'eta_D_tilde', 'V_tilde', 'H_tilde', 'g']
    old = dict(zip(names, SV('probe', old_frame, ww, names, Vc=Vc, y=y_probe)))
    t = 'probe, frame: '
    for nm in ('xi', 'eta', 'eta_D', 'z', 'r', 'w_tilde', 'xi_tilde', 'eta_tilde', 'eta_D_tilde', 'V_tilde',
               'H_tilde'):
        cmp(t + nm, new[nm], old[nm])
    for nm in ('mu', 'mu_tilde'):
        cmp(t + nm, new[nm], old[nm])
    for nm in ('nu', 'nu_L', 'nu_tilde', 'nu_L_tilde'):
        cmp(t + nm, new[nm], old[nm], shift=1)
    (z_noVc,) = SV('probe', old_frame, ww, ('z',))        # today's z without Vc: its eta_D route
    cmp(t + 'z through eta_D and D (the T3 route)', new['z_D'], z_noVc)
    fv = 0.5 * sum((ri ** 2).sum(axis=(0, 1, ri.ndim - 1)) for ri in new['r'])
    cmp(t + 'f', fv, old['f'])
    dnames = ['xi_U_dot', 'mu_R_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'Jp_norm_sq', 'JtJp_seed', 'JtJp']
    oldd = dict(zip(dnames, SV('probe', old_frame, ww, dnames, Vc=Vc, y=y_probe, variations=(V, H))))
    cmp(t + 'xi_U_dot', new['xi_U_dot'], oldd['xi_U_dot'])
    cmp(t + 'mu_R_dot', new['mu_R_dot'], oldd['mu_R_dot'])
    cmp(t + 'nu_L_dot (frame form)', new['frame_nu_L_dot'], oldd['nu_L_dot'], shift=1)
    cmp(t + 'eta_D_dot (frame form)', new['frame_eta_D_dot'], oldd['eta_D_dot'])
    cmp(t + 'Jp', new['Jp'], oldd['Jp'])
    cmp(t + 'JtJp_seed', new['Jp'], oldd['JtJp_seed'])
    cmp(t + 'JtJp V blocks', new['JtJp'][0], oldd['JtJp'][0])
    cmp(t + 'JtJp H blocks', new['JtJp'][1], oldd['JtJp'][1])
    jns = sum((j ** 2).sum(axis=(0, j.ndim - 1)) for j in new['Jp'])
    cmp(t + 'Jp_norm_sq', jns, oldd['Jp_norm_sq'])
    rnames = ['xi_dot', 'mu_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'xi_tilde_dot', 'mu_tilde_dot', 'nu_L_tilde_dot',
              'eta_D_tilde_dot', 'V_tilde_dot', 'H_tilde_dot']
    oldr = dict(zip(rnames, SV('probe', old_frame, ww, rnames, Vc=Vc, y=y_probe, core_directions=(D_dot, G_dot))))
    t2 = 'probe, frame, the base point as a T3: '
    for nm in ('xi_dot', 'eta_D_dot', 'xi_tilde_dot', 'eta_D_tilde_dot', 'V_tilde_dot', 'H_tilde_dot'):
        cmp(t2 + nm, new[nm], oldr[nm])
    for nm in ('mu_dot', 'mu_tilde_dot'):
        cmp(t2 + nm, new[nm], oldr[nm])
    for nm in ('nu_L_dot', 'nu_L_tilde_dot'):
        cmp(t2 + nm, new[nm], oldr[nm], shift=1)
    cmp(t2 + 'Jp (raw route)', new['Jp_raw'], oldr['Jp'])

    # ---- apply, frame call
    ya = g(*W, *C)
    newa = frame_rows('apply', frame, centers, w, ya.reshape(W + (1,) + C), (V, H), (D_dot, G_dot), one_l, one_r)
    an = ['z', 'r', 'w_tilde', 'mu', 'nu', 'nu_L', 'nu_tilde', 'eta_tilde', 'nu_L_tilde', 'eta_D_tilde', 'V_tilde',
          'H_tilde']
    olda = dict(zip(an, SV('apply', old_frame, ww, an, y=ya)))
    t = 'apply, frame: '
    cmp(t + 'z (closing step at site d-1)', newa['z'], olda['z'])
    cmp(t + 'z, T3 route (close through G[d-1])', newa['z_close'], olda['z'])
    cmp(t + 'r', newa['r'], olda['r'])
    cmp(t + 'mu', newa['mu'], olda['mu'])
    for nm in ('nu', 'nu_L', 'nu_tilde', 'nu_L_tilde'):
        cmp(t + nm, newa[nm], olda[nm], shift=1)
    for nm in ('eta_tilde', 'eta_D_tilde', 'V_tilde', 'H_tilde'):
        cmp(t + nm, newa[nm], olda[nm])
    ad = ['mu_R_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'JtJp']
    oldad = dict(zip(ad, SV('apply', old_frame, ww, ad, y=ya, variations=(V, H))))
    cmp(t + 'mu_R_dot', newa['mu_R_dot'], oldad['mu_R_dot'])
    cmp(t + 'nu_L_dot (frame form)', newa['frame_nu_L_dot'], oldad['nu_L_dot'], shift=1)
    cmp(t + 'eta_D_dot (frame form)', newa['frame_eta_D_dot'], oldad['eta_D_dot'])
    cmp(t + 'Jp (closing step of mu_R_dot at site d-1)', newa['Jp'], oldad['Jp'])
    cmp(t + 'JtJp V blocks', newa['JtJp'][0], oldad['JtJp'][0])
    cmp(t + 'JtJp H blocks', newa['JtJp'][1], oldad['JtJp'][1])
    ar = ['mu_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'nu_L_tilde_dot', 'eta_D_tilde_dot', 'V_tilde_dot', 'H_tilde_dot']
    oldar = dict(zip(ar, SV('apply', old_frame, ww, ar, y=ya, core_directions=(D_dot, G_dot))))
    t2 = 'apply, frame, the base point as a T3: '
    cmp(t2 + 'mu_dot', newa['mu_dot'], oldar['mu_dot'])
    for nm in ('nu_L_dot', 'nu_L_tilde_dot'):
        cmp(t2 + nm, newa[nm], oldar[nm], shift=1)
    for nm in ('eta_D_dot', 'eta_D_tilde_dot', 'V_tilde_dot', 'H_tilde_dot'):
        cmp(t2 + nm, newa[nm], oldar[nm])
    cmp(t2 + 'Jp (raw, closing step of mu_dot)', newa['Jp_raw'], oldar['Jp'])

    # ---- entries, frame call: apply at the one-hot vectors
    index = tuple(rng.integers(0, N[i], size=W) for i in range(d))
    onehot = tuple(np.eye(N[i])[index[i]] for i in range(d))
    w1 = tuple(x.reshape(W + (1,) * (1 + len(C)) + (x.shape[-1],)) for x in onehot)
    newe = frame_rows('apply', frame, centers, w1, ya.reshape(W + (1,) + C), (V, H), None, one_l, one_r)
    en = ['z', 'g', 'Jp', 'JtJp', 'mu', 'nu']
    olde = dict(zip(en, SV('entries', old_frame, index, en, y=ya, variations=(V, H))))
    t = 'entries, frame: '
    cmp(t + 'z', newe['z'], olde['z'])
    cmp(t + 'g V blocks', newe['V_tilde'], olde['g'][0])
    cmp(t + 'g H blocks', newe['H_tilde'], olde['g'][1])
    cmp(t + 'Jp', newe['Jp'], olde['Jp'])
    cmp(t + 'JtJp V blocks', newe['JtJp'][0], olde['JtJp'][0])
    cmp(t + 'JtJp H blocks', newe['JtJp'][1], olde['JtJp'][1])
    cmp(t + 'mu', newe['mu'], olde['mu'])
    cmp(t + 'nu', newe['nu'], olde['nu'], shift=1)

    # ---- the T3 graph, on a T3 with tails (boundary ranks lr[0] = 2 and rr[d-1] = 3)
    Bt, Gt = D, tuple(g(*C, *G_shape[i]) for i in range(d))
    for kind, yk in (('probe', y), ('apply', ya.reshape(W + (1,) + C))):
        xi = [xi_t(Bt[i], w[i]) for i in range(d)]
        mu = left(d, one_l, lambda i, c: mu_t(c, Gt[i], xi[i]))           # G[0..d-2]
        pre = t3_rows(kind, Bt, Gt, mu, None, xi, w, None, ones_right=one_r)
        if kind == 'probe':
            z = pre['z_D']
            wt = [z[i] - yk[i] for i in range(d)]
            xit = [xi_t(Bt[i], wt[i]) for i in range(d)]
            mut = left(d, ZL(mu[0]), lambda i, c: add(mu_t(c, Gt[i], xi[i]), mu_t(mu[i], Gt[i], xit[i])))
        else:
            z = pre['z_close']
            wt, mut = z - yk, None
        new3 = t3_rows(kind, Bt, Gt, mu, mut, xi, w, wt, D_dot, G_dot, one_r)
        names3 = ['xi', 'mu', 'nu', 'eta', 'z', 'nu_tilde', 'eta_tilde', 'g', 'xi_dot', 'mu_dot', 'nu_dot', 'eta_dot',
                  'Jp', 'eta_tilde_dot', 'nu_tilde_dot', 'Kp']
        if kind == 'probe':
            names3 += ['mu_tilde', 'xi_tilde', 'xi_tilde_dot', 'mu_tilde_dot']
        yarg = y_probe if kind == 'probe' else ya
        old3 = dict(zip(names3, SV(kind, (Bt, Gt), ww, names3, y=yarg, core_directions=(D_dot, G_dot))))
        t = '%s, T3 with tails: ' % kind
        cmp(t + 'mu', mu, old3['mu'])
        cmp(t + 'z', z, old3['z'])
        for nm in ('nu', 'nu_tilde', 'nu_dot', 'nu_tilde_dot'):
            cmp(t + nm, new3[nm], old3[nm], shift=1)
        for nm in ('eta', 'eta_tilde', 'xi_dot', 'eta_dot', 'eta_tilde_dot'):
            cmp(t + nm, new3[nm], old3[nm])
        cmp(t + 'mu_dot', new3['mu_dot'], old3['mu_dot'])
        cmp(t + 'g V blocks', new3['V_tilde_corewise'], old3['g'][0])
        cmp(t + 'g H blocks', new3['H_tilde_corewise'], old3['g'][1])
        cmp(t + 'Jp', new3['Jp_raw'], old3['Jp'])
        cmp(t + 'Kp V blocks', new3['V_tilde_dot'], old3['Kp'][0])
        cmp(t + 'Kp H blocks', new3['H_tilde_dot'], old3['Kp'][1])
        if kind == 'probe':
            cmp(t + 'mu_tilde', mut, old3['mu_tilde'])
            cmp(t + 'mu_tilde_dot', new3['mu_tilde_dot'], old3['mu_tilde_dot'])
            cmp(t + 'xi_tilde_dot', new3['xi_tilde_dot'], old3['xi_tilde_dot'])

    # ---- dense anchors: z and Jp against the dense tensors (no engine)
    def dense(Bs, Gs):
        M = np.ones(Gs[0].shape[0])
        for B_, G_ in zip(Bs, Gs):
            M = np.einsum('...a,aib,iN->...Nb', M, G_, B_)
        return M.sum(-1)

    def contract_all_but(T, wv, i):
        out = T
        for j in reversed(range(d)):
            if j == i:
                continue
            out = np.tensordot(out, wv[j], axes=([j], [0]))
        return out

    # a genuine frame and centers from a T3 (boundary 1, as the orthogonal representations make it)
    xB = tuple(g(nD[i], N[i]) for i in range(d))
    xG = tuple(g(*((1,) + G_shape[i][1:] if i == 0 else G_shape[i][:2] + ((1,) if i == d - 1 else G_shape[i][2:])))
               for i in range(d))
    (Do, Uo, Lo, Ro), (Vco, Hco) = fvc.t3_orthogonal_representations((xB, xG))
    fr, ce = (Do, Uo, Lo[:-1], Ro[1:]), (Vco, Hco)
    Vd = tuple(g(*Vco[i].shape) for i in range(d))
    Hd = tuple(g(*Hco[i].shape) for i in range(d))
    X = dense(xB, xG)
    Lf, Rf = fr[2], fr[3]
    T = 0
    for i in range(d):
        cores = list(Lf[:i]) + [Hd[i]] + list(Rf[i:])
        T = T + dense(Do, cores)
        cores = list(Lf[:i]) + [Uo[i]] + list(Rf[i:])
        T = T + dense(tuple(Do[:i]) + (Vd[i],) + tuple(Do[i + 1:]), cores)
    wv = [g(N[i]) for i in range(d)]
    wq = tuple(x.reshape((1, 1, x.shape[-1])) for x in wv)     # W = (1,), no C, no K
    o1l = np.ones((1, 1, Uo[0].shape[0])); o1r = np.ones((1, 1, Uo[d - 1].shape[-1]))
    yq = tuple(np.zeros((1, 1, N[i])) for i in range(d))
    nf = frame_rows('probe', fr, ce, wq, yq, (Vd, Hd), None, o1l, o1r)
    worst_z = max(np.max(np.abs(nf['z'][i].ravel() - contract_all_but(X, wv, i))) for i in range(d))
    worst_zD = max(np.max(np.abs(nf['z_D'][i].ravel() - contract_all_but(X, wv, i))) for i in range(d))
    worst_J = max(np.max(np.abs(nf['Jp'][i].ravel() - contract_all_but(T, wv, i))) for i in range(d))
    full = lambda A: contract_all_but(A, wv, -1)
    na = frame_rows('apply', fr, ce, wq, np.zeros((1, 1)), (Vd, Hd), None, o1l, o1r)
    rows.append(('dense: probe z, frame call (genuine frame)', d, 'vs the dense T3', worst_z / np.abs(X).max(), 'dense'))
    rows.append(('dense: probe z through eta_D, D (genuine frame)', d, 'vs the dense T3', worst_zD / np.abs(X).max(),
                 'dense'))
    rows.append(('dense: probe Jp, frame call', d, 'vs the dense tangent', worst_J / np.abs(T).max(), 'dense'))
    rows.append(('dense: apply z, frame call', 1, 'vs the dense T3',
                 abs(na['z'].item() - full(X)) / abs(full(X)), 'dense'))
    rows.append(('dense: apply Jp, frame call', 1, 'vs the dense tangent',
                 abs(na['Jp'].item() - full(T)) / abs(full(T)), 'dense'))
    # the T3 graph on a T3 with tails, dense
    Gq = tuple(x[0] for x in Gt) if C else Gt
    Bq = tuple(x[0] for x in Bt) if C else Bt
    Xt = dense(Bq, Gq)
    Bd = tuple(g(*Bq[i].shape) for i in range(d)); Gd = tuple(g(*Gq[i].shape) for i in range(d))
    Tt = 0
    for i in range(d):
        Tt = Tt + dense(Bq, tuple(Gq[:i]) + (Gd[i],) + tuple(Gq[i + 1:]))
        Tt = Tt + dense(tuple(Bq[:i]) + (Bd[i],) + tuple(Bq[i + 1:]), Gq)
    xi = [xi_t(Bq[i], wq[i]) for i in range(d)]
    ol, orr = np.ones((1, 1, Gq[0].shape[0])), np.ones((1, 1, Gq[d - 1].shape[-1]))
    mu = left(d, ol, lambda i, c: mu_t(c, Gq[i], xi[i]))
    p3 = t3_rows('probe', Bq, Gq, mu, None, xi, wq, None, Bd, Gd, orr)
    a3 = t3_rows('apply', Bq, Gq, mu, None, xi, wq, None, Bd, Gd, orr)
    rows.append(('dense: probe z, T3 with tails', d, 'vs the dense T3',
                 max(np.max(np.abs(p3['z_D'][i].ravel() - contract_all_but(Xt, wv, i))) for i in range(d))
                 / np.abs(Xt).max(), 'dense'))
    rows.append(('dense: probe Jp, T3 with tails', d, 'vs the dense pushforward',
                 max(np.max(np.abs(p3['Jp_raw'][i].ravel() - contract_all_but(Tt, wv, i))) for i in range(d))
                 / np.abs(Tt).max(), 'dense'))
    rows.append(('dense: apply z, T3 with tails', 1, 'vs the dense T3',
                 abs(a3['z_close'].item() - full(Xt)) / abs(full(Xt)), 'dense'))
    rows.append(('dense: apply Jp, T3 with tails', 1, 'vs the dense pushforward',
                 abs(a3['Jp_raw'].item() - full(Tt)) / abs(full(Tt)), 'dense'))


if __name__ == '__main__':
    import sys
    ORDINARY = '--ordinary' in sys.argv
    print('zero starts:', 'ordinary (option A)' if ORDINARY else 'absent (the broad rule)')
    results = {}
    for d in (4, 1, 2):
        rows.clear()
        run(d)
        results[d] = list(rows)
    for d in (4, 1, 2):
        worst = max(r[3] for r in results[d])
        print('d = %d: %d comparisons, worst relative difference %.1e' % (d, len(results[d]), worst))
    print()
    print('d = 4, every comparison (relative max-abs difference):')
    for label, count, mapping, rel, what in results[4]:
        print('  %-62s %3s  %-16s %.1e' % (label, count, mapping if what == 'engine' else what, rel))
    bad = [(d, r) for d in results for r in results[d] if r[3] > 1e-12]
    print()
    print('FAIL' if bad else 'all agree to 1e-12', bad[:5] if bad else '')
    sys.exit(1 if bad else 0)
