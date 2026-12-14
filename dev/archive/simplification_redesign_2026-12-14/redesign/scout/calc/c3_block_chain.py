"""Claim 3: the block chain C_i = [[L_i, S_i], [0, R_i]].

(a) dense block 3-tensors: [1 0] C_0 ... C_(d-1) [0 1]^T is the tangent's open tensor (and tv_to_dense closed);
(b) segments compose: P(a..b) P(b+1..c) = P(a..c), and the top-right block of P(a..b) is the hole sum over a..b;
(c) sampled (mode legs contracted with sample vectors): [mu, mu_R_dot] from [1, 0] and [nu_L_dot, nu] from [0, 1]
    reproduce today's engine at every bond (today's frame, carriers in place, as the engine reads them);
(d) L = R = G: the block chain is the corewise tangent (derivative of the cores-to-tensor map), by complex step.
"""
import numpy as np
from common import *
from t3toolbox.backend.algebra import tv_operations as tvo
from t3toolbox.backend.sampling.sampling_variables import sampling_variables as SV

rng = np.random.default_rng(3)


def block_core(Lc, S, Rc):
    """Dense block 3-tensor [[L, S], [0, R]] with the mode axis in the middle: (aL + aR, N, bL + bR)."""
    aL, N, bL = Lc.shape
    aR, _, bR = Rc.shape
    C = np.zeros((aL + aR, N, bL + bR))
    C[:aL, :, :bL] = Lc
    C[:aL, :, bL:] = S
    C[aL:, :, bL:] = Rc
    return C


def slot_dense(frame, coords, i):
    D, U, L, R = frame
    V, H = coords
    return E('aib,iN->aNb', H[i], D[i]) + E('aib,iN->aNb', U[i], V[i])


def block_cores(frame, coords):
    D, U, L, R = frame
    return [block_core(E('aib,iN->aNb', L[i], D[i]), slot_dense(frame, coords, i), E('aib,iN->aNb', R[i], D[i]))
            for i in range(len(D))]


def segment(Cs):
    return chain_open(Cs)


rows = []
for d in (1, 2, 4):
    for (a0, ad), squash in (((1, 1), True), ((2, 3), False)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        frame_old, centers = today(B, G, squash=squash)
        frame, _, _ = genuine(frame_old, centers)
        v = random_coords(rng, centers)
        Cs = block_cores(frame, v)
        P = segment(Cs)
        rL0 = frame[2][0].shape[0]; rRd = frame[3][-1].shape[-1]
        top_right = P[:rL0, ..., -rRd:]                    # [1 0] P [0 1]^T with the boundary legs open
        Topen = tangent_open(frame, v)
        lib = tvo.tv_to_dense(frame_old, v)
        e_open = rel(top_right, Topen)
        e_lib = rel(close_ones(top_right), lib)
        # segments
        worst_seg, worst_tr = 0.0, 0.0
        for a in range(d):
            for b in range(a, d):
                Pab = segment(Cs[a:b + 1])
                for c in range(b + 1, d):
                    Pbc = segment(Cs[b + 1:c + 1])
                    Pac = segment(Cs[a:c + 1])
                    worst_seg = max(worst_seg, rel(np.tensordot(Pab, Pbc, axes=([-1], [0])), Pac))
                # top-right of the segment = holes a..b of the segment's own frame slice
                sl = tuple(tuple(s[a:b + 1]) for s in frame)
                vs = tuple(tuple(s[a:b + 1]) for s in v)
                rLa = sl[2][0].shape[0]; rRb = sl[3][-1].shape[-1]
                worst_tr = max(worst_tr, rel(Pab[:rLa, ..., -rRb:], tangent_open(sl, vs)))
        rows.append((d, (a0, ad), 'squashed' if squash else 'open', P.shape, e_open, e_lib, worst_seg, worst_tr))
table('3a/3b. Dense block chain against the tangent; segments compose',
      ['d', '(r0, rd)', 'boundary', 'block product shape', 'top-right vs open tangent (mine)',
       'closed top-right vs tv_to_dense', 'max P(a..b)P(b+1..c) vs P(a..c)', 'max top-right of P(a..b) vs slice tangent'],
      rows)

# ---------------------------------------------------------------- (c) the sampled block chain against the engine
rows = []
W, K = 3, 2
for d in (1, 2, 4):
    N, n, r = sizes(d)
    B, G = random_t3(rng, N, n, r)
    frame_old, centers = today(B, G)
    D, U, L, R = frame_old
    Vc, Hc = centers
    V = tuple(rng.standard_normal((K,) + x.shape) for x in Vc)
    H = tuple(rng.standard_normal((K,) + x.shape) for x in Hc)
    ww = tuple(rng.standard_normal((W, N[i])) for i in range(d))
    names = ['mu', 'nu', 'mu_R_dot', 'nu_L_dot', 'Jp']
    out = dict(zip(names, SV('probe', frame_old, ww, names, Vc=Vc, variations=(V, H))))
    outa = dict(zip(['mu', 'mu_R_dot', 'Jp'], SV('apply', frame_old, ww, ['mu', 'mu_R_dot', 'Jp'], variations=(V, H))))
    worst = {k: 0.0 for k in ('mu', 'mu_R_dot', 'nu', 'nu_L_dot', 'apply Jp')}
    for w in range(W):
        for k in range(K):
            xi = [D[i] @ ww[i][w] for i in range(d)]
            Lm = [E('aib,i->ab', L[i], xi[i]) for i in range(d)]
            Rm = [E('aib,i->ab', R[i], xi[i]) for i in range(d)]
            Sm = [E('aib,i->ab', H[i][k], xi[i]) + E('aib,i->ab', U[i], V[i][k] @ ww[i][w]) for i in range(d)]
            Cm = [np.block([[Lm[i], Sm[i]], [np.zeros((Rm[i].shape[0], Lm[i].shape[1])), Rm[i]]]) for i in range(d)]
            # left environments from [1, 0] at bond 0
            e = np.concatenate([np.ones(L[0].shape[0]), np.zeros(R[0].shape[0])])
            for b in range(d + 1):
                if b > 0:
                    e = e @ Cm[b - 1]
                nL = L[b].shape[0] if b < d else L[d - 1].shape[-1]
                worst['mu'] = max(worst['mu'], rel(e[:nL], out['mu'][b][w]))
                worst['mu_R_dot'] = max(worst['mu_R_dot'], rel(e[nL:], out['mu_R_dot'][b][w, k]))
            worst['apply Jp'] = max(worst['apply Jp'], rel(e[nL:].sum(), outa['Jp'][w, k]))
            # right environments from [0, 1] at bond d
            f = np.concatenate([np.zeros(L[d - 1].shape[-1]), np.ones(R[d - 1].shape[-1])])
            for b in range(d, -1, -1):
                if b < d:
                    f = Cm[b] @ f
                nL = L[b].shape[0] if b < d else L[d - 1].shape[-1]
                worst['nu_L_dot'] = max(worst['nu_L_dot'], rel(f[:nL], out['nu_L_dot'][b][w, k]))
                worst['nu'] = max(worst['nu'], rel(f[nL:], out['nu'][b][w]))
    rows.append((d,) + tuple(worst[k] for k in ('mu', 'mu_R_dot', 'nu', 'nu_L_dot', 'apply Jp')))
table('3c. Sampled block chain vs today\'s engine at every bond b = 0..d (today\'s frame, probe kind; apply Jp)',
      ['d', 'mu', 'mu_R_dot', 'nu', 'nu_L_dot', 'apply Jp = mu_R_dot[d] . 1'], rows)

# ---------------------------------------------------------------- (d) corewise: L = R = G
rows = []
for d in (1, 2, 4):
    for a0, ad in ((1, 1), (2, 3)):
        N, n, r = sizes(d, a0, ad)
        B, G = random_t3(rng, N, n, r)
        Bd = tuple(rng.standard_normal(b.shape) for b in B)
        Gd = tuple(rng.standard_normal(g.shape) for g in G)
        Cs = [block_core(E('aib,iN->aNb', G[i], B[i]),
                         E('aib,iN->aNb', Gd[i], B[i]) + E('aib,iN->aNb', G[i], Bd[i]),
                         E('aib,iN->aNb', G[i], B[i])) for i in range(d)]
        P = segment(Cs)
        tr = P[:r[0], ..., -r[-1]:]
        h = 1e-30
        cs = chain_open([g + 1j * h * gd for g, gd in zip(G, Gd)], [b + 1j * h * bd for b, bd in zip(B, Bd)]).imag / h
        # the library's corewise frame (D, U, L, R) = (B, G, G, G), coordinates (Bdot, Gdot)
        lib = tvo.tv_to_dense((B, G, G, G), (Bd, Gd))
        rows.append((d, (a0, ad), rel(tr, cs), rel(close_ones(tr), lib),
                     rel(P[:r[0], ..., :r[-1]], chain_open(G, B)), rel(P[r[0]:, ..., r[-1]:], chain_open(G, B))))
table('3d. L = R = G: the block chain is the corewise tangent (first-order jet of the T3)',
      ['d', '(r0, rd)', 'top-right vs complex-step derivative (open)', 'closed vs tv_to_dense(corewise frame)',
       'top-left block vs x', 'bottom-right block vs x'], rows)
