"""Claim 4: today's engine, unchanged, on a frame whose carriers are replaced by the genuine end cores.

Which outputs are unchanged, which change; for those that change, two ways to supply the point:
  (a) the base point's T3 cores (D, L_0..L_(d-2), Hc[d-1]), as a T3 call of the engine (and as a held z);
  (b) the frame's own left chain (genuine L) closed with the right boundary vector c = T_d . 1 (plain numpy).
"""
import numpy as np
from common import *
from t3toolbox.backend.sampling.sampling_variables import sampling_variables as SV, HeldVariables

rng = np.random.default_rng(4)
W, K = 3, 2

PROBE = ['xi', 'mu', 'nu', 'nu_L', 'eta', 'eta_D', 'z', 'r', 'f', 'w_tilde', 'xi_tilde', 'mu_tilde', 'nu_tilde',
         'eta_tilde', 'nu_L_tilde', 'eta_D_tilde', 'V_tilde', 'H_tilde', 'g']
DOT = ['xi_U_dot', 'mu_R_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'Jp_norm_sq', 'JtJp_seed', 'JtJp']
RAW = ['xi_dot', 'mu_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'xi_tilde_dot', 'mu_tilde_dot', 'nu_L_tilde_dot',
       'eta_D_tilde_dot', 'V_tilde_dot', 'H_tilde_dot', 'Kp']
APPLY = ['xi', 'mu', 'nu', 'nu_L', 'eta', 'eta_D', 'z', 'r', 'f', 'w_tilde', 'nu_tilde', 'eta_tilde', 'nu_L_tilde',
         'eta_D_tilde', 'V_tilde', 'H_tilde', 'g']
RAW_A = ['xi_dot', 'mu_dot', 'nu_L_dot', 'eta_D_dot', 'Jp', 'nu_L_tilde_dot', 'eta_D_tilde_dot', 'V_tilde_dot',
         'H_tilde_dot', 'Kp']


def flat(x):
    if isinstance(x, (list, tuple)):
        return [y for z in x for y in flat(z)]
    return [np.asarray(x)]


def diff(a, b):
    """Max relative difference, and the indices of the top-level entries that differ."""
    if isinstance(a, (list, tuple)) and not (len(a) == 2 and isinstance(a[0], (list, tuple))):
        idx = [i for i in range(len(a)) if (a[i].shape != b[i].shape) or rel(a[i], b[i]) > 1e-12]
        worst = max(rel(x, y) if x.shape == y.shape else np.inf for x, y in zip(a, b))
        return worst, idx
    fa, fb = flat(a), flat(b)
    worst = max(rel(x, y) if x.shape == y.shape else np.inf for x, y in zip(fa, fb))
    return worst, ('all' if worst > 1e-12 else [])


def label(idx, d):
    if idx == 'all' or not idx:
        return str(idx) if idx else 'unchanged'
    return 'entries ' + ','.join(map(str, idx))


report = {}
supply = []
for d in (1, 2, 4):
    N, n, r = sizes(d)
    B, G = random_t3(rng, N, n, r)
    frame_old, centers = today(B, G)
    Vc, Hc = centers
    frame_new, T0, Td = genuine(frame_old, centers)
    D, U, L, R = frame_new
    V = tuple(rng.standard_normal((K,) + x.shape) for x in Vc)
    H = tuple(rng.standard_normal((K,) + x.shape) for x in Hc)
    Dd = tuple(rng.standard_normal((K,) + x.shape) for x in D)
    Gshape = [x.shape for x in frame_old[2]]          # raw directions have the shapes of today's L (carrier last)
    Ld = tuple(rng.standard_normal((K,) + s) for s in Gshape)
    ww = tuple(rng.standard_normal((W, N[i])) for i in range(d))
    yp = tuple(rng.standard_normal((W, N[i])) for i in range(d))
    ya = rng.standard_normal(W)
    idx = tuple(rng.integers(0, N[i], size=W) for i in range(d))
    calls = {
        'probe, Vc': lambda fr: SV('probe', fr, ww, PROBE + DOT, Vc=Vc, y=yp, variations=(V, H)),
        'probe, no Vc': lambda fr: SV('probe', fr, ww, PROBE + DOT, y=yp, variations=(V, H)),
        'probe, raw dirs': lambda fr: SV('probe', fr, ww, RAW, Vc=Vc, y=yp, core_directions=(Dd, Ld)),
        'apply': lambda fr: SV('apply', fr, ww, APPLY + DOT, y=ya, variations=(V, H)),
        'apply, raw dirs': lambda fr: SV('apply', fr, ww, RAW_A, y=ya, core_directions=(Dd, Ld)),
        'entries': lambda fr: SV('entries', fr, idx, ['mu', 'nu', 'z', 'r', 'g', 'mu_R_dot', 'nu_L_dot', 'Jp',
                                                      'JtJp'], y=ya, variations=(V, H)),
    }
    names = {'probe, Vc': PROBE + DOT, 'probe, no Vc': PROBE + DOT, 'probe, raw dirs': RAW, 'apply': APPLY + DOT,
             'apply, raw dirs': RAW_A, 'entries': ['mu', 'nu', 'z', 'r', 'g', 'mu_R_dot', 'nu_L_dot', 'Jp', 'JtJp']}
    old_out, new_out = {}, {}
    for c, f in calls.items():
        o = dict(zip(names[c], f(frame_old)))
        nw = dict(zip(names[c], f(frame_new)))
        old_out[c], new_out[c] = o, nw
        for nm in names[c]:
            report.setdefault((c, nm), {})[d] = diff(nw[nm], o[nm])

    # ---- supplying the point
    # (a) the T3 call on (D, L_0..L_(d-2), Hc[d-1]): its nu, eta, z are the frame call's nu_L, eta_D, z
    G3 = tuple(L[:d - 1]) + (Hc[d - 1],)
    p3 = dict(zip(['z', 'nu', 'eta'], SV('probe', (D, G3), ww, ['z', 'nu', 'eta'])))
    a3 = dict(zip(['z'], SV('apply', (D, G3), ww, ['z'])))
    e3 = dict(zip(['z'], SV('entries', (D, G3), idx, ['z'])))
    o_p = old_out['probe, no Vc']
    sa = (rel(np.concatenate([x.ravel() for x in p3['z']]), np.concatenate([x.ravel() for x in o_p['z']])),
          max(rel(a, b) for a, b in zip(p3['nu'], o_p['nu_L'])), max(rel(a, b) for a, b in zip(p3['eta'], o_p['eta_D'])),
          rel(a3['z'], old_out['apply']['z']), rel(e3['z'], old_out['entries']['z']))
    # (a') the genuine frame with z held from the T3 call: g and everything after
    gp = SV('probe', frame_new, ww, ['g'], y=yp, held=HeldVariables(z=p3['z']))[0]
    ga = SV('apply', frame_new, ww, ['g'], y=ya, held=HeldVariables(z=a3['z']))[0]
    ge = SV('entries', frame_new, idx, ['g'], y=ya, held=HeldVariables(z=e3['z']))[0]
    sa_g = (diff(gp, old_out['probe, no Vc']['g'])[0], diff(ga, old_out['apply']['g'])[0],
            diff(ge, old_out['entries']['g'])[0])
    # (b) the genuine left chain closed with c = T_d . 1 at bond d (boundary 1: c = T_d)
    c = Td @ np.ones(Td.shape[-1])
    xi = [ww[i] @ D[i].T for i in range(d)]                       # (W, nD)
    mu = [np.ones((W, 1))]
    for i in range(d):
        mu.append(E('wa,aib,wi->wb', mu[i], L[i], xi[i]))
    nuL = [None] * (d + 1)
    nuL[d] = np.broadcast_to(c, (W,) + c.shape)
    for i in range(d - 1, -1, -1):
        nuL[i] = E('aib,wi,wb->wa', L[i], xi[i], nuL[i + 1])
    etaD = [E('wa,aib,wb->wi', mu[i], L[i], nuL[i + 1]) for i in range(d)]
    zp = [etaD[i] @ D[i] for i in range(d)]
    za = mu[d] @ c
    xe = [D[i][:, idx[i]].T for i in range(d)]
    me = np.ones((W, 1))
    for i in range(d):
        me = E('wa,aib,wi->wb', me, L[i], xe[i])
    ze = me @ c
    sb = (max(rel(a, b) for a, b in zip(zp, o_p['z'])), max(rel(a, b) for a, b in zip(nuL[:d], o_p['nu_L'][:d])),
          max(rel(a, b) for a, b in zip(etaD, o_p['eta_D'])), rel(za, old_out['apply']['z']),
          rel(ze, old_out['entries']['z']))
    supply.append((d, float(c[0]), np.linalg.norm(chain_open(G, B))) + sa + sa_g + sb)

rows = []
for (c, nm), byd in report.items():
    rows.append((c, nm) + tuple('%s (%.0e)' % (label(byd[d][1], d), byd[d][0]) if byd[d][1] else 'unchanged'
                                for d in (1, 2, 4)))
table('4a. Today\'s engine on the frame with genuine end cores, against the same call on today\'s frame '
      '(entries of a bond variable are bonds 0..d; "unchanged" = within 1e-12 relative)',
      ['call', 'variable', 'd = 1', 'd = 2', 'd = 4'], rows)

table('4b. Supplying the point to the changed rows: (a) the T3 call on (D, L_0..L_(d-2), Hc[d-1]); '
      '(a\') the genuine frame with z held from (a); (b) the genuine L chain closed with c = T_d . 1',
      ['d', 'c', '||x||', '(a) probe z', '(a) nu vs nu_L', '(a) eta vs eta_D', '(a) apply z', '(a) entries z',
       '(a\') probe g', '(a\') apply g', '(a\') entries g', '(b) probe z', '(b) nu_L, bonds 0..d-1', '(b) eta_D', '(b) apply z',
       '(b) entries z'], supply)
