"""Claim 2: one center per edge. T_b (b = 0..d) from the genuine frame; x_open = L_<b T_b R_>=b for every b;
Hc[i] = L_i T_(i+1) = T_i R_i; today's fv_center_factors, fv_lift_factors and the sharing companion from these."""
import numpy as np
from common import *
from t3toolbox.backend.algebra import fv_operations as fvo
from t3toolbox.backend.algebra import sharing
from t3toolbox.backend.base import linalg

rng = np.random.default_rng(2)


def check(d, a0, ad, squash):
    N, n, r = sizes(d, a0, ad)
    B, G = random_t3(rng, N, n, r)
    if squash:
        X = close_ones(chain_open(G, B))[None, ..., None]
    else:
        X = chain_open(G, B)
    frame_old, centers = today(B, G, squash=squash)
    frame, T0, Td = genuine(frame_old, centers)
    D, U, L, R = frame
    Vc, Hc = centers
    fl, fr = bond_centers(frame, centers)
    T = [T0] + [fl[b] for b in range(1, d)] + [Td]
    # left and right readings agree at the internal bonds
    lr_agree = max([rel(fl[b], fr[b]) for b in range(1, d)], default=0.0)
    # x_open = L_<b T_b R_>=b
    worst_x = 0.0
    for b in range(d + 1):
        left = chain_open(L[:b], D[:b]) if b > 0 else None
        right = chain_open(R[b:], D[b:]) if b < d else None
        if left is None:
            Y = np.tensordot(T[b], right, axes=([-1], [0]))
        elif right is None:
            Y = np.tensordot(left, T[b], axes=([-1], [0]))
        else:
            Y = np.tensordot(np.tensordot(left, T[b], axes=([-1], [0])), right, axes=([-1], [0]))
        worst_x = max(worst_x, rel(Y, X))
    # Hc[i] = L_i T_(i+1) = T_i R_i
    hl = max(rel(E('aib,bc->aic', L[i], T[i + 1]), Hc[i]) for i in range(d))
    hr = max(rel(E('ab,bic->aic', T[i], R[i]), Hc[i]) for i in range(d))
    # Tucker centers: Vc[i] = S_i^T D_i with S_i^T = <U_i, Hc_i>
    ST = [E('axb,aub->xu', U[i], Hc[i]) for i in range(d)]
    vc = max(rel(ST[i] @ D[i], Vc[i]) for i in range(d))
    # today's fv_center_factors on today's frame
    c_old, ST_old, T_old = fvo.fv_center_factors(frame_old)
    fc_c = max(rel(c_old[i], Hc[i]) for i in range(d))
    fc_s = max(rel(ST_old[i], ST[i]) for i in range(d))
    fc_t = max([rel(T_old[b - 1], T[b]) for b in range(1, d)], default=0.0)
    # lift factors at eps = 0 and eps > 0
    lf = fvo.fv_lift_factors(frame_old, 1e-3)
    eps = lf.eps
    lt = max(rel(lf.tucker_pinvs[i], linalg.damped_pseudo_inverse(ST[i], eps, None)[0]) for i in range(d))
    lb = max([rel(lf.bond_pinvs[b - 1], linalg.damped_pseudo_inverse(T[b], eps, None)[0]) for b in range(1, d)],
             default=0.0)
    nx = np.linalg.norm(X)
    return (d, (a0, ad), 'squashed' if squash else 'open', lr_agree, worst_x, hl, hr, vc, fc_c, fc_s, fc_t, lt, lb,
            rel(np.linalg.norm(T0), nx), rel(np.linalg.norm(Td), nx))


rows = []
for d in (1, 2, 4):
    rows.append(check(d, 1, 1, True))
    rows.append(check(d, 2, 3, True))
    rows.append(check(d, 2, 3, False))
table('2a. One center per bond',
      ['d', 'input (r0, rd)', 'boundary', 'T_b left vs right reading', 'max_b x vs L_<b T_b R_>=b',
       'Hc[i] vs L_i T_(i+1)', 'Hc[i] vs T_i R_i', 'Vc[i] vs S_i^T D_i', 'fv_center_factors centers vs Hc',
       '... S_i^T', '... bond factors vs T_1..T_(d-1)', 'lift tucker_pinvs (eps>0)', 'lift bond_pinvs (eps>0)',
       '||T_0||_F vs ||x||', '||T_d||_F vs ||x||'], rows)

# the sharing companion: modes 0 and 2 tied, 1 and 3 tied
rows = []
for d, labels in ((2, (0, 0)), (4, (0, 1, 0, 1))):
    N = (5, 6, 5, 6)[:d] if d == 4 else (5, 5)
    n = (2, 3, 2, 3)[:d] if d == 4 else (2, 2)
    _, r = None, (1,) + (2, 5, 3)[:d - 1] + (1,)
    B0 = {lab: rng.standard_normal((n[i], N[i])) for i, lab in enumerate(labels)}
    B = tuple(B0[lab] for lab in labels)
    G = tuple(rng.standard_normal((r[i], n[i], r[i + 1])) for i in range(d))
    frame_old, centers = today(B, G)
    frame, T0, Td = genuine(frame_old, centers)
    D, U, L, R = frame
    groups = sharing.validate_sharing(labels, N)
    sfd = sharing.fv_shared_frame_data(frame_old, groups)
    fl, _ = bond_centers(frame, centers)
    T = [T0] + [fl[b] for b in range(1, d)] + [Td]
    Hc_new = [E('aib,bc->aic', L[i], T[i + 1]) for i in range(d)]
    ST = [E('axb,aub->xu', U[i], Hc_new[i]) for i in range(d)]
    worst_c, worst_s = 0.0, 0.0
    for gi, grp in enumerate(sharing.nontrivial_groups(groups)):
        worst_c = max(worst_c, max(rel(sfd.centers[gi][j], Hc_new[i]) for j, i in enumerate(grp)))
        M = np.concatenate([ST[i] for i in grp], axis=0)
        worst_s = max(worst_s, rel(np.linalg.svd(M, compute_uv=False), sfd.svd_s[gi]))
    rows.append((d, labels, worst_c, worst_s))
table('2b. The sharing companion from T_b', ['d', 'labels', 'companion centers vs L_i T_(i+1)',
                                            'group spectrum vs svd of stacked <U_i, L_i T_(i+1)>'], rows)

# today's fv_center_factors on an UNSQUASHED (open) frame: the zipper starts from the ones matrix at bond d
rows = []
for d in (1, 2, 4):
    N, n, r = sizes(d, 2, 3)
    B, G = random_t3(rng, N, n, r)
    frame_old, centers = today(B, G, squash=False)
    c_old, ST_old, T_old = fvo.fv_center_factors(frame_old)
    frame, T0, Td = genuine(frame_old, centers)
    fl, _ = bond_centers(frame, centers)
    T = [T0] + [fl[b] for b in range(1, d)] + [Td]
    rows.append((d, max(rel(c_old[i], centers[1][i]) for i in range(d)),
                 max([rel(T_old[b - 1], T[b]) for b in range(1, d)], default=0.0)))
table('2c. Today\'s fv_center_factors on a frame with open legs (2, 3)',
      ['d', 'its centers vs the construction\'s Hc', 'its bond factors vs T_b'], rows)
