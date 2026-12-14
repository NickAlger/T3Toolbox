# M3 checks: the design's indexing and formulas against today's code, on a random T3 with all sizes different.
import numpy as np
import t3toolbox.backend.algebra.t3_constructors as t3c
import t3toolbox.backend.algebra.t3_conversions as t3conv
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.fv_operations as fvo
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.t3_svd as t3svd
from t3toolbox.backend.base.contractions import contract

np.random.seed(1)
shape, tk, tt = (5, 6, 7, 8), (3, 4, 2, 5), (2, 3, 4, 3, 2)     # tails at both ends, all sizes different
x = t3c.t3_corewise_randn(shape, tk, tt)
X = t3conv.t3_to_dense(x)
frame, (Vc, Hc) = fvc.t3_orthogonal_representations(x)
D, U, L, R = frame
d = len(D)
print('[1] Hc[d-1] is L[d-1]:', np.array_equal(Hc[-1], L[-1]), ' Hc[0] is R[0]:', np.array_equal(Hc[0], R[0]))
Ln, Rn = L[:-1], R[1:]                       # the design's stores: d-1 cores each
newframe = (D, U, Ln, Rn)
print('    shapes L:', [l.shape for l in Ln], ' R:', [r.shape for r in Rn])
print('    boundary legs: Hc[0] left', Hc[0].shape[0], ' Hc[-1] right', Hc[-1].shape[-1], ' U[0] left', U[0].shape[0], ' U[-1] right', U[-1].shape[-1])

# [2] center factors from (frame, centers), no zipper
_, SsT_today, T_today = fvo.fv_center_factors(frame)
SsT = [contract('Caxb,Caub->Cxu', U[i], Hc[i]) for i in range(d)]
T_left = [contract('Caib,Caic->Cbc', Ln[i], Hc[i]) for i in range(d - 1)]        # T_i = L_i^T Hc_i
T_right = [contract('Cbic,Caic->Cba', Hc[i + 1], Rn[i]) for i in range(d - 1)]   # T_i = Hc_{i+1} R_(i+1)^T
print('[2] S^T = <U_i,Hc_i>:', max(np.abs(a - b).max() for a, b in zip(SsT, SsT_today)),
      ' T = L^T Hc:', max(np.abs(a - b).max() for a, b in zip(T_left, T_today)),
      ' T = Hc R^T:', max(np.abs(a - b).max() for a, b in zip(T_right, T_today)))
nX = np.linalg.norm(X)
print('    ||X|| vs ||S0^T||, ||Hc[d-1]||, ||Vc[0]||:', abs(np.linalg.norm(SsT[0]) - nX) / nX,
      abs(np.linalg.norm(Hc[-1]) - nX) / nX, abs(np.linalg.norm(Vc[0]) - nX) / nX)

# [3] fv_to_t3 / tv_to_t3 with the design's indexing
def term(frame, V, H, tt_slot, i):
    D, U, L, R = frame
    if tt_slot:
        return D, tuple(L[:i]) + (H[i],) + tuple(R[i:])
    return tuple(D[:i]) + (V[i],) + tuple(D[i + 1:]), tuple(L[:i]) + (U[i],) + tuple(R[i:])
def tv_dense_new(frame, VH):
    V, H = VH
    return sum(t3conv.t3_to_dense(term(frame, V, H, b, i)) for b in (False, True) for i in range(d))
v = fvo.fv_variations_randn(fvo.fv_variation_shapes(frame))
print('[3] tv_to_dense, design indexing vs today:', np.abs(tv_dense_new(newframe, v) - tvo.tv_to_dense(frame, v)).max())

def tv_to_t3_new(frame, VH):
    D, U, L, R = frame
    V, H = VH
    tk = [np.concatenate([D[i], V[i]], axis=-2) for i in range(d)]
    cores = []
    Z = np.zeros((U[0].shape[0], U[0].shape[1], L[0].shape[-1]))
    cores.append(np.concatenate([np.concatenate([H[0], L[0]], -1), np.concatenate([U[0], Z], -1)], -2))
    for i in range(1, d - 1):
        Li, Ri, Ui, Hi = L[i], R[i - 1], U[i], H[i]          # right store shifted by one
        top = np.concatenate([np.concatenate([Ri, np.zeros((Ri.shape[0], Hi.shape[1], Li.shape[-1]))], -1),
                              np.concatenate([Hi, Li], -1)], -3)
        bot = np.concatenate([np.concatenate([np.zeros((Ri.shape[0], Ui.shape[1], Ri.shape[-1])),
                                              np.zeros((Ri.shape[0], Ui.shape[1], Li.shape[-1]))], -1),
                              np.concatenate([Ui, np.zeros((Li.shape[0], Ui.shape[1], Li.shape[-1]))], -1)], -3)
        cores.append(np.concatenate([top, bot], -2))
    Rl, Ul, Hl = R[-1], U[-1], H[-1]
    top = np.concatenate([Rl, Hl], -3)
    bot = np.concatenate([np.zeros((Rl.shape[0], Ul.shape[1], Rl.shape[-1])), Ul], -3)
    cores.append(np.concatenate([top, bot], -2))
    return tuple(tk), tuple(cores)
print('    tv_to_t3 design vs dense of v:', np.abs(t3conv.t3_to_dense(tv_to_t3_new(newframe, v)) - tvo.tv_to_dense(frame, v)).max())
shifted = (v[0], v[1][:-1] + (v[1][-1] + Hc[-1],))
print('    shift by Hc[d-1] in the last slot vs X + v:',
      np.abs(t3conv.t3_to_dense(tv_to_t3_new(newframe, shifted)) - (X + tvo.tv_to_dense(frame, v))).max() / nX)
left_ranks_new = (1,) + tuple(l.shape[-1] for l in Ln) + (1,)
down_ranks = tuple(Dd.shape[-2] for Dd in D)
retr_new, _, _ = t3svd.t3svd(tv_to_t3_new(newframe, shifted), max_tucker_ranks=down_ranks, max_tt_ranks=left_ranks_new)
retr_today = tvo.tv_retract(frame, v)
print('    retraction, design vs today (dense):', np.abs(t3conv.t3_to_dense(retr_new) - t3conv.t3_to_dense(retr_today)).max() / nX,
      ' today left ranks', tuple(l.shape[-3] for l in L) + (L[-1].shape[-1],), 'design', left_ranks_new)

# [4] gauge projections and residual with d-1 left cores
def ortho_new(frame, VH):
    D, U, L, R = frame
    V, H = VH
    Hn = [h - contract('Ciaj,Cjk->Ciak', l, contract('Ciaj,Ciak->Cjk', l, h)) for h, l in zip(H[:-1], L)] + [H[-1]]
    Vn = [vv - (vv @ Dd.T) @ Dd for vv, Dd in zip(V, D)]
    return tuple(Vn), tuple(Hn)
a, b = ortho_new(newframe, v), tvo.tv_orthogonal_gauge_projection(frame, v)
print('[4] orthogonal gauge projection:', max(np.abs(p - q).max() for fa, fb in zip(a, b) for p, q in zip(fa, fb)))
def oblique_new(frame, VH):     # TT step restated: the carry is the correction X_i R_(i+1) for the next slot
    D, U, L, R = frame
    V, H = [list(t) for t in VH]
    for i in range(d):
        Xji = V[i] @ D[i].T
        V[i] = V[i] - Xji @ D[i]
        H[i] = H[i] + np.einsum('aib,ij->ajb', U[i], Xji)
    carry = 0.0
    for i in range(d - 1):                 # pairs (L[i], R[i]): L at site i, R at site i+1
        h = H[i] + carry
        Xi = np.einsum('iaj,iak->jk', L[i], h)
        H[i] = h - np.einsum('iaj,jk->iak', L[i], Xi)
        carry = np.einsum('jk,kbl->jbl', Xi, R[i])
    H[d - 1] = H[d - 1] + carry
    return tuple(V), tuple(H)
a, b = oblique_new(newframe, v), tvo.tv_oblique_gauge_projection(frame, v)
print('    oblique gauge projection:', max(np.abs(p - q).max() for fa, fb in zip(a, b) for p, q in zip(fa, fb)))
print('    gauge residual of the result (design, left store d-1):',
      max(np.abs(np.einsum('abi,abj->ij', l, h)).max() for l, h in zip(Ln, a[1][:-1])))

# [5] the lift with factors from (frame, centers); lift output is a variation of (D, L_design + (Hc[d-1],))
lf_today = fvo.fv_lift_factors(frame, 0.0)
bond_p = [np.linalg.pinv(T) for T in T_left]; tuck_p = [np.linalg.pinv(S) for S in SsT]
Bdot = tuple(tuck_p[i] @ v[0][i] for i in range(d))
Gdot = tuple(contract('Caib,Cbc->Caic', v[1][i], bond_p[i]) for i in range(d - 1)) + (v[1][-1],)
theta = (D, tuple(Ln) + (Hc[-1],))
cw_frame = fvc.t3_corewise_frame(theta)
print('[5] lift from (frame, centers): dPhi[theta_hat] vs Phi_F v:',
      np.abs(tvo.tv_to_dense(cw_frame, (Bdot, Gdot)) - tvo.tv_to_dense(frame, v)).max(),
      ' theta == today (D, L):', all(np.array_equal(p, q) for p, q in zip(theta[1], L)))

# [6] centers consistency: each single-slot term (one center in its slot) == the point (D, L_design + Hc[d-1])
P = t3conv.t3_to_dense(theta)
errs = []
for i in range(d):
    Vz = tuple(Vc[j] if j == i else np.zeros_like(Vc[j]) for j in range(d)); Hz = tuple(np.zeros_like(h) for h in Hc)
    errs.append(np.abs(tv_dense_new(newframe, (Vz, Hz)) - P).max())
    Vz = tuple(np.zeros_like(vv) for vv in Vc); Hz = tuple(Hc[j] if j == i else np.zeros_like(Hc[j]) for j in range(d))
    errs.append(np.abs(tv_dense_new(newframe, (Vz, Hz)) - P).max())
print('[6] each of the 2d centers alone gives the point (design frame):', max(errs) / nX, ' point == X:', np.abs(P - X).max() / nX)

# [7] reverse: new left = reversed old right, new right = reversed old left (d-1 each); centers reverse slotwise
from t3toolbox.backend.algebra.tt_operations import tt_reverse
rf = (tuple(Dd for Dd in D[::-1]), tt_reverse(U), tt_reverse(Rn), tt_reverse(Ln))
rc = (tuple(Vc[::-1]), tt_reverse(Hc))
Xr = np.transpose(X, tuple(range(d))[::-1])
vr = (tuple(v[0][::-1]), tt_reverse(v[1]))
print('[7] reversed frame, tangent:', np.abs(tv_dense_new(rf, vr) - np.transpose(tvo.tv_to_dense(frame, v), tuple(range(d))[::-1])).max(),
      ' reversed base point (L_rev + Hc_rev[d-1]):', np.abs(t3conv.t3_to_dense((rf[0], tuple(rf[2]) + (rc[1][-1],))) - Xr).max() / nX)
print('    orthonormal: new L', max(np.abs(np.einsum('iaj,iak->jk', l, l) - np.eye(l.shape[-1])).max() for l in rf[2]),
      ' new R', max(np.abs(np.einsum('iaj,kaj->ik', r, r) - np.eye(r.shape[0])).max() for r in rf[3]))
