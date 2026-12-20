import numpy as np
import t3toolbox.backend.base.linalg as linalg
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.tt_orthogonalization as tto_orth
import t3toolbox.backend.algebra.t3_linalg as t3la
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.ranks as ranks
contract = contractions.contract

def fused_sketch(x, y, max_tucker_ranks=None, max_tt_ranks=None, rtol=None, atol=None):
    (Bx, Gx), (By, Gy) = x, y
    d = len(Bx)
    max_n = ranks.normalize_max_ranks(max_tucker_ranks, d)
    max_r = ranks.normalize_max_ranks(max_tt_ranks, d + 1)
    Gx = tto_orth.tt_right_orthogonalize(tto.tt_squash_tails(Gx))
    Gy = tto_orth.tt_right_orthogonalize(tto.tt_squash_tails(Gy))
    C = Bx[0].shape[:-2]
    Z_Cxab = np.ones(C + (1, 1, 1))
    B_out, G_out = [], []
    for ii in range(d):
        P = contract('Cxab,Caic,Cbjd->Cxijcd', Z_Cxab, Gx[ii], Gy[ii])
        x_, ni, nj, cx, cy = P.shape[-5:]
        P_Cxkc = P.reshape(C + (x_, ni * nj, cx * cy))
        W_Cko = contract('Cio,Cjo->Cijo', Bx[ii], By[ii]).reshape(C + (ni * nj, Bx[ii].shape[-1]))
        P_Cxkc, W_Cko, _ = linalg.down_svd_pair(P_Cxkc, W_Cko)
        U_Cxkc, s_Ck, Vt_Ckl = linalg.up_svd(P_Cxkc, max_rank=max_n[ii], rtol=rtol, atol=atol)
        B_out.append(contract('Ckl,Clo->Cko', Vt_Ckl, W_Cko))
        P_Cxkc = U_Cxkc * s_Ck[..., None, :, None]
        if ii < d - 1:
            A_Cxky, s_Cy, Vt_Cyc = linalg.left_svd(P_Cxkc, max_rank=max_r[ii + 1], rtol=rtol, atol=atol)
            G_out.append(A_Cxky)
            Z_Cxab = (s_Cy[..., :, None] * Vt_Cyc).reshape(C + (s_Cy.shape[-1], cx, cy))
        else:
            G_out.append(P_Cxkc)
    return tuple(B_out), tuple(G_out)

np.random.seed(1)
x = t3k.t3_corewise_randn((5,6,7,4), (3,2,3,2), (2,3,2,3,2))
y = t3k.t3_corewise_randn((5,6,7,4), (2,3,2,2), (1,2,3,2,3))
for kw in (dict(max_tucker_ranks=3, max_tt_ranks=4), dict(rtol=1e-1), dict(max_tucker_ranks=(2,3,4,2), max_tt_ranks=(1,3,5,3,1))):
    a = t3c.t3_to_dense(t3la.t3m_inplace_fused(x, y, **kw))
    b = t3c.t3_to_dense(fused_sketch(x, y, **kw))
    print(kw, np.linalg.norm(a-b)/np.linalg.norm(a))
# stacked
xs = t3k.t3_corewise_randn((5,6,7), (3,2,3), (1,3,2,1), stack_shape=(2,))
ys = t3k.t3_corewise_randn((5,6,7), (2,3,2), (1,2,3,1), stack_shape=(2,))
a = t3c.t3_to_dense(t3la.t3m_inplace_fused(xs, ys, max_tucker_ranks=3, max_tt_ranks=3))
b = t3c.t3_to_dense(fused_sketch(xs, ys, max_tucker_ranks=3, max_tt_ranks=3))
print('stacked', np.linalg.norm(a-b)/np.linalg.norm(a))
