import numpy as np
import t3toolbox.backend.base.contractions as contractions
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.t3_linalg as t3la
import t3toolbox.backend.algebra.t3_orthogonalization as t3o
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.fv_conversions as fvc
contract = contractions.contract

def inner_product_sweep(z, D, L, R):
    Bz, Gz = z
    Gz = tto.tt_squash_tails(Gz)
    d = len(D)
    zB = tuple(contract('KCzn,Cun->KCzu', Bz[i], D[i]) for i in range(d))
    G2 = tuple(contract('KCazb,KCzu->KCaub', Gz[i], zB[i]) for i in range(d))
    ZL = tto.tt_zipper_left_to_right(G2, L)      # d+1: ZL[i] = everything left of core i
    ZR = tto.tt_zipper_right_to_left(G2, R)      # d+1: ZR[i+1] = everything right of core i
    env = tuple(contract('KCxa,KCxzc,KCcb->KCazb', ZL[i], Gz[i], ZR[i + 1]) for i in range(d))
    return zB, G2, ZL, ZR, env

def frame_transpose(frame, z):
    D, U, L, R = frame
    zB, _, _, _, env = inner_product_sweep(z, D, L, R)
    Bz = z[0]
    H = tuple(contract('KCazb,KCzu->KCaub', e, b) for e, b in zip(env, zB))
    V = tuple(contract('KCazb,Caub,KCzn->KCun', e, u, bz) for e, u, bz in zip(env, U, Bz))
    return V, H

def inner(x, y):
    x = t3o.t3_left_orthogonalize((x[0], tto.tt_squash_tails(x[1])))
    y = t3o.t3_left_orthogonalize((y[0], tto.tt_squash_tails(y[1])))
    (Bx, Gx), (By, Gy) = x, y
    Gx_y = tuple(contract('Caib,Cio,Cjo->Cajb', G, bx, by) for G, bx, by in zip(Gx, Bx, By))
    return np.sum(tto.tt_zipper_left_to_right(Gx_y, Gy)[-1], axis=(-2, -1))

np.random.seed(0)
for d in (1, 2, 3):
    sh = (5,6,7)[:d]
    x = t3k.t3_corewise_randn(sh, (2,3,2)[:d], (2,2,3,2)[:d] + (2,))
    zK = t3k.t3_corewise_randn(sh, (3,3,3)[:d], (1,3,3,1)[:d] + (1,), stack_shape=(4,))
    z = t3k.t3_corewise_randn(sh, (3,3,3)[:d], (2,3,3,1)[:d] + (3,))
    frame, _ = fvc.t3_orthogonal_representations(x)
    a = t3la._inner_product_frame_transpose(frame, zK)
    b = frame_transpose(frame, zK)
    ok1 = all(np.allclose(p, q) for fa, fb in zip(a, b) for p, q in zip(fa, fb))
    g1 = t3la.t3_inner_product_corewise_transpose(z, x)
    g2 = frame_transpose(fvc.t3_corewise_frame(x), z)
    ok2 = all(np.allclose(p, q) for fa, fb in zip(g1, g2) for p, q in zip(fa, fb))
    print(d, 'frame transpose (K stack)', ok1, 'gradient', ok2, 'inner', np.isclose(inner(x, z), t3la.t3_inner_product(x, z)))
