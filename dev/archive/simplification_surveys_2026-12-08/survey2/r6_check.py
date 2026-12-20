import numpy as np
import t3toolbox.backend.algebra.tt_operations as tto
import t3toolbox.backend.algebra.t3_constructors as t3k
import t3toolbox.backend.algebra.fv_conversions as fvc
import t3toolbox.backend.algebra.tv_operations as tvo
import t3toolbox.backend.algebra.t3_conversions as t3c
import t3toolbox.backend.algebra.fv_operations as fvo
np.random.seed(0)
# 1. zipper of full chain minus last == zipper of chain[:-1]
for d in (1,2,3,4):
    A = [np.random.randn(2 if i==0 else 3, 4, 3 if i<d-1 else 2) for i in range(d)]
    B = [np.random.randn(1 if i==0 else 2, 4, 2 if i<d-1 else 1) for i in range(d)]
    ZL_full = tto.tt_zipper_left_to_right(A, B)[:-1]
    ZR_full = tto.tt_zipper_right_to_left(A, B)[1:]
    if d > 1:
        ZL = tto.tt_zipper_left_to_right(A[:-1], B[:-1]); ZR = tto.tt_zipper_right_to_left(A[1:], B[1:])
        print(d, all(np.allclose(a,b) for a,b in zip(ZL,ZL_full)), all(np.allclose(a,b) for a,b in zip(ZR,ZR_full)), len(ZL_full))
    else:
        print(d, [z.shape for z in ZL_full], [z.shape for z in ZR_full], np.allclose(ZL_full[0],1), np.allclose(ZR_full[0],1))

# 2. tv_to_t3 as one general block core + boundary slices
def tv_to_t3_general(frame, variations, include_shift=False):
    D, U, L, R = frame
    V, H = variations
    d = len(D)
    H = list(H)
    if include_shift:
        H[-1] = H[-1] + L[-1]
    B_out = tuple(np.concatenate([D_i, V_i], axis=-2) for D_i, V_i in zip(D, V))
    G_out = []
    for i in range(d):
        rR0, nD, rR1 = R[i].shape[-3:]
        rL0, _, rL1 = L[i].shape[-3:]
        nU = U[i].shape[-2]
        top = np.zeros((rR0 + rL0, nD, rR1 + rL1))   # Tucker slot D: [[R, 0], [H, L]]
        top[:rR0, :, :rR1] = R[i]; top[rR0:, :, :rR1] = H[i]; top[rR0:, :, rR1:] = L[i]
        bot = np.zeros((rR0 + rL0, nU, rR1 + rL1))   # Tucker slot V: [[0, 0], [U, 0]]
        bot[rR0:, :, :rR1] = U[i]
        G = np.concatenate([top, bot], axis=-2)
        if i == 0: G = G[rR0:]               # the left boundary enters on the L row
        if i == d - 1: G = G[..., :rR1]      # the right boundary leaves on the R column
        G_out.append(G)
    return B_out, tuple(G_out)
for d in (1, 2, 4):
    shape = (5,6,7,4)[:d]; tk=(2,3,2,3)[:d]; tt=(1,2,2,3,1)[:d]+(1,)
    x = t3k.t3_corewise_randn(shape, tk, tt)
    frame, _ = fvc.t3_orthogonal_representations(x)
    v = fvo.fv_variations_randn(fvo.fv_variation_shapes(frame))
    for sh in (False, True):
        a = t3c.t3_to_dense(tvo.tv_to_t3(frame, v, include_shift=sh))
        b = t3c.t3_to_dense(tv_to_t3_general(frame, v, include_shift=sh))
        print('tv_to_t3', d, sh, np.allclose(a, b))
