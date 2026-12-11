"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: plain tensor trains ---

import numpy as np
from t3toolbox.backend.algebra import t3_svd, tt_operations, tt_orthogonalization

np.random.seed(0)
tt = (np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1))
T = np.einsum('aib,bjc,ckd->ijk', *tt)

def dense(cores):  # a 3-mode train with boundary ranks 1, as a dense array
    return np.einsum('aib,bjc,ckd->ijk', *cores)

print([G.shape for G in tt_operations.tt_reverse(tt)])
print(np.allclose(dense(tt_operations.tt_reverse(tt)), T.transpose(2, 1, 0)))

wide = (np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4))
squashed = tt_operations.tt_squash_tails(wide)
print([G.shape for G in squashed], np.allclose(dense(squashed), np.einsum('aib,bjc,ckd->ijk', *wide)))

padded = tt_operations.tt_change_core_shapes(tt, (10, 11, 12), (1, 5, 4, 1))
print([G.shape for G in padded], np.allclose(dense(padded), T))

L = tt_orthogonalization.tt_left_orthogonalize(tt)
print(np.allclose(dense(L), T))
print(all(np.allclose(np.einsum('aib,aic->bc', G, G), np.eye(G.shape[2])) for G in L[:-1]))
print(np.isclose(np.linalg.norm(L[-1]), np.linalg.norm(T)))

R = tt_orthogonalization.tt_right_orthogonalize(tt)
print(np.allclose(dense(R), T), np.isclose(np.linalg.norm(R[0]), np.linalg.norm(T)))

tt2 = (np.random.randn(1, 10, 2), np.random.randn(2, 11, 2), np.random.randn(2, 12, 1))
Z = tt_operations.tt_zipper_left_to_right(tt, tt2)
print([M.shape for M in Z])
print(np.isclose(Z[-1][0, 0], np.sum(T * dense(tt2))))

Z_back = tt_operations.tt_zipper_right_to_left(tt, tt2)
print(np.isclose(Z_back[0][0, 0], np.sum(T * dense(tt2))))

cores, ss = t3_svd.dense_ttsvd(T)
print([G.shape for G in cores], len(ss), np.allclose(dense(cores), T))

cores, ss = t3_svd.dense_ttsvd(T, rtol=1e-10)
print([G.shape for G in cores], np.allclose(dense(cores), T))

# --- Round through a T3 ---

from t3toolbox.backend.algebra import t3_conversions, t3_linalg

x = t3_conversions.t3_from_tensor_train(tt)
s = t3_linalg.t3_add(x, x)
print([G.shape for G in t3_conversions.t3_to_tensor_train(s)])

s_rounded, _, _ = t3_svd.t3svd(s, rtol=1e-10)
tt_rounded = t3_conversions.t3_to_tensor_train(s_rounded)
print([G.shape for G in tt_rounded], np.allclose(dense(tt_rounded), 2 * T))
