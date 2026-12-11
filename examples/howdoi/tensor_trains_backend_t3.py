"""How do I move between tensor trains and Tucker tensor trains, or port code from another tensor-train library?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tensor_trains.html
(source: docs/howdoi/tensor_trains.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: Tucker tensor trains ---

import numpy as np
from t3toolbox.backend.algebra import t3_conversions, t3_operations, t3_svd, tt_operations

np.random.seed(0)
tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
T = np.einsum('aib,bjc,ckd->ijk', *tt)

x = t3_conversions.t3_from_tensor_train(tt)
print([B.shape for B in x[0]], np.allclose(t3_conversions.t3_to_dense(x), T))

x, _, _ = t3_svd.t3svd(x)  # lossless: minimal Tucker ranks
tt_again = t3_conversions.t3_to_tensor_train(x)
print([G.shape for G in tt_again], np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt_again), T))
print(all(np.allclose(G, H) for G, H in zip(t3_operations.t3_absorb_tucker_into_tt(*x), tt_again)))

wide = (np.random.randn(2, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 4))
w = t3_conversions.t3_from_tensor_train(wide)
w1 = t3_operations.t3_squash_tails(w)
print([G.shape for G in w1[1]], np.allclose(t3_conversions.t3_to_dense(w1), t3_conversions.t3_to_dense(w)))

x_rev = (x[0][::-1], tt_operations.tt_reverse(x[1]))
print(np.allclose(t3_conversions.t3_to_dense(x_rev), T.transpose(2, 1, 0)))

(bases, C), _ = t3_svd.dense_tucker_svd(T, max_ranks=(3, 6, 2))
print([B.shape for B in bases], C.shape)

core_tt, _ = t3_svd.dense_ttsvd(C)
y = (bases, core_tt)
print(np.allclose(t3_conversions.t3_to_dense(y), T))

C_again = t3_conversions.t3_to_dense(t3_conversions.t3_from_tensor_train(y[1]))
print(np.allclose(C_again, C))
