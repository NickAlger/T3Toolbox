"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()

ux, masks = ut3.from_t3(x)
print(ux)
print(np.allclose(ut3.to_dense(ux, masks), X))
print(ut3.to_t3(ux, masks).corewise_equal(x))

print(ux.tucker_supercore.shape)  # (d, n, N)
print(ux.tt_supercore.shape)      # (d, r, n, r)
print(ux.shape, ux.N, ux.n, ux.r)

print(x.tucker_ranks, x.tt_ranks)          # ragged: tuples, from the sizes of the cores
print(masks.tucker_ranks, masks.tt_ranks)  # uniform: arrays, from the masks

# --- Choose the padded sizes ---

uz, z_masks = ut3.from_t3(x, N=16, n=8, r=6)
print(uz)
print(z_masks.tucker_ranks, z_masks.tt_ranks)
print(np.allclose(ut3.to_dense(uz, z_masks), X))

# --- Boundary TT ranks ---

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 2, 3))  # boundary TT ranks 2 and 3
W = w.to_dense()

w1 = ut3.to_t3(*ut3.from_t3(w))
w2 = ut3.to_t3(*ut3.from_t3(w.squash_tails()))
print(w1.tt_ranks, np.allclose(w1.to_dense(), W))
print(w2.tt_ranks, np.allclose(w2.to_dense(), W))
