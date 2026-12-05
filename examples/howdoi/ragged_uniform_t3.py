"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
print(np.allclose(ux.to_dense(), X))

y = ux.to_t3()
print(all(np.array_equal(a, b) for a, b in zip(x.data[0] + x.data[1], y.data[0] + y.data[1])))

print(ux.tucker_supercore.shape)  # (d, n, N)
print(ux.tt_supercore.shape)      # (d, r, n, r)
print(ux.shape, ux.N, ux.n, ux.r)

print(x.tucker_ranks, x.tt_ranks)    # ragged: tuples
print(ux.tucker_ranks, ux.tt_ranks)  # uniform: arrays, from the masks
print(ux.masks.tucker_edge_mask.astype(int))

# --- Choose the padded sizes ---

uz = t3t.UniformTuckerTensorTrain.from_t3(x, N=16, n=8, r=6)
print(uz)
print(uz.tucker_ranks, uz.tt_ranks)
print(np.allclose(uz.to_dense(), X))

try:
    ux + uz
except ValueError as e:
    print('ValueError:', e)

# --- Boundary TT ranks ---

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 2, 3))  # boundary TT ranks 2 and 3
W = w.to_dense()

w1 = t3t.UniformTuckerTensorTrain.from_t3(w).to_t3()
w2 = t3t.UniformTuckerTensorTrain.from_t3(w, squash_tails=False).to_t3()
print(w1.tt_ranks, np.allclose(w1.to_dense(), W))
print(w2.tt_ranks, np.allclose(w2.to_dense(), W))
