"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Raise the ranks ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

x0 = x.resize(x.shape, (4, 6, 3), (1, 4, 3, 1))
print(x0.ranks, np.allclose(x0.to_dense(), X))
print(x0.has_minimal_ranks())

x_big = x.resize(x.shape, (4, 6, 3), (1, 4, 5, 1))
print(x_big.has_minimal_ranks(), x_big.minimal_ranks())

# --- Change the mode sizes ---

x_wide = x.resize((12, 11, 12), x.tucker_ranks, x.tt_ranks)
print(x_wide.shape, np.allclose(x_wide.to_dense()[:10], X), np.allclose(x_wide.to_dense()[10:], 0))

x_short = x.resize((8, 11, 12), x.tucker_ranks, x.tt_ranks)
print(np.allclose(x_short.to_dense(), X[:8]))

# --- Lower the ranks ---

x_cut = x.resize(x.shape, (2, 4, 2), (1, 2, 2, 1))
x_round, _, _ = x.t3svd(max_tucker_ranks=(2, 4, 2), max_tt_ranks=(1, 2, 2, 1))
err = lambda y: np.linalg.norm(y.to_dense() - X)
print(x_cut.ranks == x_round.ranks, err(x_round) < err(x_cut))

# --- Choose the ranks ---

print(t3t.TuckerTensorTrain.get_minimal_ranks((10, 11, 12), (20, 20, 20), (1, 50, 50, 1)))

print(x.data_size, t3m.manifold_dim(x.structure))
print(x0.data_size, t3m.manifold_dim(x0.structure))

print(x.oversampled_ranks(1))
print(x.oversampled_ranks(10))

i, j, k = np.ogrid[0:10, 0:11, 0:12]
T = 1.0 / (1 + 0.05 * i + j + 8 * k)  # decays at very different rates along each mode
y, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, max_tucker_ranks=3, max_tt_ranks=3)

print(y.ranks)
print(y.continuation_ranks())
print(y.continuation_ranks(max_grow=1))  # raise one edge at a time

# --- Stacked Tucker tensor trains ---

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
xs0 = xs.resize(xs.shape, (4, 6, 3), (1, 4, 3, 1))
print(xs0.stack_shape, xs0.ranks, np.allclose(xs0.to_dense(), xs.to_dense()))

try:
    xs.continuation_ranks()
except ValueError:
    print('continuation_ranks on a stack raises ValueError')
