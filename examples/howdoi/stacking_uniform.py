"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
uxs = t3t.UniformTuckerTensorTrain.from_t3(xs)
print(uxs)
print(uxs.tucker_supercore.shape, uxs.tt_supercore.shape)
print(np.allclose(uxs.to_dense(), xs.to_dense()))

# --- Ranks may vary across a uniform stack ---

a = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
b = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 4, 2), (1, 2, 2, 1))
ua = t3t.UniformTuckerTensorTrain.from_t3(a)
ub = t3t.UniformTuckerTensorTrain.from_t3(b, n=ua.n, r=ua.r)  # pad b like a
uab = t3t.UniformTuckerTensorTrain.stack((ua, ub))
print(uab)
print(uab.tucker_ranks.tolist(), uab.tt_ranks.tolist())
D = uab.to_dense()
print(np.allclose(D[0], a.to_dense()), np.allclose(D[1], b.to_dense()))

tucker_ranks = np.array([[3, 2], [5, 4], [2, 2]])
tt_ranks = np.array([[1, 1], [3, 2], [2, 2], [1, 1]])
vab = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), tucker_ranks, tt_ranks, stack_shape=(2,))
print(vab, vab.tucker_ranks.tolist())

try:
    t3t.UniformTuckerTensorTrain.stack((ua, t3t.UniformTuckerTensorTrain.from_t3(b)))
except ValueError:
    print('stack raises ValueError')

# --- Unstack, convert back and sum ---

parts = uab.unstack()
print(parts[1])
ragged = uab.to_t3()
print(type(ragged).__name__, ragged[1].tucker_ranks, ragged[1].tt_ranks)

print(uab.norm().shape)

s = uab.direct_sum_stack()
print(s, np.allclose(s.to_dense(), D.sum(axis=0)))
print(s.tt_ranks, s.squash_tails().tt_ranks)
print(uab.direct_sum_stack(axis=0).stack_shape)
