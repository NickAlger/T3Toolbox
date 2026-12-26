"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux)
uw = ux.widened(n=8, r=6)  # or from_t3(x, n=8, r=6)
print(uw)
print(uw.tucker_ranks, uw.tt_ranks, np.allclose(uw.to_dense(), X))
print(uw.narrowed(n=5, r=3))  # raises if a real slot would be dropped

uy = t3t.UniformTuckerTensorTrain.from_t3(uw.to_t3().resize(x.shape, (4, 6, 3), (1, 4, 3, 1)), n=uw.n, r=uw.r)
print(uy)
print(uy.tucker_ranks, uy.tt_ranks, np.allclose(uy.to_dense(), X))

print(uy.minimal_ranks(), uy.has_minimal_ranks())
print(uy.oversampled_ranks(1))
