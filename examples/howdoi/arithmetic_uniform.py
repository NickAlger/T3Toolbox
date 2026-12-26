"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uy = t3t.UniformTuckerTensorTrain.from_t3(y)

uz = 2 * ux - uy / 4
print(np.allclose(uz.to_dense(), 2 * X - Y / 4))
print(np.isclose(ux.inner(uy), np.sum(X * Y)), np.isclose(ux.norm(), np.linalg.norm(X)))

print(ux)
print(uy)
print(ux + uy)
print((ux + uy).tucker_ranks, (ux + uy).tt_ranks)

up = t3t.UniformTuckerTensorTrain.from_t3(ux.to_t3() * uy.to_t3())
print(np.allclose(up.to_dense(), X * Y))

us, _, _ = (ux + uy).t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(us, us.tucker_ranks, us.tt_ranks)
