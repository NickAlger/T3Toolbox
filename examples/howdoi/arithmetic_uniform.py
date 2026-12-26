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

uz = (2 * ux).direct_sum(-uy / 4)
print(np.allclose(uz.to_dense(), 2 * X - Y / 4))
print(np.isclose(ux.inner(uy), np.sum(X * Y)), np.isclose(ux.norm(), np.linalg.norm(X)))

us = ux.direct_sum(uy)
print(ux)
print(uy)
print(us)
print(us.tucker_ranks, us.tt_ranks)
us = us.squash_tails()
print(us.tt_ranks, np.allclose(us.to_dense(), X + Y))

try:
    ux + uy
except TypeError as e:
    print('TypeError:', e)

a, b = np.random.randn(ux.r), np.random.randn(ux.r)  # what closes the legs of ux
c, d = np.random.randn(uy.r), np.random.randn(uy.r)  # and of uy; in one environment they are the same vectors
uv = ux.direct_sum(uy).squash_tails(np.concatenate([a, c]), np.concatenate([b, d]))
print(uv.tt_ranks, np.allclose(uv.to_dense(), ux.to_dense(a, b) + uy.to_dense(c, d)))

up = t3t.UniformTuckerTensorTrain.from_t3(ux.to_t3() * uy.to_t3())
print(np.allclose(up.to_dense(), X * Y))

us, _, _ = us.t3svd(max_tucker_ranks=4, max_tt_ranks=3)
print(us, us.tucker_ranks, us.tt_ranks)
