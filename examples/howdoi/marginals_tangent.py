"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(x))  # a tangent vector at x
U = u.to_dense()

print(np.allclose(u.to_t3().sum(axis=0).to_dense(), U.sum(axis=0)))
print(np.isclose(u.to_t3().sum(), U.sum()))

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uu = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(ux))
print(np.isclose(uu.to_ut3().sum(), uu.to_dense().sum()))

ws = [np.random.rand(N) for N in x.shape]
uW = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
integral = np.einsum('ijk,i,j,k->', uu.to_dense(), *ws)
print(np.isclose(uu.to_ut3().inner(uW), integral))  # wrong: not squashed
print(np.isclose(uu.to_ut3().squash_tails().inner(uW), integral))
