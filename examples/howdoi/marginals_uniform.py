"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import math
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux = t3t.UniformTuckerTensorTrain.from_t3(x)

print(np.isclose(ux.sum(), X.sum()))
print(np.isclose(ux.sum() / math.prod(ux.shape), X.mean()))

ws = [np.random.rand(N) for N in x.shape]
uW = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
print(np.isclose(ux.inner(uW), np.einsum('ijk,i,j,k->', X, *ws)))

try:
    ux.sum(axis=1)
except NotImplementedError:
    print('ux.sum(axis=1) raises NotImplementedError')

m = ux.to_t3().sum(axis=1)
print(np.allclose(m.to_dense(), X.sum(axis=1)))
