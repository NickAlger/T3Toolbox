"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import math
import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
ux, masks = ut3.from_t3(x)

print(np.isclose(ut3.sum(ux, masks), X.sum()))
print(np.isclose(ut3.sum(ux, masks) / math.prod(ux.shape), X.mean()))

ws = [np.random.rand(N) for N in x.shape]
uW, W_masks = ut3.from_t3(t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws]))
print(np.isclose(ut3.inner(ux, uW, masks, W_masks), np.einsum('ijk,i,j,k->', X, *ws)))

m = ut3.to_t3(ux, masks).sum(axis=1)
print(np.allclose(m.to_dense(), X.sum(axis=1)))
