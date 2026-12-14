"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
XS = xs.to_dense()  # dense, shape (4, 10, 11, 12)

m = xs.sum(axis=(0, 2))
print(m.stack_shape, m.shape, np.allclose(m.to_dense(), XS.sum(axis=(1, 3))))
print(xs.sum().shape, np.allclose(xs.sum(), XS.sum(axis=(1, 2, 3))))

ws = [np.random.rand(N) for N in xs.shape]
xw = t3t.TuckerTensorTrain(tuple(B * w for B, w in zip(xs.tucker_cores, ws)), xs.tt_cores)
print(np.allclose(xw.sum(), np.einsum('sijk,i,j,k->s', XS, *ws)))

W = t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws])  # not stacked
try:
    xs.inner(W)
except ValueError:
    print('xs.inner(W) raises ValueError')
