"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
elements = list(xs.unstack())
elements[2] = 1.001 * elements[2]
ys = t3t.TuckerTensorTrain.stack(elements)  # element 2 differs
XS, YS = xs.to_dense(), ys.to_dense()

close = xs.allclose(ys)
print(close, close.all(), np.flatnonzero(~close))
print((xs - ys).norm().shape)
print(np.allclose((xs - ys).norm(), np.linalg.norm((XS - YS).reshape(4, -1), axis=1)))
print(xs.corewise_equal(ys))
