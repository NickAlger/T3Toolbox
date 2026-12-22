"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1), stack_shape=(4,))
XS, YS = xs.to_dense(), ys.to_dense()  # dense, shape (4, 10, 11, 12)

zs = 2 * xs - ys
print(zs.stack_shape, zs.tucker_ranks, zs.tt_ranks)
print(np.allclose(zs.to_dense(), 2 * XS - YS))
print(xs.inner(ys).shape, xs.norm().shape)
print(np.allclose(xs.inner(ys), np.einsum('sijk,sijk->s', XS, YS)))

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))  # not stacked
try:
    xs + y
except ValueError as e:
    print('ValueError:', e)

total = xs.sum_stack()
print(total.stack_shape, total.tucker_ranks, total.tt_ranks)
print(np.allclose(total.to_dense(), XS.sum(axis=0)))
