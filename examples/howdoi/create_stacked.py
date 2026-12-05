"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(xs)
print(xs.to_dense().shape, xs.size, xs.data_size)

F = [np.random.randn(4, 2, N) for N in (10, 11, 12)]  # 4 CP decompositions of rank 2
cs = t3t.TuckerTensorTrain.from_canonical(F)
print(cs.stack_shape, np.allclose(cs.to_dense(), np.einsum('sri,srj,srk->sijk', *F)))

xs.save('xs.npz')
print(t3t.TuckerTensorTrain.load('xs.npz').corewise_equal(xs))

XS = xs.to_dense()
x4, _, _ = t3t.TuckerTensorTrain.t3svd_dense(XS)  # stack_shape forgotten
print(x4.stack_shape, x4.shape)
xs2, _, _ = t3t.TuckerTensorTrain.t3svd_dense(
    XS, stack_shape=(4,), max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))
print(xs2.stack_shape, xs2.ranks, np.allclose(xs2.to_dense(), XS))
