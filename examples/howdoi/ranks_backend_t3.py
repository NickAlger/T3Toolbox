"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import math

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_operations, t3_svd, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
shape, n, r = (10, 11, 12), (4, 6, 3), (1, 4, 3, 1)
x = t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data
tucker_cores, tt_cores = x

x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
print([B.shape for B in x0[0]], [G.shape for G in x0[1]])
print(np.allclose(t3_to_dense(x0), t3_to_dense(x)))

print(ranks.compute_minimal_ranks(shape, n, (1, 4, 5, 1)))
print(ranks.oversampled_ranks(shape, (3, 5, 2), (1, 3, 2, 1), 1))
tucker_shapes, tt_shapes = t3_operations.t3_core_shapes(shape, n, r)
print(sum(math.prod(s) for s in tucker_shapes + tt_shapes), ranks.compute_manifold_dim(shape, n, r))

i, j, k = np.ogrid[0:10, 0:11, 0:12]
T = 1.0 / (1 + 0.05 * i + j + 8 * k)
y, _, _ = t3_svd.dense_t3svd(T, max_tucker_ranks=3, max_tt_ranks=3)
_, ss_tucker, ss_tt = t3_svd.t3svd(y)

kappa_tucker, kappa_tt = ranks.edge_condition_numbers(ss_tucker, ss_tt)
print([f'{kappa:.0e}' for kappa in kappa_tucker], [f'{kappa:.0e}' for kappa in kappa_tt])
print(ranks.compute_continuation_ranks(shape, ss_tucker, ss_tt))
