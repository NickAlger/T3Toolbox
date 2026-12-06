"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, sharing, t3_operations, t3_svd, tt_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
shape, labels = (10, 10, 12), (0, 0, 1)
x = t3t.TuckerTensorTrain.randn(shape, (3, 3, 2), (1, 2, 2, 1)).data
print(sharing.validate_sharing(labels, shape))

xs, ss_tucker, ss_tt = t3_svd.t3_share_tucker_factors(x, labels, max_tucker_ranks=3)
tucker_cores, tt_cores = xs
print([B.shape for B in tucker_cores], tucker_cores[0] is tucker_cores[1])
print(bool(sharing.t3_tucker_factors_shared(x, labels)), bool(sharing.t3_tucker_factors_shared(xs, labels)))
print(float(sharing.t3_sharing_residual(xs, labels)))

y, _, _ = t3_svd.t3svd(x, sharing=labels)  # x is untied
print(np.allclose(t3_to_dense(y), t3_to_dense(x)))

xt = sharing.t3_tie_tucker_factors(x, labels)
print(xt[0][0] is xt[0][1], bool(sharing.t3_tucker_factors_shared(xt, labels)))

y, ss_tucker, ss_tt = t3_svd.t3svd(xs, sharing=labels, max_tucker_ranks=2)
print([B.shape for B in y[0]], y[0][0] is y[0][1])

z = t3_svd.t3_rank_adjustment_sweep(xs, 'right_to_left', sharing=labels)
print([B.shape for B in z[0]], np.allclose(t3_to_dense(z), t3_to_dense(xs)))

n, r = (3, 3, 2), (1, 2, 2, 1)
print(ranks.compute_minimal_ranks(shape, n, r), ranks.compute_minimal_ranks(shape, n, r, sharing=labels))
print(ranks.compute_manifold_dim(shape, n, r, sharing=labels))

_, ss_tucker, ss_tt = t3_svd.t3svd(xs, sharing=labels)  # lossless: the full spectra
new_n, new_r = ranks.compute_continuation_ranks(shape, ss_tucker, ss_tt, sharing=labels)
print(new_n, new_r)

grown = sharing.t3_tie_tucker_factors(
    (t3_operations.tucker_change_core_shapes(tucker_cores, shape, new_n),
     tt_operations.tt_change_core_shapes(tt_cores, new_n, new_r)), labels)
print([B.shape for B in grown[0]], grown[0][0] is grown[0][1], np.allclose(t3_to_dense(grown), t3_to_dense(xs)))
