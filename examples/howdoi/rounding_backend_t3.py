"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_linalg, t3_operations, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense


def ranks_of(x):  # (Tucker ranks, TT ranks) of raw T3 data
    tucker_cores, tt_cores = x
    return (tuple(B.shape[-2] for B in tucker_cores),
            tuple(G.shape[-3] for G in tt_cores) + (tt_cores[-1].shape[-1],))


np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).data
z = t3_linalg.t3_add(x, y)
Z = t3_to_dense(z)

print(ranks_of(z), ranks.compute_minimal_ranks((10, 11, 12), *ranks_of(z)))
print(ranks_of(t3_operations.t3_squash_tails(z)))

z_exact, ss_tucker, ss_tt = t3_svd.t3svd(z)
print(ranks_of(z_exact), np.allclose(t3_to_dense(z_exact), Z))

z_capped, _, _ = t3_svd.t3svd(z, max_tucker_ranks=4, max_tt_ranks=3)
z_min = t3_svd.t3_rank_adjustment_sweep(z_capped, 'right_to_left')
print(ranks_of(z_capped), ranks_of(z_min), np.allclose(t3_to_dense(z_min), t3_to_dense(z_capped)))

d, _, _ = t3_svd.t3svd(t3_linalg.t3_add(x, x), rtol=1e-10)  # numerically redundant rank
print(ranks_of(d))

i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)
t, ss_tucker, ss_tt = t3_svd.dense_t3svd(T, rtol=1e-4)
print(ranks_of(t), np.linalg.norm(t3_to_dense(t) - T) <= np.sqrt(5) * 1e-4 * np.linalg.norm(T))
