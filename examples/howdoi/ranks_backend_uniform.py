"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, t3_operations, tt_operations, ut3_masking, ut3_operations
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense, ut3_to_t3
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape, n, r = (10, 11, 12), (4, 6, 3), (1, 4, 3, 1)
ux = t3_to_ut3(t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data)

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

X = dense(ux)

uw = (*ut3_operations.ut3_widened(ux[:2], 8, 6), ux[2], ut3_masking.ut3_widened_masks(ux[3], 8, 6))
print(uw[0].shape, uw[1].shape, uw[3][0].sum(axis=-1), np.allclose(dense(uw), X))
(narrow_tucker, narrow_tt), _ = ut3_operations.ut3_narrowed(uw[:2], uw[3], 5, 3)
print(narrow_tucker.shape)

tucker_cores, tt_cores = ut3_to_t3(uw[:2], uw[2], uw[3])
x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
uy = t3_to_ut3(x0, n=8, r=6)
tucker_ranks, tt_ranks = uy[3][0].sum(axis=-1), uy[3][1].sum(axis=-1)
print(uy[0].shape, tucker_ranks, tt_ranks, np.allclose(dense(uy), X))
print(ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks))
