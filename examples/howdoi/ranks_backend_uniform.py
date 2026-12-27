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
cores, _, masks = t3_to_ut3(t3t.TuckerTensorTrain.randn(shape, (3, 5, 2), (1, 3, 2, 1)).data)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

X = dense(cores, masks)

wide, wide_masks = ut3_operations.ut3_widened(cores, 8, 6), ut3_masking.ut3_widened_masks(masks, 8, 6)
print(wide[0].shape, wide[1].shape, wide_masks[0].sum(axis=-1), np.allclose(dense(wide, wide_masks), X))
(narrow_tucker, narrow_tt), _ = ut3_operations.ut3_narrowed(wide, wide_masks, 5, 3)
print(narrow_tucker.shape)

tucker_cores, tt_cores = ut3_to_t3(wide, shape, wide_masks)
x0 = (t3_operations.tucker_change_core_shapes(tucker_cores, shape, n),
      tt_operations.tt_change_core_shapes(tt_cores, n, r))
y, _, y_masks = t3_to_ut3(x0, n=8, r=6)
tucker_ranks, tt_ranks = (mask.sum(axis=-1) for mask in y_masks)
print(y[0].shape, tucker_ranks, tt_ranks, np.allclose(dense(y, y_masks), X))
print(ranks.compute_minimal_ranks(shape, tucker_ranks, tt_ranks))
