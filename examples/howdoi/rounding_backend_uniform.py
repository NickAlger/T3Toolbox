"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ranks, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
z, shape, z_masks = t3_to_ut3((x + y).data)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

Z = dense(z, z_masks)

cores, masks, ss_tucker, ss_tt = ut3_svd.ut3svd(z, shape, z_masks, max_tucker_ranks=4, max_tt_ranks=3)
tucker_mask, tt_mask = masks
print(cores[0].shape, cores[1].shape, ss_tucker.shape, ss_tt.shape)
print(tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1))
print(ranks.compute_minimal_ranks(shape, tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1)))

cores_min, masks_min = ut3_svd.ut3_rank_adjustment_sweep(cores, shape, masks, 'right_to_left')
print(masks_min[0].sum(axis=-1), np.allclose(dense(cores_min, masks_min), dense(cores, masks)))

cores_n, masks_n = ut3_operations.ut3_narrowed(cores, masks, n=4, r=3)
print(cores_n[0].shape, cores_n[1].shape, np.allclose(dense(cores_n, masks_n), dense(cores, masks)))
