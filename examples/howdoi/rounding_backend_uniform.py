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
z = t3_to_ut3((x + y).data)

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

Z = dense(z)

shape = z[2]
cores, masks, ss_tucker, ss_tt = ut3_svd.ut3svd(z[:2], shape, z[3], max_tucker_ranks=4, max_tt_ranks=3)
tucker_mask, tt_mask = masks
zc = (*cores, shape, masks)
print(zc[0].shape, zc[1].shape, ss_tucker.shape, ss_tt.shape)
print(tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1))
print(ranks.compute_minimal_ranks(zc[2], tucker_mask.sum(axis=-1), tt_mask.sum(axis=-1)))

cores_min, masks_min = ut3_svd.ut3_rank_adjustment_sweep(cores, shape, masks, 'right_to_left')
z_min = (*cores_min, shape, masks_min)
print(z_min[3][0].sum(axis=-1), np.allclose(dense(z_min), dense(zc)))

cores_n, masks_n = ut3_operations.ut3_narrowed(cores, masks, n=4, r=3)
zn = (*cores_n, shape, masks_n)
print(zn[0].shape, zn[1].shape, np.allclose(dense(zn), dense(zc)))
