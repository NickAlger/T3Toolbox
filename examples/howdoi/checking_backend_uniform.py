"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import ut3_linalg, ut3_masking, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
from t3toolbox.backend.algebra.ut3_orthogonalization import ut3_orthogonality_residual

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
y = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))).data
shape, masks_x, masks_y = x[2], x[3], y[3]
x, y = ut3_apply_masks(x[:2], shape, masks_x), ut3_apply_masks(y[:2], shape, masks_y)  # zero outside the real slots
X, Y = ut3_to_dense(x, shape), ut3_to_dense(y, shape)

s = ut3_linalg.ut3_direct_sum(x, y)
masks = ut3_masking.ut3_squash_tails_masks(ut3_masking.ut3_direct_sum_masks(masks_x, masks_y))
s = (*ut3_operations.ut3_squash_tails(s), shape, masks)  # raw data again: the T3-SVD needs the masks
z, _, _ = ut3_svd.ut3svd(s)
s_cores, z_cores = ut3_apply_masks(s[:2], shape, s[3]), ut3_apply_masks(z[:2], shape, z[3])
print(np.linalg.norm(ut3_to_dense(z_cores, shape) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal(z, s), cw.corewise_equal(s, s))

minus_s = ut3_linalg.ut3_scale(s_cores, -1.0)
distance = ut3_linalg.ut3_norm(ut3_linalg.ut3_direct_sum(z_cores, minus_s), shape)
print(distance <= 1e-9 * max(ut3_linalg.ut3_norm(z_cores, shape), ut3_linalg.ut3_norm(s_cores, shape)))  # allclose

print(ut3_orthogonality_residual(z, 'left') < 1e-12)
