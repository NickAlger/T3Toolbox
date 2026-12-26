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
def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x), shape=x[2])

def direct_sum(x, y):  # one function for the supercores, one for the shape and the masks
    shape, *masks = ut3_masking.ut3_direct_sum_masks((x[2], *x[3]), (y[2], *y[3]))
    return (*ut3_linalg.ut3_direct_sum(x[:2], y[:2]), shape, tuple(masks))

X, Y = dense(x), dense(y)

s = ut3_operations.ut3_squash_tails(direct_sum(x, y))
z, _, _ = ut3_svd.ut3svd(s)
print(np.linalg.norm(dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

distance = ut3_linalg.ut3_norm(direct_sum(z, ut3_linalg.ut3_scale(s, -1.0)))
print(distance <= 1e-9 * max(ut3_linalg.ut3_norm(z), ut3_linalg.ut3_norm(s)))  # allclose

print(ut3_orthogonality_residual(z, 'left') < 1e-12)
