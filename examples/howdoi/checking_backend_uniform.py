"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import ut3_linalg, ut3_operations, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_orthogonalization import ut3_orthogonality_residual

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
y = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))).data
X, Y = ut3_to_dense(x), ut3_to_dense(y)

s = ut3_operations.ut3_squash_tails(ut3_linalg.ut3_direct_sum(x, y))
z, _, _ = ut3_svd.ut3svd(s)
print(np.linalg.norm(ut3_to_dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

distance = ut3_linalg.ut3_norm(ut3_linalg.ut3_direct_sum(z, ut3_linalg.ut3_scale(s, -1.0)))
print(distance <= 1e-9 * max(ut3_linalg.ut3_norm(z), ut3_linalg.ut3_norm(s)))  # allclose

print(ut3_orthogonality_residual(z, 'left') < 1e-12)
