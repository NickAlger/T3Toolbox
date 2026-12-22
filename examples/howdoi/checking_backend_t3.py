"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import t3_linalg, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.algebra.t3_orthogonalization import t3_left_orthogonalize, t3_orthogonality_residual

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1)).data
X, Y = t3_to_dense(x), t3_to_dense(y)

s = t3_linalg.t3_add(x, y)
z, _, _ = t3_svd.t3svd(s)
print(np.linalg.norm(t3_to_dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)

distance = t3_linalg.t3_norm(t3_linalg.t3_add(z, t3_linalg.t3_scale(s, -1.0)))
print(distance <= 1e-9 * max(t3_linalg.t3_norm(z), t3_linalg.t3_norm(s)))  # allclose
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

print(t3_orthogonality_residual(z, 'left') < 1e-12)

w = t3_left_orthogonalize(x)  # the same tensor and ranks, other cores
print(cw.corewise_relerr(x, w) > 0.5)
