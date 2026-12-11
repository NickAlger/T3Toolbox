"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import ut3_linalg, ut3_svd
from t3toolbox.backend.algebra.ut3_operations import ut3_squash_tails
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_orthogonalization import ut3_orthogonality_residual

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
y = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))).data
X, Y = ut3_to_dense(x), ut3_to_dense(y)

s = ut3_linalg.ut3_add(x, y)
z, _, _ = ut3_svd.ut3svd(s)
print(np.linalg.norm(ut3_to_dense(z) - (X + Y)) / np.linalg.norm(X + Y) < 1e-12)
print(cw.corewise_equal(z, s), cw.corewise_equal(x, x))

print(np.isclose(ut3_linalg.ut3_norm(s), np.linalg.norm(X + Y)))  # wrong: s is not squashed
print(s[3][1][0], s[3][1][-1])                                     # the boundary TT masks

def norm(x):  # the norm of a uniform T3, squashed first
    return ut3_linalg.ut3_norm(ut3_squash_tails(x))

print(np.isclose(norm(s), np.linalg.norm(X + Y)))
distance = norm(ut3_linalg.ut3_add(z, ut3_linalg.ut3_scale(s, -1.0)))
print(distance <= 1e-9 * max(norm(z), norm(s)))  # allclose

print(ut3_orthogonality_residual(z, 'left') < 1e-12)
