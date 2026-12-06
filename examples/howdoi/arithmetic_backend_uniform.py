"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ut3_conversions, ut3_linalg, ut3_svd
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).data
y = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))).data
X, Y = ut3_to_dense(x), ut3_to_dense(y)

print(np.allclose(ut3_to_dense(ut3_linalg.ut3_add(x, y)), X + Y))
print(np.allclose(ut3_to_dense(ut3_linalg.ut3_add(x, ut3_linalg.ut3_scale(y, -1.0))), X - Y))
print(np.isclose(ut3_linalg.ut3_inner(x, y), np.sum(X * Y)))
print(np.isclose(ut3_linalg.ut3_norm(x), np.linalg.norm(X)))

z, tucker_singular_values, tt_singular_values = ut3_svd.ut3svd(
    ut3_linalg.ut3_add(x, y), max_tucker_ranks=4, max_tt_ranks=3)
print(z[0].shape, z[1].shape)  # the two supercores

from t3toolbox.backend.algebra import ut3_operations

s = ut3_linalg.ut3_add(x, y)  # boundary TT ranks 2
print(np.isclose(ut3_linalg.ut3_norm(s), np.linalg.norm(X + Y)))        # wrong
print(np.isclose(ut3_linalg.ut3_inner(s, x), np.sum((X + Y) * X)))      # wrong

s = ut3_operations.ut3_squash_tails(s)
print(np.isclose(ut3_linalg.ut3_norm(s), np.linalg.norm(X + Y)))
print(np.isclose(ut3_linalg.ut3_inner(s, x), np.sum((X + Y) * X)))
