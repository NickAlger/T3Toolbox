"""How do I do arithmetic with Tucker tensor trains?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/arithmetic.html
(source: docs/howdoi/arithmetic.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_linalg, t3_svd
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X, Y = t3_to_dense(x), t3_to_dense(y)

print(np.allclose(t3_to_dense(t3_linalg.t3_add(x, y)), X + Y))
print(np.allclose(t3_to_dense(t3_linalg.t3_add(x, t3_linalg.t3_scale(y, -1.0))), X - Y))
print(np.allclose(t3_to_dense(t3_linalg.t3_plus_scalar(x, 1.5)), X + 1.5))
print(np.allclose(t3_to_dense(t3_linalg.t3_mult(x, y)), X * Y))
print(np.isclose(t3_linalg.t3_inner_product(x, y), np.sum(X * Y)))
print(np.isclose(t3_linalg.t3_norm(x), np.linalg.norm(X)))

q = t3_linalg.t3m_inplace_fused(x, y, max_tucker_ranks=4, max_tt_ranks=3)
print([core.shape for core in q[1]])  # the TT cores of the product

z, tucker_singular_values, tt_singular_values = t3_svd.t3svd(t3_linalg.t3_add(x, y))
print(np.allclose(t3_to_dense(z), X + Y))

# --- Corewise arithmetic is not tensor arithmetic ---

import t3toolbox.backend.base.corewise as cw

c = cw.corewise_add(x, y)
print(np.allclose(t3_to_dense(c), X + Y))
