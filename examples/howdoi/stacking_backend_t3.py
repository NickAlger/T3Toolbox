"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
from t3toolbox.backend.algebra import stacking, t3_linalg, t3_operations
from t3toolbox.backend.algebra.t3_constructors import t3_corewise_randn
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
xs = t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2, 3))
XS = t3_to_dense(xs)
print(xs[0][0].shape[:-2], XS.shape)  # the stack shape, from a Tucker core

xx = t3_operations.t3_unstack(xs)
print(np.allclose(t3_to_dense(xx[1][2]), XS[1, 2]))
print(np.allclose(t3_to_dense(t3_operations.t3_stack(xx)), XS))

xx = stacking.unstack(xs, axes=(0, 1))  # the same, with the axes explicit
print(np.allclose(t3_to_dense(stacking.stack(xx, axes=(0, 1))), XS))

print(t3_linalg.t3_norm(xs).shape, t3_linalg.t3_inner_product(xs, xs).shape)
s = t3_linalg.t3_sum_stack(xs, axis=1)
print(np.allclose(t3_to_dense(s), XS.sum(axis=1)))

import t3toolbox.backend.base.corewise as cw

print(np.ndim(cw.corewise_dot(xs, xs)), cw.corewise_stack_dot(xs, xs, 2).shape)
print(np.isclose(cw.corewise_stack_dot(xs, xs, 2).sum(), cw.corewise_dot(xs, xs)))
print(cw.corewise_stack_norm(xs, 2).shape)
