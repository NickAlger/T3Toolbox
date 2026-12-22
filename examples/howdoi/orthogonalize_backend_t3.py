"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged cores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_orthogonalization as t3_orth
from t3toolbox.backend.algebra import tt_orthogonalization as tt_orth
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)).data
X = t3_to_dense(x)

xl = t3_orth.t3_left_orthogonalize(x)
xr = t3_orth.t3_right_orthogonalize(x)
print(t3_orth.t3_orthogonality_residual(x, 'left') < 1e-12)
print(t3_orth.t3_orthogonality_residual(xl, 'left') < 1e-12, t3_orth.t3_orthogonality_residual(xr, 'right') < 1e-12)
print(np.allclose(t3_to_dense(xl), X), np.isclose(np.linalg.norm(xl[1][-1]), np.linalg.norm(X)))

tucker_cores, tt_cores = t3_orth.t3_down_orthogonalize_tucker_cores(x)
xl2 = (tucker_cores, tt_orth.tt_left_orthogonalize(tt_cores))
print(np.allclose(t3_to_dense(xl2), X), t3_orth.t3_orthogonality_residual(xl2, 'left') < 1e-12)
print(np.allclose(t3_to_dense(t3_orth.t3_up_orthogonalize_tt_cores(x)), X))

y = t3_orth.t3_orthogonalize_relative_to_tt_core(x, 1)
print(np.isclose(np.linalg.norm(y[1][1]), np.linalg.norm(X)))

y = t3_orth.t3_orthogonalize_relative_to_tucker_core(x, 1)
y2, ss = t3_orth.t3_down_svd_tucker_core(y, 1)
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]), np.allclose(t3_to_dense(y2), X))

from t3toolbox.backend.algebra import fv_conversions, fv_operations

frame, (tucker_vars, tt_vars) = fv_conversions.t3_orthogonal_representations(x)
down, up, left, right = frame
print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
point = fv_operations.fv_point_cores(frame, (tucker_vars, tt_vars))   # down, left[:-1] and the last tt_vars core
print(np.allclose(t3_to_dense(point), X), t3_orth.t3_orthogonality_residual(point, 'left') < 1e-12)
print(np.allclose(t3_to_dense((down, left[:1] + (tt_vars[1],) + right[2:])), X),
      np.isclose(np.linalg.norm(tt_vars[1]), np.linalg.norm(X)))
