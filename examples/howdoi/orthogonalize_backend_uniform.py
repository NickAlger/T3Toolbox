"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ut3_orthogonalization as ut3_orth
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
x = t3_to_ut3(w.data)

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

X = dense(x)

cores, shape, masks = x[:2], x[2], x[3]
down, down_masks = ut3_orth.ut3_down_orthogonalize_tucker_cores(cores, shape, masks)
left, left_masks = ut3_orth.ut3_left_orthogonalize_tt_cores(down, shape, down_masks)
right, right_masks = ut3_orth.ut3_right_orthogonalize_tt_cores(down, shape, down_masks)
print(ut3_orth.ut3_orthogonality_residual(left, shape, left_masks, 'left') < 1e-12,
      ut3_orth.ut3_orthogonality_residual(right, shape, right_masks, 'right') < 1e-12)
xl, xr = (*left, shape, left_masks), (*right, shape, right_masks)
print(x[3][1].sum(axis=-1), xl[3][1].sum(axis=-1), xr[3][1].sum(axis=-1))
print(np.allclose(dense(xl), X), np.isclose(np.linalg.norm(xl[1][-1]), np.linalg.norm(X)))
up, up_masks = ut3_orth.ut3_up_orthogonalize_tt_cores(cores, shape, masks)
print(np.allclose(dense((*up, shape, up_masks)), X))

from t3toolbox.backend.algebra import ufv_conversions, ufv_operations

frame, centers = ufv_conversions.ut3_orthogonal_representations(x)
print(ufv_operations.ufv_frame_orthogonality_residual(frame[:4], frame[4], frame[5]) < 1e-12)
print([bool(np.isclose(np.linalg.norm(H), np.linalg.norm(X))) for H in centers[1]],
      [bool(np.isclose(np.linalg.norm(V), np.linalg.norm(X))) for V in centers[0]])
