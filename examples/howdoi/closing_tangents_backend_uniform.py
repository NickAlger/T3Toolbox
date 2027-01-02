"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend, uniform frames and coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
ux, x_masks = ut3.from_t3(x)
a, b = (np.pad(np.random.randn(k), (0, ux.r - k)) for k in (2, 3))
p, p_masks = ut3.MANIFOLD.base_point(ux, x_masks)
frame = p.frame.supercores                     # (down, up, left, right)
shape, frame_masks = p.shape, p_masks.data
tangent = ut3.MANIFOLD.randn(p.frame, p_masks)
u = tangent.coordinates                        # (tucker_coordinates, tt_coordinates)

z = utv_operations.utv_to_ut3(frame, u)
left, right = utv_operations.utv_to_ut3_boundaries(frame, u, a, b)
U = ut3_to_dense(z, shape, left, right)
print(U.shape, np.allclose(U, ut3.tangent_to_dense(tangent, p_masks, a, b)))
print(np.allclose(ut3_to_dense(z, shape), ut3.tangent_to_dense(tangent, p_masks)))  # ones on both blocks: wrong

masks = utv_operations.utv_to_ut3_masks(frame_masks)
print(masks[1][0].astype(int).tolist(), masks[1][-1].astype(int).tolist())  # the left leg, the right leg
masked = ut3_apply_masks(z, shape, masks)
print(np.allclose(ut3_to_dense(masked, shape, left, right), ut3.tangent_to_dense(tangent, p_masks, a, b)))
print(np.allclose(ut3_to_dense(masked, shape), ut3.tangent_to_dense(tangent, p_masks)))
