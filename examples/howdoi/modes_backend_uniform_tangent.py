"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame and coordinates ---

import numpy as np
from t3toolbox.backend.algebra import ufv_conversions, ufv_masking, ufv_operations, ut3_constructors, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape = (10, 11, 12)
cores, masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
frame, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(cores, shape, masks)
g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))
v = utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)  # a gauged tangent vector

def dense(frame, v, shape, frame_masks):  # the tensor of the vector v at frame
    cores, masks = utv_operations.utv_to_ut3(frame, v), utv_operations.utv_to_ut3_masks(frame_masks)
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

V = dense(frame, v, shape, frame_masks)

frame_r, shape_r = ufv_operations.ufv_frame_reverse(frame), shape[::-1]
masks_r = ufv_masking.ufv_frame_reverse_masks(frame_masks)
v_r = ufv_operations.ufv_coordinates_reverse(v)

v_g = utv_operations.utv_oblique_gauge_projection(frame_r, v_r, shape_r, masks_r)
print(utv_operations.utv_gauge_residual(frame_r, v_g, shape_r, masks_r) < 1e-12)
print(np.allclose(dense(frame_r, v_g, shape_r, masks_r), V.transpose(2, 1, 0)))
