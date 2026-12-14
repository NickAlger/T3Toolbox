"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged frame and coordinates ---

import numpy as np
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, tt_operations, tv_operations

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = fv_conversions.t3_orthogonal_representations(x)[0]
g = fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(frame))
v = tv_operations.tv_orthogonal_gauge_projection(frame, g)  # a gauged tangent vector
V = tv_operations.tv_to_dense(frame, v)

frame_r = fv_operations.fv_frame_reverse(frame)
v_r = (v[0][::-1], tt_operations.tt_reverse(v[1]))
print(fv_operations.fv_frame_orthogonality_residual(frame_r) < 1e-12)

v_g = tv_operations.tv_oblique_gauge_projection(frame_r, v_r)
print(tv_operations.tv_gauge_residual(frame_r, v_g) < 1e-12)
print(np.allclose(tv_operations.tv_to_dense(frame_r, v_g), V.transpose(2, 1, 0)))
