"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged frames and coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations, sharing, tv_operations
from t3toolbox.backend.algebra.fv_conversions import t3_orthogonal_representations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
labels = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(labels, max_tucker_ranks=3).data
groups = sharing.validate_sharing(labels, (10, 10, 12))

frame, centers = t3_orthogonal_representations(x)
sd = sharing.fv_shared_frame_data(frame, centers, groups)
print([s.shape for s in sd.svd_s])

g = fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(frame)) # untied, not gauged
u = tv_operations.tv_orthogonal_gauge_projection(frame, g, shared_data=sd)
print(sharing.fv_tied_coordinates_residual(g, sd) > 0.1, sharing.fv_tied_coordinates_residual(u, sd) < 1e-12)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12)

step = (tuple(0.1 * V for V in u[0]), tuple(0.1 * H for H in u[1]))
x_new = tv_operations.tv_retract(frame, centers, step, shared_data=sd)
print(x_new[0][0] is x_new[0][1], bool(sharing.tucker_factors_shared(x_new[0], labels)))

x_plus_u = (u[0], u[1][:-1] + (u[1][-1] + centers[1][-1],))  # add Hc[d-1] to the last TT slot
shifted = tv_operations.tv_to_t3(frame, x_plus_u, shared_data=sd)  # x + u, tied
closed = t3_to_dense(shifted, *tv_operations.tv_to_t3_boundaries(frame, x_plus_u))
print(shifted[0][0] is shifted[0][1], np.allclose(closed, t3_to_dense(x) + tv_operations.tv_to_dense(frame, u)))

y = t3t.TuckerTensorTrain.randn((10, 10, 12), (2, 2, 2), (1, 2, 2, 1)).data
p = tv_operations.tv_project_t3_onto_tangent_space(frame, y, shared_data=sd)
print(sharing.fv_tied_coordinates_residual(p, sd) < 1e-12)

gc = (tuple(np.random.randn(*B.shape) for B in x[0]), tuple(np.random.randn(*G.shape) for G in x[1]))
c = sharing.fv_share_tucker_coordinates_corewise(gc, groups)
print(np.allclose(c[0][0], c[0][1]))

tucker_c, tt_c = cw.corewise_add(x, c)
x_c = (sharing.tucker_tie_factors(tucker_c, labels), tt_c)
print(x_c[0][0] is x_c[0][1], np.allclose(x_c[0][0], x[0][0] + c[0][0]))
