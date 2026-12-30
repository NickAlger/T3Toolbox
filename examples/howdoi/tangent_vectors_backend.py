"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: ragged frames and coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_conversions, fv_operations, ranks, t3_constructors, t3_operations, tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense

np.random.seed(0)
x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # a random point
y = t3_constructors.t3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = t3_to_dense(x), t3_to_dense(y)

frame, centers = fv_conversions.t3_orthogonal_representations(x)  # (down, up, left, right), (Vc, Hc)
print(fv_operations.fv_frame_orthogonality_residual(frame) < 1e-12)
print(np.allclose(t3_to_dense(fv_operations.fv_point_cores(frame, centers)), X))  # the point, from its centers
print(ranks.compute_manifold_dim((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))

shapes = fv_operations.fv_coordinate_shapes(frame)
g = fv_operations.fv_coordinates_randn(shapes)           # random coordinates, not gauged
u = tv_operations.tv_orthogonal_gauge_projection(frame, g)  # what MANIFOLD.randn returns
z = fv_operations.fv_coordinates_zeros(shapes)
U, G = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, g)
print(tv_operations.tv_gauge_residual(frame, g) > 0.1, tv_operations.tv_gauge_residual(frame, u) < 1e-12)
print(np.allclose(tv_operations.tv_to_dense(frame, z), 0.0))

g_oblique = tv_operations.tv_oblique_gauge_projection(frame, g)
print(np.allclose(tv_operations.tv_to_dense(frame, g_oblique), G))

e = fv_operations.fv_coordinates_unit(shapes, (False, 0, (0, 0))) # one coordinate set to 1
print(tv_operations.tv_gauge_residual(frame, e) > 0.1)

p = tv_operations.tv_project_t3_onto_tangent_space(frame, y)
P = tv_operations.tv_to_dense(frame, p)
print(np.allclose(tv_operations.tv_to_dense(frame, tv_operations.tv_project_dense_onto_tangent_space(frame, Y)), P))
print(np.isclose(np.sum((Y - P) * U), 0.0))

x_new = tv_operations.tv_retract(frame, centers, cw.corewise_scale(u, 0.1))
print([core.shape for core in x_new[1]])  # the TT cores keep the ranks of x

new_frame = fv_conversions.t3_orthogonal_representations(x_new)[0]
z = t3_operations.t3_squash_tails(tv_operations.tv_to_t3(frame, u), *tv_operations.tv_to_t3_boundaries(frame, u))
u_moved = tv_operations.tv_project_t3_onto_tangent_space(new_frame, z)
print(tv_operations.tv_gauge_residual(new_frame, u_moved) < 1e-12)

us = tv_operations.tv_orthogonal_gauge_projection(frame, fv_operations.fv_coordinates_randn(shapes, (3,)))
ns = cw.corewise_stack_scale(us, 1.0 / cw.corewise_stack_norm(us, 1))  # 1: one stack axis
print(np.allclose(np.linalg.norm(tv_operations.tv_to_dense(frame, ns).reshape(3, -1), axis=1), 1.0))

corewise_frame = fv_conversions.t3_corewise_frame(x)
print(cw.corewise_equal(corewise_frame, (x[0], x[1], x[1], x[1])))
