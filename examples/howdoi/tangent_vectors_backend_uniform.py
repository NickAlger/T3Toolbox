"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform frames and variations ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense

np.random.seed(0)
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # a random point
y = ut3_constructors.ut3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = ut3_to_dense(x), ut3_to_dense(y)

frame, v = ufv_conversions.ut3_orthogonal_representations(x)
print(ufv_operations.ufv_frame_orthogonality_residual(frame) < 1e-12)
point = ufv_operations.ufv_point_cores(frame, v[:2])  # the point, from its centers (the first two of v)
print(np.allclose(ut3_to_dense(point), X))
print(ufv_operations.ufv_variation_shapes(frame))

def dense(t):  # the dense tensor of variations t at frame
    return ut3_to_dense(utv_operations.utv_to_ut3(frame, t))

g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]  # not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame, g)
z = (np.zeros_like(v[0]), np.zeros_like(v[1])) + v[2:]
U, G = dense(u), dense(g)
print(utv_operations.utv_gauge_residual(frame, g) > 0.1, utv_operations.utv_gauge_residual(frame, u) < 1e-12)
print(np.allclose(dense(z), 0.0))

g_oblique = utv_operations.utv_oblique_gauge_projection(frame, g)
print(np.allclose(dense(g_oblique), G))

p = utv_operations.utv_project_ut3_onto_tangent_space(frame, y)
print(np.isclose(np.sum((Y - dense(p)) * U), 0.0))

x_new = utv_operations.utv_retract(frame, v[:2], (0.1 * u[0], 0.1 * u[1]) + u[2:])  # v[:2]: the centers
print(x_new[0].shape, x_new[1].shape)

new_frame, _ = ufv_conversions.ut3_orthogonal_representations(x_new)
u_moved = utv_operations.utv_project_ut3_onto_tangent_space(new_frame, utv_operations.utv_to_ut3(frame, u))
print(utv_operations.utv_gauge_residual(new_frame, u_moved) < 1e-12)

def randn_gauged():
    g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]
    return utv_operations.utv_orthogonal_gauge_projection(frame, g)

us = utv_operations.utv_stack_tangent_stack([randn_gauged() for _ in range(3)])  # three vectors
s = utv_operations.utv_corewise_inner(us, us, 1) ** 0.5  # one norm per vector; 1: one stack axis
ns = (us[0] / s[..., None, None], us[1] / s[..., None, None, None]) + us[2:]
print(np.allclose(np.linalg.norm(dense(ns).reshape(3, -1), axis=1), 1.0))

corewise_frame = t3t.UNIFORM_COREWISE.frame(t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))))
g = t3t.UNIFORM_COREWISE.randn(corewise_frame)
x_step = utv_operations.utv_corewise_retract(corewise_frame.data, g.coordinates)
print(np.allclose(ut3_to_dense(x_step), t3t.UNIFORM_COREWISE.retract(g).to_dense()))
