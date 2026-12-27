"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform frames and coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import (ufv_conversions, ufv_masking, ufv_operations, ut3_constructors, ut3_operations,
                                       utv_operations)
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
shape = (10, 11, 12)
x, x_masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))  # a random point
y, y_masks = ut3_constructors.ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))

def ut3_dense(cores, masks):  # the tensor of a uniform T3
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

X, Y = ut3_dense(x, x_masks), ut3_dense(y, y_masks)

frame, frame_masks, centers = ufv_conversions.ut3_orthogonal_representations(x, shape, x_masks)
print(ufv_operations.ufv_frame_orthogonality_residual(frame, shape, frame_masks) < 1e-12)
point = ufv_operations.ufv_point_cores(frame, centers)  # the point, from its centers
print(np.allclose(ut3_dense(point, ufv_masking.ufv_point_cores_masks(frame_masks)), X))
shapes = ufv_operations.ufv_coordinate_shapes(frame)
print(shapes)

def dense(t):  # the dense tensor of coordinates t at frame
    K = t[0].shape[1:1 + t[0].ndim - frame[0].ndim]  # the stack of t over the frame's
    return ut3_dense(utv_operations.utv_to_ut3(frame, t), utv_operations.utv_to_ut3_masks(frame_masks, K))

g = tuple(np.random.randn(*s) for s in shapes)  # not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)
z = tuple(np.zeros(s) for s in shapes)
U, G = dense(u), dense(g)
print(utv_operations.utv_gauge_residual(frame, g, shape, frame_masks) > 0.1,
      utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) < 1e-12)
print(np.allclose(dense(z), 0.0))

g_oblique = utv_operations.utv_oblique_gauge_projection(frame, g, shape, frame_masks)
print(np.allclose(dense(g_oblique), G))

p = utv_operations.utv_project_ut3_onto_tangent_space(frame, y, shape, frame_masks, y_masks)
print(np.isclose(np.sum((Y - dense(p)) * U), 0.0))

x_new, x_new_masks = utv_operations.utv_retract(frame, centers, (0.1 * u[0], 0.1 * u[1]), shape, frame_masks)
print(x_new[0].shape, x_new[1].shape)

new_frame, new_masks, _ = ufv_conversions.ut3_orthogonal_representations(x_new, shape, x_new_masks)
u_ut3, u_masks = utv_operations.utv_to_ut3(frame, u), utv_operations.utv_to_ut3_masks(frame_masks)
left, right = utv_operations.utv_to_ut3_boundaries(frame, u, 'open', 'open')  # how it is attached to the frame's legs
u_moved = utv_operations.utv_project_ut3_onto_tangent_space(new_frame, u_ut3, shape, new_masks, u_masks,
                                                            left_boundary=left, right_boundary=right)
print(utv_operations.utv_gauge_residual(new_frame, u_moved, shape, new_masks) < 1e-12)

def randn_gauged():
    g = tuple(np.random.randn(*s) for s in shapes)
    return utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)

us = utv_operations.utv_stack_tangent_stack([randn_gauged() for _ in range(3)])  # three vectors, K = (3,)
masks = ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, (), (3,))  # the frame's, over K
s = utv_operations.utv_corewise_inner(us, us, shape, masks, 1) ** 0.5  # one norm per vector; 1: one stack axis
ns = (us[0] / s[..., None, None], us[1] / s[..., None, None, None])
print(np.allclose(np.linalg.norm(dense(ns).reshape(3, -1), axis=1), 1.0))

ux = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
g = t3t.COREWISE.randn(ux)
x_step = ut3_operations.ut3_corewise_add(ux.supercores, g.coordinates)
print(np.allclose(ut3_dense(x_step, ux.masks.data), t3t.COREWISE.retract(ux, g).to_dense()))
