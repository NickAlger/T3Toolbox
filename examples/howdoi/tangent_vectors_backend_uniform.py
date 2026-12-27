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
x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # a random point
y = ut3_constructors.ut3_corewise_randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

def ut3_dense(x):  # the tensor of the raw data x of a T3
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

X, Y = ut3_dense(x), ut3_dense(y)

frame, centers = ufv_conversions.ut3_orthogonal_representations(x)
print(ufv_operations.ufv_frame_orthogonality_residual(frame[:4], frame[4], frame[5]) < 1e-12)
point = (*ufv_operations.ufv_point_cores(frame[:4], centers), frame[4],  # the point, from its centers
         ufv_masking.ufv_point_cores_masks(frame[5]))
print(np.allclose(ut3_dense(point), X))
shapes = ufv_operations.ufv_coordinate_shapes(frame[:4])
print(shapes)

def dense(t):  # the dense tensor of coordinates t at frame
    K = t[0].shape[1:1 + t[0].ndim - frame[0].ndim]  # the stack of t over the frame's
    return ut3_dense((*utv_operations.utv_to_ut3(frame[:4], t), frame[4], utv_operations.utv_to_ut3_masks(frame[5], K)))

g = tuple(np.random.randn(*shape) for shape in shapes)  # not gauged
u = utv_operations.utv_orthogonal_gauge_projection(frame[:4], g, frame[4], frame[5])
z = tuple(np.zeros(shape) for shape in shapes)
U, G = dense(u), dense(g)
print(utv_operations.utv_gauge_residual(frame[:4], g, frame[4], frame[5]) > 0.1, utv_operations.utv_gauge_residual(frame[:4], u, frame[4], frame[5]) < 1e-12)
print(np.allclose(dense(z), 0.0))

g_oblique = utv_operations.utv_oblique_gauge_projection(frame[:4], g, frame[4], frame[5])
print(np.allclose(dense(g_oblique), G))

p = utv_operations.utv_project_ut3_onto_tangent_space(frame[:4], y[:2], frame[4], frame[5], y[3])
print(np.isclose(np.sum((Y - dense(p)) * U), 0.0))

cores_new, masks_new = utv_operations.utv_retract(frame[:4], centers, (0.1 * u[0], 0.1 * u[1]), frame[4], frame[5])
print(cores_new[0].shape, cores_new[1].shape)
x_new = (*cores_new, frame[4], masks_new)

new_frame, _ = ufv_conversions.ut3_orthogonal_representations(x_new)
u_ut3 = (*utv_operations.utv_to_ut3(frame[:4], u), frame[4], utv_operations.utv_to_ut3_masks(frame[5]))
left, right = utv_operations.utv_to_ut3_boundaries(frame[:4], u, 'open', 'open')  # how it is attached to the frame's legs
u_moved = utv_operations.utv_project_ut3_onto_tangent_space(new_frame[:4], u_ut3[:2], new_frame[4], new_frame[5], u_ut3[3], left_boundary=left, right_boundary=right)
print(utv_operations.utv_gauge_residual(new_frame[:4], u_moved, new_frame[4], new_frame[5]) < 1e-12)

def randn_gauged():
    g = tuple(np.random.randn(*shape) for shape in shapes)
    return utv_operations.utv_orthogonal_gauge_projection(frame[:4], g, frame[4], frame[5])

us = utv_operations.utv_stack_tangent_stack([randn_gauged() for _ in range(3)])  # three vectors, K = (3,)
masks = ufv_masking.ufv_coordinate_masks_over_stack(frame[5], (), (3,))   # the frame's, over K
s = utv_operations.utv_corewise_inner(us, us, frame[4], masks, 1) ** 0.5  # one norm per vector; 1: one stack axis
ns = (us[0] / s[..., None, None], us[1] / s[..., None, None, None])
print(np.allclose(np.linalg.norm(dense(ns).reshape(3, -1), axis=1), 1.0))

ux = t3t.UniformTuckerTensorTrain.from_t3(t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
g = t3t.COREWISE.randn(ux)
x_step = ut3_operations.ut3_corewise_add(ux.supercores, g.coordinates)
x_step = (*x_step, *ux.data[2:])  # the shape and the masks of ux
print(np.allclose(ut3_dense(x_step), t3t.COREWISE.retract(ux, g).to_dense()))
