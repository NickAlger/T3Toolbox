"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import fv_operations, ufv_conversions, ufv_masking, utv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_from_vector, t3_to_vector
from t3toolbox.backend.algebra.ut3_conversions import t3_to_ut3, ut3_to_dense, ut3_to_t3
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
x, shape, masks = ux.supercores, ux.shape, ux.masks.data

xr = ut3_to_t3(x, shape, masks)  # ragged cores
v = t3_to_vector(xr)
tucker_ranks = tuple(B.shape[-2] for B in xr[0])
tt_ranks = tuple(G.shape[-3] for G in xr[1]) + (xr[1][-1].shape[-1],)
n, N = x[0].shape[-2:]  # padded sizes
r = x[1].shape[-1]
x_again, _, masks_again = t3_to_ut3(t3_from_vector(v, shape, tucker_ranks, tt_ranks), N=N, n=n, r=r)

def dense(cores, masks):  # the tensor of a uniform T3 of this shape
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

print(v.shape, np.allclose(dense(x_again, masks_again), dense(x, masks)))

point = t3t.MANIFOLD.base_point(ux).frame
frame, frame_masks = point.supercores, point.masks.data  # frame: (down, up, left, right)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
u = t3t.MANIFOLD.randn(point).coordinates              # (tucker_coordinates, tt_coordinates)

c = t3_to_vector(ufv_conversions.ut3coordinates_to_t3coordinates(u, shape, masks))
shapes = fv_operations.fv_coordinate_shapes(ufv_conversions.ut3frame_to_t3frame(frame, shape, frame_masks))
nU, N = u[0].shape[-2:]
rL, nD, rR = u[1].shape[-3:]
u_again = ufv_conversions.t3coordinates_to_ut3coordinates(
    fv_operations.fv_coordinates_from_vector(c, shapes), N=N, nD=nD, nU=nU, rL=rL, rR=rR)
dense_tangent = lambda u: utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, u, shape, frame_masks), shape)
print(c.shape, np.allclose(dense_tangent(u_again), dense_tangent(u)))
print(np.isclose(c @ c, utv_operations.utv_corewise_inner(u, u, shape, masks, 0)))  # 0: no stack axes
