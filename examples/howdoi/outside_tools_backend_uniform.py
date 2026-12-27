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
x = ux.data  # (tucker_supercore, tt_supercore, shape, masks)

xr = ut3_to_t3(x[:2], x[2], x[3])  # ragged cores
v = t3_to_vector(xr)
shape = tuple(B.shape[-1] for B in xr[0])
tucker_ranks = tuple(B.shape[-2] for B in xr[0])
tt_ranks = tuple(G.shape[-3] for G in xr[1]) + (xr[1][-1].shape[-1],)
n, N = x[0].shape[-2:]  # padded sizes
r = x[1].shape[-1]
x_again = t3_to_ut3(t3_from_vector(v, shape, tucker_ranks, tt_ranks), N=N, n=n, r=r)

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

print(v.shape, np.allclose(dense(x_again), dense(x)))

point = t3t.MANIFOLD.base_point(ux).frame
frame = point.data                                     # (down, up, left, right, shape, masks)
masks = ufv_masking.ufv_coordinate_masks(frame[5])     # what the coordinates are read through
u = t3t.MANIFOLD.randn(point).coordinates              # (tucker_coordinates, tt_coordinates)

c = t3_to_vector(ufv_conversions.ut3coordinates_to_t3coordinates(u, frame[4], masks))
shapes = fv_operations.fv_coordinate_shapes(ufv_conversions.ut3frame_to_t3frame(frame[:4], frame[4], frame[5]))
nU, N = u[0].shape[-2:]
rL, nD, rR = u[1].shape[-3:]
u_again = ufv_conversions.t3coordinates_to_ut3coordinates(
    fv_operations.fv_coordinates_from_vector(c, shapes), N=N, nD=nD, nU=nU, rL=rL, rR=rR)
dense_tangent = lambda u: dense((*utv_operations.utv_to_ut3(frame[:4], u), frame[4], utv_operations.utv_to_ut3_masks(frame[5])))
print(c.shape, np.allclose(dense_tangent(u_again), dense_tangent(u)))
print(np.isclose(c @ c, utv_operations.utv_corewise_inner(u, u, frame[4], masks, 0)))  # 0: no stack axes
