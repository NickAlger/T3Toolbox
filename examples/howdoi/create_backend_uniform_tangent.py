"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame and coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_operations, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(ux).frame
frame, shape, masks = point.supercores, point.shape, point.masks.data  # frame: (down, up, left, right)
u = t3t.MANIFOLD.randn(point).coordinates           # (tucker_coordinates, tt_coordinates)

def dense(frame, u, shape, frame_masks):  # the tensor of the vector u at frame
    cores, masks = utv_operations.utv_to_ut3(frame, u), utv_operations.utv_to_ut3_masks(frame_masks)
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)

U = dense(frame, u, shape, masks)

ufv_operations.ufv_save('frame.npz', frame, shape, masks)
np.savez('u_coordinates.npz', *u)
frame_loaded, shape_loaded, masks_loaded = ufv_operations.ufv_load('frame.npz')
with np.load('u_coordinates.npz') as f:
    u_loaded = (f['arr_0'], f['arr_1'])
print(len(frame_loaded), len(u_loaded))
print(np.allclose(dense(frame_loaded, u_loaded, shape_loaded, masks_loaded), U))
