"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform frame and coordinates ---

import numpy as np
import t3toolbox.uniform as ut3
from t3toolbox.backend.algebra import ufv_operations, utv_operations

np.random.seed(0)
p, p_masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
frame, shape, masks = p.frame.supercores, p.shape, p_masks.data  # frame: (down, up, left, right)
u = ut3.MANIFOLD.randn(p.frame, p_masks).coordinates             # (tucker_coordinates, tt_coordinates)

def dense(frame, u, shape, frame_masks):  # the tensor of the vector u at frame
    return utv_operations.utv_to_dense(*utv_operations.utv_apply_masks(frame, u, shape, frame_masks), shape)

U = dense(frame, u, shape, masks)

ufv_operations.ufv_save('frame.npz', frame, shape, masks)
np.savez('u_coordinates.npz', *u)
frame_loaded, shape_loaded, masks_loaded = ufv_operations.ufv_load('frame.npz')
with np.load('u_coordinates.npz') as f:
    u_loaded = (f['arr_0'], f['arr_1'])
print(len(frame_loaded), len(u_loaded))
print(np.allclose(dense(frame_loaded, u_loaded, shape_loaded, masks_loaded), U))
