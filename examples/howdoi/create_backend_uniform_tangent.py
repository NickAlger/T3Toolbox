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

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(ux).frame
frame = point.data                                  # (down, up, left, right, shape, masks)
u = t3t.MANIFOLD.randn(point).coordinates           # (tucker_coordinates, tt_coordinates)
U = ut3_to_dense(utv_operations.utv_to_ut3(frame, u))

ufv_operations.ufv_save('frame.npz', frame)
np.savez('u_coordinates.npz', *u)
frame_loaded = ufv_operations.ufv_load('frame.npz')
with np.load('u_coordinates.npz') as f:
    u_loaded = (f['arr_0'], f['arr_1'])
print(len(frame_loaded), len(u_loaded))
print(np.allclose(ut3_to_dense(utv_operations.utv_to_ut3(frame_loaded, u_loaded)), U))
