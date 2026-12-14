"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged frame and coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.base import common
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)
print(U.shape)

common.save_core_families('u.npz', frame + u)
loaded = common.load_core_families('u.npz')
frame_loaded, u_loaded = loaded[:4], loaded[4:]
print(np.allclose(tv_operations.tv_to_dense(frame_loaded, u_loaded), U))
