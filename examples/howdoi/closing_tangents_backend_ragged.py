"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend, ragged frames and coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import tv_operations
from t3toolbox.backend.algebra.t3_conversions import t3_to_dense
from t3toolbox.backend.sampling.apply import tv_apply

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))
a, b = np.random.randn(2), np.random.randn(3)
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right)
u = t3t.MANIFOLD.randn(point).coordinates      # (tucker_coordinates, tt_coordinates)

U = tv_operations.tv_to_dense(frame, u, a, b)
print(U.shape, tv_operations.tv_to_dense(frame, u, 'open', b).shape)

z = tv_operations.tv_to_t3(frame, u)
left, right = tv_operations.tv_to_t3_boundaries(frame, u, a, b)  # (a, 0) and (0, b)
print(np.allclose(t3_to_dense(z, left, right), U))

ww = [np.random.randn(5, N) for N in x.shape]
print(np.allclose(tv_apply(frame, u, ww, incoming_left=a, incoming_right=b), np.einsum('ijk,wi,wj,wk->w', U, *ww)))

closed_frame, closed_u = tv_operations.tv_squash_tails(frame, u, a, b)
print(np.allclose(tv_operations.tv_to_dense(closed_frame, closed_u), U))
