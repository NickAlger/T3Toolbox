"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Ragged coordinates ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
point = t3t.MANIFOLD.base_point(xs).frame
frame = point.data                                                 # stack C = (2,)
u = t3t.MANIFOLD.randn(point, tangent_stack_shape=(4,)).coordinates   # stack K + C = (4, 2)
v = t3t.MANIFOLD.randn(point, tangent_stack_shape=(4,)).coordinates
U, V = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, v)
print(frame[0][0].shape[:-2], u[0][0].shape[:-2], U.shape)

uu = tv_operations.tv_unstack_tangent_stack(frame, u)  # K-shaped tree of coordinates
print(len(uu), np.allclose(tv_operations.tv_to_dense(frame, uu[3]), U[3]))
print(np.allclose(tv_operations.tv_to_dense(frame, tv_operations.tv_stack_tangent_stack(uu)), U))

ff = tv_operations.tv_unstack_frame_stack(frame, u)    # C-shaped tree of (frame, coordinates) pairs
frame_1, u_1 = ff[1]
print(len(ff), np.allclose(tv_operations.tv_to_dense(frame_1, u_1), U[:, 1]))
frame_back, u_back = tv_operations.tv_stack_frame_stack(ff)
print(np.allclose(tv_operations.tv_to_dense(frame_back, u_back), U))

s = cw.corewise_stack_sum(u, None, 1)  # sum over K, which has 1 axis
print(np.allclose(tv_operations.tv_to_dense(frame, s), U.sum(axis=0)))
print(np.allclose(cw.corewise_stack_dot(u, v, 2), np.einsum('kcijl,kcijl->kc', U, V)))
print(cw.corewise_stack_norm(u, 2).shape)
