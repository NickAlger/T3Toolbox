"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform coordinates ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import ufv_masking, utv_operations
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
xs = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,)))
point = t3t.MANIFOLD.base_point(xs).frame
frame, shape, frame_masks = point.supercores, point.shape, point.masks.data  # stack C = (2,)
u = t3t.MANIFOLD.randn(point, tangent_stack_shape=(4,)).coordinates          # stack K + C = (4, 2)
masks = ufv_masking.ufv_coordinate_masks_over_stack(frame_masks, (2,), (4, 2))  # the frame's, over K + C


def dense(frame, u, frame_masks=frame_masks):  # the tensors of the vectors u at frame
    K = u[0].shape[1:1 + u[0].ndim - frame[0].ndim]  # the stack of u over the frame's
    cores, masks = utv_operations.utv_to_ut3(frame, u), utv_operations.utv_to_ut3_masks(frame_masks, K)
    return ut3_to_dense(ut3_apply_masks(cores, shape, masks), shape)


U = dense(frame, u)
print(frame[0].shape[1:-2], u[0].shape[1:-2], U.shape)

uu = utv_operations.utv_unstack_tangent_stack(frame, u)
print(len(uu), np.allclose(dense(frame, utv_operations.utv_stack_tangent_stack(uu)), U))

ff = utv_operations.utv_unstack_frame_stack(frame, u)
mm = ufv_masking.ufv_unstack_masks(frame_masks)
frame_1, u_1 = ff[1]
print(len(ff), np.allclose(dense(frame_1, u_1, mm[1]), U[:, 1]))
print(np.allclose(dense(*utv_operations.utv_stack_frame_stack(ff), ufv_masking.ufv_stack_masks(mm)), U))

s = utv_operations.utv_sum_tangent_stack(u, 1)  # sum over K, which has 1 axis
print(np.allclose(dense(frame, s), U.sum(axis=0)))
print(np.allclose(utv_operations.utv_corewise_inner(u, u, shape, masks, 2), np.einsum('kcijl,kcijl->kc', U, U)))
