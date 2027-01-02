"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform ---

import numpy as np
from t3toolbox.backend.algebra import (ufv_conversions, ufv_masking, ufv_operations, ut3_constructors, ut3_linalg,
                                       ut3_masking, ut3_operations, utv_operations)
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
shape = (10, 11, 12)
cores_x, masks_x = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
cores_y, masks_y = ut3_constructors.ut3_corewise_randn(shape, (2, 3, 2), (1, 2, 2, 1))
x, y = (*cores_x, shape, masks_x), (*cores_y, shape, masks_y)  # the functions of weights take these four together

def random_weights(t):  # positive on the real slots, zero in the padding
    tucker_mask, tt_mask = t[3]
    return ((np.random.rand(*tucker_mask.shape) + 0.5) * tucker_mask,
            (np.random.rand(*tt_mask.shape) + 0.5) * tt_mask, t[3])

def dense(x):  # the tensor of raw data x
    return ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

w, wy = random_weights(x), random_weights(y)
XW = dense(t3w_backend.ut3_absorb_weights(x, w))
YW = dense(t3w_backend.ut3_absorb_weights(y, wy))

print(w[0].shape, w[1].shape)
tucker_mask = w[2][0].copy()
tucker_mask[2, -1] = True  # mode 2 has Tucker rank 2: claim a padded slot as real
try:
    t3w_backend.ut3_absorb_weights(x, (w[0], w[1], (tucker_mask, w[2][1])))
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(np.isclose(t3w_backend.ut3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w_backend.ut3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

inv = t3w_backend.ut3_reciprocal_weights(w)  # the padding stays zero
print(np.allclose(dense(t3w_backend.ut3_absorb_weights(t3w_backend.ut3_absorb_weights(x, w), inv)),
                  dense(x)))

# the direct sum: every rank adds, the boundary TT ranks too, as in the weights
xy = (*ut3_linalg.ut3_direct_sum(cores_x, cores_y), shape, ut3_masking.ut3_direct_sum_masks(masks_x, masks_y))
ws = t3w_backend.ut3_concatenate_weights(w, wy)
print(np.allclose(dense(t3w_backend.ut3_absorb_weights(xy, ws)), XW + YW))

wp = t3w_backend.ut3_kronecker_weights(w, wy)  # ranks multiply: the weights of the elementwise product
print(wp[2][0].sum(axis=-1).tolist())             # the Tucker ranks, from the mask

frame, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(cores_x, shape, masks_x)
masks = ufv_masking.ufv_coordinate_masks(frame_masks)  # what the coordinates are read through
fw = t3w_backend.ufv_weights_from_ut3_weights(w)

def randn_gauged():
    g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))
    return utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)

u, v = randn_gauged(), randn_gauged()
uw, vw = t3w_backend.ufv_absorb_weights(u, masks, fw), t3w_backend.ufv_absorb_weights(v, masks, fw)
print(np.isclose(t3w_backend.ufv_weighted_norm(u, shape, masks, fw, 0),
                 utv_operations.utv_corewise_inner(uw, uw, shape, masks, 0) ** 0.5, atol=0))
print(np.isclose(t3w_backend.ufv_weighted_inner(u, v, shape, masks, fw, 0),
                 utv_operations.utv_corewise_inner(uw, vw, shape, masks, 0), atol=0))
