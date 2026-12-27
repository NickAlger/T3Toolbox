"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: tangent vectors and weights ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import (tv_operations, ufv_conversions, ufv_masking, ut3_conversions, ut3_masking,
                                       utv_operations)
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
point = t3t.MANIFOLD.base_point(x).frame
frame = point.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(point).coordinates  # (tucker_coordinates, tt_coordinates)
U = tv_operations.tv_to_dense(frame, u)

uframe, shape, frame_masks = ufv_conversions.t3frame_to_ut3frame(frame)
N, nD = uframe[0].shape[-1], uframe[0].shape[-2]
rL, nU, rR = uframe[1].shape[-3:]
uu = ufv_conversions.t3coordinates_to_ut3coordinates(u, N=N, nD=nD, nU=nU, rL=rL, rR=rR)
print([s.shape for s in uframe])
print([s.shape for s in uu])
z, masks = utv_operations.utv_to_ut3(uframe, uu), utv_operations.utv_to_ut3_masks(frame_masks)  # a uniform T3
print(np.allclose(ut3_conversions.ut3_to_dense(ut3_masking.ut3_apply_masks(z, shape, masks), shape), U))

frame2 = ufv_conversions.ut3frame_to_t3frame(uframe, shape, frame_masks)
u2 = ufv_conversions.ut3coordinates_to_t3coordinates(uu, shape, ufv_masking.ufv_coordinate_masks(frame_masks))
print(np.allclose(tv_operations.tv_to_dense(frame2, u2), U))

weights = t3w.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
w = weights.data                                                  # (tucker_weights, tt_weights)
fw = t3w.T3FrameWeights.from_t3weights(weights).data              # (down, up, left, right)

(_, tt_supercore), _, _ = ut3_conversions.t3_to_ut3(x.data)
n, r = tt_supercore.shape[-2:]
uw = t3w_backend.t3weights_to_ut3weights(w, n=n, r=r)         # pad like the T3
ufw = t3w_backend.t3frameweights_to_ut3frameweights(fw, nD=nD, nU=nU, rL=rL, rR=rR)  # pad like the frame
print([s.shape for s in uw[:2]], [s.shape for s in ufw[:4]])

w2 = t3w_backend.ut3weights_to_t3weights(uw)
fw2 = t3w_backend.ut3frameweights_to_t3frameweights(ufw)
print(t3w.T3Weights(*w2).allclose(weights), t3w.T3FrameWeights(*fw2).allclose(t3w.T3FrameWeights(*fw)))
