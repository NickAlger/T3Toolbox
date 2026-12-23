"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
w = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
                  tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks))
fw = t3w.T3FrameWeights.from_t3weights(w)  # a metric on tangent coordinates at x
frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)              # two tangent vectors at x
v = t3t.MANIFOLD.randn(frame)

print(fw.down_ranks, fw.up_ranks, fw.left_ranks, fw.right_ranks)
try:
    t3w.absorb_weights(u, fw.concatenate(fw))  # a metric of twice the ranks does not fit
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

# --- What the metric does ---

import t3toolbox.backend.base.corewise as cw
from t3toolbox.backend.algebra import fv_operations

uw, vw = t3w.absorb_weights(u, fw), t3w.absorb_weights(v, fw)
print(np.isclose(t3w.weighted_norm(u, fw), uw.coordinate_norm(), atol=0))
print(np.isclose(t3w.weighted_inner(u, v, fw), uw.coordinate_dot(vw), atol=0))
print(cw.corewise_equal(t3w_backend.fv_absorb_weights(u.coordinates, fw.data), uw.coordinates))

total = 0.0
for V, H, dn, up, lf, rt in zip(*u.coordinates, *fw.data):
    total += np.sum((up[:, None] * V) ** 2)
    total += np.sum((lf[:, None, None] * dn[None, :, None] * rt[None, None, :] * H) ** 2)
print(np.isclose(t3w.weighted_norm(u, fw), np.sqrt(total), atol=0))

ones = t3w.T3FrameWeights(*(tuple(np.ones_like(a) for a in f) for f in fw.data))
print(np.isclose(t3w.weighted_norm(u, ones), np.linalg.norm(u.to_dense()), atol=0))

print(uw.is_gauged(), uw.gauged().is_gauged())
