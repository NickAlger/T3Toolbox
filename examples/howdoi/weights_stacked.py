"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked weights ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w
import t3toolbox.experimental.weights_backend as t3w_backend

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ws = t3w.T3Weights(tuple(np.random.rand(2, n) + 0.5 for n in xs.tucker_ranks),
                   tuple(np.random.rand(2, r) + 0.5 for r in xs.tt_ranks))
print(ws.stack_shape, t3w.t3_weighted_norm(xs, ws).shape)

x1 = xs.unstack()[1]
print(np.isclose(t3w.t3_weighted_norm(xs, ws)[1], t3w.t3_weighted_norm(x1, ws.unstack()[1]), atol=0))

w1 = ws.unstack()[1]
w_all = t3w.T3Weights.stack((w1,))  # stack shape (1,)
print(t3w.t3_weighted_norm(xs, w_all).shape)
print(np.isclose(t3w.t3_weighted_norm(xs, w_all)[0], t3w.t3_weighted_norm(xs.unstack()[0], w1), atol=0))

frame = t3t.MANIFOLD.base_point(xs).frame                  # C = (2,)
fw = t3w.T3FrameWeights.from_t3weights(ws)
u = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(3,))  # K = (3,)
print(frame.stack_shape, fw.stack_shape, u.stack_shape)
print(t3w.weighted_norm(u, fw).shape)

u1 = u.unstack_frame()[1]                        # the three vectors at base point 1
print(np.allclose(t3w.weighted_norm(u, fw)[:, 1], t3w.weighted_norm(u1, fw.unstack()[1])))

try:
    t3w.weighted_norm(u, fw.unstack()[1])
except ValueError:
    print('an unstacked metric raises ValueError')

from t3toolbox.backend.algebra import fv_operations

fw_kc = t3w.T3FrameWeights(*(tuple(np.stack([a, a, a]) for a in f) for f in fw.data))
try:
    t3w.weighted_norm(u, fw_kc)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])
print(t3w_backend.fv_absorb_weights(u.coordinates, fw_kc.data)[0][0].shape[:-2])
