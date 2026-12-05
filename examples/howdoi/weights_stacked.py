"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked weights ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
ws = t3t.T3Weights(tuple(np.random.rand(2, n) + 0.5 for n in xs.tucker_ranks),
                   tuple(np.random.rand(2, r) + 0.5 for r in xs.tt_ranks))
print(ws.stack_shape, t3t.t3_weighted_norm(xs, ws).shape)

x1 = xs.unstack()[1]
print(np.isclose(t3t.t3_weighted_norm(xs, ws)[1], t3t.t3_weighted_norm(x1, ws.unstack()[1]), atol=0))

w1 = ws.unstack()[1]
print(t3t.t3_weighted_norm(xs, w1).shape, w1.is_consistent_with(xs))
print(np.isclose(t3t.t3_weighted_norm(xs, w1)[0], t3t.t3_weighted_norm(xs.unstack()[0], w1), atol=0))

frame = t3t.MANIFOLD.frame(xs)                  # C = (2,)
fw = t3t.T3FrameWeights.from_t3weights(ws)
u = t3t.MANIFOLD.randn(frame, stack_shape=(3,))  # K = (3,)
print(frame.stack_shape, fw.stack_shape, u.stack_shape)
print(u.weighted_norm(fw).shape)

u1 = u.unstack_frame()[1]                        # the three vectors at base point 1
print(np.allclose(u.weighted_norm(fw)[:, 1], u1.weighted_norm(fw.unstack()[1])))

try:
    u.weighted_norm(fw.unstack()[1])
except ValueError:
    print('an unstacked metric raises ValueError')

from t3toolbox.frame_variations_format import check_fw_pair

fw_kc = t3t.T3FrameWeights(*(tuple(np.stack([a, a, a]) for a in f) for f in fw.data))
print(fw_kc.is_consistent_with(u))
try:
    check_fw_pair(frame, fw_kc)  # u.weighted_norm(fw_kc) raises the same error
except ValueError as e:
    print('ValueError:', str(e).splitlines()[-1])
print(t3t.fv_absorb_weights(u.variations, fw_kc).stack_shape)
