"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Weights ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
weights = t3w.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)

ux, masks = ut3.from_t3(x, n=8, r=6)
uw = t3w.UT3Weights.from_t3weights(weights, n=ux.n, r=ux.r)
print(uw)
print(np.isclose(t3w.ut3_weighted_norm(ux, uw, masks), t3w.t3_weighted_norm(x, weights)))
print(uw.to_t3weights().allclose(weights))

try:
    t3w.ut3_weighted_norm(ux, t3w.UT3Weights.from_t3weights(weights), masks)
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

frame_weights = t3w.T3FrameWeights.from_t3weights(weights)
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
uu, f_masks = ut3.from_t3tangent(u)

ufw = t3w.UT3FrameWeights.from_t3frameweights(frame_weights)
print(ufw)
print(np.isclose(t3w.weighted_norm(uu, ufw, f_masks), t3w.weighted_norm(u, frame_weights)))
print(ufw.to_t3frameweights().allclose(frame_weights))
