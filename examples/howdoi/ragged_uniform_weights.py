"""How do I convert between ragged and uniform representations?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ragged_uniform.html
(source: docs/howdoi/ragged_uniform.md). GENERATED from that page; edit the page, not this file.
"""

# --- Weights ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
weights = t3t.T3Weights(  # positive vectors as long as the ranks of x
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)

ux = t3t.UniformTuckerTensorTrain.from_t3(x, n=8, r=6)
uw = t3t.UT3Weights.from_t3weights(weights, n=ux.n, r=ux.r)
print(uw)
print(np.isclose(t3t.ut3_weighted_norm(ux, uw), t3t.t3_weighted_norm(x, weights)))
print(uw.to_t3weights().allclose(weights))

try:
    t3t.ut3_weighted_norm(ux, t3t.UT3Weights.from_t3weights(weights))
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

frame_weights = t3t.T3FrameWeights.from_t3weights(weights)
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame)
uu = t3t.UT3Tangent.from_t3tangent(u)

ufw = t3t.UT3FrameWeights.from_t3frameweights(frame_weights)
print(ufw)
print(np.isclose(uu.weighted_norm(ufw), u.weighted_norm(frame_weights)))
print(ufw.to_t3frameweights().allclose(frame_weights))
