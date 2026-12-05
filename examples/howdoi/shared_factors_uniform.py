"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
sharing = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(sharing, max_tucker_ranks=3)
ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(ux.has_shared_tucker_factors(sharing))

uy, ss_tucker, ss_tt = ux.t3svd(sharing=sharing, max_tucker_ranks=2)
y, _, _ = x.t3svd(sharing=sharing, max_tucker_ranks=2)
print(uy.tucker_ranks, np.allclose(uy.to_dense(), y.to_dense()))
print(ss_tucker.shape, np.array_equal(ss_tucker[0], ss_tucker[1]))

uz = ux.rank_adjustment_sweep('right_to_left', sharing=sharing)
print(uz.tucker_ranks, np.allclose(uz.to_dense(), ux.to_dense()))

geom = t3t.shared(t3t.UNIFORM_MANIFOLD, sharing)
frame = geom.frame(ux)
u = geom.randn(frame)
uw = geom.retract(0.1 * u)
print(type(frame).__name__, type(u).__name__, uw.has_shared_tucker_factors(sharing))
