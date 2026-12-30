"""How do I round a Tucker tensor train with t3svd?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/rounding.html
(source: docs/howdoi/rounding.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p = t3t.MANIFOLD.base_point(x)
u = 0.1 * t3t.MANIFOLD.randn(p.frame)

shifted = (p.as_tangent() + u).to_t3_fixed_environment()  # x + u
print(shifted.ranks)

x_new = t3t.MANIFOLD.retract(p, u)
by_hand, _, _ = shifted.t3svd(max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
print(x_new.ranks, np.allclose(x_new.to_dense(), by_hand.to_dense()))
