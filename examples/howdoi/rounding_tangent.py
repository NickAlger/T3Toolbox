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
u = 0.1 * t3t.MANIFOLD.randn(t3t.MANIFOLD.frame(x))

shifted = u.to_t3(include_shift=True)  # x + u
print(shifted.ranks)

x_new = t3t.MANIFOLD.retract(u)
by_hand, _, _ = shifted.t3svd(max_tucker_ranks=x.tucker_ranks, max_tt_ranks=x.tt_ranks)
print(x_new.ranks, np.allclose(x_new.to_dense(), by_hand.to_dense()))
