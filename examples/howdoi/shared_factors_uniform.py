"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
sharing = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(sharing, max_tucker_ranks=3)
ux, x_masks = ut3.from_t3(x)
print(ut3.has_shared_tucker_factors(ux, x_masks, sharing))

uy, y_masks, ss_tucker, ss_tt = ut3.t3svd(ux, x_masks, sharing=sharing, max_tucker_ranks=2)
y, _, _ = x.t3svd(sharing=sharing, max_tucker_ranks=2)
print(y_masks.tucker_ranks, np.allclose(ut3.to_dense(uy, y_masks), y.to_dense()))
print(ss_tucker.shape, np.allclose(ss_tucker[0], ss_tucker[1]))

uz, z_masks = ut3.rank_adjustment_sweep(ux, x_masks, 'right_to_left', sharing=sharing)
print(z_masks.tucker_ranks, ut3.allclose(uz, ux, z_masks, x_masks))

geom = ut3.shared(ut3.MANIFOLD, sharing)
p, masks = geom.base_point(ux, x_masks)
u = geom.randn(p, masks)
uw, w_masks = geom.retract(p, 0.1 * u, masks)
print(type(p).__name__, type(u).__name__, ut3.has_shared_tucker_factors(uw, w_masks, sharing))
