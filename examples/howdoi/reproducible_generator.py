"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Use your own generator ---

import numpy as np
import t3toolbox as t3t

def randn_t3(rng, shape, tucker_ranks, tt_ranks):
    B = tuple(rng.standard_normal((n, N)) for n, N in zip(tucker_ranks, shape))
    G = tuple(rng.standard_normal((tt_ranks[i], n, tt_ranks[i + 1])) for i, n in enumerate(tucker_ranks))
    return t3t.TuckerTensorTrain(B, G)

x = randn_t3(np.random.default_rng(0), (10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x_again = randn_t3(np.random.default_rng(0), (10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
print(x.structure)
print(x_again.corewise_equal(x))

rng = np.random.default_rng(0)
frame = t3t.MANIFOLD.base_point(x).frame
tucker_shapes, tt_shapes = frame.coordinate_shapes
g = t3t.T3Cotangent(frame, (tuple(rng.standard_normal(s) for s in tucker_shapes),
                            tuple(rng.standard_normal(s) for s in tt_shapes)))
u = t3t.MANIFOLD.riesz(g)
print(u.is_gauged())

import t3toolbox.uniform as ut3

up, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
V_shape, H_shape = up.frame.coordinate_shapes
ug = ut3.UT3CotangentSupercores(up.frame, (rng.standard_normal(V_shape), rng.standard_normal(H_shape)))
uu = ut3.MANIFOLD.riesz(ug, masks)
print(ut3.is_gauged(uu, masks))
