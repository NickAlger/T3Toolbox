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

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
uframe = t3t.UNIFORM_MANIFOLD.frame(ux)
zero = t3t.UT3Tangent.zeros(uframe).variations
g = t3t.UT3Variations(rng.standard_normal(zero.tucker_variations.shape),
                      rng.standard_normal(zero.tt_variations.shape), zero.shape, zero.masks)
uu = t3t.UNIFORM_MANIFOLD.project(t3t.UT3Tangent(uframe, g))
print(uu.is_gauged().all())
