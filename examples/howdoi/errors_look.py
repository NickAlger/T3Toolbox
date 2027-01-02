"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Look at an object ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
print(x)
print(x.structure)    # shape, Tucker ranks, TT ranks, stack shape
print(x.core_shapes)  # Tucker core shapes, TT core shapes

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
print(xs)
print(xs.core_shapes == x.core_shapes)
print([B.shape for B in xs.tucker_cores], [G.shape for G in xs.tt_cores])

import t3toolbox.uniform as ut3

ux, masks = ut3.from_t3(x)
print(ux)
print(masks)
print(ux.uniform_structure)
print(ux.tucker_supercore.shape, ux.tt_supercore.shape)            # (d, n, N) and (d, r, n, r)
print(masks.tucker_edge_mask.shape, masks.tt_edge_mask.shape)      # (d, n) and (d + 1, r)

u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(x).frame, tangent_stack_shape=(4,))  # four tangent vectors at x
print(u)
print(u.frame)
print(u.frame.coordinate_shapes)
print([V.shape for V in u.tucker_coordinates])
