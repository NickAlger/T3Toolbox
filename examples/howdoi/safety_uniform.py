"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform objects ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

np.random.seed(0)
p, masks = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
q, _ = ut3.MANIFOLD.base_point(*ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))  # the same ranks, so the same masks
u, v = ut3.MANIFOLD.randn(p.frame, masks), ut3.MANIFOLD.randn(q.frame, masks)
scaled_frame = ut3.UT3FrameSupercores(*(2.0 * core for core in p.frame.supercores), p.shape)  # not an orthogonal frame

try:
    ut3.tangent_add(u, v, masks)
except ValueError:
    print('tangent_add at two frames raises ValueError')
try:
    ut3.MANIFOLD.randn(scaled_frame, masks)
except ValueError:
    print('MANIFOLD.randn(scaled_frame, masks) raises ValueError')
with t3t.unsafe():
    w = ut3.tangent_add(u, v, masks)
    print(np.allclose(ut3.tangent_to_dense(w, masks), ut3.tangent_to_dense(u, masks) + ut3.tangent_to_dense(v, masks)))
    print(ut3.is_gauged(ut3.MANIFOLD.randn(scaled_frame, masks), masks))
