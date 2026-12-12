"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform objects ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
uy = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
u = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(ux).frame)
v = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(uy).frame)
corewise_frame = t3t.UNIFORM_COREWISE.frame(ux)  # not an orthogonal frame

try:
    u + v
except ValueError:
    print('u + v raises ValueError')
try:
    t3t.MANIFOLD.randn(corewise_frame)
except ValueError:
    print('MANIFOLD.randn(corewise_frame) raises ValueError')
with t3t.unsafe():
    print(np.allclose((u + v).to_dense(), u.to_dense() + v.to_dense()))
    print(t3t.MANIFOLD.randn(corewise_frame).is_gauged())
