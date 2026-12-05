"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- When to turn the checks off ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
v = t3t.MANIFOLD.randn(frame)
u_near = u + 1e-10 * v

d_safe = u_near - u
with t3t.unsafe():
    d_unsafe = u_near - u
print(d_safe.is_gauged(), d_unsafe.is_gauged())
