"""How do I check a result against the dense tensor, and compare two objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/checking.html
(source: docs/howdoi/checking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Check the properties operations rely on ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))

z, _, _ = x.t3svd()
print(x.is_left_orthogonal(), z.is_left_orthogonal(), z.is_right_orthogonal())

frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
g = t3t.COREWISE.randn(frame)  # not gauged
print(frame.is_orthogonal(), frame.orthogonality_residual < 1e-12)
print(u.is_gauged(), g.is_gauged(), u.gauge_residual < 1e-12, g.gauge_residual > 1e-3)

frame_z = t3t.MANIFOLD.frame(z)  # z is x, rounded: the same point
print(t3t.safety.frames_equal(frame.data, t3t.MANIFOLD.frame(x).data))
print(t3t.safety.frames_equal(frame.data, frame_z.data), frame.allclose(frame_z))
