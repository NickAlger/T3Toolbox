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

frame = t3t.MANIFOLD.base_point(x).frame
u = t3t.MANIFOLD.randn(frame)
g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
print(frame.is_orthogonal(), frame.orthogonality_residual < 1e-12)
print(u.is_gauged(), g.is_gauged(), u.gauge_residual() < 1e-12, g.gauge_residual() > 1e-3)

p_z = t3t.MANIFOLD.base_point(z)  # z is x, rounded: the same point
frame_z = p_z.frame
print(t3t.safety.frames_equal(frame.data, t3t.MANIFOLD.base_point(x).frame.data))
print(t3t.safety.frames_equal(frame.data, frame_z.data), frame.allclose(frame_z), p_z.to_t3().allclose(x))
