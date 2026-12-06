"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- On another machine ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
z, _, _ = x.t3svd()
zz, _, _ = z.t3svd()
same_up_to_sign = all(np.allclose(abs(a), abs(b)) for a, b in zip(z.tucker_cores + z.tt_cores, zz.tucker_cores + zz.tt_cores))
print(zz.allclose(z), zz.corewise_equal(z), same_up_to_sign)

# --- A tangent vector needs its own frame ---

frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
frame_z = t3t.MANIFOLD.frame(z)  # the same point, computed from other cores

print(frame_z.to_t3().allclose(frame.to_t3()))  # the same point ...
print(t3t.safety.frames_equal(frame_z.data, frame.data))  # ... but another frame

wrong = t3t.T3Tangent(frame_z, u.variations)
moved = t3t.MANIFOLD.transport(u, frame_z)
print(wrong.to_t3().allclose(u.to_t3()), moved.to_t3().allclose(u.to_t3()))
try:
    moved.allclose(u)
except ValueError:
    print('moved.allclose(u) raises ValueError: the frames differ')

# --- Keep a result exactly ---

z.save('z.npz')
print(t3t.TuckerTensorTrain.load('z.npz').corewise_equal(z))

u.save('u.npz')
print(t3t.T3Tangent.load('u.npz').corewise_equal(u))
