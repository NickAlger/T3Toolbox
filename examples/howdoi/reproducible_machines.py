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

p = t3t.MANIFOLD.base_point(x)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
p_z = t3t.MANIFOLD.base_point(z)  # the same point, computed from other cores
frame_z = p_z.frame

print(p_z.to_t3().allclose(p.to_t3()))  # the same point ...
print(t3t.safety.frames_equal(frame_z.data, frame.data))  # ... but another frame

wrong = t3t.T3Tangent(frame_z, u.coordinates)
moved = t3t.MANIFOLD.transport(u, frame_z)
as_t3 = lambda w: w.to_t3().squash_tails(*w.to_t3_boundaries())
print(as_t3(wrong).allclose(as_t3(u)), as_t3(moved).allclose(as_t3(u)))
try:
    moved.allclose(u)
except ValueError:
    print('moved.allclose(u) raises ValueError: the frames differ')

# --- Keep a result exactly ---

z.save('z.npz')
print(t3t.TuckerTensorTrain.load('z.npz').corewise_equal(z))

u.save('u.npz')
u_loaded = t3t.T3Tangent.load('u.npz')
print(np.array_equal(u_loaded.to_vector(), u.to_vector()) and bool(u_loaded.frame.allclose(u.frame, rtol=0.0)))
