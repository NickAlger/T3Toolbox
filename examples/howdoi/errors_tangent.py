"""How do I fix a shape or rank error?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/errors.html
(source: docs/howdoi/errors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors at different frames ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
x2 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame, frame2 = t3t.MANIFOLD.base_point(x).frame, t3t.MANIFOLD.base_point(x2).frame
u = t3t.MANIFOLD.randn(frame)
u2 = t3t.MANIFOLD.randn(frame2)
try:
    u + u2
except ValueError as e:
    print('ValueError:', e)

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
uy = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(y).frame)
try:
    u + uy
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])  # the message goes on to show the two shapes

u2_moved = t3t.MANIFOLD.transport(u2, frame)
w = u + u2_moved
print(w.frame is u.frame, np.allclose(u2_moved.to_dense(), u2.to_dense()))  # u2 changed

t = u.to_t3().squash_tails(*u.to_t3_boundaries()) + u2.to_t3().squash_tails(*u2.to_t3_boundaries())
print(np.allclose(t.to_dense(), u.to_dense() + u2.to_dense()))

# --- The frame stack and the tangent stack ---

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
u_k = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # K = (4,), C = ()
u_c = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(xs).frame)   # K = (), C = (4,)
print(u_k.stack_shape, u_k.tangent_stack_shape, u_k.frame_stack_shape)
print(u_c.stack_shape, u_c.tangent_stack_shape, u_c.frame_stack_shape)

try:
    u_k + u_c
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])  # the message goes on to show the two shapes

u_kc = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(xs).frame, tangent_stack_shape=(4,))
print(u_kc.stack_shape)
try:
    u_kc + u_c
except ValueError as e:
    print('ValueError:', e)

# --- A tangent vector from a frame and coordinates ---

y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
for other_frame in [t3t.MANIFOLD.base_point(xs).frame, t3t.MANIFOLD.base_point(y).frame]:
    try:
        t3t.T3Tangent(other_frame, u.coordinates)
    except ValueError as e:
        print('ValueError:', e)

print(t3t.MANIFOLD.base_point(y).frame.coordinate_shapes)

# --- Ragged and uniform tangent vectors ---

import t3toolbox.uniform as ut3

p, masks = ut3.MANIFOLD.base_point(*ut3.from_t3(x))
uu = ut3.MANIFOLD.randn(p.frame, masks)
for call in (lambda: u + uu, lambda: t3t.MANIFOLD.norm(uu), lambda: ut3.MANIFOLD.norm(u, masks)):
    try:
        call()
    except TypeError as e:
        print('TypeError:', e)

ut, t_masks = ut3.from_t3tangent(u)
w = ut3.tangent_add(ut, ut3.MANIFOLD.transport(uu, ut.frame, masks, t_masks), t_masks)
print(np.allclose(ut3.tangent_to_dense(w, t_masks), u.to_dense() + ut3.tangent_to_dense(uu, masks)))
