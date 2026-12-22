"""How do I work with stacked objects?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/stacking.html
(source: docs/howdoi/stacking.md). GENERATED from that page; edit the page, not this file.
"""

# --- Stacked tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
frame = t3t.MANIFOLD.base_point(xs).frame                # C = (2,): two base points
u = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))  # K = (4,): four vectors at each
v = t3t.MANIFOLD.randn(frame, tangent_stack_shape=(4,))
U, V = u.to_dense(), v.to_dense()

print(u.tangent_stack_shape, u.frame_stack_shape, u.stack_shape)
print(frame.stack_shape, [V_i.shape for V_i in u.tucker_coordinates])
print(U.shape)

# --- Inner products and norms of each element ---

print(t3t.MANIFOLD.inner(u, v).shape, t3t.MANIFOLD.norm(u).shape)
print(np.allclose(t3t.MANIFOLD.inner(u, v), np.einsum('kcijl,kcijl->kc', U, V)))

w = t3t.MANIFOLD.randn(frame)
try:
    u + w
except ValueError:
    print(u.stack_shape, '+', w.stack_shape, 'raises ValueError')

# --- Split and join the tangent stack ---

uu = u.unstack_tangents()
print(len(uu), uu[0].stack_shape, uu[0].frame is uu[1].frame)
print(np.allclose((uu[0] + uu[1]).to_dense(), U[0] + U[1]))

u2 = t3t.T3Tangent.stack_tangents(uu)
print(u2.tangent_stack_shape, np.allclose(u2.to_dense(), U))

s = u.sum_tangents()
print(s.tangent_stack_shape, s.frame_stack_shape, np.allclose(s.to_dense(), U.sum(axis=0)))

x_new = t3t.MANIFOLD.retract(t3t.MANIFOLD.base_point(xs), 0.01 * s)
print(x_new.stack_shape, x_new.tucker_ranks)

# --- Split and join the frame stack ---

ff = u.unstack_frame()
print(len(ff), ff[1].tangent_stack_shape, ff[1].frame_stack_shape)
print(np.allclose(ff[1].to_dense(), U[:, 1]))

for expr in ['ff[0] + ff[1]', 't3t.T3Tangent.stack_tangents(ff)']:
    try:
        eval(expr)
    except ValueError:
        print(expr, 'raises ValueError')

u3 = t3t.T3Tangent.stack_frame(ff)
print(u3.stack_shape, np.allclose(u3.to_dense(), U))

p0 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
p1 = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
t0 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(p0).frame)
t1 = t3t.MANIFOLD.randn(t3t.MANIFOLD.base_point(p1).frame)
tt = t3t.T3Tangent.stack_frame((t0, t1))
print(tt.tangent_stack_shape, tt.frame_stack_shape)
