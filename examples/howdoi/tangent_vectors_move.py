"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Retract and transport ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()
p = t3t.MANIFOLD.base_point(x)
frame = p.frame
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

print(u.to_t3().tucker_ranks, u.to_t3().tt_ranks)
print(np.allclose((p.as_tangent() + u).to_t3().to_dense(), X + U))

# --- Retract ---

x_new = t3t.MANIFOLD.retract(p, 0.1 * u)
print(x_new.tucker_ranks, x_new.tt_ranks)

def error(h):
    return np.linalg.norm(t3t.MANIFOLD.retract(p, h * u).to_dense() - (X + h * U))

print(f'{error(0.01) / error(0.1):.2f}')

# --- Transport ---

new_frame = t3t.MANIFOLD.base_point(x_new).frame
v = t3t.MANIFOLD.randn(new_frame)
try:
    u + v
except ValueError:
    print('u + v raises ValueError')

u_moved = t3t.MANIFOLD.transport(u, new_frame)
print(np.allclose(u_moved.to_dense(), t3t.MANIFOLD.project_ambient(new_frame, U).to_dense()))
print(np.allclose((u_moved + v).to_dense(), u_moved.to_dense() + v.to_dense()))

other = t3t.MANIFOLD.base_point(x.t3svd()[0])  # the same point, another frame
other_frame = other.frame
print(other.to_t3().allclose(x), other_frame.allclose(frame))       # the same point, other cores
try:
    u + t3t.MANIFOLD.randn(other_frame)
except ValueError:
    print('u + (vector at other_frame) raises ValueError')
print(np.allclose(t3t.MANIFOLD.transport(u, other_frame).to_dense(), U))

# --- Normalize ---

n = (3 * u).normalized()
print(np.isclose(np.linalg.norm(n.to_dense()), 1.0))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
print(np.isclose(np.linalg.norm(g.normalized().to_dense()), 1.0))
