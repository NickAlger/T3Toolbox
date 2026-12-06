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
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

print(u.to_t3().tucker_ranks, u.to_t3().tt_ranks)
print(np.allclose(u.to_t3(include_shift=True).to_dense(), X + U))

# --- Retract ---

x_new = t3t.MANIFOLD.retract(0.1 * u)
print(x_new.tucker_ranks, x_new.tt_ranks)

def error(h):
    return np.linalg.norm(t3t.MANIFOLD.retract(h * u).to_dense() - (X + h * U))

print(f'{error(0.01) / error(0.1):.2f}')

# --- Transport ---

new_frame = t3t.MANIFOLD.frame(x_new)
v = t3t.MANIFOLD.randn(new_frame)
try:
    u + v
except ValueError:
    print('u + v raises ValueError')

u_moved = t3t.MANIFOLD.transport(u, new_frame)
print(np.allclose(u_moved.to_dense(), t3t.MANIFOLD.project_ambient(new_frame, U).to_dense()))
print(np.allclose((u_moved + v).to_dense(), u_moved.to_dense() + v.to_dense()))

other_frame = t3t.MANIFOLD.frame(x.t3svd()[0])  # the same point, another frame
print(other_frame.allclose(frame).all())       # the same point
try:
    u + t3t.MANIFOLD.randn(other_frame)
except ValueError:
    print('u + (vector at other_frame) raises ValueError')
print(np.allclose(t3t.MANIFOLD.transport(u, other_frame).to_dense(), U))

# --- Normalize ---

n = (3 * u).normalized()
print(np.isclose(np.linalg.norm(n.to_dense()), 1.0))

g = t3t.COREWISE.randn(frame)  # not gauged
print(np.isclose(np.linalg.norm(g.normalized().to_dense()), 1.0))
print(np.isclose(np.linalg.norm(t3t.MANIFOLD.project_oblique(g).normalized().to_dense()), 1.0))
