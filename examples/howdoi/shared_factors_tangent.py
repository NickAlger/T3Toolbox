"""How do I use shared Tucker factors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/shared_factors.html
(source: docs/howdoi/shared_factors.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m
from t3toolbox.backend.algebra import tv_operations

np.random.seed(0)
sharing = (0, 0, 1)
x = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1)).share(sharing, max_tucker_ranks=3)

geom = t3t.shared(t3t.MANIFOLD, sharing)
p = geom.base_point(x)
frame = p.frame
u = geom.randn(p)  # a random tied vector
print(geom, type(p).__name__, type(u).__name__)
print(u.is_gauged())

# --- Count the dimensions ---

us = geom.randn(p, tangent_stack_shape=(100,))  # 100 tied vectors
spanned = np.linalg.matrix_rank(us.to_dense().reshape(100, -1), tol=1e-8)
print(spanned, t3m.manifold_dim(x.structure, sharing=sharing), t3m.manifold_dim(x.structure))

# --- Tie a vector, or project a tensor ---

g = t3m.MANIFOLD.randn(frame)  # an untied vector
t = geom.project_tied(p, g)
G, T, U = g.to_dense(), t.to_dense(), u.to_dense()
print(np.allclose(geom.project_tied(p, t).to_dense(), T))  # t is tied
print(np.isclose(np.sum((G - T) * U), 0.0))              # G - T is orthogonal to the tied vector u

Y = np.random.randn(10, 10, 12)
q = geom.project_ambient(p, Y)
print(np.allclose(geom.project_tied(p, q).to_dense(), q.to_dense()))
print(np.isclose(geom.inner(u, t), np.sum(U * T)))

# --- Retract and transport ---

x_new = geom.retract(p, 0.1 * u)
print(x_new.ranks, x_new.tucker_cores[0] is x_new.tucker_cores[1])
print(bool(t3m.MANIFOLD.retract(p, 0.1 * u).has_shared_tucker_factors(sharing)))

def gap(t):  # distance between the retraction and x + t * u
    return np.linalg.norm(geom.retract(p, t * u).to_dense() - x.to_dense() - t * U)
print(gap(1e-3) < gap(1e-2) / 50)  # shrinks like t ** 2: they agree to first order

print(u.to_t3().tucker_ranks)

sd = geom.shared_frame_data(p)
tied = t3t.TuckerTensorTrain(*tv_operations.tv_to_t3(frame.data, u.coordinates, shared_data=sd))
print(tied.tucker_ranks, tied.tucker_cores[0] is tied.tucker_cores[1], np.allclose(tied.to_dense(*u.to_t3_boundaries()), U))

new_p = geom.base_point(x_new)
v = geom.transport(u, new_p)
print(v.is_gauged(), np.allclose(geom.project_tied(new_p, v).to_dense(), v.to_dense()))

# --- What the shared geometry checks ---

try:
    geom.retract(p, g)
except ValueError:
    print('retract of an untied vector raises ValueError')

y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 2, 2, 1))  # untied
print(geom.base_point(y).to_t3().allclose(y))

# --- The corewise geometry ---

cgeom = t3t.shared(t3t.COREWISE, sharing)
g = x.apply_corewise_transpose([np.random.randn(5, N) for N in x.shape], np.random.randn(5))   # a covector
c = cgeom.riesz(g)  # the tied vector that represents it
dB = c.tucker_coordinates
print(np.allclose(dB[0], dB[1]), np.allclose(dB[0], (g.tucker_coordinates[0] + g.tucker_coordinates[1]) / 2))

x_c = cgeom.retract(x, c)
print(x_c.tucker_cores[0] is x_c.tucker_cores[1])
print(np.allclose(x_c.tucker_cores[0], x.tucker_cores[0] + dB[0]))
