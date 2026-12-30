"""How do I hand a T3 or a tangent vector to an outside tool?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/outside_tools.html
(source: docs/howdoi/outside_tools.md). GENERATED from that page; edit the page, not this file.
"""

# --- A linear solve with scipy ---

import numpy as np
import t3toolbox as t3t
from scipy.sparse.linalg import LinearOperator, cg

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.base_point(x).frame
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
a = y * y + 1.0  # entries at least 1
z = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 2, 2), (1, 2, 2, 1))
A, Z = a.to_dense(), z.to_dense()

def matvec(c):
    u = t3t.T3Tangent.from_vector(c, frame)
    u_t3 = u.to_t3().squash_tails(*u.to_t3_boundaries())
    return t3t.MANIFOLD.project_ambient(frame, a * u_t3).to_vector()

b = t3t.MANIFOLD.project_ambient(frame, z).to_vector()
M = LinearOperator((b.size, b.size), matvec=matvec)
c, info = cg(M, b, rtol=1e-10)
u = t3t.T3Tangent.from_vector(c, frame)
print(info, u.is_gauged())

R = A * u.to_dense() - Z
for _ in range(3):
    V = t3t.MANIFOLD.randn(frame).to_dense()
    print(abs(np.sum(R * V)) < 1e-8 * np.linalg.norm(R) * np.linalg.norm(V))

p = t3t.MANIFOLD.randn(frame).to_vector()  # gauged
q = t3t.MANIFOLD.randn(frame).to_vector()
r = t3t.MANIFOLD.randn(frame, entrywise=True).to_vector()  # not gauged
print(np.isclose(p @ matvec(q), q @ matvec(p)))
print(np.isclose(p @ matvec(r), r @ matvec(p)))

g = t3t.MANIFOLD.randn(frame, entrywise=True)  # not gauged
_, info = cg(M, g.to_vector(), rtol=1e-10, maxiter=300)
print(info)
_, info = cg(M, g.gauged().to_vector(), rtol=1e-10)
print(info)
