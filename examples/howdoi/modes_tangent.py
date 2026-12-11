"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tangent vectors ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
frame = t3t.MANIFOLD.frame(x)
u = t3t.MANIFOLD.randn(frame)
U = u.to_dense()

ur = u.reverse()
print(ur.frame.is_orthogonal(), ur.frame.allclose(t3t.MANIFOLD.frame(x.reverse())))
print(np.allclose(ur.to_dense(), U.transpose(2, 1, 0)))

print(ur.is_gauged())
try:
    t3t.MANIFOLD.norm(ur)
except ValueError:
    print('MANIFOLD.norm raises')
with t3t.unsafe():
    print(np.isclose(t3t.MANIFOLD.norm(ur), np.linalg.norm(U)))
print(np.allclose(t3t.MANIFOLD.project(ur).to_dense(), U.transpose(2, 1, 0)))

ug = t3t.MANIFOLD.project_oblique(ur)
print(ug.is_gauged(), np.allclose(ug.to_dense(), U.transpose(2, 1, 0)))
print(np.isclose(t3t.MANIFOLD.norm(ug), np.linalg.norm(U)))

uu = t3t.UNIFORM_MANIFOLD.randn(t3t.UNIFORM_MANIFOLD.frame(t3t.UniformTuckerTensorTrain.from_t3(x)))
uur = uu.reverse()
print(np.allclose(uur.to_dense(), uu.to_dense().transpose(2, 1, 0)), uur.is_gauged())
uug = t3t.UNIFORM_MANIFOLD.project_oblique(uur)
print(uug.is_gauged(), np.allclose(uug.to_dense(), uur.to_dense()))
