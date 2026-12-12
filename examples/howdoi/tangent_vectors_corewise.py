"""How do I work with tangent vectors?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/tangent_vectors.html
(source: docs/howdoi/tangent_vectors.md). GENERATED from that page; edit the page, not this file.
"""

# --- The two geometries ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

frame = t3t.COREWISE.frame(x)
g = t3t.COREWISE.randn(frame)
G = g.to_dense()
print(cw.corewise_equal((frame.down_tucker_cores, frame.left_tt_cores), x.data), frame.is_orthogonal())
print(np.isclose(t3t.COREWISE.norm(g), np.linalg.norm(G)))  # a coordinate norm, not the tensor norm

x_new = t3t.COREWISE.retract(g)
print(cw.corewise_equal(x_new.data, cw.corewise_add(x.data, g.coordinates)))
print(np.linalg.norm(t3t.COREWISE.retract(0.001 * g).to_dense() - (X + 0.001 * G)) < 0.01 * np.linalg.norm(0.001 * G))

p = t3t.MANIFOLD.base_point(x)
u = t3t.MANIFOLD.randn(p.frame)
U = u.to_dense()
try:
    t3t.MANIFOLD.retract(p, g)
except ValueError:
    print('MANIFOLD.retract(p, g) raises ValueError')

wrong = t3t.COREWISE.retract(0.001 * u)  # no error raised
print(np.linalg.norm(wrong.to_dense() - (X + 0.001 * U)) > 10 * np.linalg.norm(0.001 * U))  # far from x + 0.001 u
