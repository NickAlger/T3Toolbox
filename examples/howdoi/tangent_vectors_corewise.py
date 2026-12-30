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

g = t3t.COREWISE.randn(x)
print(type(g).__name__, [B.shape for B in g.tucker_coordinates])
G = x.pushforward(g).to_dense(*x.pushforward_boundaries(g))  # the tensor of g at x
print(np.isclose(t3t.COREWISE.norm(g), np.linalg.norm(g.to_vector())), np.isclose(t3t.COREWISE.norm(g), np.linalg.norm(G)))

x_new = t3t.COREWISE.retract(x, g)
print(cw.corewise_equal(x_new.data, cw.corewise_add(x.data, g.coordinates)))
print(np.linalg.norm(t3t.COREWISE.retract(x, 0.001 * g).to_dense() - (X + 0.001 * G)) < 0.01 * np.linalg.norm(0.001 * G))

p = t3t.MANIFOLD.base_point(x)
u = t3t.MANIFOLD.randn(p.frame)
for name, step in (('MANIFOLD.retract(p, g)', lambda: t3t.MANIFOLD.retract(p, g)),
                   ('COREWISE.retract(x, u)', lambda: t3t.COREWISE.retract(x, u))):
    try:
        step()
    except TypeError:
        print(name, 'raises TypeError')
