"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Seed the random state ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.uniform as ut3

def draw():
    x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
    frame = t3t.T3Frame.random_orthogonal((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    return x, frame, t3t.MANIFOLD.randn(frame)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
np.random.seed(1)
x_other, _, _ = draw()
same = lambda a, b: all(np.array_equal(p, q) for p, q in zip(a.to_vector(), b.to_vector()))
print(x_again.corewise_equal(x), bool(frame_again.allclose(frame, rtol=0.0)), same(u_again, u))
print(x_other.corewise_equal(x))

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))

np.random.seed(0)
x_bigger = t3t.TuckerTensorTrain.randn((10, 11, 12), (4, 5, 2), (1, 3, 2, 1))  # one Tucker rank more
y_after = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
print(y_after.corewise_equal(y))

np.random.seed(0)
ux, masks = ut3.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
np.random.seed(0)
xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(2,))
X = x.to_dense()
print(np.allclose(ut3.to_dense(ux, masks), X), np.allclose(xs.to_dense()[0], X))
print(np.allclose(ut3.to_dense(*ut3.from_t3(x)), X))

state = np.random.get_state()
z, _, _ = (x + y).t3svd()
f = t3t.MANIFOLD.base_point(x).frame
up, up_masks = ut3.MANIFOLD.base_point(ux, masks)
p = t3t.T3BasePoint.augmented(x, (4, 6, 3), (1, 4, 3, 1))
print(all(np.array_equal(a, b) for a, b in zip(state, np.random.get_state())))
