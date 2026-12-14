"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: ragged cores ---

import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import fv_conversions, fv_operations, t3_constructors, tv_operations

def draw():
    x = t3_constructors.t3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    frame = fv_conversions.t3_orthogonal_representations(x)[0]
    g = fv_operations.fv_coordinates_randn(fv_operations.fv_coordinate_shapes(frame))
    return x, frame, tv_operations.tv_orthogonal_gauge_projection(frame, g)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
print(corewise.corewise_equal(x_again, x), corewise.corewise_equal(u_again, u))

rng = np.random.default_rng(0)
tucker_shapes, tt_shapes = fv_operations.fv_coordinate_shapes(frame)
g = (tuple(rng.standard_normal(s) for s in tucker_shapes), tuple(rng.standard_normal(s) for s in tt_shapes))
u = tv_operations.tv_orthogonal_gauge_projection(frame, g)
print(tv_operations.tv_gauge_residual(frame, u) < 1e-12)
