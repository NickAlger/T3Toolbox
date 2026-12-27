"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, utv_operations

shape = (10, 11, 12)

def draw():
    x, masks = ut3_constructors.ut3_corewise_randn(shape, (3, 5, 2), (1, 3, 2, 1))
    frame, frame_masks, _ = ufv_conversions.ut3_orthogonal_representations(x, shape, masks)
    g = tuple(np.random.randn(*s) for s in ufv_operations.ufv_coordinate_shapes(frame))  # not gauged
    return x, frame, frame_masks, utv_operations.utv_orthogonal_gauge_projection(frame, g, shape, frame_masks)

np.random.seed(0)
x, frame, frame_masks, u = draw()
np.random.seed(0)
x_again, _, _, u_again = draw()
print(corewise.corewise_equal(x_again, x), corewise.corewise_equal(u_again, u))
print(utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) < 1e-12)
