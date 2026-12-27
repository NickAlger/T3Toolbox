"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import ufv_conversions, ufv_operations, ut3_constructors, utv_operations

def draw():
    x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    frame, _ = ufv_conversions.ut3_orthogonal_representations(x)
    g = tuple(np.random.randn(*shape) for shape in ufv_operations.ufv_coordinate_shapes(frame[:4]))  # not gauged
    return x, frame, utv_operations.utv_orthogonal_gauge_projection(frame[:4], g, frame[4], frame[5])

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
print(corewise.corewise_equal(x_again[:2], x[:2]), corewise.corewise_equal(u_again, u))
print(utv_operations.utv_gauge_residual(frame[:4], u, frame[4], frame[5]) < 1e-12)
