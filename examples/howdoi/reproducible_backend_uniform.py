"""How do I make my results reproducible?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/reproducible.html
(source: docs/howdoi/reproducible.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: uniform supercores ---

import numpy as np
from t3toolbox.backend.base import corewise
from t3toolbox.backend.algebra import ufv_conversions, ut3_constructors, utv_operations

def draw():
    x = ut3_constructors.ut3_corewise_randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
    frame, v = ufv_conversions.ut3_orthogonal_representations(x)
    g = (np.random.randn(*v[0].shape), np.random.randn(*v[1].shape)) + v[2:]  # not gauged
    return x, frame, utv_operations.utv_orthogonal_gauge_projection(frame, g)

np.random.seed(0)
x, frame, u = draw()
np.random.seed(0)
x_again, frame_again, u_again = draw()
print(corewise.corewise_equal(x_again[:2], x[:2]), corewise.corewise_equal(u_again[:2], u[:2]))
print(utv_operations.utv_gauge_residual(frame, u) < 1e-12)
