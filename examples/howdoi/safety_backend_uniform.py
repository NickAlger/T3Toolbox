"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform backend ---

import numpy as np
import t3toolbox as t3t
from t3toolbox import safety
from t3toolbox.backend.algebra import ufv_masking, ufv_operations, utv_operations

np.random.seed(0)
ux = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
F = t3t.MANIFOLD.base_point(ux).frame
frame = F.data                                     # (down, up, left, right, shape, masks)
u = t3t.MANIFOLD.randn(F).coordinates              # (tucker_coordinates, tt_coordinates)
g = t3t.MANIFOLD.randn(F, entrywise=True).coordinates  # not gauged

if safety.checks_active(frame[:4], u, g):
    tol = safety.effective_rtol(frame[:4], u, g)
    print(ufv_operations.ufv_frame_orthogonality_residual(frame[:4], frame[4], frame[5]) <= tol)
    print(utv_operations.utv_gauge_residual(frame[:4], u, frame[4], frame[5]) <= tol,
          utv_operations.utv_gauge_residual(frame[:4], g, frame[4], frame[5]) <= tol)

masked = ufv_masking.ufv_apply_frame_masks(frame[:4], frame[4], frame[5])
print(safety.frames_equal(masked, masked))
