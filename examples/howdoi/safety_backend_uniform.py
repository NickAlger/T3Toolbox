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
frame, shape, frame_masks = F.supercores, F.shape, F.masks.data  # frame: (down, up, left, right)
u = t3t.MANIFOLD.randn(F).coordinates              # (tucker_coordinates, tt_coordinates)
g = t3t.MANIFOLD.randn(F, entrywise=True).coordinates  # not gauged

if safety.checks_active(frame, u, g):
    tol = safety.effective_rtol(frame, u, g)
    print(ufv_operations.ufv_frame_orthogonality_residual(frame, shape, frame_masks) <= tol)
    print(utv_operations.utv_gauge_residual(frame, u, shape, frame_masks) <= tol,
          utv_operations.utv_gauge_residual(frame, g, shape, frame_masks) <= tol)

masked = ufv_masking.ufv_apply_frame_masks(frame, shape, frame_masks)
print(safety.frames_equal(masked, masked))
