"""How do I turn the numerical safety checks on and off?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/safety.html
(source: docs/howdoi/safety.md). GENERATED from that page; edit the page, not this file.
"""

# --- Backend: check it yourself ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.backend.base.corewise as cw
from t3toolbox import safety
from t3toolbox.backend.algebra import fv_operations, tv_operations

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
F = t3t.MANIFOLD.base_point(x).frame
frame = F.data                             # (down, up, left, right) cores
u = t3t.MANIFOLD.randn(F).coordinates  # (tucker_coordinates, tt_coordinates), gauged
g = t3t.MANIFOLD.randn(F, entrywise=True).coordinates  # not gauged
U, G = tv_operations.tv_to_dense(frame, u), tv_operations.tv_to_dense(frame, g)

print(np.isclose(cw.corewise_dot(u, g), np.sum(U * G)))  # wrong, and no error

def checked_inner(frame, u, v):
    if safety.checks_active(frame, u, v):
        tol = safety.effective_rtol(frame, u, v)
        safety.require(fv_operations.fv_frame_orthogonality_residual(frame) <= tol,
                       'the frame is not orthogonal')
        safety.require(tv_operations.tv_gauge_residual(frame, u) <= tol and
                       tv_operations.tv_gauge_residual(frame, v) <= tol,
                       'the coordinates are not gauged')
    return cw.corewise_dot(u, v)

print(np.isclose(checked_inner(frame, u, u), np.sum(U * U)))
try:
    checked_inner(frame, u, g)
except ValueError as e:
    print('ValueError:', e)
with safety.unsafe():
    checked_inner(frame, u, g)  # not checked

other = t3t.MANIFOLD.base_point(t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))).frame.data
print(safety.frames_equal(frame, frame), safety.frames_equal(frame, other))

from t3toolbox.backend.algebra import sharing as backend_sharing

sharing = (0, 0, 1)
y = t3t.TuckerTensorTrain.randn((10, 10, 12), (3, 3, 2), (1, 3, 2, 1))
y_tied = y.share(sharing)
if safety.checks_active(y.data, y_tied.data):
    tol = safety.effective_rtol(y.data, y_tied.data)
    print(backend_sharing.tucker_sharing_residual(y.tucker_cores, sharing) <= tol,
          backend_sharing.tucker_sharing_residual(y_tied.tucker_cores, sharing) <= tol)
