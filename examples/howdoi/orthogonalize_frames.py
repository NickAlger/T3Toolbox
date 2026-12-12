"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Frames ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
X = x.to_dense()

p = t3t.t3_orthogonal_representations(x)
frame = p.frame
print(frame.is_orthogonal())
xl = p.to_t3()  # the left cores, then the last TT center
xr = t3t.TuckerTensorTrain(frame.down_tucker_cores, (p.tt_centers[0],) + frame.right_tt_cores[1:])
print(xl.is_left_orthogonal(), xr.is_right_orthogonal())
print(np.allclose(xl.to_dense(), X), np.allclose(xr.to_dense(), X))

cf = t3t.COREWISE.frame(x)
op = t3t.MANIFOLD.base_point(x)
print(cf.is_orthogonal(), op.frame.is_orthogonal(), np.allclose(op.to_t3().to_dense(), X))

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
up = t3t.MANIFOLD.base_point(ux)
print(t3t.UNIFORM_COREWISE.frame(ux).is_orthogonal(), up.frame.is_orthogonal(), np.allclose(up.to_ut3().to_dense(), X))

# --- Every relative form at once ---

p = t3t.t3_orthogonal_representations(x)
frame = p.frame
D, U, L, R = frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores
k = 1
around_tt = t3t.TuckerTensorTrain(D, L[:k] + (p.tt_centers[k],) + R[k + 1:])
around_tucker = t3t.TuckerTensorTrain(D[:k] + (p.tucker_centers[k],) + D[k + 1:],
                                      L[:k] + (U[k],) + R[k + 1:])
print(np.allclose(around_tt.to_dense(), X), np.allclose(around_tucker.to_dense(), X))
print([bool(np.isclose(np.linalg.norm(H), np.linalg.norm(X))) for H in p.tt_centers],
      [bool(np.isclose(np.linalg.norm(V), np.linalg.norm(X))) for V in p.tucker_centers])
