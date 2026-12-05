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

frame = t3t.T3Frame.from_t3(x)
print(frame.is_orthogonal())
xl = t3t.TuckerTensorTrain(frame.down_tucker_cores, frame.left_tt_cores)
xr = frame.to_t3()  # down_tucker_cores with right_tt_cores
print(xl.is_left_orthogonal(), xr.is_right_orthogonal())
print(np.allclose(xl.to_dense(), X), np.allclose(xr.to_dense(), X))

cf = t3t.COREWISE.frame(x)
of = cf.orthogonalize()
print(cf.is_orthogonal(), of.is_orthogonal(), np.allclose(of.to_dense(), X))

ux = t3t.UniformTuckerTensorTrain.from_t3(x)
print(t3t.UT3Frame.from_ut3(ux).is_orthogonal(), t3t.UNIFORM_COREWISE.frame(ux).orthogonalize().is_orthogonal())

# --- Every relative form at once ---

frame, var = t3t.t3_orthogonal_representations(x)
D, U, L, R = frame.down_tucker_cores, frame.up_tt_cores, frame.left_tt_cores, frame.right_tt_cores
k = 1
around_tt = t3t.TuckerTensorTrain(D, L[:k] + (var.tt_variations[k],) + R[k + 1:])
around_tucker = t3t.TuckerTensorTrain(D[:k] + (var.tucker_variations[k],) + D[k + 1:],
                                      L[:k] + (U[k],) + R[k + 1:])
print(np.allclose(around_tt.to_dense(), X), np.allclose(around_tucker.to_dense(), X))
print([bool(np.isclose(np.linalg.norm(H), np.linalg.norm(X))) for H in var.tt_variations],
      [bool(np.isclose(np.linalg.norm(V), np.linalg.norm(X))) for V in var.tucker_variations])
