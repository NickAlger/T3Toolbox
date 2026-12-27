"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Uniform supercores ---

import numpy as np
import t3toolbox as t3t
from t3toolbox.backend.algebra import t3_operations, ut3_conversions, ut3_linalg, utv_operations
from t3toolbox.backend.sampling import ut3_sampling
from t3toolbox.backend.algebra.ut3_conversions import ut3_to_dense
from t3toolbox.backend.algebra.ut3_masking import ut3_apply_masks

np.random.seed(0)
x_object = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1)))
x = x_object.data  # (tucker_supercore, tt_supercore, shape, masks)
X = ut3_to_dense(ut3_apply_masks(x[:2], x[2], x[3]), x[2])

print(np.isclose(ut3_sampling.ut3_full_sum(ut3_apply_masks(x[:2], x[2], x[3])), X.sum()))

ws = [np.random.rand(N) for N in X.shape]
d, N = x[0].shape[0], x[0].shape[-1]
padded = np.zeros((d, N))                      # pad with zeros
for i, w in enumerate(ws):
    padded[i, :len(w)] = w
B = x[0] * padded.reshape((d,) + (1,) * (x[0].ndim - 2) + (N,))  # broadcast over any stack and the rank axis n
xw = (B,) + x[1:]
print(np.isclose(ut3_sampling.ut3_full_sum(ut3_apply_masks(xw[:2], xw[2], xw[3])), np.einsum('ijk,i,j,k->', X, *ws)))

W = t3t.UniformTuckerTensorTrain.from_t3(
    t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws])).data  # rank-1 weights
print(np.isclose(ut3_linalg.ut3_inner(ut3_apply_masks(x[:2], x[2], x[3]), ut3_apply_masks(W[:2], W[2], W[3]), x[2]), np.einsum('ijk,i,j,k->', X, *ws)))

m = t3_operations.t3_sum(ut3_conversions.ut3_to_t3(x[:2], x[2], x[3]), axis=1)
print(np.allclose(t3t.TuckerTensorTrain(*m).to_dense(), X.sum(axis=1)))

point = t3t.MANIFOLD.base_point(x_object).frame
frame = point.data                                     # (down, up, left, right, shape, masks)
u = t3t.MANIFOLD.randn(point).coordinates              # (tucker_coordinates, tt_coordinates)
t = utv_operations.utv_to_ut3(frame, u)
U = ut3_to_dense(ut3_apply_masks(t[:2], t[2], t[3]), t[2])

print(np.isclose(ut3_sampling.ut3_full_sum(ut3_apply_masks(t[:2], t[2], t[3])), U.sum()))

integral = np.einsum('ijk,i,j,k->', U, *ws)
print(np.isclose(ut3_linalg.ut3_inner(ut3_apply_masks(t[:2], t[2], t[3]), ut3_apply_masks(W[:2], W[2], W[3]), t[2]), integral))
