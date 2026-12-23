"""How do I weight a Tucker tensor train or a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/weights.html
(source: docs/howdoi/weights.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.experimental.weights as t3w

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (2, 3, 2), (1, 2, 2, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

# --- What a weight does ---

w = t3w.T3Weights(
    tucker_weights=tuple(np.random.rand(n) + 0.5 for n in x.tucker_ranks),
    tt_weights=tuple(np.random.rand(r) + 0.5 for r in x.tt_ranks),
)
print(w.tucker_ranks, w.tt_ranks)

try:
    t3w.t3_absorb_weights(y, w)  # w has x's ranks, not y's
except ValueError as e:
    print('ValueError:', str(e).splitlines()[0])

xw = t3w.t3_absorb_weights(x, w)
print(xw.tucker_ranks, xw.tt_ranks)

B, G = x.tucker_cores, x.tt_cores
a, b = w.tucker_weights, w.tt_weights
XW = np.einsum('p,piq,q,qjr,r,rks,s,i,iI,j,jJ,k,kK->IJK',
               b[0], G[0], b[1], G[1], b[2], G[2], b[3], a[0], B[0], a[1], B[1], a[2], B[2])
print(np.allclose(xw.to_dense(), XW))

# --- Weighted norms and inner products ---

wy = t3w.T3Weights(tuple(np.random.rand(n) + 0.5 for n in y.tucker_ranks),
                   tuple(np.random.rand(r) + 0.5 for r in y.tt_ranks))
YW = t3w.t3_absorb_weights(y, wy).to_dense()

print(np.isclose(t3w.t3_weighted_norm(x, w), np.linalg.norm(XW), atol=0))
print(np.isclose(t3w.t3_weighted_inner(x, w, y, wy), np.sum(XW * YW), atol=0))

try:
    t3w.t3_weighted_norm(y, w)
except ValueError as e:
    print('ValueError:', e)

(B0, B1, B2), (G0, G1, G2) = x.data
x2 = t3t.TuckerTensorTrain((B0[::-1], B1, B2), (G0[:, ::-1], G1, G2))
print(np.allclose(x2.to_dense(), X))
print(np.isclose(t3w.t3_weighted_norm(x2, w), t3w.t3_weighted_norm(x, w), atol=0))

# --- Reciprocal and square root ---

print(np.allclose(t3w.t3_absorb_weights(xw, w.reciprocal()).to_dense(), X))

r = w.sqrt()
print(np.allclose(t3w.t3_absorb_weights(t3w.t3_absorb_weights(x, r), r).to_dense(), XW))

# --- Weights for sums and products ---

ws = w.concatenate(wy)
print(ws.tt_ranks, x.direct_sum(y).tt_ranks)
print(np.allclose(t3w.t3_absorb_weights(x.direct_sum(y), ws).to_dense(), XW + YW))

wp = w.kronecker(wy)
print(wp.tt_ranks, (x * y).tt_ranks)
print(np.allclose(t3w.t3_absorb_weights(x * y, wp).to_dense(), XW * YW))
