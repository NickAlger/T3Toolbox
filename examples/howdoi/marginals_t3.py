"""How do I sum, average or marginalize over modes, or integrate against weights?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/marginals.html
(source: docs/howdoi/marginals.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import math
import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results

# --- Sum over modes ---

m = x.sum(axis=1)
print(m.shape, np.allclose(m.to_dense(), X.sum(axis=1)))

m = x.sum(axis=(0, 2))
print(m.shape, np.allclose(m.to_dense(), X.sum(axis=(0, 2))))

print(x.sum(axis=-1).shape)  # the last mode

s = x.sum()
print(type(s).__name__, np.isclose(s, X.sum()))

m = x.sum(axis=1)
m_small, _, _ = m.t3svd()
print(m.tucker_ranks, m.tt_ranks, '->', m_small.tucker_ranks, m_small.tt_ranks)
print(np.allclose(m_small.to_dense(), X.sum(axis=1)))

# --- Averages ---

print(np.allclose((x.sum(axis=1) / x.shape[1]).to_dense(), X.mean(axis=1)))
print(np.allclose((x.sum(axis=(0, 2)) / math.prod([x.shape[0], x.shape[2]])).to_dense(),
                  X.mean(axis=(0, 2))))
print(np.isclose(x.sum() / math.prod(x.shape), X.mean()))

# --- Weighted sums and integrals ---

ws = [np.random.rand(N) for N in x.shape]  # one weight per index of each mode
xw = t3t.TuckerTensorTrain(tuple(B * w for B, w in zip(x.tucker_cores, ws)), x.tt_cores)
print(xw.tucker_ranks, xw.tt_ranks)
print(np.isclose(xw.sum(), np.einsum('ijk,i,j,k->', X, *ws)))  # the integral
print(np.allclose(xw.to_dense(), np.einsum('ijk,i,j,k->ijk', X, *ws)))  # the weighted tensor

B0, B1, B2 = x.tucker_cores
partial = t3t.TuckerTensorTrain((B0, B1 * ws[1], B2 * ws[2]), x.tt_cores).sum(axis=(1, 2))
print(partial.shape, np.allclose(partial.to_dense(), np.einsum('ijk,j,k->i', X, ws[1], ws[2])))

W = t3t.TuckerTensorTrain.from_canonical([w[None, :] for w in ws])  # factors of shape (1, Ni)
print(np.isclose(x.inner(W), np.einsum('ijk,i,j,k->', X, *ws)))
print((x * W).tucker_ranks, (x * W).tt_ranks, np.allclose((x * W).to_dense(), xw.to_dense()))

# --- Marginals of a probability table ---

factors = [np.random.rand(4, N) for N in (10, 11, 12)]  # four nonnegative rank-1 terms
p = t3t.TuckerTensorTrain.from_canonical(factors)
p = p / p.sum()
P = p.to_dense()

p01 = p.sum(axis=2)       # the joint marginal of modes 0 and 1, a 10 x 11 table
p0 = p.sum(axis=(1, 2))   # the marginal of mode 0
print(p01.shape, np.allclose(p01.to_dense(), P.sum(axis=2)))
print(p0.shape, np.isclose(p0.to_dense().sum(), 1.0))

i0 = np.arange(10)        # the expected value of the index of mode 0
p_i0 = t3t.TuckerTensorTrain((p.tucker_cores[0] * i0,) + p.tucker_cores[1:], p.tt_cores)
print(np.isclose(p_i0.sum(), np.sum(P.sum(axis=(1, 2)) * i0)))
