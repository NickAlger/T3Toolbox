"""How do I orthogonalize a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/orthogonalize.html
(source: docs/howdoi/orthogonalize.md). GENERATED from that page; edit the page, not this file.
"""

# --- Left- and right-orthogonal forms ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
X = x.to_dense()  # a dense copy, used only to check the results
print(x.is_left_orthogonal(), x.is_right_orthogonal())

xl = x.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
xr = x.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(xl.is_left_orthogonal(), xr.is_right_orthogonal())
print(np.allclose(xl.to_dense(), X), np.allclose(xr.to_dense(), X))
print(np.isclose(np.linalg.norm(xl.tt_cores[-1]), np.linalg.norm(X)),
      np.isclose(np.linalg.norm(xr.tt_cores[0]), np.linalg.norm(X)))

B, G = xl.tucker_cores[1], xl.tt_cores[1]
print(np.allclose(np.einsum('io,jo->ij', B, B), np.eye(B.shape[0])))   # down
print(np.allclose(np.einsum('aib,aic->bc', G, G), np.eye(G.shape[2])))  # left

print(x.t3svd()[0].is_left_orthogonal(), x.t3svd(max_tt_ranks=2)[0].is_left_orthogonal())

print(x.left_orthogonalize_tt_cores().is_left_orthogonal())
xu = x.up_orthogonalize_tt_cores()
G = xu.tt_cores[1]
print(np.allclose(np.einsum('aib,ajb->ij', G, G), np.eye(G.shape[1])), np.allclose(xu.to_dense(), X))

# --- Orthogonal relative to one core ---

y = x.orthogonalize_relative_to_tt_core(1)
print(np.allclose(y.to_dense(), X), np.isclose(np.linalg.norm(y.tt_cores[1]), np.linalg.norm(X)))

y = x.orthogonalize_relative_to_tucker_core(1)
print(np.allclose(y.to_dense(), X), np.isclose(np.linalg.norm(y.tucker_cores[1]), np.linalg.norm(X)))

print(x.orthogonalize_relative_to_tt_core(2).is_left_orthogonal(),
      x.orthogonalize_relative_to_tt_core(0).is_right_orthogonal())

s = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 2, 2))
print(s.tt_ranks)
y = s.orthogonalize_relative_to_tt_core(2)
print(y.is_left_orthogonal(), np.isclose(np.linalg.norm(y.tt_cores[2]), np.linalg.norm(s.to_dense())))

y = s.squash_tails().orthogonalize_relative_to_tt_core(2)
print(y.tt_ranks, np.isclose(np.linalg.norm(y.tt_cores[2]), np.linalg.norm(s.to_dense())))

# --- One edge at a time ---

y = x.orthogonalize_relative_to_tucker_core(1)
_, ss = y.down_svd_tucker_core(1)
X_1 = np.moveaxis(X, 1, 0).reshape(11, -1)  # mode-1 matricization
print(ss.shape, np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))

y = x.orthogonalize_relative_to_tt_core(1)
_, ss = y.left_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X.reshape(10 * 11, 12), compute_uv=False)[:2]))
_, ss = y.right_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X.reshape(10, 11 * 12), compute_uv=False)[:3]))
_, ss = y.up_svd_tt_core(1)
print(ss.shape, np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))

_, ss = x.down_svd_tucker_core(1)  # x itself is not orthogonal: other numbers
print(np.allclose(ss, np.linalg.svd(X_1, compute_uv=False)[:5]))

y = x.orthogonalize_relative_to_tucker_core(1)
_, ss = y.down_svd_tucker_core(1)
y3, _ = y.down_svd_tucker_core(1, max_rank=3)
print(y3.tucker_ranks, np.isclose(np.linalg.norm(y3.to_dense() - X), np.linalg.norm(ss[3:])))

# --- Ranks ---

w = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 6, 6, 1))
print(w.minimal_ranks())
print(w.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores().ranks)
print(w.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores().ranks)
print(w.orthogonalize_relative_to_tt_core(1).ranks)

wl = w.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores()
print(wl.rank_adjustment_sweep('right_to_left').ranks)

x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
s = x + x
print(s.down_orthogonalize_tucker_cores().left_orthogonalize_tt_cores().ranks)
print(s.t3svd()[0].ranks, s.t3svd(rtol=1e-10)[0].ranks)

# --- Skip the sweep in t3svd ---

a, _, _ = xr.t3svd(max_tt_ranks=1, assume_orthogonal=True)
b, _, _ = x.t3svd(max_tt_ranks=1)
print(xr.is_right_orthogonal(), xr.tt_ranks, np.allclose(a.to_dense(), b.to_dense()))

try:
    x.t3svd(max_tt_ranks=1, assume_orthogonal=True)  # x is not right-orthogonal
except ValueError as e:
    print('ValueError:', str(e).split(',')[0])

with t3t.unsafe():
    c, _, _ = x.t3svd(max_tt_ranks=1, assume_orthogonal=True)
    print(np.allclose(c.to_dense(), b.to_dense()))
    c, _, _ = x.t3svd(assume_orthogonal=True)
print(np.allclose(c.to_dense(), X), c.is_left_orthogonal())

s = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 10, 4), (2, 6, 4, 2))
b, _, _ = s.t3svd(max_tt_ranks=2)
sr = s.down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
print(sr.is_right_orthogonal(), sr.tt_ranks)
try:
    sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)
except ValueError as e:
    print('ValueError:', str(e).split('. ')[0])

sr = s.squash_tails().down_orthogonalize_tucker_cores().right_orthogonalize_tt_cores()
a, _, _ = sr.t3svd(max_tt_ranks=2, assume_orthogonal=True)
print(sr.is_right_orthogonal(), sr.tt_ranks, np.allclose(a.to_dense(), b.to_dense()))
