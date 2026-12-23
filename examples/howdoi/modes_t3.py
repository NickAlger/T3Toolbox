"""How do I take some of the modes of a Tucker tensor train, reverse their order, or join two T3s?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/modes.html
(source: docs/howdoi/modes.md). GENERATED from that page; edit the page, not this file.
"""

# --- Tucker tensor trains ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
y = t3t.TuckerTensorTrain.randn((13, 14), (4, 2), (1, 3, 1))
X, Y = x.to_dense(), y.to_dense()  # dense copies, used only to check the results

# --- Take some of the modes ---

s = x.segment(1, 3)  # modes 1 and 2
print(s.shape, s.tucker_ranks, s.tt_ranks)
print(x.segment(-1, 3).shape)  # the last mode

L = x.segment(0, 1).to_dense(left_boundary='open', right_boundary='open')  # shape (1, 10, 3)
S = s.to_dense(left_boundary='open', right_boundary='open')                # shape (3, 11, 12, 1)
print(L.shape, S.shape)
print(np.allclose(np.einsum('aib,bjkc->ijk', L, S), X))
print(np.allclose(s.to_dense(), S.sum(axis=(0, -1))))

# --- Join T3s end to end ---

z = t3t.TuckerTensorTrain.concatenate([x, y])
print(z.shape, z.tucker_ranks, z.tt_ranks)
print(np.allclose(z.to_dense(), np.multiply.outer(X, Y)))

try:
    t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), y])
except ValueError as e:
    print(e)

# --- Split and join again ---

pieces = [x.segment(0, 1), x.segment(1, 2), x.segment(2, 3)]
print([p.tt_ranks for p in pieces])
w = t3t.TuckerTensorTrain.concatenate(pieces)
print(w.tt_ranks, w.corewise_equal(x))

s1 = s.squash_tails()
print(s1.tt_ranks, np.allclose(s1.to_dense(), s.to_dense()))
print(np.allclose(t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), s]).to_dense(), X))
try:
    t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), s1])
except ValueError:
    print('the squashed piece does not fit')

# --- Reverse the mode order ---

r = x.reverse()
print(r.shape, r.tucker_ranks, r.tt_ranks)
print(np.allclose(r.to_dense(), X.transpose(2, 1, 0)))
print(r.reverse().corewise_equal(x))

# --- Other changes to the modes ---

p, _, _ = t3t.TuckerTensorTrain.t3svd_dense(X.transpose(1, 0, 2))
print(p.shape, np.allclose(p.to_dense(), X.transpose(1, 0, 2)))

v = np.random.randn(7)
e = t3t.TuckerTensorTrain.from_canonical([v[None, :]])  # one mode, all ranks 1
print(np.allclose(t3t.TuckerTensorTrain.concatenate([x, e]).to_dense(), np.multiply.outer(X, v)))

r1 = x.tt_ranks[1]
m = t3t.TuckerTensorTrain((v[None, :],), (np.eye(r1)[:, None, :],))  # TT ranks (r1, r1)
z = t3t.TuckerTensorTrain.concatenate([x.segment(0, 1), m, x.segment(1, 3)])
print(z.shape, np.allclose(z.to_dense(), np.einsum('ijk,m->imjk', X, v)))

B = list(x.tucker_cores)
B[1] = B[1][:, 2:5]  # indices 2, 3, 4 of mode 1
print(np.allclose(t3t.TuckerTensorTrain(tuple(B), x.tt_cores).to_dense(), X[:, 2:5, :]))

B[1] = x.tucker_cores[1][:, 4:5]  # index 4 only; mode 1 now has size 1
f = t3t.TuckerTensorTrain(tuple(B), x.tt_cores).sum(axis=1)
print(f.shape, np.allclose(f.to_dense(), X[:, 4, :]))

# --- Stacked Tucker tensor trains ---

xs = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1), stack_shape=(4,))
ys = t3t.TuckerTensorTrain.randn((13, 14), (4, 2), (1, 3, 1), stack_shape=(4,))
XS, YS = xs.to_dense(), ys.to_dense()  # shape (4, 10, 11, 12) and (4, 13, 14)

print(xs.segment(1, 3).stack_shape, xs.segment(1, 3).shape)
print(np.allclose(xs.reverse().to_dense(), XS.transpose(0, 3, 2, 1)))
zs = t3t.TuckerTensorTrain.concatenate([xs, ys])
print(np.allclose(zs.to_dense(), np.einsum('sijk,slm->sijklm', XS, YS)))
try:
    t3t.TuckerTensorTrain.concatenate([xs, y])  # y is not stacked
except ValueError:
    print('stack shapes differ')
