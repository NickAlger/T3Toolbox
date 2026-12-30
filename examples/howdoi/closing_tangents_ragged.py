"""How do I close the boundary legs of a tangent vector?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/closing_tangents.html
(source: docs/howdoi/closing_tangents.md). GENERATED from that page; edit the page, not this file.
"""

# --- Close a tangent vector ---

import numpy as np
import t3toolbox as t3t

MANIFOLD = t3t.MANIFOLD
np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (2, 3, 4, 3))  # shape, Tucker ranks, TT ranks
a, b = np.random.randn(2), np.random.randn(3)

p = MANIFOLD.base_point(x)
u = MANIFOLD.randn(p.frame)
U = u.to_dense(a, b)
print(U.shape)

s = 1e-6
moved = MANIFOLD.retract(p, s * u)
print(moved.tt_ranks)  # the legs are kept
print(np.allclose((moved.to_dense(a, b) - x.to_dense(a, b)) / s, U, atol=1e-3))

print(np.allclose(u.to_dense(), u.to_dense(np.ones(2), np.ones(3))))
print(u.to_dense('open', b).shape)  # or leave a leg open: it is an axis

# --- Sample it without the dense tensor ---

ww = [np.random.randn(5, N) for N in x.shape]  # 5 samples, one vector for each mode
z = u.apply(ww, incoming_left=a, incoming_right=b)
print(z.shape, np.allclose(z, np.einsum('ijk,wi,wj,wk->w', U, *ww)))

# --- When the closing vectors change too ---

da, db = np.random.randn(2), np.random.randn(3)
dX = x.to_dense(da, b) + u.to_dense(a, b) + x.to_dense(a, db)
fd = (moved.to_dense(a + s * da, b + s * db) - x.to_dense(a, b)) / s
print(np.allclose(fd, dX, atol=1e-3))

# --- Inner products and projections for the closed tensor ---

v = MANIFOLD.randn(p.frame)
V = v.to_dense(a, b)
legs = ('open', 'open')
print(np.isclose(MANIFOLD.inner(u, v), np.sum(u.to_dense(*legs) * v.to_dense(*legs))))
print(np.isclose(MANIFOLD.inner(u, v), np.sum(U * V)))

pc = MANIFOLD.base_point(x.squash_tails(a, b))
uc, vc = (MANIFOLD.transport(w.squash_tails(a, b), pc.frame) for w in (u, v))
print(pc.frame.left_ranks[0], pc.frame.right_ranks[-1])  # no legs left to close
print(np.allclose(uc.to_dense(), U), np.isclose(MANIFOLD.inner(uc, vc), np.sum(U * V)))

# --- Split a tangent vector into two pieces ---

z = u.to_t3()
left, right = u.to_t3_boundaries(a, b)
print(z.tt_ranks, np.allclose(z.to_dense(left, right), U))

first, second = z.segment(0, 1), z.segment(1, 3)
F, S = first.to_dense(left, 'open'), second.to_dense('open', right)
print(F.shape, S.shape)
print(np.allclose(np.einsum('iq,qjk->ijk', F, S), U))

r = p.frame.left_ranks[1]
print(r, p.frame.right_ranks[1])
moves_later = np.einsum('iq,qjk->ijk', F[:, :r], S[:r])
moved_before = np.einsum('iq,qjk->ijk', F[:, r:], S[r:])
print(np.allclose(moves_later + moved_before, U))

print(np.array_equal(left, [*a, 0, 0]), np.array_equal(right, [0, 0, 0, *b]))
print(np.allclose(z.to_dense(), u.to_dense()))  # ones on both halves: wrong, and nothing raises

F, S = u.segment(0, 1).to_t3().to_dense(left, 'open'), u.segment(1, 3).to_t3().to_dense('open', right)
print(np.allclose(np.einsum('iq,qjk->ijk', F, S), U))
