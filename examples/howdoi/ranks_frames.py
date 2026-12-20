"""How do I change the ranks of a Tucker tensor train?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/ranks.html
(source: docs/howdoi/ranks.md). GENERATED from that page; edit the page, not this file.
"""

# --- Frames for a grown point ---

import numpy as np
import t3toolbox as t3t
import t3toolbox.manifold as t3m
from t3toolbox.tangent_vectors import fv_aligned_padded_frame

np.random.seed(0)
y = t3t.TuckerTensorTrain.randn((10, 11, 12), (6, 8, 5), (1, 6, 5, 1))  # a target
x, _, _ = y.t3svd(max_tucker_ranks=(3, 5, 2), max_tt_ranks=(1, 3, 2, 1))  # an approximation of y
n, r = (4, 6, 3), (1, 4, 3, 1)
x0 = x.resize(x.shape, n, r)

P = t3t.T3BasePoint.padded(x, n, r)
F = P.frame
print(F.down_ranks, F.left_ranks, F.is_orthogonal())
print(P.to_t3().allclose(x0))

old = t3m.MANIFOLD.base_point(x).frame
print(np.array_equal(F.down_tucker_cores[0][:3], old.down_tucker_cores[0]))  # the old frame, bitwise

u = t3m.MANIFOLD.randn(F)
print(F.tangent_space_dimension() == t3m.manifold_dim(x0.structure))

# --- Align the new directions with a tensor ---

hint = y - x  # a T3, or a dense array of the same shape
Fa, movements = fv_aligned_padded_frame(old, n, r, hint, t3m.MANIFOLD.project_ambient)
print(Fa.down_ranks, Fa.is_orthogonal())

captured = lambda frame, h: float(t3m.MANIFOLD.norm(t3m.MANIFOLD.project_ambient(frame, h)))  # norm of the projection
print(captured(Fa, hint) > 1.5 * captured(F, hint))

v = t3m.MANIFOLD.project_ambient(F, hint)
F1, movement = v.align_padded(*x.minimal_ranks())
print(F1.down_ranks, float(movement) > 0.1)

Fc, _ = fv_aligned_padded_frame(old, n, r, hint, t3m.MANIFOLD.project_ambient, tol=1e-10, max_passes=300)
_, movement = t3m.MANIFOLD.project_ambient(Fc, hint).align_padded(*x.minimal_ranks())
print(float(movement) < 1e-8)

x_big = x.resize(x.shape, (3, 5, 2), (1, 3, 5, 1))  # the same tensor, TT rank 2 not minimal
v_big = t3m.MANIFOLD.project_ambient(t3t.T3BasePoint.padded(x_big, n, (1, 4, 5, 1)).frame, hint)
print(v_big.align_padded(*x_big.minimal_ranks())[0].is_orthogonal())
print(v_big.align_padded(x_big.tucker_ranks, x_big.tt_ranks)[0].is_orthogonal())  # wrong

# --- Start from the zero tensor ---

zero = t3t.TuckerTensorTrain.zeros((10, 11, 12), (0, 0, 0), (1, 0, 0, 1))
Fz, _ = fv_aligned_padded_frame(t3m.MANIFOLD.base_point(zero).frame, n, r, y, t3m.MANIFOLD.project_ambient)
print(Fz.down_ranks, Fz.is_orthogonal())
print(captured(Fz, y) > 1.5 * captured(t3t.T3BasePoint.padded(zero, n, r).frame, y))
