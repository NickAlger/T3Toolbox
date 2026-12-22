"""How do I create a Tucker tensor train, read it back, and save it?

A complete program from the documentation page
https://nickalger.github.io/T3Toolbox/howdoi/create.html
(source: docs/howdoi/create.md). GENERATED from that page; edit the page, not this file.
"""

# --- Random, zeros and ones ---

import numpy as np
import t3toolbox as t3t

np.random.seed(0)
x = t3t.TuckerTensorTrain.randn((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))  # shape, Tucker ranks, TT ranks
z = t3t.TuckerTensorTrain.zeros((10, 11, 12), (3, 5, 2), (1, 3, 2, 1))
o = t3t.TuckerTensorTrain.ones((10, 11, 12))
print(x)
print(o)
print(np.allclose(z.to_dense(), 0.0), np.allclose(o.to_dense(), 1.0))

x_unit = x / x.norm()
print(np.isclose(x_unit.norm(), 1.0))

# --- From your own cores ---

B = [np.random.randn(n, N) for n, N in zip((3, 5, 2), (10, 11, 12))]          # Tucker cores
G = [np.random.randn(r0, n, r1) for r0, n, r1 in [(1, 3, 3), (3, 5, 2), (2, 2, 1)]]  # TT cores
y = t3t.TuckerTensorTrain(tuple(B), tuple(G))
print(y)
print(np.allclose(y.to_dense(), np.einsum('ai,bj,ck,xay,ybz,zcw->ijk', *B, *G)))

try:
    t3t.TuckerTensorTrain(tuple(B), (G[0], G[2], G[1]))
except ValueError as e:
    print('ValueError:', e)

Y = y.to_dense()
y2 = y.copy()
y2.tucker_cores[0][0, 0] = 100.0
print(np.allclose(y.to_dense(), Y))  # y is unchanged

# --- From a dense array or another format ---

i, j, k = np.ogrid[1:11, 1:12, 1:13]
T = 1.0 / (i + j + k)  # a smooth tensor, shape (10, 11, 12)

x_full, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T)
x_dense, _, _ = t3t.TuckerTensorTrain.t3svd_dense(T, rtol=1e-4)
print(x_full.ranks)
print(x_dense.ranks, np.linalg.norm(x_dense.to_dense() - T) < 1e-3 * np.linalg.norm(T))

tt = [np.random.randn(1, 10, 3), np.random.randn(3, 11, 2), np.random.randn(2, 12, 1)]
t = t3t.TuckerTensorTrain.from_tensor_train(tt)
print(t.ranks, np.allclose(t.to_dense(), np.einsum('aib,bjc,ckd->ijk', *tt)))

t_small, _, _ = t.t3svd()
print(t_small.ranks, np.allclose(t_small.to_dense(), t.to_dense()))
print(t.has_minimal_ranks(), t_small.has_minimal_ranks())

F = [np.random.randn(4, N) for N in (10, 11, 12)]  # CP rank 4
c = t3t.TuckerTensorTrain.from_canonical(F)
print(c.ranks, np.allclose(c.to_dense(), np.einsum('ri,rj,rk->ijk', *F)))

c1 = c.squash_tails()
print(c1.ranks, np.allclose(c1.to_dense(), c.to_dense()))

# --- Read it back ---

X = x.to_dense()
print(X.shape)
print(x.shape, x.tucker_ranks, x.tt_ranks)
print(x.d, x.stack_shape)  # number of modes; () unless stacked
print(x.structure)  # shape, Tucker ranks, TT ranks, stack shape
print(x.core_shapes)
tucker_cores, tt_cores = x.data

print(x.size, x.data_size)

tt = x.to_tensor_train()
print([core.shape for core in tt])
print(np.allclose(np.einsum('aib,bjc,ckd->ijk', *tt), X))

v = x.to_vector()
print(v.shape)
x_again = t3t.TuckerTensorTrain.from_vector(v, x.shape, x.tucker_ranks, x.tt_ranks)
print(x_again.corewise_equal(x))  # the same cores, exactly

# --- Save and load ---

x.save('x.npz')
x_loaded = t3t.TuckerTensorTrain.load('x.npz')
print(x_loaded.corewise_equal(x), x_loaded.allclose(x))

x.save('my_t3')  # writes my_t3.npz
try:
    t3t.TuckerTensorTrain.load('my_t3')
except FileNotFoundError:
    print("load('my_t3') raises FileNotFoundError")
print(t3t.TuckerTensorTrain.load('my_t3.npz').corewise_equal(x))

print(sorted(np.load('x.npz').files))
